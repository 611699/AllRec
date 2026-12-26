"""Split-specific offline GenPlugin user retrieval (sparse.py, fusion.py)."""

from dataclasses import dataclass
import string

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F


def _iter_title_terms(dataset):
    from nltk.tokenize import word_tokenize

    meta = getattr(dataset, "item2allmeta", None) or {}
    fallback = getattr(dataset, "item2meta", None) or {}
    strip = str.maketrans("", "", string.punctuation)
    for item in dataset.id_mapping["id2item"][1:]:
        record = meta.get(item) or fallback.get(item) or ""
        title = record.get("title", "") if isinstance(record, dict) else record
        # Titles are already separate strings with ASCII punctuation removed.
        yield word_tokenize(str(title or "").lower().translate(strip), preserve_line=True)


def validate_titles(dataset):
    # 找到首个有效标题即可，无需在预训练前构建完整检索矩阵。
    if not any(_iter_title_terms(dataset)):
        raise ValueError("GenPlugin 的标题词表为空，无法构建 BM25 检索矩阵，请检查物品 title 字段。")


def _title_matrix(dataset):
    """Sparse item-by-term counts. Padding contributes an empty document."""
    vocab, indices, ptr = {}, [], [0, 0]
    for terms in _iter_title_terms(dataset):
        indices.extend(vocab.setdefault(term, len(vocab)) for term in terms)
        ptr.append(len(indices))
    if not vocab:
        raise ValueError("GenPlugin 的标题词表为空，无法构建 BM25 检索矩阵，请检查物品 title 字段。")
    counts = sparse.csr_matrix((np.ones(len(indices), dtype=np.float32), indices, ptr),
                               shape=(dataset.n_items, len(vocab)))
    counts.sum_duplicates()
    return counts


class BM25:
    """Okapi with k1=1.5, b=0.75 and the rank_bm25 negative IDF floor."""

    def __init__(self, titles, histories, split="unknown"):
        self.titles = titles
        docs = self._counts(histories)
        if docs.nnz == 0:
            raise ValueError(f"GenPlugin 的 {split} 检索历史中没有有效标题词项，无法构建 BM25 索引。")
        sizes = np.asarray(docs.sum(axis=1)).ravel()
        df = np.bincount(docs.indices, minlength=docs.shape[1])
        idf = np.log((len(histories) - df + 0.5) / (df + 0.5))
        idf[idf < 0] = 0.25 * idf[df > 0].mean()
        penalty = 1.5 * (0.25 + 0.75 * sizes / sizes.mean())
        denom = docs.data + np.repeat(penalty, np.diff(docs.indptr))
        docs.data *= (2.5 * idf[docs.indices] / denom).astype(np.float32)
        self.index = docs.T.tocsr()

    def _counts(self, histories):
        rows, length = histories.shape
        counts = sparse.csr_matrix(
            (np.ones(rows * length, np.float32), histories.numpy().ravel(),
             np.arange(rows + 1) * length), shape=(rows, self.titles.shape[0])
        )
        return counts @ self.titles

    def score(self, histories):
        return torch.from_numpy((self._counts(histories) @ self.index).toarray())


def _encode(model, histories):
    device = model.item_id2tokens.device
    ids = histories.to(device)
    lengths = ids.ne(0).sum(1)
    states, mask = model.encode_id(ids, lengths)
    pooled = (states.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    batch = dict(input_ids=ids, attention_mask=ids.ne(0).long(), seq_lens=lengths)
    cf = model.cf(batch, return_loss=False).final_states
    cf = cf[torch.arange(len(ids), device=device), lengths - 1]
    return pooled, F.normalize(cf.float(), dim=-1)


def _merge(sparse_ids, cf_ids, query, support, excluded, limit):
    """Keep intersections in BM25 order, then rerank the unique remainder by cosine."""
    overlap = sparse_ids.unsqueeze(-1).eq(cf_ids.unsqueeze(1))
    candidates = torch.cat((sparse_ids, cf_ids), dim=1)
    k = sparse_ids.shape[1]
    scores = torch.bmm(support[candidates], F.normalize(query, dim=-1).unsqueeze(-1)).squeeze(-1)
    priority = torch.arange(k + 1, 1, -1, device=query.device, dtype=scores.dtype)
    scores[:, :k] = torch.where(overlap.any(2), priority, scores[:, :k])
    scores[:, k:].masked_fill_(overlap.any(1), -torch.inf)
    scores.masked_fill_(excluded.gather(1, candidates), -torch.inf)
    values, order = scores.topk(min(limit, 2 * k), dim=1)
    # Row zero in the bank is a masked sentinel, including the one-user case.
    return (1 + candidates.gather(1, order)).masked_fill(~values.isfinite(), 0)


@dataclass
class UserMemory:
    vectors: torch.Tensor
    indices: torch.Tensor
    offset: int

    def lookup(self, row_ids):
        selected = self.indices.index_select(0, row_ids - self.offset)
        return self.vectors[selected], selected.ne(0)


def _bm25_histories(histories, split):
    # sparse.py uses items[-20:-3], [-20:-2], [-20:-1]. Our right-padded
    # histories already omit those suffixes. Only trim the oldest excess items.
    keep = {"train": 17, "val": 18, "test": 19}[split]
    start = histories.ne(0).sum(1, keepdim=True) - keep
    positions = torch.arange(histories.shape[1], device=histories.device)
    return histories.masked_fill(positions < start, 0)


def _build_split(model, split, titles):
    """Compute BM25, CF and SID reranking strictly within one split."""
    cfg = model.config
    rows = model.tokenizer.windows[split]
    # One final prefix per training user. Val/test already have one row per user.
    histories = rows.ids[rows.last] if split == "train" else rows.ids
    device = model.item_id2tokens.device
    owners = (rows.user[rows.last] if split == "train" else rows.user).to(device)
    if not len(owners):
        raise ValueError(f"GenPlugin needs non-empty {split} histories.")
    size = int(cfg["retrieval_batch_size"])
    k = min(int(cfg["retrieval_topk"]), len(owners))
    limit = min(int(cfg["retrieval_users"]), 2 * k)
    if min(size, k, limit) <= 0:
        raise ValueError("GenPlugin retrieval sizes must be positive.")
    documents = _bm25_histories(histories, split)
    bm25 = BM25(titles, documents, split=split)
    support, cf = zip(*(_encode(model, part) for part in histories.split(size)))
    support = torch.cat(support)
    normalized = F.normalize(support, dim=-1)
    cf = torch.cat(cf)
    indices = torch.empty((len(rows), limit), device=device, dtype=torch.long)
    for i in range(0, len(rows), size):
        block = slice(i, i + size)
        if split == "train":
            # Every sliding prefix is a query, even though only the last is indexed.
            terms = rows.ids[block]
            query, cf_query = _encode(model, terms)
        else:
            terms = documents[block]
            query, cf_query = support[block], cf[block]
        excluded = rows.user[block, None].to(device).eq(owners[None, :])
        sparse_scores = bm25.score(terms).to(device)
        sparse_ids = sparse_scores.masked_fill_(excluded, -torch.inf).topk(k, dim=1).indices
        dense_scores = cf_query @ cf.T
        cf_ids = dense_scores.masked_fill_(excluded, -torch.inf).topk(k, dim=1).indices
        indices[block] = _merge(sparse_ids, cf_ids, query, normalized, excluded, limit)
    model.log(f"[GenPlugin] RAR split={split}, support={len(owners)}, queries={len(rows)}")
    return UserMemory(F.pad(support, (0, 0, 1, 0)), indices, rows.offset)


@torch.no_grad()
def build_memory(model, test=False):
    """Only the item vocabulary is shared. Each split has its own user bank."""
    model.eval()
    titles = _title_matrix(model.dataset)
    splits = ("test",) if test else ("train", "val")
    return {split: _build_split(model, split, titles) for split in splits}
