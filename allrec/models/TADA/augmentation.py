"""Training-only item neighborhoods and TADA sequence views."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
import torch
from scipy import sparse
from scipy.linalg import cho_factor
from scipy.linalg.lapack import dpotri
from torch.utils.data import Dataset


def linear_neighbors(sequences, k, threshold):
    """Invert the regularized Gram matrix in place and keep only top neighbors."""
    active = sorted({i for seq in sequences for i in seq})
    index = {item: j for j, item in enumerate(active)}
    count = len(active)
    rows, cols = [], []
    for user, history in enumerate(sequences):
        unique = set(history)
        rows.extend([user] * len(unique))
        cols.extend(index[i] for i in unique)
    x = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                          shape=(len(sequences), count))
    gram = (x.T @ x).toarray(order="F")
    gram.flat[::count + 1] += 0.1
    factor = cho_factor(gram, overwrite_a=True, check_finite=False)
    # Only the upper triangle of the symmetric inverse is needed.
    precision, info = dpotri(factor[0], lower=factor[1], overwrite_c=True)
    if info:
        raise ValueError(f"TADA LIS factorization failed (info={info}).")
    scale = np.maximum(0.1, 0.8 / precision.diagonal())
    k = min(k, count - 1)
    for i in range(count):
        row = np.concatenate((precision[:i, i], precision[i, i:]))
        score = -row * scale
        score[i] = -np.inf
        best = np.argpartition(-score, k)[:k]
        selected = best[score[best] >= threshold]
        yield active[i], [active[j] for j in (selected if len(selected) else best)]


def neighborhoods(sequences, head, dataset, cfg):
    length, k, threshold = cfg["max_item_seq_len"], cfg["top_k"], cfg["th"]
    folder = Path(dataset.processed_dir) / "TADA"
    path = folder / f"neighbors_len{length}_head{cfg['head_ratio']}_k{k}_th{threshold}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            ptr, ids = data["ptr"], data["ids"]
            if len(ptr) == dataset.n_items + 1:
                return [ids[a:b].tolist() for a, b in zip(ptr, ptr[1:])]

    recent = [seq[-length:] for seq in sequences]
    links = defaultdict(set)
    for seq in recent:
        for a, b in zip(seq, seq[1:]):
            if b not in head or a not in head:
                links[b].add(a)
            if a in head and b not in head:
                links[a].add(b)
    result = [[] for _ in range(dataset.n_items)]
    for item, neighbors in linear_neighbors(recent, k, threshold):
        result[item] = sorted(links[item].union(neighbors))
    folder.mkdir(parents=True, exist_ok=True)
    ptr = np.cumsum([0] + [len(row) for row in result])
    ids = np.array([i for row in result for i in row], dtype=np.int64)
    np.savez(path, ptr=ptr, ids=ids)
    return result


class TrainingSequences(Dataset):
    def __init__(self, sequences, cfg):
        self.sequences = sequences
        self.length = cfg["max_item_seq_len"]
        self.rates = (cfg["rate_a"], cfg["rate_b"])
        freq = Counter(i for seq in sequences for i in seq)
        self.catalog = tuple(freq)
        self.head = set(sorted(freq, key=freq.get, reverse=True)[:int(len(freq) * cfg["head_ratio"])])

    def prepare(self, dataset, cfg):
        self.links = neighborhoods(self.sequences, self.head, dataset, cfg)

    def __len__(self):
        return len(self.sequences)

    def _pad(self, values):
        cropped = values[-self.length:]
        return torch.tensor([0] * (self.length - len(cropped)) + cropped, dtype=torch.long)

    def __getitem__(self, index):
        seq = self.sequences[index]
        history, positive = seq[:-1], seq[1:]
        seen = set(seq)
        if len(seen) >= len(self.catalog):
            raise ValueError("TADA requires an unseen item for negative sampling.")
        negative = []
        while len(negative) < len(history):
            candidate = random.choice(self.catalog)
            if candidate not in seen:
                negative.append(candidate)
        insert = random.random() < 1 - len(history) / self.length
        rate = random.uniform(*self.rates)
        first, second, pos, neg = [], [], [], []
        for item, p, n in zip(history, positive, negative):
            candidates = self.links[item]
            change = ((item not in self.head) == insert and candidates and random.random() < rate)
            other = random.choice(candidates) if change else item
            if insert and change:
                first.append(item)
                second.append(other)
                pos.append(p)
                neg.append(n)
            first.append(item)
            second.append(item if insert else other)
            pos.append(p)
            neg.append(n)
        return dict(input_ids=self._pad(history), labels=self._pad(positive),
                    negative=self._pad(negative), first=self._pad(first), second=self._pad(second),
                    aug_pos=self._pad(pos), aug_neg=self._pad(neg),
                    tail=sum(i not in self.head for i in seq) * 2 >= len(seq))
