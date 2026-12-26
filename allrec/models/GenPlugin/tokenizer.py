"""TIGER-compatible text SID cache and user-aware AllRec sliding windows."""

from collections import Counter
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset

from allrec.tokenizer import AbstractTokenizer
from .RQ_Kmeans import RQ_Kmeans
from .retrieval import validate_titles


class Windows(Dataset):
    """Keep user identity and a stable lookup row through shuffling and sharding."""

    def __init__(self, split_data, split, dataset, width, offset):
        self.offset = offset
        self.train = split == "train"
        histories, targets, users, last = [], [], [], []
        for example in split_data:
            items = [dataset.item2id[item] for item in example["item_seq"]]
            if len(items) < 2:
                continue
            uid = dataset.user2id[example["user"]]
            for end in range(1 if self.train else len(items) - 1, len(items)):
                histories.append(items[max(0, end - width):end])
                targets.append(items[end])
                users.append(uid)
            last.append(len(histories) - 1)
        self.last = torch.tensor(last, dtype=torch.long)
        self.user = torch.tensor(users, dtype=torch.long)
        self.lengths = torch.tensor(list(map(len, histories)), dtype=torch.long)
        self.ids = torch.zeros((len(targets), width), dtype=torch.long)
        for i, history in enumerate(histories):
            self.ids[i, :len(history)] = torch.as_tensor(history)
        self.labels = torch.tensor(targets, dtype=torch.long).reshape(-1, 1)
        if self.train:
            self.labels = torch.full_like(self.ids, -100).scatter_(
                1, self.lengths[:, None] - 1, self.labels
            )

    def __len__(self):
        return self.ids.shape[0]

    def __getitem__(self, i):
        return dict(input_ids=self.ids[i], attention_mask=self.ids[i].ne(0).long(),
                    labels=self.labels[i], seq_lens=self.lengths[i], row_id=i + self.offset)


class GenPlugin_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("GenPlugin needs a single next-item label per sliding window.")
        if config["modality"] != "text" or not config["use_collision_bit"]:
            raise ValueError("GenPlugin requires TIGER text SIDs with a collision digit.")
        self.n_digit = self.n_codebook = int(config["n_codebook"])
        self.codebook_size = int(config["codebook_size"])
        if self.n_digit < 2 or self.codebook_size < 2 or self.max_history_sequence_len < 1:
            raise ValueError("Invalid SID or history dimensions.")
        self.pad_token = self.bos_token = 0
        self.eos_token = self.n_digit * self.codebook_size + 1
        self.vocab_size = self.eos_token + 1
        self.item2id, self.user2id = dataset.item2id, dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        validate_titles(dataset)
        self.item2tokens = self._init_tokenizer()

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    def _init_tokenizer(self):
        folder = Path(self.dataset.processed_dir)
        folder.mkdir(parents=True, exist_ok=True)
        self.text_embs = np.asarray(self._encode_text_embs(self.dataset, str(folder)), dtype=np.float32)
        if (self.text_embs.ndim != 2 or self.text_embs.shape[0] != self.dataset.n_items - 1
                or not np.isfinite(self.text_embs).all()):
            raise ValueError("Invalid AllRec text embeddings. Expected one finite row per real item.")
        encoder = self.config["text_feature_extractor"].replace("/", "-")
        path = folder / f"{encoder}_text_short_{self.n_digit}_{self.codebook_size}_col_sem_ids.json"
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                codes = json.load(handle)
        else:
            codes = self._fit_tiger_codes()
            tmp = None
            try:
                with tempfile.NamedTemporaryFile("w", dir=folder, delete=False, encoding="utf-8") as f:
                    tmp = Path(f.name)
                    json.dump(codes, f)
                os.replace(tmp, path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

        if set(codes) != {str(x) for x in self.id2item[1:]}:
            raise ValueError(f"TIGER SID catalog mismatch: {path}")
        tokens = {}
        for item in self.id2item[1:]:
            code = codes[str(item)]
            if len(code) != self.n_digit or any(type(v) is not int or not 0 <= v < self.codebook_size for v in code):
                raise ValueError(f"Invalid TIGER SID for {item} in {path}")
            tokens[item] = tuple(1 + j * self.codebook_size + v for j, v in enumerate(code))
        if len(set(tokens.values())) != len(tokens):
            raise ValueError(f"Duplicate SIDs in {path}. Cannot map all items uniquely.")
        self.log(f"[GenPlugin] TIGER SID: {path}, unique items={len(tokens)}")
        return tokens

    def _fit_tiger_codes(self):
        # 与 TIGER 一致：只拟合训练见过的物品，用未做归一化的原始文本向量编码全库。
        seen = np.zeros(len(self.text_embs), dtype=bool)
        for seq in self.dataset.split_data["train"]["item_seq"]:
            for item in seq:
                seen[self.item2id[item] - 1] = True
        if seen.sum() < self.codebook_size:
            raise ValueError("Fewer training items than codebook_size.")
        quantizer = RQ_Kmeans(
            self.config, [self.codebook_size] * (self.n_digit - 1),
            max_iter=self.config["train_RQ_KMeans_max_iter"],
            random_state=self.config["train_RQ_KMeans_random_state"],
            n_init=self.config["train_RQ_KMeans_n_init"],
        )
        quantizer.fit(self.text_embs[seen])
        counts, codes = Counter(), {}
        for item, row in zip(self.id2item[1:], quantizer.generate(self.text_embs)):
            prefix = tuple(row.tolist())
            if counts[prefix] >= self.codebook_size:
                raise ValueError("TIGER collision digit overflow.")
            codes[str(item)] = [*prefix, counts[prefix]]
            counts[prefix] += 1
        return codes

    def tokenize_datasets(self, datasets):
        self.windows = {}
        offset = 0
        for split in ("train", "val", "test"):
            rows = Windows(datasets[split], split, self.dataset, self.max_history_sequence_len, offset)
            self.windows[split] = rows
            offset += len(rows)
        return self.windows
