"""FLASH SimHash and AllRec compression windows."""
from pathlib import Path

import numpy as np

from allrec.tokenizer import AbstractTokenizer


def simhash(features, slots, size, seed):
    """固定超平面按码位排列，每个码位内最低位在前。"""
    bits = (size - 1).bit_length()
    planes = np.random.default_rng(seed).standard_normal((slots * bits, features.shape[1]))
    projections = features @ planes.astype(np.float32).T
    signs = (projections > 0).reshape(len(features), slots, bits)
    return (signs @ (1 << np.arange(bits))) % size


class FLASH_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["modality"] != "text" or config["tokenizer_datasets_mode"] != "compression":
            raise ValueError("FLASH 需要 modality=text 和 tokenizer_datasets_mode=compression。")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.n_digit = config["n_codebook"]
        self.codebook_size = config["codebook_size"]
        if self.n_digit < 1 or self.codebook_size < 2:
            raise ValueError("FLASH 需要 n_codebook >= 1 且 codebook_size >= 2。")
        self.eos_token = self.n_digit * self.codebook_size + 1
        self.codes = self._init_tokenizer(dataset)

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def vocab_size(self):
        return self.eos_token + 1

    def _init_tokenizer(self, dataset):
        count = dataset.n_items - 1
        folder = Path(dataset.processed_dir) / "FLASH"
        extractor = self.config["text_feature_extractor"].replace("/", "-")
        seed = self.config["rand_seed"]
        path = folder / f"{extractor}_simhash_{self.n_digit}_{self.codebook_size}_s{seed}.npy"
        if path.exists():
            codes = np.load(path, allow_pickle=False)
            if codes.shape == (count, self.n_digit):
                if self.config["align_weight"] > 0:
                    self.text_embs = self._encode_text_embs(dataset, dataset.processed_dir)
                self.log(f"[FLASH] Loaded {path}")
                return codes
        self.text_embs = self._encode_text_embs(dataset, dataset.processed_dir)
        codes = simhash(self.text_embs, self.n_digit, self.codebook_size, seed)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(path, codes)
        self.log(f"[FLASH] Saved {path}")
        return codes
