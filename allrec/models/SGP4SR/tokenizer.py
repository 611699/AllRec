"""AllRec tokenizer adapter for SGP4SR."""

from __future__ import annotations

import os

import numpy as np

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class SGP4SR_Tokenizer(AbstractTokenizer):
    """Reuse AllRec item sequences and shared image/text feature caches."""

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise NotImplementedError(
                "SGP4SR reproduces one next-item target per prefix and therefore "
                "requires tokenizer_datasets_mode='slide_window'."
            )
        self.collate_fn = {"train": None, "val": None, "test": None}
        self._init_tokenizer()

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self) -> int:
        return 0

    def _init_tokenizer(self) -> None:
        # These extractors and their canonical cache locations are public AllRec
        # functionality. SGP4SR only consumes the resulting feature matrices.
        embedding_dir = os.path.join(self.dataset.cache_dir, "processed")
        self.image_embs = np.asarray(
            self._encode_img_embs(self.dataset, embedding_dir), dtype=np.float32
        )
        self.text_embs = np.asarray(
            self._encode_text_embs(self.dataset, embedding_dir), dtype=np.float32
        )
