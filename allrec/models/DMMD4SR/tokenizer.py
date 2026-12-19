"""AllRec tokenizer adapter for DMMD4SR.

Sequence construction is inherited unchanged from ``AbstractTokenizer``.
This adapter only exposes the shared AllRec text/image item features required
by DMMD4SR's model-private denoising layers.
"""

from __future__ import annotations

import os

import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class DMMD4SR_Tokenizer(AbstractTokenizer):
    """Prepare AllRec sequence IDs and shared multimodal item features."""

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        if dataset.__class__.__name__ != "AmazonReviews2014":
            raise NotImplementedError(
                "The DMMD4SR adapter currently supports AmazonReviews2014 only."
            )
        if config.get("tokenizer_datasets_mode") != "slide_window":
            raise ValueError(
                "DMMD4SR requires tokenizer_datasets_mode='slide_window' so "
                "each record has one next-item target."
            )
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self._init_tokenizer()

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self) -> int:
        return 0

    def _init_tokenizer(self) -> None:
        feature_dir = os.path.join(self.dataset.cache_dir, "processed")
        text = torch.as_tensor(
            self._encode_text_embs(self.dataset, feature_dir), dtype=torch.float32
        )
        image = torch.as_tensor(
            self._encode_img_embs(self.dataset, feature_dir), dtype=torch.float32
        )
        expected = self.dataset.n_items - 1
        if text.ndim != 2 or text.size(0) != expected:
            raise ValueError(
                f"DMMD4SR expected {expected} text features, got {tuple(text.shape)}."
            )
        if image.ndim != 2 or image.size(0) != expected:
            raise ValueError(
                f"DMMD4SR expected {expected} image features, got {tuple(image.shape)}."
            )
        if not torch.isfinite(text).all() or not torch.isfinite(image).all():
            raise ValueError("DMMD4SR multimodal features contain NaN or Inf.")

        self.text_embeddings = torch.cat(
            [torch.zeros(1, text.size(1), dtype=text.dtype), text], dim=0
        )
        self.image_embeddings = torch.cat(
            [torch.zeros(1, image.size(1), dtype=image.dtype), image], dim=0
        )
