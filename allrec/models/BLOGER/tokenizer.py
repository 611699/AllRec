from pathlib import Path

import torch
from torch.nn import functional as F

from allrec.tokenizer import AbstractTokenizer


class BLOGER_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["modality"] != "text" or config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("BLOGER 需要 modality=text 和 tokenizer_datasets_mode=slide_window。")
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]
        self.user2id = dataset.user2id
        self.n_digit = config["n_codebook"]
        self.size = config["codebook_size"]
        self.vocab_size = self.n_digit * self.size + 2
        embeddings = self._encode_text_embs(dataset, dataset.processed_dir)
        self.features = F.pad(torch.as_tensor(embeddings, dtype=torch.float32), (0, 0, 1, 0))
        extractor = config["text_feature_extractor"].replace("/", "-")
        folder = Path(dataset.processed_dir) / "BLOGER"
        self.pretrain_path = folder / f"{extractor}_text_{self.n_digit}_{self.size}.pth"

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]
