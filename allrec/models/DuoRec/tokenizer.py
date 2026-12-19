
import os

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class DuoRec_Tokenizer(AbstractTokenizer):
    """
    DuoRec 的 tokenizer.

    DuoRec 直接使用 AbstractTokenizer 生成的 item id 序列样本, 不额外引入特殊 token.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise NotImplementedError(
                "DuoRec_Tokenizer only supports tokenizer_datasets_mode='slide_window'."
            )

        # 直接使用 DataLoader 默认的 `default_collate`.
        self.collate_fn = {"train": None, "val": None, "test": None}

    @property
    def max_history_sequence_len(self):
        """
        返回该模型支持的最大历史长度 L.
        """
        return self.config["max_item_seq_len"]

    def tokenize_datasets(self, datasets: dict) -> dict:
        """
        复用通用 tokenization, 并在需要语义增强对比时包装 train split.
        """
        tokenized_datasets = super().tokenize_datasets(datasets)
        if self.config.get("contrast_mode") in {"dropout_and_semantic", "semantic_only", "dropout_vs_semantic"}:
            from allrec.models.DuoRec.semantic_dataset import DuoRecSemanticTrainDataset
            semantic_cache_dir = os.path.join(
                self.dataset.cache_dir,
                "processed",
                "DuoRec",
                f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}",
            )

            tokenized_datasets["train"] = DuoRecSemanticTrainDataset(
                base_dataset=tokenized_datasets["train"],
                cache_dir=semantic_cache_dir,
                ignored_label=getattr(self, "ignored_label", -100),
            )
        return tokenized_datasets
