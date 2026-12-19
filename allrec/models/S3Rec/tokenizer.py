import os
from logging import getLogger

from datasets import load_from_disk

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class S3Rec_Tokenizer(AbstractTokenizer):
    """
    S3Rec tokenizer.

    Fine-tune stage reuses the framework's standard sequential tokenization.
    Pre-train stage additionally needs item-attribute mappings, which are built
    from Amazon metadata following the official code:
    - attributes = brand + categories
    - the first category level is dropped
    """

    def __init__(self, config: dict, dataset: AbstractDataset):
        super(S3Rec_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset
        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]

        self.attribute2id: dict[str, int] = {}
        self.id2attribute: list[str] = ["[PAD]"]
        self.item_id2attributes: dict[str, list[int]] = {"0": []}
        self.attribute_size = 1

        self._init_tokenizer(dataset)
        self.ignored_label = -100

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def padding_token(self):
        return 0

    def _extract_item_attributes(self, meta: dict) -> list[str]:
        attributes: list[str] = []

        brand = meta.get("brand")
        if brand is not None:
            brand = str(brand).strip()
            if brand:
                attributes.append(brand)

        for cate_path in meta.get("categories", []) or []:
            if not isinstance(cate_path, list):
                continue
            for cate in cate_path[1:]:
                cate = str(cate).strip()
                if cate:
                    attributes.append(cate)

        return attributes

    def _init_tokenizer(self, dataset: AbstractDataset):
        next_attr_id = 1
        item_id2attributes: dict[str, list[int]] = {"0": []}
        total_items = max(dataset.n_items - 1, 0)
        zero_attribute_items = 0

        for item_id in range(1, dataset.n_items):
            asin = dataset.id_mapping["id2item"][item_id]
            meta = {}
            if dataset.item2allmeta is not None:
                meta = dataset.item2allmeta.get(asin, {})

            attr_ids: list[int] = []
            for attr in self._extract_item_attributes(meta):
                if attr not in self.attribute2id:
                    self.attribute2id[attr] = next_attr_id
                    self.id2attribute.append(attr)
                    next_attr_id += 1
                attr_id = self.attribute2id[attr]
                attr_ids.append(attr_id)

            item_id2attributes[str(item_id)] = attr_ids
            if len(attr_ids) == 0:
                zero_attribute_items += 1

        self.item_id2attributes = item_id2attributes
        self.attribute_size = len(self.attribute2id) + 1
        zero_attribute_ratio = zero_attribute_items / total_items if total_items > 0 else 0.0
        self.log(
            "[S3RecTokenizer] Attribute stats: "
            f"unique_attributes={self.attribute_size - 1}, "
            f"zero_attribute_items={zero_attribute_items}/{total_items} "
            f"({zero_attribute_ratio:.2%})"
        )

    def tokenize_datasets(self, datasets: dict) -> dict:
        tokenized_datasets = {}
        cache_name = (
            f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        )
        save_dir = os.path.join(
            self.dataset.cache_dir,
            "processed",
            "S3Rec",
            "tokenized_datasets",
            cache_name,
        )
        os.makedirs(save_dir, exist_ok=True)

        for split in datasets:
            save_path = os.path.join(save_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(
                    f"[Tokenizer] Loaded cached {cache_name} tokenized datasets from {save_path}"
                )
                continue

            tokenize_function = (
                self.compression_tokenize_function
                if self.config["tokenizer_datasets_mode"] == "compression"
                else self.slide_window_tokenize_function
            )
            tokenized_datasets[split] = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_datasets[split].save_to_disk(save_path)
            self.log(
                f"[Tokenizer] Saved {cache_name} tokenized datasets to {save_path}"
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")

        return tokenized_datasets

    def compression_tokenize_function(self, example: dict, split: str) -> dict:
        tokenized = super().compression_tokenize_function(example, split)
        user_id = self.user2id[example["user"][0]]
        tokenized["user_id"] = [user_id] * len(tokenized["input_ids"])
        return tokenized

    def slide_window_tokenize_function(self, example: dict, split: str) -> dict:
        tokenized = super().slide_window_tokenize_function(example, split)
        user_id = self.user2id[example["user"][0]]
        tokenized["user_id"] = [user_id] * len(tokenized["input_ids"])
        return tokenized
