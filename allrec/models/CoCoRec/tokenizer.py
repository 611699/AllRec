"""CoCoRec 独立类别映射、完整前缀的同类子序列和 REDS 风格缓存。"""
from collections import defaultdict, deque
import json
import os

import torch
from datasets import Dataset, Features, Sequence, Value, load_from_disk

from allrec.tokenizer import AbstractTokenizer


class CoCoRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("CoCoRec requires slide_window, with one target per prefix.")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.category_history_len = int(config["category_history_len"])
        if self.max_history_sequence_len < 1 or self.category_history_len < 1:
            raise ValueError("History lengths must be positive.")
        self.cache_root = os.path.join(dataset.cache_dir, "processed", "CoCoRec")
        self._init_tokenizer()
        self.collate_fn = {split: self.collate for split in ("train", "val", "test")}
        integer = Value("int64")
        self.features = Features({
            "input_ids": Sequence(integer), "attention_mask": Sequence(integer),
            "labels": Sequence(integer), "seq_lens": integer, "user_ids": integer,
            "category_ids": Sequence(integer),
            "category_input_ids": Sequence(Sequence(integer)),
            "category_seq_lens": Sequence(integer),
        })

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self):
        return 0

    @staticmethod
    def category_path(meta):
        """每个物品取第一条有效类别路径；用完整路径区分同名叶子类别。"""
        raw = meta.get("categories", meta.get("category")) if isinstance(meta, dict) else None
        if isinstance(raw, str):
            return (raw.strip(),) if raw.strip() else None
        if not isinstance(raw, (list, tuple)) or not raw:
            return None
        if isinstance(raw[0], (list, tuple)):
            for path in raw:
                if isinstance(path, (list, tuple)):
                    key = tuple(str(x).strip() for x in path if str(x).strip())
                    if key:
                        return key
            return None
        return tuple(str(x).strip() for x in raw if str(x).strip()) or None

    def _init_tokenizer(self):
        metadata = self.dataset.item2allmeta or {}
        paths = [None] + [self.category_path(metadata.get(item)) for item in self.id2item[1:]]
        known = sorted({path for path in paths[1:] if path is not None})
        if not known:
            raise ValueError("CoCoRec needs item categories in dataset.item2allmeta; none were found.")
        # 0 为 PAD，1 为缺失元数据的 UNK；其余为稳定排序后的完整类别路径。
        mapping = {key: index + 2 for index, key in enumerate(known)}
        self.item_categories = torch.tensor([0] + [mapping.get(p, 1) for p in paths[1:]])
        self.n_categories = len(known) + 2
        self.category_names = ["[PAD]", "[UNK]"] + [list(path) for path in known]
        self.category_active = torch.bincount(
            self.item_categories[1:], minlength=self.n_categories).gt(0)
        self.item_freq = torch.zeros(self.dataset.n_items, dtype=torch.long)
        # 按原始训练交互统计流行度，不能重复累计展开窗口，更不能使用留出目标。
        for example in self.dataset.split()["train"]:
            ids = torch.tensor([self.item2id[item] for item in example["item_seq"]], dtype=torch.long)
            self.item_freq += torch.bincount(ids, minlength=self.dataset.n_items)
        self.item_freq[0] = 0
        self.log(f"[CoCoRec] {len(known)} metadata categories; "
                 f"{int(self.item_categories[1:].eq(1).sum())} items use UNK.")

    def slide_window_tokenize_function(self, example, split):
        sequence = example["item_seq"][0]
        user = self.user2id[example["user"][0]]
        result = {key: [] for key in self.features}
        # 必须保留整个已知前缀：类别内最近 T 次行为可能早于全局最近 L 次行为。
        histories = defaultdict(lambda: deque(maxlen=self.category_history_len))
        ids = [self.item2id[item] for item in sequence]
        for target in range(1, len(ids)):
            previous = ids[target - 1]
            histories[int(self.item_categories[previous])].append(previous)
            if split != "train" and target != len(ids) - 1:
                continue
            recent = ids[max(0, target - self.max_history_sequence_len):target]
            length = len(recent)
            cats = sorted(histories)
            subsequences = [list(histories[c]) for c in cats]
            result["input_ids"].append(recent + [0] * (self.max_history_sequence_len - length))
            result["attention_mask"].append([1] * length + [0] * (self.max_history_sequence_len - length))
            result["labels"].append([ids[target]])
            result["seq_lens"].append(length)
            result["user_ids"].append(user)
            result["category_ids"].append(cats)
            result["category_seq_lens"].append([len(s) for s in subsequences])
            result["category_input_ids"].append([
                s + [0] * (self.category_history_len - len(s)) for s in subsequences])
        return result

    def collate(self, examples):
        batch = {key: torch.tensor([e[key] for e in examples], dtype=torch.long)
                 for key in ("input_ids", "attention_mask", "labels", "seq_lens", "user_ids")}
        width = max(len(e["category_ids"]) for e in examples)
        batch["category_ids"] = torch.zeros(len(examples), width, dtype=torch.long)
        batch["category_seq_lens"] = torch.zeros(len(examples), width, dtype=torch.long)
        batch["category_input_ids"] = torch.zeros(
            len(examples), width, self.category_history_len, dtype=torch.long)
        for row, example in enumerate(examples):
            size = len(example["category_ids"])
            for key in ("category_ids", "category_seq_lens", "category_input_ids"):
                batch[key][row, :size] = torch.tensor(example[key], dtype=torch.long)
        return batch

    def tokenize_datasets(self, datasets):
        os.makedirs(self.cache_root, exist_ok=True)
        mapping_path = os.path.join(self.cache_root, "category_mapping.json")
        identity = {"id2item": list(self.id2item), "category_names": self.category_names,
                    "item_categories": self.item_categories.tolist()}
        if os.path.exists(mapping_path):
            with open(mapping_path, encoding="utf-8") as stream:
                if json.load(stream) != identity:
                    raise ValueError("CoCoRec category/item mapping changed; remove only processed/CoCoRec and rebuild.")
        else:
            with open(mapping_path, "w", encoding="utf-8") as stream:
                json.dump(identity, stream, ensure_ascii=False)
        # 参考 REDS：专属目录，名称仅包含影响窗口语义的参数，不添加指纹。
        name = f"slide_window_len{self.max_history_sequence_len}_cat{self.category_history_len}"
        root = os.path.join(self.cache_root, "tokenized_datasets", name)
        tokenized = {}
        for split, data in datasets.items():
            path = os.path.join(root, split)
            if os.path.exists(path):
                tokenized[split] = load_from_disk(path)
                self.log(f"[CoCoRec Tokenizer] Loaded {split} cache from {path}")
            else:
                if len(data) == 0:
                    processed = Dataset.from_dict({k: [] for k in self.features}, features=self.features)
                else:
                    processed = data.map(
                        lambda examples: self.slide_window_tokenize_function(examples, split),
                        batched=True, batch_size=1, remove_columns=data.column_names,
                        features=self.features, num_proc=None, load_from_cache_file=False,
                        desc=f"Tokenizing CoCoRec {split}")
                processed.save_to_disk(path)
                tokenized[split] = processed
                self.log(f"[CoCoRec Tokenizer] Saved {split} cache to {path}")
            tokenized[split].set_format(type=None)
        return tokenized
