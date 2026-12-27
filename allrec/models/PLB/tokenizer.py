import json
import os
from collections import Counter

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class PLB_Tokenizer(AbstractTokenizer):
    """共享文本 SID 缓存，按训练集频次在内存中添加路由标记。"""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["modality"] != "text" or config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("PLB requires text features and slide_window samples.")
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.pad_token = 0
        self.eos_token = self.n_codebook * self.codebook_size + 1
        self.group_start = self.eos_token + 1
        self.item2tokens = self._init_tokenizer(dataset)

        counts = Counter(self.item2id[item] for seq in dataset.split_data["train"]["item_seq"]
                         for item in seq)
        # Stable tie break by item ID. Unseen items always belong to the tail.
        head_size = max(1, int((dataset.n_items - 1) * 0.2))
        head = set(sorted(counts, key=lambda i: (-counts[i], i))[:head_size])
        self.codes = torch.zeros(dataset.n_items, self.n_codebook + 1, dtype=torch.long)
        for i in range(1, dataset.n_items):
            sid = self.item2tokens[self.id2item[i]]
            self.codes[i] = torch.tensor((self.group_start + int(i in head), *sid))
        self.log(f"[PLB] head={len(head)}, tail={dataset.n_items - 1 - len(head)}")

    @property
    def vocab_size(self):
        return self.group_start + 2

    @property
    def n_codebook(self):
        return self.config['n_codebook']

    @property
    def codebook_size(self):
        return self.config['codebook_size']

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        """
        获取训练集中的所有物品,并返回一个布尔型掩码(mask),用于指示哪些物品在训练集中出现过.

        参数:
            dataset (AbstractDataset): 数据集对象,包含item2id,split_data等属性.

        返回:
            np.ndarray: shape = (n_items-1, ),类型为bool.
                        mask[i]为True表示item_id=i+1的物品在训练集出现过,否则为False.
        """
        items_for_training = set()  # 用于存储训练集中出现过的item(item为原始item_id,非索引)

        # 遍历训练集中的所有item序列,收集所有出现过的item
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)

        self.log(
            f"Items for training:{len(items_for_training)} of {dataset.n_items-1}")

        # 构建布尔型掩码,长度为n_items-1(假设item2id是从1开始编号,0未用)
        mask = np.zeros(dataset.n_items-1, dtype=bool)

        # 将出现过的item对应的mask位置设为True
        for item in items_for_training:
            # item2id[item]为item的索引(从1开始),所以要-1
            mask[dataset.item2id[item] - 1] = True

        return mask  # shape: (n_items-1, ), dtype: bool

    def generate_short_semantic_ID(self, sent_embs, sem_ids_path, train_mask):
        use_collision_bit = self.collision_tag == 'col'
        # 聚类用的码本数: 启用碰撞位时少一位(末位留给碰撞位), 否则全部用于聚类
        n_cluster_codebook = self.config['n_codebook'] - 1 if use_collision_bit else self.config['n_codebook']
        if n_cluster_codebook <= 0:
            raise ValueError(
                "n_codebook must be greater than 1 when use_collision_bit=True."
            )

        if self.quantizer == "rqvae":
            from .rqvae import generate_codes
        else:
            from .rqkmeans import generate_codes

        all_item_indices = generate_codes(
            self.config, sent_embs, train_mask, n_cluster_codebook, sem_ids_path, self.log
        )

        # Populate item2sem_ids: item -> 聚类得到的语义ID元组
        item2sem_ids = {}
        for i in range(all_item_indices.shape[0]):
            item = self.id2item[i + 1]  # ⚠️注意:id从1开始,0是[PAD]
            sem_id_tuple = tuple(all_item_indices[i].tolist())
            item2sem_ids[item] = sem_id_tuple

        if not use_collision_bit:
            # 不加碰撞位: 多个物品可能共享同一语义ID, 生成时由 _map_tokens_item 随机选一个
            self.log(f"[Tokenizer] 语义ID不加碰撞位, 量化码本数={n_cluster_codebook}")
            self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}...")
            with open(sem_ids_path, "w") as f:
                json.dump(item2sem_ids, f, indent=4, ensure_ascii=False)
            return item2sem_ids

        # 以下为启用碰撞位的逻辑: 在末尾追加碰撞标识, 消除语义ID冲突
        sem_id_to_items = {}
        for item, sem_id_tuple in item2sem_ids.items():
            if sem_id_tuple not in sem_id_to_items:
                sem_id_to_items[sem_id_tuple] = []
            sem_id_to_items[sem_id_tuple].append(item)

        max_conflict_group_size = max(
            len(items) for items in sem_id_to_items.values()
        ) if sem_id_to_items else 0
        if max_conflict_group_size > self.codebook_size:
            raise ValueError(
                f"Collision bit overflow: largest SID conflict group has "
                f"{max_conflict_group_size} items, but codebook_size is "
                f"{self.codebook_size}."
            )

        # Resolve conflicts by adding a conflict identifier to items with the same semantic ID
        item_conflict_id = {}
        conflict_count = 0  # Used to track the conflict groups

        for sem_id, items in sem_id_to_items.items():
            if len(items) > 1:  # Only handle items with conflicts (more than one item has the same semantic ID)
                for j, item in enumerate(items):
                    item_conflict_id[item] = j  # Assign conflict id (0, 1, 2, ...) to each item in the conflict group
                    conflict_count += 1
            else:
                item_conflict_id[items[0]] = 0

        # Add the conflict identifiers to the semantic IDs
        item2sem_ids_with_conflict = {}
        for item, sem_id in item2sem_ids.items():
            conflict_id = item_conflict_id.get(item, 0)
            item2sem_ids_with_conflict[item] = sem_id + (conflict_id,)  # Append the conflict id to the semantic ID

        self.log(f"[Tokenizer] 追加冲突编号, 量化码本数={n_cluster_codebook}, 碰撞物品数={conflict_count}")
        self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}...")
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids_with_conflict, f, indent=4, ensure_ascii=False)
        return item2sem_ids_with_conflict



    def _init_tokenizer(self, dataset: AbstractDataset):
        self.collision_tag = "col" if self.config.get("use_collision_bit", False) else "nocol"
        self.quantizer = self.config.get("quantizer", "RQKMeans").lower()
        if self.quantizer not in ("rqkmeans", "rqvae"):
            raise ValueError("PLB quantizer 仅支持 RQKMeans 或 RQVAE。")
        folder = dataset.processed_dir
        tag = "short"
        if self.quantizer == "rqvae":
            strategy = self.config["rqvae_collision_strategy"]
            if strategy not in ("append_collision_id", "sinkhorn"):
                raise ValueError("rqvae_collision_strategy 仅支持 append_collision_id 或 sinkhorn。")
            self.collision_tag = "col" if strategy == "append_collision_id" else "sinkhorn"
            metric = self.config["rqvae_best_metric"]
            if metric not in ("collision_rate", "loss"):
                raise ValueError("rqvae_best_metric 仅支持 collision_rate 或 loss。")
            folder = os.path.join(folder, "PLB")
            os.makedirs(folder, exist_ok=True)
            tag = "rqvae" if metric == "collision_rate" else "rqvae_loss"
            tag += f"_rmsnorm_dp{self.config['rqvae_dropout']:g}"
        sem_ids_path = os.path.join(
            folder,
            f"{self.config['text_feature_extractor'].replace('/', '-')}_text_{tag}_"
            f"{self.config['n_codebook']}_{self.codebook_size}_{self.collision_tag}_sem_ids.json",
        )
        emb_dir = dataset.processed_dir

        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(
                f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            return self._sem_ids_to_tokens(item2sem_ids)

        text_embs = self._encode_text_embs(dataset, emb_dir)

        training_item_mask = self._get_items_for_training(dataset)
        self.generate_short_semantic_ID(
            text_embs, sem_ids_path, training_item_mask)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        return self._sem_ids_to_tokens(item2sem_ids)

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            if any(code < 0 or code >= self.codebook_size for code in tokens):
                raise ValueError(
                    f"物品 {item!r} 的短 SID {tokens} 越界，每位必须在 [0, {self.codebook_size - 1}] 内。"
                )
            for digit in range(self.n_codebook):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids
