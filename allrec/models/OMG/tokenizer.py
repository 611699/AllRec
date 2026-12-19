import json
import math
import os
import random
from logging import getLogger

import numpy as np
import torch

from allrec.dataset import AbstractDataset
from .RQ_Kmeans import RQ_Kmeans
from allrec.tokenizer import AbstractTokenizer


class OMG_Tokenizer(AbstractTokenizer):
    """
    多码本 tokenizer.

    负责为 OMG 构建 `item -> semantic token 序列` 映射, 并定义 `bos_token`, `eos_token`, `pad_token` 与词表边界.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(OMG_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.logger = getLogger()

        self.id2item = dataset.id_mapping["id2item"]
        if self.codebook_size <= 0:
            raise ValueError("OMG codebook_size must be a positive integer.")

        self.item2tokens = self._init_tokenizer(dataset)

        self.item_token_tensor = torch.tensor(
            list(self.item2tokens.values()),
            dtype=torch.long,
            device=self.config["device"],
        )
        self.compute_semantic_conflicts_and_utilization(
            self.item_token_tensor.cpu().numpy()
        )
        self.eos_token = self.n_digit * self.codebook_size + 1
        self.bos_token = 0
        self.pad_token = 0

        self.ignored_label = -100

    @property
    def n_digit(self):
        return self.config["n_codebook"]

    @property
    def n_codebook(self):
        return self.config["n_codebook"]

    @property
    def codebook_size(self):
        return self.config["codebook_size"]

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def vocab_size(self) -> int:
        return self.eos_token + 1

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

    def _generate_semantic_ids(
        self,
        item_embeddings: np.ndarray,
        semantic_id_path: str,
        training_item_mask: np.ndarray,
    ):
        rq_kmeans_model = RQ_Kmeans(
            config=self.config,
            codebook_size_list=[
                self.codebook_size
            ] * (self.config["n_codebook"] - 1),
            max_iter=self.config["train_RQ_KMeans_max_iter"],
            random_state=self.config["train_RQ_KMeans_random_state"],
            n_init=self.config["train_RQ_KMeans_n_init"],
        )
        train_embeddings = item_embeddings[training_item_mask]

        rq_kmeans_model.fit(train_embeddings)
        all_item_indices = rq_kmeans_model.generate(item_embeddings)
        # 增加一列,用以区分冲突的item

        # Initialize a dictionary to store item to semantic ID mapping
        item2sem_ids = {}
        
        # Create a dictionary to track items sharing the same semantic ID
        sem_id_to_items = {}
        
        # Populate item2sem_ids and track the semantic IDs
        for i in range(all_item_indices.shape[0]):
            item = self.id2item[i + 1]  # ⚠️注意:id从1开始,0是[PAD]
            sem_id_tuple = tuple(all_item_indices[i].tolist())
            item2sem_ids[item] = sem_id_tuple
            
            if sem_id_tuple not in sem_id_to_items:
                sem_id_to_items[sem_id_tuple] = []
            sem_id_to_items[sem_id_tuple].append(item)
        
        # Resolve conflicts by adding a conflict identifier to items with the same semantic ID
        item_conflict_id = {}
        # Check if circular conflict ID assignment is enabled from the config
        if self.config["circle"]:  # Use the new logic (circular conflict ID assignment)
            # Initialize a counter for global conflict ID (it will be shared across all items)
            global_conflict_id = 0
            for sem_id, items in sem_id_to_items.items():
                # Even non-conflicting items need a unique conflict ID
                for item in items:
                    item_conflict_id[item] = global_conflict_id
                    global_conflict_id = (
                        global_conflict_id + 1
                    ) % self.codebook_size
        else:  # Use the original logic (each conflict group starts from 0)
            for sem_id, items in sem_id_to_items.items():
                if len(items) > 1:  # Only handle items with conflicts (more than one item has the same semantic ID)
                    for j, item in enumerate(items):
                        item_conflict_id[item] = j  # Conflict ID from 0 to len(items)-1
                else:
                    item_conflict_id[items[0]] = 0
        
        # Add the conflict identifiers to the semantic IDs
        item2sem_ids_with_conflict = {}
        for item, sem_id in item2sem_ids.items():
            conflict_id = item_conflict_id.get(item, 0)  
            item2sem_ids_with_conflict[item] = sem_id + (conflict_id,)  # Append the conflict id to the semantic ID
        
        self.log(
            f"[Tokenizer] Saving semantic IDs to {semantic_id_path}..."
        )
        with open(semantic_id_path, "w") as f:
            json.dump(item2sem_ids_with_conflict, f, indent=4, ensure_ascii=False)
        return item2sem_ids_with_conflict

    def _replace_overflow_semantic_ids(self, item2sem_ids: dict) -> dict:
        overflow_items = [
            item
            for item, semantic_ids in item2sem_ids.items()
            if max(semantic_ids) >= self.codebook_size
        ]
        if not overflow_items:
            return item2sem_ids

        self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        self.log(
            "item2sem_ids contains tokens >= "
            f"{self.codebook_size},超过的数量为{len(overflow_items)},"
            f"占比为{len(overflow_items) / len(item2sem_ids):.4f}"
        )
        self.log(
            "溢出处理: 将超过码本大小的token替换为"
            f"0-{self.codebook_size - 1}的随机数"
        )
        for item in overflow_items:
            item2sem_ids[item] = tuple(
                token
                if token < self.codebook_size
                else random.randint(0, self.codebook_size - 1)
                for token in item2sem_ids[item]
            )
        self.log("溢出处理完成！")
        self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return item2sem_ids



    def _init_tokenizer(self, dataset: AbstractDataset):
        import numpy as np
        from sklearn.decomposition import PCA
        if self.config["modality"] == "multimodal":
            semantic_id_path = os.path.join(
                dataset.cache_dir, "processed", 
                f"{self.config['text_feature_extractor'].replace('/', '-')}_{self.config['image_feature_extractor'].replace('/', '-')}_multimodal_short_{self.config['n_codebook']}_{self.codebook_size}{'_circle' if self.config['circle'] else ''}_sem_ids.json"
            )
        elif self.config["modality"] == "text":
            semantic_id_path = os.path.join(
                dataset.cache_dir, "processed", 
                f"{self.config['text_feature_extractor'].replace('/', '-')}_text_short_{self.config['n_codebook']}_{self.codebook_size}{'_circle' if self.config['circle'] else ''}_sem_ids.json"
            )
        elif self.config["modality"] == "image":
            semantic_id_path = os.path.join(
                dataset.cache_dir, "processed", 
                f"{self.config['image_feature_extractor'].replace('/', '-')}_image_short_{self.config['n_codebook']}_{self.codebook_size}{'_circle' if self.config['circle'] else ''}_sem_ids.json"
            )
        elif self.config["modality"] == "collaborative":
            semantic_id_path = os.path.join(
                dataset.cache_dir, "processed", 
                f"collaborative_short_{self.config['n_codebook']}_{self.codebook_size}{'_circle' if self.config['circle'] else ''}_sem_ids.json"
            )
        else:
            raise ValueError(f"Invalid modality: {self.config['modality']}")
        embedding_cache_dir = os.path.join(dataset.cache_dir, "processed")

        if os.path.exists(semantic_id_path):
            with open(semantic_id_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(
                f"[Tokenizer] Loaded cached semantic IDs from {semantic_id_path}")
            item2sem_ids = self._replace_overflow_semantic_ids(item2sem_ids)
            return self._offset_semantic_ids_to_token_ids(item2sem_ids)
            
        # 编码图像和文本特征 类型为numpy.ndarray
        if self.config["modality"] == "image":
            img_embs = self._encode_img_embs(dataset, embedding_cache_dir)
        elif self.config["modality"] == "text":
            text_embs = self._encode_text_embs(dataset, embedding_cache_dir)
        elif self.config["modality"] == "multimodal":
            img_embs = self._encode_img_embs(dataset, embedding_cache_dir)
            text_embs = self._encode_text_embs(dataset, embedding_cache_dir)
        elif self.config["modality"] == "collaborative":
            with open(
                os.path.join(
                    embedding_cache_dir,
                    "item_collaborative_embs.json",
                ),
                "r",
            ) as f:
                item_collaborative_embs = np.array(json.load(f), dtype=np.float32)
            # 不要第一行,因为是填充的
            item_collaborative_embs = item_collaborative_embs[1:]
            item_collaborative_embs = item_collaborative_embs / \
                (np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True)+1e-12)
        else:
            raise ValueError(f"Invalid modality: {self.config['modality']}")


        training_item_mask = self._get_items_for_training(dataset)
        if self.config["use_pca"]:
            from sklearn.decomposition import PCA
            n_components = self.config["PCA_n_components"]
            pca_modality = self.config["modality"]
            if pca_modality == "text":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                self.log(
                    f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                all_embs = text_embs
            elif pca_modality == "image":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                self.log(
                    f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = img_embs
            elif pca_modality == "multimodal":
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                text_embs = text_embs / \
                    (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                img_embs = img_embs / \
                    (np.linalg.norm(img_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
            elif pca_modality == "collaborative":
                pca = PCA(n_components=n_components,
                          whiten=True, random_state=2026)
                item_collaborative_embs = pca.fit_transform(item_collaborative_embs)
                item_collaborative_embs = item_collaborative_embs / \
                    (np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True)+1e-12)
                self.log(
                    f"[Tokenizer] PCA applied, item_collaborative_embs shape:{item_collaborative_embs.shape}")
                all_embs = item_collaborative_embs
        else:
            if self.config["modality"] == "text":
                all_embs = text_embs
            elif self.config["modality"] == "image":
                all_embs = img_embs
            elif self.config["modality"] == "collaborative":
                all_embs = item_collaborative_embs
            elif self.config["modality"] == "multimodal":
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
        self._generate_semantic_ids(
            all_embs,
            semantic_id_path,
            training_item_mask,
        )
        self.log(f"[Tokenizer] Saved semantic IDs to {semantic_id_path}")
        with open(semantic_id_path, "r") as f:
            item2sem_ids = json.load(f)
        item2sem_ids = self._replace_overflow_semantic_ids(item2sem_ids)
        return self._offset_semantic_ids_to_token_ids(item2sem_ids)

    def _offset_semantic_ids_to_token_ids(
        self,
        item2sem_ids: dict,
    ) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_codebook):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    @torch.no_grad()
    # @eval_mode
    def exists_prefix(
        self,
        semantic_token_prefixes: torch.Tensor,
    ) -> torch.Tensor:
        BATCH_SIZE = 256
        # =========================================================
        # 作用:
        #   判断给定的 semantic id 前缀 是否存在于已有 item 的 token 集合中
        #
        # 输入:
        #   semantic_token_prefixes: 形状通常为 [M, L]
        #       M = 要检查的前缀数量
        #       L = 前缀长度(例如前 1 层,前 2 层 codebook)
        #
        # 输出:
        #   out: [M] 的布尔张量
        #       True  = 这个前缀在已有 item tokens 里存在
        #       False = 不存在
        # =========================================================

        # 当前前缀长度 L
        prefix_length = semantic_token_prefixes.shape[-1]

        # self.item_token_tensor:
        #   形状 = [N, K]
        #   N = item 数量
        #   K = 每个 item 的完整 semantic token 长度
        #
        # 这里只取前 L 列:
        #   变成 [N, L]
        #
        # 表示所有 item 的"前缀缓存"
        prefix_cache = self.item_token_tensor[:, :prefix_length]

        # 初始化输出布尔向量
        # 形状 = [M]
        # 默认全 False
        out = torch.zeros(
            *semantic_token_prefixes.shape[:-1],
            dtype=bool,
            device=semantic_token_prefixes.device
        )

        # =========================================================
        # 为避免一次性构造巨大 M×N 比较矩阵导致 OOM
        # 分 batch 进行前缀匹配
        # =========================================================
        batches = math.ceil(
            semantic_token_prefixes.shape[0] / BATCH_SIZE
        )

        for i in range(batches):

            # 取当前 batch 的前缀
            # prefixes: [B, L]
            batch_start = i * BATCH_SIZE
            batch_end = min(
                (i + 1) * BATCH_SIZE,
                semantic_token_prefixes.shape[0],
            )
            prefixes = semantic_token_prefixes[batch_start:batch_end, ...]

            # =====================================================
            # 核心匹配逻辑
            # =====================================================
            #
            # prefixes.unsqueeze(-2):
            #     [B, L] → [B, 1, L]
            #
            # prefix_cache.unsqueeze(-3):
            #     [N, L] → [1, N, L]
            #
            # 广播后比较:
            #     → [B, N, L]
            #
            # 表示:
            #   每个 prefix 与 所有 item 前缀做逐元素比较
            #
            # .all(axis=-1):
            #   在最后一维 L 上做 AND
            #   → [B, N]
            #
            #   表示:
            #   第 b 个 prefix 是否和第 n 个 item 前缀完全一致
            #
            # .any(axis=-1):
            #   在 N 维上做 OR
            #   → [B]
            #
            #   表示:
            #   第 b 个 prefix 是否"至少匹配一个 item"
            #
            matches = (
                (prefixes.unsqueeze(-2) == prefix_cache.unsqueeze(-3))
                .all(axis=-1)
                .any(axis=-1)
            )

            # 把当前 batch 的结果写回输出
            out[batch_start:batch_end, ...] = matches
        return out


    
    def compute_semantic_conflicts_and_utilization(self, semantic_ids: np.ndarray):
        """
        计算语义ID的冲突率以及每个码本的使用率.

        参数:
        - semantic_ids (numpy.ndarray): 形状为 (n_items, n_digits),表示每个样本的语义ID

        返回:
        - conflict_rate (float): 冲突率,值在 0 和 1 之间
        - codebook_utilization (dict): 每个码本的使用率,值为一个字典,键为码本编号,值为该码本的使用率
        """
        # 1. 计算冲突率(两个物品有完全相同的语义ID视为冲突)
        unique_semantic_ids = np.unique(semantic_ids, axis=0)  # 获取所有唯一的语义ID
        conflict_rate = 1 - (len(unique_semantic_ids) / semantic_ids.shape[0])  # 唯一ID占比的反向即为冲突率

        self.logger.info(f"Semantic ID conflict rate: {conflict_rate:.4f}")
        
        # 2. 计算每个码本的使用率
        codebook_utilization = {}

        # 分别计算每个层级(每个码本)token的使用频率
        for digit in range(self.n_codebook):
            codebook_utilization[digit] = {}

            # 获取该码本层级的所有token(即该层级的所有语义ID)
            level_tokens = semantic_ids[:, digit]

            # 计算该层级使用的token占码本大小的比例
            codebook_utilization[digit]['utilization'] = np.unique(level_tokens).shape[0] / self.codebook_size
            
            # 计算token的使用频率
            token_usage = np.zeros(self.codebook_size)
            for i in range(semantic_ids.shape[0]):
                token_usage[level_tokens[i]-self.codebook_size*digit-1] += 1
            codebook_utilization[digit]['token_usage'] = token_usage / semantic_ids.shape[0]
            
            # 输出该层级码本的利用率
            self.logger.info(f"Codebook {digit} utilization: {codebook_utilization[digit]['utilization']:.4f}")

            # 输出前十个最常用的tokens频率
            sorted_token_usage = sorted(enumerate(codebook_utilization[digit]['token_usage']), key=lambda x: x[1], reverse=True)
            self.logger.info(f"Top 10 most used tokens in Codebook {digit}:")
            for token, usage in sorted_token_usage[:10]:
                self.logger.info(f"Token {token}: {usage:.4f}")

        return conflict_rate, codebook_utilization
