
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import json
import requests
from sklearn.decomposition import NMF
import torch
from tqdm import tqdm
import os
import random
from logging import getLogger
from allrec.utils import log
from einops import pack
from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.TrieRec.RQ_Kmeans import RQ_Kmeans


class TrieRec_Tokenizer(AbstractTokenizer):
    """
    多码本 tokenizer.

    负责为 TrieRec 构建 `item -> semantic token 序列` 映射, 并定义生成模型使用的特殊 token 和词表边界.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('TrieRec requires tokenizer_datasets_mode=slide_window.')
        super(TrieRec_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.n_codebook_bits = self._get_codebook_bits(
            self.config["codebook_size"])

        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self.item2tokens = self._init_tokenizer(dataset)

        self.pt_tokens = torch.tensor(
            list(self.item2tokens.values()), dtype=torch.long, device=self.config['device'])
        self.compute_semantic_conflicts_and_utilization(self.pt_tokens.cpu().numpy())
        self.eos_token = self.n_digit*self.codebook_size+1
        self.bos_token = 0
        self.pad_token = 0

        self.ignored_label = -100

    @property
    def n_digit(self):
        return self.config['n_codebook']

    @property
    def n_codebook(self):
        return self.config['n_codebook']

    @property
    def codebook_size(self):
        return self.config['codebook_size']

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    @property
    def vocab_size(self) -> int:
        return self.eos_token+1

    def _get_codebook_bits(self, n_codebook):
        import math
        """
        根据每个子码本大小 (codebook_size) 计算需要多少 bit 来表示一个索引.

        参数:
            n_codebook (int): 实际传入的 codebook_size, 即每个子码本的槽位数, 比如 256.

        返回:
            int: 表示一个索引所需的二进制位数 (bit 数).

        逻辑:
        - 如果一个子码本有 codebook_size 个离散槽位,
        那么就需要 log2(codebook_size) 个 bit 才能唯一表示每个槽位.
            例如:
                codebook_size = 256 -> log2(256) = 8 bit
                codebook_size = 16  -> log2(16)  = 4 bit
        - 这里要求 codebook_size 必须是 2 的幂,否则无法保证整数位数.
        """

        # 计算以 2 为底的对数,得到需要多少比特.
        x = math.log2(n_codebook)

        # 检查:
        # 1. 必须是整数(实际传入的 codebook_size 必须是 2 的幂)
        # 2. 必须 >= 0(实际传入的 codebook_size 至少是 1)
        assert x.is_integer() and x >= 0, "Invalid value for n_codebook"

        # 转 int 返回
        return int(x)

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
        use_collision_bit = self.config.get('use_collision_bit', False)
        # 聚类用的码本数: 启用碰撞位时少一位(末位留给碰撞位), 否则全部用于聚类
        n_cluster_codebook = self.config['n_codebook'] - 1 if use_collision_bit else self.config['n_codebook']
        if n_cluster_codebook <= 0:
            raise ValueError(
                "n_codebook must be greater than 1 when use_collision_bit=True."
            )

        rq_kmeans_model = RQ_Kmeans(
            config=self.config,
            codebook_size_list=[self.codebook_size]*n_cluster_codebook,
            max_iter=self.config['train_RQ_KMeans_max_iter'],
            random_state=self.config['train_RQ_KMeans_random_state'],
            n_init=self.config['train_RQ_KMeans_n_init']
        )
        train_embeddings = sent_embs[train_mask]

        rq_kmeans_model.fit(train_embeddings)
        all_item_indices = rq_kmeans_model.generate(sent_embs) # [n_items, n_cluster_codebook]

        # Populate item2sem_ids: item -> 聚类得到的语义ID元组
        item2sem_ids = {}
        for i in range(all_item_indices.shape[0]):
            item = self.id2item[i + 1]  # ⚠️注意:id从1开始,0是[PAD]
            sem_id_tuple = tuple(all_item_indices[i].tolist())
            item2sem_ids[item] = sem_id_tuple

        if not use_collision_bit:
            # 不加碰撞位: 多个物品可能共享同一语义ID, 生成时由 _map_tokens_item 随机选一个
            self.log(f"[Tokenizer] use_collision_bit=False, 语义ID不加碰撞位, 聚类码本数={n_cluster_codebook}")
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

        self.log(f"[Tokenizer] use_collision_bit=True, 聚类码本数={n_cluster_codebook}, 碰撞物品数={conflict_count}")
        self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}...")
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids_with_conflict, f, indent=4, ensure_ascii=False)
        return item2sem_ids_with_conflict



    def _init_tokenizer(self, dataset: AbstractDataset):
        import numpy as np
        from sklearn.decomposition import PCA
        use_collision_bit = self.config.get('use_collision_bit', False)
        collision_tag = "col" if use_collision_bit else "nocol"
        if self.config["modality"] == "multimodal":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed",
                f"{self.config['text_feature_extractor'].replace('/', '-')}_{self.config['image_feature_extractor'].replace('/', '-')}_multimodal_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json"
            )
        elif self.config["modality"] == "text":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed",
                f"{self.config['text_feature_extractor'].replace('/', '-')}_text_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json"
            )
        elif self.config["modality"] == "image":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed",
                f"{self.config['image_feature_extractor'].replace('/', '-')}_image_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json"
            )
        elif self.config["modality"] == "collaborative":
            sem_ids_path = os.path.join(
                dataset.cache_dir, "processed",
                f"collaborative_short_{self.config['n_codebook']}_{self.codebook_size}_{collision_tag}_sem_ids.json"
            )
        emb_dir = os.path.join(dataset.cache_dir, "processed")

        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(
                f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            if any(max(item2sem_ids[item]) >= self.codebook_size for item in item2sem_ids):
                overflow_items = [item for item in item2sem_ids if max(item2sem_ids[item]) >= self.codebook_size]
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                self.log(f"item2sem_ids contains tokens >= {self.codebook_size},超过的数量为{len(overflow_items)},占比为{len(overflow_items)/len(item2sem_ids):.4f}")
                self.log(f"溢出处理: 将超过{self.codebook_size}的token替换为0-{self.codebook_size-1}的随机数")
                for item in overflow_items:
                    item2sem_ids[item] = tuple(
                        token if token < self.codebook_size else random.randint(0, self.codebook_size-1)
                        for token in item2sem_ids[item]
                    )
                self.log(f"溢出处理完成！")
                self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            return self._sem_ids_to_tokens(item2sem_ids)

        # 编码图像和文本特征 类型为numpy.ndarray
        if self.config["modality"] == "image":
            img_embs = self._encode_img_embs(dataset, emb_dir)
        elif self.config["modality"] == "text":
            text_embs = self._encode_text_embs(dataset, emb_dir)
        elif self.config["modality"] == "multimodal":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            text_embs = self._encode_text_embs(dataset, emb_dir)
        elif self.config["modality"] == "collaborative":
            with open(os.path.join(emb_dir, "item_collaborative_embs.json"), "r") as f:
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
        self.generate_short_semantic_ID(
            all_embs, sem_ids_path, training_item_mask)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        if any(max(item2sem_ids[item]) >= self.codebook_size for item in item2sem_ids):
            overflow_items = [item for item in item2sem_ids if max(item2sem_ids[item]) >= self.codebook_size]
            self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            self.log(f"item2sem_ids contains tokens >= {self.codebook_size},超过的数量为{len(overflow_items)},占比为{len(overflow_items)/len(item2sem_ids):.4f}")
            self.log(f"溢出处理: 将超过{self.codebook_size}的token替换为0-{self.codebook_size-1}的随机数")
            for item in overflow_items:
                item2sem_ids[item] = tuple(
                    token if token < self.codebook_size else random.randint(0, self.codebook_size-1)
                    for token in item2sem_ids[item]
                )
            self.log(f"溢出处理完成！")
            self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return self._sem_ids_to_tokens(item2sem_ids)

    def tokenize_datasets(self, datasets: dict) -> dict:
        """
        将 train, val, test 三个切分的原始序列数据转成 tokenized 数据集.

        参数:
            datasets: dict[str, Dataset]. 每条样本至少包含 `item_seq`.

        返回:
            dict[str, Dataset]. 每条样本通常包含:
                - input_ids: [n_windows, L].
                - attention_mask: [n_windows, L].
                - labels: [n_windows, L] 或 [n_windows, 1].
                - seq_lens: [n_windows].
        """
        from datasets import load_from_disk
        tokenized_datasets = {}
        cache_name = f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}"
        save_dir=os.path.join(self.dataset.cache_dir, "processed","tokenized_datasets",cache_name)
        os.makedirs(save_dir,exist_ok=True)
        for split in datasets:
            save_path=os.path.join(save_dir,split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(f"[Tokenizer] Loaded cached {cache_name} tokenized datasets from {save_path}")
                continue
            tokenize_function = self.compression_tokenize_function if self.config['tokenizer_datasets_mode'] == "compression" else self.slide_window_tokenize_function
            tokenized_datasets[split] = datasets[split].map(
                lambda t: tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f'Tokenizing {split} set'
            )
            tokenized_datasets[split].save_to_disk(save_path)
            self.log(f"[Tokenizer] Saved {cache_name} tokenized datasets to {save_path}")

        for split in datasets:
            tokenized_datasets[split].set_format(type='torch')

        return tokenized_datasets

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        expected_items = {item for item, index in self.item2id.items() if index != 0}
        if set(item2sem_ids) != expected_items:
            raise ValueError('TrieRec SID cache item keys differ from the current dataset.')
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_codebook):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    @torch.no_grad()
    # @eval_mode
    def exists_prefix(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        BATCH_SIZE = 256
        # =========================================================
        # 作用:
        #   判断给定的 semantic id 前缀 是否存在于已有 item 的 token 集合中
        #
        # 输入:
        #   sem_id_prefix: 形状通常为 [M, L]
        #       M = 要检查的前缀数量
        #       L = 前缀长度(例如前 1 层,前 2 层 codebook)
        #
        # 输出:
        #   out: [M] 的布尔张量
        #       True  = 这个前缀在已有 item tokens 里存在
        #       False = 不存在
        # =========================================================

        # 当前前缀长度 L
        prefix_length = sem_id_prefix.shape[-1]

        # self.pt_tokens:
        #   形状 = [N, K]
        #   N = item 数量
        #   K = 每个 item 的完整 semantic token 长度
        #
        # 这里只取前 L 列:
        #   变成 [N, L]
        #
        # 表示所有 item 的"前缀缓存"
        prefix_cache = self.pt_tokens[:, :prefix_length]

        # 初始化输出布尔向量
        # 形状 = [M]
        # 默认全 False
        out = torch.zeros(
            *sem_id_prefix.shape[:-1],
            dtype=bool,
            device=sem_id_prefix.device
        )

        # =========================================================
        # 为避免一次性构造巨大 M×N 比较矩阵导致 OOM
        # 分 batch 进行前缀匹配
        # =========================================================
        import math
        batches = math.ceil(sem_id_prefix.shape[0] / BATCH_SIZE)

        for i in range(batches):

            # 取当前 batch 的前缀
            # prefixes: [B, L]
            prefixes = sem_id_prefix[i*BATCH_SIZE:min(
                (i+1)*BATCH_SIZE, sem_id_prefix.shape[0]), ...]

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
            out[i*BATCH_SIZE:min((i+1)*BATCH_SIZE,
                                 sem_id_prefix.shape[0]), ...] = matches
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
