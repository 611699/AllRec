
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import numpy as np
import json
import requests
from sklearn.decomposition import NMF
import torch
from tqdm import tqdm
import os
from logging import getLogger
from allrec.utils import log
from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class MMPGR_Tokenizer(AbstractTokenizer):
    """
    多码本 tokenizer.

    负责为 MMPGR 构建 `item -> semantic token 序列` 映射, 并定义生成模型使用的词表边界.
    多模态场景下, 文本和图像特征分别 PCA 降维、分别 OPQ 量化, 再拼接为一个长语义 ID.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(MMPGR_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.n_codebook_bits = self._get_codebook_bits(
            self.config["codebook_size"])

        # 2. 构造 FAISS 的 index 配置字符串
        #    例如:OPQ32,IVF1,PQ32x8
        #    - OPQ32: 正交旋转
        #    - IVF1: 倒排文件数=1
        #    - PQ32x8: 32个子码本,每个用8bit编码
        self.index_factory = self._build_index_factory(config["n_codebook"])

        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self.item2tokens = self._init_tokenizer(dataset)

        self.eos_token = self.n_digit*self.codebook_size+1

        self.ignored_label = -100

    @property
    def n_digit(self):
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

    def _build_index_factory(self, n_digit: int) -> str:
        return f"OPQ{n_digit},IVF1,PQ{n_digit}x{self.n_codebook_bits}"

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

    def _generate_semantic_id_opq(self, sent_embs, sem_ids_path, train_mask, n_digit=None, cache_label="semantic"):
        """
        使用 FAISS 的 OPQ+PQ 算法生成语义 ID,并保存到文件.

        参数:
            sent_embs (np.ndarray): 句向量矩阵,形状 (n_items-1, sent_emb_dim)
            sem_ids_path (str): 输出路径,用于保存 item → 语义 ID 映射 (JSON)
            train_mask (np.ndarray): 布尔 mask,形状 (n_items-1,)
                                    True 表示该物品参与训练 OPQ 量化器
        """
        import faiss
        n_digit = int(n_digit or self.n_digit)
        train_mask = np.asarray(train_mask, dtype=bool)
        if train_mask.shape[0] != sent_embs.shape[0]:
            raise ValueError(
                f"{cache_label} train_mask shape mismatch: "
                f"mask={train_mask.shape}, embeddings={sent_embs.shape}"
            )
        # if os.path.exists(sem_ids_path):
        #     with open(sem_ids_path, "r") as f:
        #         item2tokens = json.load(f)
        #     self.log(
        #         f"[TOKENIZER] Loaded cached semantic IDs from {sem_ids_path}")
        #     return item2tokens

        # 1. 如果配置里要求用 GPU
        if self.config['opq_use_gpu']:
            res = faiss.StandardGpuResources()     # GPU 资源管理器
            res.setTempMemory(1024 * 1024 * 512)   # 设置显存缓存(512MB)
            co = faiss.GpuClonerOptions()          # GPU 克隆参数
            co.useFloat16 = n_digit >= 56     # 如果 codebook 数过大,用半精度减少显存

        # 2. 设置 FAISS 的线程数
        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])

        # 3. 构建索引
        # sent_embs.shape[1] = 向量维度 (sent_emb_dim)
        # index_factory = 'OPQ{n_digit},IVF1,PQ{n_digit}x{n_codebook_bits}'
        index_factory = self._build_index_factory(n_digit)
        index = faiss.index_factory(
            sent_embs.shape[1],
            index_factory,
            faiss.METRIC_INNER_PRODUCT    # 使用内积(余弦相似)作为度量
        )

        self.log(f'[TOKENIZER] Training {cache_label} OPQ index: {index_factory}')

        # 4. 如果用 GPU,把索引搬到 GPU 上
        if self.config['opq_use_gpu']:
            index = faiss.index_cpu_to_gpu(
                res, self.config['opq_gpu_id'], index, co)

        # 5. 训练 OPQ+PQ
        # 用 train_mask 过滤后的数据作为训练集
        train_embs = np.ascontiguousarray(
            sent_embs[train_mask], dtype=np.float32)
        index.train(train_embs)  # shape: (n_train_items, sent_emb_dim)

        # 6. 把所有物品的向量都加进索引(包括未训练的物品)
        sent_embs = np.ascontiguousarray(sent_embs, dtype=np.float32)
        index.add(sent_embs)               # shape: (n_items-1, sent_emb_dim)

        # 7. 如果用 GPU,把索引拷回 CPU,方便后续处理
        if self.config['opq_use_gpu']:
            index = faiss.index_gpu_to_cpu(index)

        # 8. 提取 PQ 编码结果
        ivf_index = faiss.downcast_index(index.index)
        # 👉 index.index:内部的 IVF+PQ 索引对象
        # 👉 downcast_index:把索引转成具体的 IVF 类型 (IndexIVF),方便访问

        invlists = faiss.extract_index_ivf(ivf_index).invlists
        # 👉 取出 IVF 索引的"倒排表"(inverted lists),里面保存了所有 item 的 PQ 编码结果
        #    invlists 是一个低层级的存储结构,包含了:
        #      - 每个 list 的大小 (多少个向量)
        #      - 每个向量的 PQ 编码(二进制码流)

        ls = invlists.list_size(0)
        # 👉 list_size(0):取第0号倒排表的大小
        # 👉 因为我们用的是 IVF1(只有一个倒排表),所以这里的大小 = 物品总数 (n_items-1)

        pq_codes = faiss.rev_swig_ptr(
            invlists.get_codes(0), ls * invlists.code_size
        )
        # 👉 get_codes(0):取出第0个倒排表里所有 PQ 编码(二进制码流)
        # 👉 每个编码的长度 = invlists.code_size (字节数)
        # 👉 rev_swig_ptr:把底层 C++ 指针转换成 numpy 可用的内存指针
        # 👉 输出是一个 1D uint8 array,长度 = ls * code_size

        pq_codes = pq_codes.reshape(-1, invlists.code_size)
        # 👉 reshape 成二维矩阵
        # 👉 shape = (n_items-1, code_size),每行对应一个物品的 PQ 编码(二进制序列)
        #    例如 code_size=32,表示 32 字节 = 256 bit 的编码

        # 9. 解码 PQ bitstream → 语义 ID
        faiss_sem_ids = []   # 用来存储每个 item 的语义 ID(离散整数向量)
        n_bytes = pq_codes.shape[1]    # 每个编码占用的字节数
        # 👉 pq_codes shape = (n_items-1, code_size)
        # 👉 所以 n_bytes = code_size (例如 32 字节)

        for u8code in pq_codes:   # 遍历每个物品的编码
            # u8code: np.ndarray,形状 = (n_bytes,) ,dtype=uint8
            # 例如: array([ 34, 255, 78, ...], dtype=uint8)

            # 把这段字节流交给 BitstringReader,可以逐位(bit-level)读取
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)

            code = []
            for i in range(n_digit):
                # 每次从 bitstream 中读 n_codebook_bits 位(例如 8 位 → [0,255] 整数)
                # 对应一个子码本(sub-codebook)的索引
                # n_digit 表示一共有多少个子码本
                code.append(bs.read(self.n_codebook_bits))

            # code = 一个物品的离散语义 ID
            # 形状: (n_digit,)
            # 例如: [12, 233, 45, 87, ...]
            faiss_sem_ids.append(code)

        # 把所有物品的语义 ID 组成 numpy 数组
        # 维度: (n_items-1, n_digit)
        pq_codes = np.array(faiss_sem_ids)

        # 10. 建立 item → 语义 ID 的字典
        item2sem_ids = {}
        for i in range(pq_codes.shape[0]):
            item = self.id2item[i + 1]   # ⚠️ 注意:id 从 1 开始,0 是 [PAD]
            item2sem_ids[item] = tuple(pq_codes[i].tolist())

        # 11. 保存到 JSON 文件
        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        os.makedirs(os.path.dirname(sem_ids_path), exist_ok=True)
        with open(sem_ids_path, 'w') as f:
            json.dump(item2sem_ids, f, indent=4, ensure_ascii=False)
        return item2sem_ids

    def _compute_similarity_stats_for_embs(self, embs: np.ndarray, name: str) -> dict:
        """
        块状统计全量 item cosine 相似度的 min/max,但不保存 [n_items-1, n_items-1] 矩阵.

        参数:
            embs: np.ndarray, shape = [n_items-1, D],每行对应 item_id-1.
            name: str,日志里使用的模态名称.

        返回:
            dict,包含排除对角线后的 min/max.
        """
        embs = np.ascontiguousarray(embs, dtype=np.float32)
        n_items = embs.shape[0]
        if n_items <= 1:
            raise ValueError(f"{name} similarity stats require at least 2 items.")

        block_size = max(1, int(self.config.get("similarity_stats_block_size", 2048)))
        min_val = np.inf
        max_val = -np.inf

        for start in tqdm(range(0, n_items, block_size), desc=f"Computing {name} similarity stats"):
            end = min(start + block_size, n_items)
            similarity_block = np.matmul(embs[start:end], embs.T).astype(np.float32, copy=False)
            row_idx = np.arange(end - start)
            col_idx = np.arange(start, end)
            similarity_block[row_idx, col_idx] = np.nan

            block_min = np.nanmin(similarity_block)
            block_max = np.nanmax(similarity_block)

            min_val = min(min_val, float(block_min))
            max_val = max(max_val, float(block_max))

        self.log(
            f"[Tokenizer] {name} similarity stats (excluding diagonal) -> "
            f"max: {max_val:.4f}, min: {min_val:.4f}"
        )
        return {
            "min": float(min_val),
            "max": float(max_val),
        }

    def _embedding_fingerprint(self, embs: np.ndarray) -> str:
        import hashlib
        embs = np.ascontiguousarray(embs, dtype=np.float32)
        return hashlib.blake2b(embs.view(np.uint8), digest_size=16).hexdigest()

    def _prepare_realtime_similarity_targets(self, text_embs: np.ndarray, img_embs: np.ndarray, emb_dir: str):
        """
        为 MMPGR 的相似度 MSE 准备等价目标:
        - text_embs/image_embs: shape = [n_items-1, D],行号等于 item_id-1.
        - *_similarity_min/max: 排除对角线后统计,用于复用原来的 [-1,1] 归一化公式.
        """
        self.text_embs = np.ascontiguousarray(text_embs, dtype=np.float32)
        self.image_embs = np.ascontiguousarray(img_embs, dtype=np.float32)
        text_fingerprint = self._embedding_fingerprint(self.text_embs)
        image_fingerprint = self._embedding_fingerprint(self.image_embs)

        stats_file = os.path.join(
            emb_dir,
            f"{self.config['text_feature_extractor'].replace('/', '-')}_"
            f"{self.config['image_feature_extractor'].replace('/', '-')}_similarity_stats.json"
        )
        stats = None
        required_stats_keys = {"text", "image"}
        required_value_keys = {"min", "max"}
        if os.path.exists(stats_file):
            try:
                with open(stats_file, "r") as f:
                    stats = json.load(f)
                stats_valid = (
                    isinstance(stats, dict)
                    and required_stats_keys.issubset(stats.keys())
                    and all(
                        isinstance(stats[name], dict) and required_value_keys.issubset(stats[name].keys())
                        for name in required_stats_keys
                    )
                    and stats.get("text_shape") == list(self.text_embs.shape)
                    and stats.get("image_shape") == list(self.image_embs.shape)
                    and stats.get("text_fingerprint") == text_fingerprint
                    and stats.get("image_fingerprint") == image_fingerprint
                )
                if stats_valid:
                    self.log(f"[Tokenizer] Loaded cached similarity stats from {stats_file}")
                else:
                    self.log(f"[Tokenizer] Invalid similarity stats cache at {stats_file}, recomputing.", level="warning")
                    stats = None
            except Exception as e:
                self.log(f"[Tokenizer] Failed to load similarity stats from {stats_file}: {e}", level="warning")
                stats = None

        if stats is None:
            stats = {
                "text": self._compute_similarity_stats_for_embs(self.text_embs, "Text"),
                "image": self._compute_similarity_stats_for_embs(self.image_embs, "Image"),
                "text_shape": list(self.text_embs.shape),
                "image_shape": list(self.image_embs.shape),
                "text_fingerprint": text_fingerprint,
                "image_fingerprint": image_fingerprint,
            }
            with open(stats_file, "w") as f:
                json.dump(stats, f, indent=4, ensure_ascii=False)
            self.log(f"[Tokenizer] Saved similarity stats to {stats_file}")

        self.text_similarity_min = float(stats["text"]["min"])
        self.text_similarity_max = float(stats["text"]["max"])
        self.image_similarity_min = float(stats["image"]["min"])
        self.image_similarity_max = float(stats["image"]["max"])
        self.log(f"[Tokenizer] Cached text embeddings shape: {self.text_embs.shape}")
        self.log(f"[Tokenizer] Cached image embeddings shape: {self.image_embs.shape}")

    @staticmethod
    def _safe_name(value) -> str:
        return str(value).replace("/", "-")

    @staticmethod
    def _stable_hash(value) -> str:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _l2_normalize(embs: np.ndarray) -> np.ndarray:
        embs = np.asarray(embs, dtype=np.float32)
        return embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)

    def _apply_pca_for_semantic(self, embs: np.ndarray, n_components: int, name: str) -> np.ndarray:
        from sklearn.decomposition import PCA

        max_components = min(embs.shape[0], embs.shape[1])
        if n_components > max_components:
            self.log(
                f"[Tokenizer] PCA_n_components for {name} exceeds max={max_components}; "
                f"use {max_components}.",
                level="warning",
            )
            n_components = max_components
        pca = PCA(n_components=n_components, whiten=True, random_state=2026)
        embs = pca.fit_transform(embs).astype(np.float32, copy=False)
        embs = self._l2_normalize(embs)
        self.log(f"[Tokenizer] PCA applied for {name}, shape:{embs.shape}")
        return embs

    def _semantic_cache_paths(self, dataset: AbstractDataset) -> dict:
        cache_dir = os.path.join(dataset.cache_dir, "processed", "MMPGR")
        os.makedirs(cache_dir, exist_ok=True)
        text_key = self._safe_name(self.config["text_feature_extractor"])
        image_key = self._safe_name(self.config["image_feature_extractor"])
        signature = {
            "version": "separate-modal-opq-v1",
            "modality": self.config["modality"],
            "text_feature_extractor": self.config["text_feature_extractor"],
            "image_feature_extractor": self.config["image_feature_extractor"],
            "use_pca": bool(self.config.get("use_pca", False)),
            "PCA_n_components": int(self.config.get("PCA_n_components", 0)),
            "n_codebook": int(self.config["n_codebook"]),
            "codebook_size": int(self.config["codebook_size"]),
            "n_items": int(dataset.n_items),
            "id2item_hash": self._stable_hash(dataset.id_mapping.get("id2item", [])),
        }
        name = (
            f"{text_key}_{image_key}_{self.config['modality']}_"
            f"separate_opq_l{self.n_digit}_k{self.codebook_size}_"
            f"{self._stable_hash(signature)}"
        )
        return {
            "final": os.path.join(cache_dir, f"{name}_sem_ids.json"),
            "text": os.path.join(cache_dir, f"{name}_text_sem_ids.json"),
            "image": os.path.join(cache_dir, f"{name}_image_sem_ids.json"),
        }

    def _load_json_if_exists(self, path: str):
        if not os.path.exists(path):
            return None
        with open(path, "r") as f:
            return json.load(f)

    def _save_json(self, path: str, value) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(value, f, indent=4, ensure_ascii=False)

    def _concat_modal_semantic_ids(self, text_item2sem_ids: dict, image_item2sem_ids: dict, sem_ids_path: str) -> dict:
        item2sem_ids = {}
        for i in range(self.dataset.n_items - 1):
            item = self.id2item[i + 1]
            if item not in text_item2sem_ids or item not in image_item2sem_ids:
                raise KeyError(f"Missing modality semantic ID for item={item}")
            item2sem_ids[item] = list(text_item2sem_ids[item]) + list(image_item2sem_ids[item])
        self._save_json(sem_ids_path, item2sem_ids)
        self.log(f"[Tokenizer] Saved concatenated semantic IDs to {sem_ids_path}")
        return item2sem_ids


    def _init_tokenizer(self, dataset: AbstractDataset):
        emb_dir = os.path.join(dataset.cache_dir, "processed")
        cache_paths = self._semantic_cache_paths(dataset)
        sem_ids_path = cache_paths["final"]

        # 编码图像和文本特征 类型为numpy.ndarray
        img_embs = self._encode_img_embs(dataset, emb_dir)
        text_embs = self._encode_text_embs(dataset, emb_dir)
        img_embs = self._l2_normalize(img_embs)
        text_embs = self._l2_normalize(text_embs)
        self._prepare_realtime_similarity_targets(text_embs, img_embs, emb_dir)

        item2sem_ids = self._load_json_if_exists(sem_ids_path)
        if item2sem_ids is not None:
            self.log(f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            return self._sem_ids_to_tokens(item2sem_ids)

        training_item_mask = self._get_items_for_training(dataset)
        modality = self.config["modality"]
        use_pca = bool(self.config.get("use_pca", False))
        n_components = int(self.config.get("PCA_n_components", 512))

        if modality == "multimodal":
            if self.n_digit % 2 != 0:
                raise ValueError("MMPGR multimodal semantic ID requires even n_codebook.")
            branch_digit = self.n_digit // 2
            branch_components = max(1, n_components // 2)
            text_sem_embs = (
                self._apply_pca_for_semantic(text_embs, branch_components, "text semantic ID")
                if use_pca
                else text_embs
            )
            image_sem_embs = (
                self._apply_pca_for_semantic(img_embs, branch_components, "image semantic ID")
                if use_pca
                else img_embs
            )

            text_item2sem_ids = self._load_json_if_exists(cache_paths["text"])
            if text_item2sem_ids is None:
                text_item2sem_ids = self._generate_semantic_id_opq(
                    text_sem_embs,
                    cache_paths["text"],
                    training_item_mask,
                    n_digit=branch_digit,
                    cache_label="text",
                )
            else:
                self.log(f"[Tokenizer] Loaded cached text semantic IDs from {cache_paths['text']}")

            image_item2sem_ids = self._load_json_if_exists(cache_paths["image"])
            if image_item2sem_ids is None:
                image_item2sem_ids = self._generate_semantic_id_opq(
                    image_sem_embs,
                    cache_paths["image"],
                    training_item_mask,
                    n_digit=branch_digit,
                    cache_label="image",
                )
            else:
                self.log(f"[Tokenizer] Loaded cached image semantic IDs from {cache_paths['image']}")

            item2sem_ids = self._concat_modal_semantic_ids(
                text_item2sem_ids,
                image_item2sem_ids,
                sem_ids_path,
            )
            return self._sem_ids_to_tokens(item2sem_ids)

        if modality == "text":
            all_embs = self._apply_pca_for_semantic(text_embs, n_components, "text semantic ID") if use_pca else text_embs
        elif modality == "image":
            all_embs = self._apply_pca_for_semantic(img_embs, n_components, "image semantic ID") if use_pca else img_embs
        else:
            raise ValueError(f"Invalid modality: {modality}")

        self.log(f"[Tokenizer] Semantic ID embeddings shape:{all_embs.shape}")
        item2sem_ids = self._generate_semantic_id_opq(
            all_embs,
            sem_ids_path,
            training_item_mask,
            n_digit=self.n_digit,
            cache_label=modality,
        )
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        return self._sem_ids_to_tokens(item2sem_ids)



    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids
