
from concurrent.futures import ThreadPoolExecutor, as_completed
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


class RPG_lowGPU_Tokenizer(AbstractTokenizer):
    """
    基于语义离散化的多码本 tokenizer.

    负责为 RPG 构建 `item -> semantic token 序列` 映射, 并定义生成模型使用的词表边界.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(RPG_lowGPU_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.n_codebook_bits = self._get_codebook_bits(
            self.config["codebook_size"])

        # 2. 构造 FAISS 的 index 配置字符串
        #    例如:OPQ32,IVF1,PQ32x8
        #    - OPQ32: 正交旋转
        #    - IVF1: 倒排文件数=1
        #    - PQ32x8: 32个子码本,每个用8bit编码
        self.index_factory = f'OPQ{config["n_codebook"]},IVF1,PQ{config["n_codebook"]}x{self.n_codebook_bits}'

        self.logger = getLogger()

        self.item2id = dataset.item2id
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

    def _generate_semantic_id_opq(self, sent_embs, sem_ids_path, train_mask):
        """
        使用 FAISS 的 OPQ+PQ 算法生成语义 ID,并保存到文件.

        参数:
            sent_embs (np.ndarray): 句向量矩阵,形状 (n_items-1, sent_emb_dim)
            sem_ids_path (str): 输出路径,用于保存 item → 语义 ID 映射 (JSON)
            train_mask (np.ndarray): 布尔 mask,形状 (n_items-1,)
                                    True 表示该物品参与训练 OPQ 量化器
        """
        import faiss

        if self.config['opq_use_gpu']:
            res = faiss.StandardGpuResources()     # GPU 资源管理器
            opq_temp_memory_mb = int(self.config.get("opq_temp_memory_mb", 512))
            if opq_temp_memory_mb <= 0:
                raise ValueError(f"Invalid opq_temp_memory_mb: {opq_temp_memory_mb}")
            res.setTempMemory(1024 * 1024 * opq_temp_memory_mb)   # 设置 FAISS GPU 临时显存池
            co = faiss.GpuClonerOptions()          # GPU 克隆参数
            co.useFloat16 = self.n_digit >= 56     # 如果 codebook 数过大,用半精度减少显存

        # 2. 设置 FAISS 的线程数
        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])

        # 3. 构建索引
        # sent_embs.shape[1] = 向量维度 (sent_emb_dim)
        # self.index_factory = 'OPQ{n_codebook},IVF1,PQ{n_codebook}x{n_codebook_bits}'
        index = faiss.index_factory(
            sent_embs.shape[1],
            self.index_factory,
            faiss.METRIC_INNER_PRODUCT    # 使用内积(余弦相似)作为度量
        )

        self.log(f'[TOKENIZER] Training index...')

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
            for i in range(self.n_digit):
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
        with open(sem_ids_path, 'w') as f:
            json.dump(item2sem_ids, f, indent=4, ensure_ascii=False)


    def _init_tokenizer(self, dataset: AbstractDataset):
        import numpy as np
        from sklearn.decomposition import PCA
        sid_dir = os.path.join(dataset.processed_dir, "RPG")
        os.makedirs(sid_dir, exist_ok=True)
        if self.config["modality"] == "multimodal":
            sem_ids_path = os.path.join(
                sid_dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_{self.config['image_feature_extractor'].replace('/', '-')}_multimodal_{self.config['n_codebook']}_{self.codebook_size}_sem_ids.json")
        elif self.config["modality"] == "text":
            sem_ids_path = os.path.join(
                sid_dir, f"{self.config['text_feature_extractor'].replace('/', '-')}_text_{self.config['n_codebook']}_{self.codebook_size}_sem_ids.json")
        elif self.config["modality"] == "image":
            sem_ids_path = os.path.join(
                sid_dir, f"{self.config['image_feature_extractor'].replace('/', '-')}_image_{self.config['n_codebook']}_{self.codebook_size}_sem_ids.json")
        emb_dir = dataset.processed_dir


        if os.path.exists(sem_ids_path):
            with open(sem_ids_path, "r") as f:
                item2sem_ids = json.load(f)
            self.log(f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            return self._sem_ids_to_tokens(item2sem_ids)
        
        # 编码图像和文本特征 类型为numpy.ndarray
        if self.config["modality"] == "image":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            img_embs = img_embs / (np.linalg.norm(img_embs, axis=1,keepdims=True)+1e-12)
        elif self.config["modality"] == "text":
            text_embs = self._encode_text_embs(dataset, emb_dir)
            text_embs = text_embs / (np.linalg.norm(text_embs, axis=1,keepdims=True)+1e-12)
        elif self.config["modality"] == "multimodal":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            text_embs = self._encode_text_embs(dataset, emb_dir)
            img_embs = img_embs / (np.linalg.norm(img_embs, axis=1,keepdims=True)+1e-12)
            text_embs = text_embs / (np.linalg.norm(text_embs, axis=1,keepdims=True)+1e-12)
        else:
            raise ValueError(f"Invalid modality: {self.config['modality']}")

        training_item_mask = self._get_items_for_training(dataset)
        training_item_mask = torch.from_numpy(training_item_mask)
        if self.config["use_pca"]:
            from sklearn.decomposition import PCA
            n_components = self.config["PCA_n_components"]
            pca_modality = self.config["modality"]
            if pca_modality == "text":
                pca = PCA(n_components=n_components, whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                all_embs = text_embs
            elif pca_modality == "image":
                pca = PCA(n_components=n_components, whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = img_embs
            elif pca_modality == "multimodal":
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                text_embs = text_embs / \
                    (np.linalg.norm(text_embs, axis=1, keepdims=True)+1e-12)
                self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                pca = PCA(n_components=n_components//2,
                          whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                img_embs = img_embs / \
                    (np.linalg.norm(img_embs, axis=1, keepdims=True)+1e-12)
                self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
        else:
            if self.config["modality"] == "text":
                all_embs = text_embs
            elif self.config["modality"] == "image":
                all_embs = img_embs
            elif self.config["modality"] == "multimodal":
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
        self.log(
            f"[Tokenizer] all PCA applied, all_embs shape:{all_embs.shape}")
        self._generate_semantic_id_opq(
            all_embs, sem_ids_path, training_item_mask)
        self.log(f"[Tokenizer] Saved semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        return self._sem_ids_to_tokens(item2sem_ids)



    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                tokens[digit] += self.codebook_size*digit+1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids
