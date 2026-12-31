import numpy as np
import torch
from logging import getLogger
from .utils import prepare
from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class PRISM_Tokenizer(AbstractTokenizer):
    """
    多码本 tokenizer.

    负责为 PRISM 构建 `item -> semantic token 序列` 映射, 并定义生成模型使用的特殊 token 和词表边界.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        if config["dataset"] != "AmazonReviews2014":
            raise NotImplementedError("PRISM only supports AmazonReviews2014.")
        if config["modality"] != "text":
            raise ValueError("PRISM requires text modality.")
        if config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("PRISM requires tokenizer_datasets_mode='slide_window'.")
        super(PRISM_Tokenizer, self).__init__(config, dataset)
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
        return self.eos_token + 1 + int((self.features["tags"].amax(0) + 1).sum())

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

    def _init_tokenizer(self, dataset):
        if self.n_codebook != 3:
            raise ValueError("PRISM requires three quantization layers.")
        self.features = prepare(dataset, self.config, self.log)
        codes = self.features["codes"].tolist()
        return self._sem_ids_to_tokens(dict(zip(self.id2item[1:], codes)))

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
