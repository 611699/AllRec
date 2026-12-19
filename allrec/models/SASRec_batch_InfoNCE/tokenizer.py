# ------------------- 导入标准库 -------------------
from concurrent.futures import ThreadPoolExecutor, as_completed  # 用于并发任务处理
import os                      # 用于文件路径拼接,目录创建,环境变量读取等操作
import json                    # 用于解析和生成 JSON 格式数据
import requests                # 用于发送 HTTP 请求
from logging import getLogger  # 用于获取一个 logger 对象,打印日志(训练过程中的信息,警告,错误等)

# ------------------ 导入第三方库 ------------------
import numpy as np             # 用于数值计算,尤其是矩阵和数组操作
from sklearn.decomposition import NMF  # 用于非负矩阵分解
import torch                   # 用于深度学习训练和张量计算
from tqdm import tqdm          # 用于显示进度条

# ------------------ 项目内部模块导入 ------------------
from allrec.utils import log   # 工具模块中的日志函数
from allrec.dataset import AbstractDataset  # 自定义数据集抽象类
from allrec.tokenizer import AbstractTokenizer  # 自定义 tokenizer 抽象类


class SASRec_batch_InfoNCE_Tokenizer(AbstractTokenizer):
    """
    SASRec_batch_InfoNCE 的 tokenizer.

    该模型直接复用 AbstractTokenizer 中的通用序列 tokenization 逻辑:
        - `tokenize_datasets`
        - `compression_tokenize_function`
        - `slide_window_tokenize_function`

    当前子类主要负责补充模型特定字段, 并保留可扩展的 `_init_tokenizer` 钩子.
    """
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(SASRec_batch_InfoNCE_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

        self._init_tokenizer(dataset)

        self.ignored_label = -100

    @property
    def max_history_sequence_len(self):
        """
        返回该模型支持的最大历史长度 L.
        """
        return self.config["max_item_seq_len"]

    @property
    def padding_token(self):
        """
        返回 padding token id.
        当前项目统一约定 [PAD] = 0.
        """
        return 0




    def _init_tokenizer(self, dataset: AbstractDataset):
        """
        预留的初始化钩子.

        当前 SASRec_batch_InfoNCE 直接使用 item id 序列建模, 不额外引入词表, 码本或模态特征.
        下方保留的注释代码是历史实验草稿, 不参与当前实现.
        """
        import numpy as np
        from sklearn.decomposition import PCA
        # emb_dir = os.path.join(dataset.cache_dir, "processed")
        # 编码图像和文本特征 类型为numpy.ndarray
        # img_embs = self._encode_img_embs(dataset, emb_dir)
        # text_embs = self._encode_text_embs(dataset, emb_dir)
        # text_embs = text_embs / (np.linalg.norm(text_embs, axis=1,keepdims=True)+1e-12)
        # img_embs = img_embs / (np.linalg.norm(img_embs, axis=1,keepdims=True)+1e-12)

        # self.text_similarity_matrix, self.image_similarity_matrix = self._compute_similarity_matrix(text_embs, img_embs, emb_dir)
