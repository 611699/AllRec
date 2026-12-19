"""CARD 协同阶段仅支持 AmazonReviews2014，使用 SASRec 原有的公共序列切分。"""

from logging import getLogger

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer


class SASRec_allitem_InfoNCE_Tokenizer(AbstractTokenizer):
    def __init__(self, config: dict, dataset: AbstractDataset):
        super(SASRec_allitem_InfoNCE_Tokenizer, self).__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        self.logger = getLogger()

        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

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
