import torch.nn as nn

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer

from logging import getLogger
class AbstractModel(nn.Module):   # 推荐模型公共抽象层.
    """
    项目内所有推荐模型的统一基类.

    约定:
        batch 通常是一个 dict, 至少可能包含:
        - input_ids: torch.LongTensor, [B, L].
        - attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
        - labels: torch.LongTensor, [B, L] 或 [B, 1] 或 [B].
        - seq_lens: torch.LongTensor, [B].
    """
    def __init__(
        self,
        config: dict,             # 配置字典, 包含训练与模型超参数.
        dataset: AbstractDataset,  # 数据集对象, 提供用户, 物品和交互序列.
        tokenizer: AbstractTokenizer,  # tokenizer, 负责把交互序列转成模型输入.
    ):
        super(AbstractModel, self).__init__()  # 初始化 nn.Module 基类.
        # 保存子类普遍需要访问的三类上下文对象.
        self.config = config
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.logger = getLogger()

    @property
    def n_parameters(self):
        """
        返回模型中可训练参数量的摘要字符串.

        返回:
            str: 参数量统计结果.
        """
        total_params = sum(p.numel()
                           for p in self.parameters() if p.requires_grad)
        return f'Total number of trainable parameters: {total_params}'

    def calculate_loss(self, batch):
        """
        抽象接口. 计算给定 batch 的训练损失.

        子类可实现为交叉熵, BPR, InfoNCE 或其他目标.
        """
        raise NotImplementedError('calculate_loss method must be implemented.')

    def generate(self, batch, n_return_sequences=1):
        """
        抽象接口. 根据输入序列生成 top-k 推荐结果.

        参数:
            batch: 模型输入 batch.
            n_return_sequences: 每个样本返回的候选 item 数量 K.
        """
        raise NotImplementedError('predict method must be implemented.')

    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)
