"""从 TIGER 复制的生成约束与输出结构。"""

from dataclasses import dataclass
from typing import Callable, List

import torch
from transformers import LogitsProcessor


@dataclass
class Output:
    loss: torch.Tensor
    logits: torch.Tensor


class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        n_codebooks: int,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int =30,
        codebook_size: int = 256,
    ):
        """
        初始化 ConstrainedLogitsProcessor 类.

        参数:
            n_codebooks (int): 生成目标 item 时需要解码的语义 token 位数.
            prefix_allowed_tokens_fn (Callable): 函数,用于根据输入 ID 返回允许的 token 列表.
            num_beams (int): 用于 beam search 的 beam 数量.
            codebook_size (int, optional): 每个代码本的大小,默认为 256.
        """
        self.n_codebooks = n_codebooks  # 代码本的数量
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn  # 前缀允许的 tokens 函数
        self._num_beams = num_beams  # beam search 的 beam 数量
        self.codebook_size = codebook_size  # 代码本的大小
        self.prefix_length = 1  # 默认的前缀长度

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        处理 logits 以应用约束.

        参数:
            input_ids (torch.LongTensor): 输入的 token ID 张量,形状为 (batch_size, sequence_length).
            scores (torch.FloatTensor): 模型当前步的预测分数(logits),形状为 (batch_size, vocab_size).

        返回:
            torch.FloatTensor: 经过处理后的预测分数,形状为 (batch_size, vocab_size).
        """
        B, L = input_ids.shape  # 获取批大小 B 和序列长度 L
        scores = torch.nn.functional.log_softmax(scores, dim=-1)  # 对 logits 应用 log softmax 转换
        mask = torch.full_like(scores, -1000000)  # 创建一个与 scores 相同形状的 mask,初始化为 -1000000

        # 根据代码本数量和当前序列长度来更新 mask
        if L < self.n_codebooks:
            # 如果序列长度小于代码本数量,则允许相应位置的 token
            mask[:, self.codebook_size * (L - 1)+1:self.codebook_size * L+1] = 0
        else:
            # 如果序列长度大于或等于代码本数量,则允许序列末尾的 token
            mask[:, self.codebook_size * (L - 1)+1:] = 0

        # 如果序列长度大于前缀长度,则根据前缀限制允许的 tokens
        if L > self.prefix_length:
            prefix_allowed_tokens = self._prefix_allowed_tokens_fn(input_ids[:, self.prefix_length:])

            mask[~prefix_allowed_tokens] = -1000000  # 对不允许的 tokens 应用 -1000000

        # 将 mask 应用到 scores 上,从而阻止不合法的 tokens 被选择
        scores = scores + mask
        return scores  # 返回调整后的分数
