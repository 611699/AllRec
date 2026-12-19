# 本文件来自 MiniOneRec 的约束解码实现:
# 根据 prefix cache 限制 LLM 下一 token，只允许生成合法 SID 前缀。
from transformers.generation import LogitsProcessor
from transformers import AutoTokenizer
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union
import math
import numpy as np
import torch
import warnings

from transformers.utils import add_start_docstrings

LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. [What are input IDs?](../glossary#input-ids)
        scores (`torch.FloatTensor` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head. These can be logits for each vocabulary when not using beam
            search or log softmax for each vocabulary token when using beam search

    Return:
        `torch.FloatTensor` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.

"""

class ConstrainedLogitsProcessor(LogitsProcessor):
    # 方法说明：在 generate 每一步把非法 SID token 的 logit 置为 -inf，只保留 trie 允许的下一 token。

    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        base_model: str = None,
        eos_token_id: int = None,
        prompt_length: Optional[int] = None,
        prompt_lengths: Optional[Iterable[int]] = None,
    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.count=0
        self.base_model = base_model or ""
        self.eos_token_id = eos_token_id
        self.prompt_length = prompt_length
        self.prompt_lengths = list(prompt_lengths) if prompt_lengths is not None else None
        # prompt_length 是所有样本共享的 prompt token 长度；
        # prompt_lengths 可为每个 batch 样本提供不同 prompt 长度，二者至少需要一个。
        if self.prompt_length is None and self.prompt_lengths is None:
            raise ValueError("ConstrainedLogitsProcessor requires prompt_length or prompt_lengths.")

    def _get_completion_prefix(self, batch_id: int, sent: torch.LongTensor) -> List[int]:
        # 方法说明：从完整序列 sent 中切出 prompt 之后已经生成的 completion token 前缀。
        if self.prompt_lengths is not None:
            prompt_length = int(self.prompt_lengths[batch_id])
        else:
            prompt_length = int(self.prompt_length)
        if prompt_length < 0:
            prompt_length = 0
        if prompt_length > sent.shape[-1]:
            prompt_length = sent.shape[-1]
        return sent[prompt_length:].tolist()

    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # input_ids 形状 [batch_size*num_beams, seq_len]，scores 形状 [batch_size*num_beams, vocab_size]。
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, float('-inf'))

        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            # reshape 后 beam_sent 形状 [num_beams, seq_len]；
            # 外层 batch_id 是原始样本编号，内层 beam_id 是该样本的第几个 beam。
            for beam_id, sent in enumerate(beam_sent):
                hash_key = self._get_completion_prefix(batch_id, sent)
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, hash_key)
                # hash_key 是已经生成的 completion token id list；
                # prefix_allowed_tokens 是 trie 查出的下一 token 候选 id 列表。

                if len(prefix_allowed_tokens) == 0:
                    # 无合法后继时强制 EOS 结束该 beam，避免继续生成非法 SID。
                    if self.eos_token_id is not None:
                        mask[batch_id * self._num_beams + beam_id, self.eos_token_id] = 0
                    continue

                mask[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

        self.count += 1

        scores = scores + mask
        # mask 中合法 token 位置为 0，非法位置为 -inf；加到 log_softmax 后，非法 token 概率变为 0。
        return scores
