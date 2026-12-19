from logging import getLogger
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config,GPT2Model

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

# 使用 HuggingFace GPT2Model 作为历史序列编码器的 SASRec 变体.



from dataclasses import dataclass
from transformers.utils import ModelOutput
@dataclass
class CustomGPT2BlockOutput(ModelOutput):
    """
    GPT2 编码器与推荐头共用的输出容器.

    字段形状约定:
        loss: torch.FloatTensor 标量.
        last_hidden_state: torch.FloatTensor, [B, L, D].
        attn_probs: 预留字段, 当前 GPT2Model 路径默认不写入.
        final_states: torch.FloatTensor, [B, L, D].
        loss_ce: 预留字段.
        loss_uniformity: 预留字段.
    """
    loss : Optional[torch.FloatTensor] =None
    last_hidden_state :Optional[torch.FloatTensor]   =None
    attn_probs :Optional[torch.FloatTensor] =None
    final_states :Optional[torch.FloatTensor] =None
    loss_ce :Optional[torch.FloatTensor] =None
    loss_uniformity :Optional[torch.FloatTensor] =None


class SASRec_GPT2(AbstractModel):
    """
    使用 HuggingFace GPT2Model 编码历史序列, 并在 batch 内执行 InfoNCE 的 SASRec 变体.

    训练时:
        - 用 batch 中所有有效监督位置的隐藏状态作为 query.
        - 用同一批监督标签对应的 item embedding 作为候选集.
        - 构造 N x N 的 batch 内分类目标.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(SASRec_GPT2, self).__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.log(f"SASRec_GPT2 init")
        self.config = config

        gpt2config = GPT2Config(
            vocab_size = tokenizer.vocab_size,
            n_positions = tokenizer.max_history_sequence_len,
            n_embd = config["n_embd"],
            n_layer = config["n_layer"],
            n_head =config["n_head"],
            n_inner = config["n_inner"],
            activation_function = config["activation_function"],
            resid_pdrop=config["resid_pdrop"],
            embd_pdrop=config["embd_pdrop"],
            attn_pdrop=config["attn_pdrop"],
            layer_norm_epsilon=config["layer_norm_epsilon"],
            initializer_range=config["initializer_range"],
            pad_token_id=tokenizer.pad_token,
            eos_token_id=tokenizer.eos_token
        )

        self.gpt2 = GPT2Model(gpt2config)

        self.temperature = config["temperature"]

        self.loss_fct = torch.nn.CrossEntropyLoss(
            ignore_index=tokenizer.ignored_label
        )


    @property
    def n_parameters(self) -> str:
        # 1. 统计总参数量.
        total_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        # 2. 统计 embedding 参数量.
        emb_params = sum(
            p.numel() for p in self.gpt2.wte.parameters() if p.requires_grad
        )

        # 3. 统计非 embedding 参数量.
        non_emb_params = total_params - emb_params

        # 4. 返回格式化摘要字符串.
        max_width = len(str(total_params))
        summary = (
            f'#Embedding parameters:     {emb_params:>{max_width}}\n'
            f'#Non-embedding parameters: {non_emb_params:>{max_width}}\n'
            f'#Total trainable parameters:{total_params:>{max_width}}\n'
        )
        return summary

    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)

    def forward(self, batch: dict, return_loss=True) -> CustomGPT2BlockOutput:
        """
        调用 GPT2 编码历史序列, 并在需要时计算 batch 内 InfoNCE 损失.

        参数:
            batch: dict.
                input_ids: torch.LongTensor, [B, L].
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
                labels: torch.LongTensor, [B, L]. 无效位置为 -100.
                seq_lens: torch.LongTensor, [B].
            return_loss: bool. 为 False 时仅返回隐藏状态.

        返回:
            CustomGPT2BlockOutput.
                final_states: torch.FloatTensor, [B, L, D].
                loss: torch.FloatTensor 标量, 仅在 return_loss=True 时写入.
        """

        input_embs = self.gpt2.wte(batch['input_ids']) # [B, L, D]
        outputs = self.gpt2(
            inputs_embeds = input_embs,
            attention_mask = batch['attention_mask']
        ) # last_hidden_state: [B, L, D]
        final_states = outputs.last_hidden_state 
        outputs.final_states = final_states # [B, L, D]

        if return_loss:
            assert 'labels' in batch, "The batch must contain the labels."

            # 仅保留 batch 内有效监督位置.
            label_mask = batch['labels'].view(-1) != -100 # [B * L]
            selected_states = final_states.view(-1, self.config["n_embd"])[label_mask] # [N, D]
            selected_states = F.normalize(selected_states, dim=-1)
            batch_items_embs = self.gpt2.wte(batch['labels'].view(-1)[label_mask]) # [N, D]
            batch_items_embs = F.normalize(batch_items_embs, dim=-1)

            item_logits = torch.matmul(
                selected_states, # [N, D]
                batch_items_embs.T # [D, N]
            )/self.temperature # [N, N]

            # 第 i 个 query 的正样本在第 i 列.
            pos_indices = torch.arange(batch['labels'].view(-1)[label_mask].shape[0], device=self.config['device'])

            loss = self.loss_fct(item_logits, pos_indices)
            outputs.loss = loss
        return outputs

    def generate(self, batch, n_return_sequences=1):
        """
        基于最后一个有效历史位置的隐藏状态检索 top-k item.

        返回:
            torch.LongTensor, [B, K]. K = n_return_sequences.
        """
        outputs = self.forward(batch, return_loss=False)

        final_states = outputs.final_states # [B, L, D]
        states = final_states.gather(
            dim=1,
            index=(batch['seq_lens']-1).view(-1,1,1).expand(-1,1,self.config['n_embd'])
        ).squeeze(1) # [B, D]
        states = F.normalize(states, dim=-1)

        # 词表末尾额外保留 eos_token, 推理候选集只取真实 item 空间 [1, n_items - 1].
        item_embs = self.gpt2.wte.weight[1:-1] # [n_items - 1, D]
        item_embs = F.normalize(item_embs, dim=-1)

        item_logits = torch.matmul(
            states, # [B, D]
            item_embs.T # [D, n_items - 1]
        ) # [B, n_items - 1]
        preds = item_logits.topk(n_return_sequences, dim=-1).indices+1
        return preds # [B, n_return_sequences]
