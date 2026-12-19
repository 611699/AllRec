from logging import getLogger
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

# 轻量化 GPT2 风格 block. Q, K, V 由外部显式传入, 其余结构保持因果自注意力 + MLP 的标准形式.


class CustomGPT2Block(nn.Module):
    """
    单层 GPT2 风格的因果自注意力块.

    记号约定:
        B: batch_size.
        L: 序列长度.
        D: 隐层维度, 即 config["n_embd"].
        H: 注意力头数, 即 config["n_head"].
        Dh: 单头维度, 即 D / H.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.hidden_size = config["n_embd"]
        self.num_heads = config["n_head"]
        self.head_dim = self.hidden_size//self.num_heads
        assert self.head_dim * \
            self.num_heads == self.hidden_size, "hidden_size must be divisible by num_heads"

        # 1. Attention 前的归一化.
        self.ln_1 = nn.LayerNorm(
            self.hidden_size, eps=config["layer_norm_epsilon"], elementwise_affine=True)

        # 2. Q, K, V 投影与输出投影.
        self.c_attn_q = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_attn_k = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_attn_v = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.attn_dropout = nn.Dropout(config["attn_pdrop"], inplace=False)
        self.resid_dropout = nn.Dropout(config["resid_pdrop"], inplace=False)

        # 3. MLP 前的第二层归一化.
        self.ln_2 = nn.LayerNorm(
            self.hidden_size, eps=config["layer_norm_epsilon"], elementwise_affine=True)

        # 4. 前馈网络. 形状流为 [B, L, D] -> [B, L, n_inner] -> [B, L, D].
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, config["n_inner"]),
            nn.GELU(),
            nn.Linear(config["n_inner"], self.hidden_size),
            nn.Dropout(config["resid_pdrop"], inplace=False)
        )

        # 5. 块尾部的额外 LayerNorm. 当前实现保留该结构.
        self.ln_f = nn.LayerNorm(
            self.hidden_size, eps=config["layer_norm_epsilon"], elementwise_affine=True)

        # 6. 线性层参数初始化遵循 GPT2 常见设置.
        for module in [self.c_attn_q, self.c_attn_k, self.c_attn_v, self.c_proj, self.mlp[0], self.mlp[2]]:
            nn.init.normal_(module.weight, mean=0.0,
                            std=config["initializer_range"])
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将隐藏状态从 [B, L, D] 重排为 [B, H, L, Dh].

        参数:
            x: torch.FloatTensor, [B, L, D].

        返回:
            torch.FloatTensor, [B, H, L, Dh].
        """
        B, L, D = x.size()
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将多头表示从 [B, H, L, Dh] 合并回 [B, L, D].

        参数:
            x: torch.FloatTensor, [B, H, L, Dh].

        返回:
            torch.FloatTensor, [B, L, D].
        """
        B, nH, L, D = x.size()
        return x.transpose(1, 2).contiguous().view(B, L, nH*D)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        计算带因果约束和 padding 约束的缩放点积注意力.

        参数:
            q: torch.FloatTensor, [B, H, L, Dh].
            k: torch.FloatTensor, [B, H, L, Dh].
            v: torch.FloatTensor, [B, H, L, Dh].
            attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].

        返回:
            tuple:
                out: torch.FloatTensor, [B, H, L, Dh].
                attn_probs: torch.FloatTensor, [B, H, L, L].
        """
        B, nH, L, D = q.size()
        # 1. 缩放点积注意力分数 [B, H, L, L].
        attn_scores = torch.matmul(
            q, k.transpose(-1, -2))/math.sqrt(self.head_dim)
        # 2. 构造因果 mask, 仅允许当前位置看到历史位置.
        if not hasattr(self, "causal_mask"):
            mask = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool)).unsqueeze(
                0).unsqueeze(0)  # [1, 1, L, L]
            self.register_buffer("causal_mask", mask)
        # 3. 构造 padding mask.
        padding_mask = attention_mask.bool().unsqueeze(1).unsqueeze(
            2).expand(-1, nH, L, -1)  # [B, H, L, L]
        # 4. 同时满足因果约束和有效位约束的位置才可见.
        combined_mask = self.causal_mask & padding_mask  # [B, H, L, L]
        # 5. 不可见位置填充为 -inf.
        attn_scores = attn_scores.masked_fill(
            ~combined_mask, float("-inf"))  # [B, H, L, L]
        # 6. softmax 后再施加 attention dropout.
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, H, L, L]
        attn_probs = self.attn_dropout(attn_probs)  # [B, H, L, L]
        # 7. 用注意力概率对 V 加权求和.
        out = torch.matmul(attn_probs, v)  # [B, H, L, Dh]
        return out, attn_probs

    def forward(self, q_input: torch.Tensor, k_input: torch.Tensor, v_input: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        执行单层 GPT2 风格 block.

        参数:
            q_input: torch.FloatTensor, [B, L, D].
            k_input: torch.FloatTensor, [B, L, D].
            v_input: torch.FloatTensor, [B, L, D].
            attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].

        返回:
            CustomGPT2BlockOutput.
                last_hidden_state: torch.FloatTensor, [B, L, D].
                attn_probs: torch.FloatTensor, [B, H, L, L].
        """
        # 1. 第一段残差分支.
        residual = q_input  # [B, L, D]
        q_norm = self.ln_1(q_input)  # [B, L, D]
        k_norm = self.ln_1(k_input)  # [B, L, D]
        v_norm = self.ln_1(v_input)  # [B, L, D]

        # 2. Q, K, V 线性投影并拆成多头形式.
        q = self._split_heads(self.c_attn_q(q_norm))
        k = self._split_heads(self.c_attn_k(k_norm))
        v = self._split_heads(self.c_attn_v(v_norm))

        # 3. 自注意力输出仍处于多头空间 [B, H, L, Dh].
        attn_output, attn_probs = self._attention(q, k, v, attention_mask)

        # 4. 合并多头并经过输出投影.
        attn_output = self._merge_heads(
            attn_output)            # [B, L, D]
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(
            attn_output)           # [B, L, D]

        # 5. Attention 残差连接.
        x = residual + attn_output

        # 6. 第二段残差分支.
        residual = x  # [B, L, D]
        x = self.ln_2(x)
        x = self.mlp(x)

        # 7. MLP 残差连接.
        x = residual + x

        # 8. 块输出归一化.
        x = self.ln_f(x)
        outputs = CustomGPT2BlockOutput(
            last_hidden_state=x,
            attn_probs=attn_probs,
        )
        return outputs

from dataclasses import dataclass
from transformers.utils import ModelOutput
@dataclass
class CustomGPT2BlockOutput(ModelOutput):
    """
    自定义 block 与推荐模型共用的输出容器.

    字段形状约定:
        loss: torch.FloatTensor 标量.
        last_hidden_state: torch.FloatTensor, [B, L, D].
        attn_probs: torch.FloatTensor, [B, H, L, L].
        final_states: torch.FloatTensor, [B, L, D].
    """
    loss : Optional[torch.FloatTensor] =None
    last_hidden_state :Optional[torch.FloatTensor]   =None
    attn_probs :Optional[torch.FloatTensor] =None
    final_states :Optional[torch.FloatTensor] =None


class SASRec_batch_InfoNCE(AbstractModel):
    """
    使用因果自注意力编码历史序列, 并在 batch 内构造正样本对比目标的 SASRec 变体.

    训练时:
        - 仅保留 labels != -100 的有效监督位置, 得到 N 个监督样本.
        - 用这 N 个位置的隐藏状态与对应 N 个正样本 item embedding 做 N x N 的 batch 内 InfoNCE 分类.

    记号:
        B: batch_size.
        L: 历史序列长度.
        D: 隐层维度, 即 config["n_embd"].
        N: 当前 batch 中有效监督位置数.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(SASRec_batch_InfoNCE, self).__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.log(f"SASRec_batch_InfoNCE init")
        self.config = config

        # item id 0 对应 [PAD], 有效 item id 从 1 开始.
        self.item_embs = nn.Embedding(dataset.n_items, config["n_embd"]).to(self.config['device'])
        self.position_embs = nn.Embedding(tokenizer.max_history_sequence_len, config["n_embd"]).to(self.config['device'])
        nn.init.normal_(self.item_embs.weight, mean=0.0, std=config["initializer_range"])
        nn.init.normal_(self.position_embs.weight, mean=0.0, std=config["initializer_range"])

        self.embd_dropout = nn.Dropout(config["embd_pdrop"], inplace=False)
        gpt2blockconfig = {
            "n_embd": config["n_embd"],
            "n_head": config["n_head"],
            "n_inner": config["n_inner"],
            "activation_function": config["activation_function"],
            "resid_pdrop": config["resid_pdrop"],
            "attn_pdrop": config["attn_pdrop"],
            "layer_norm_epsilon": config["layer_norm_epsilon"],
            "initializer_range": config["initializer_range"]
        }

        self.GPT2Block = CustomGPT2Block(gpt2blockconfig)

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
            p.numel() for p in self.item_embs.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embs.parameters() if p.requires_grad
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
        编码历史序列, 并在需要时计算 batch 内 InfoNCE 损失.

        参数:
            batch: dict.
                input_ids: torch.LongTensor, [B, L].
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
                labels: torch.LongTensor, [B, L]. 有效位置是目标 item id, 无效位置为 -100.
                seq_lens: torch.LongTensor, [B].
            return_loss: bool. 为 False 时只返回隐藏状态.

        返回:
            CustomGPT2BlockOutput.
                final_states: torch.FloatTensor, [B, L, D].
                loss: torch.FloatTensor 标量, 仅在 return_loss=True 时写入.
        """

        input_embs = self.item_embs(batch['input_ids']) # [B, L, D]

        position_embs = self.position_embs(torch.arange(batch['input_ids'].shape[1],device=self.config['device'])) # [L, D]
        input_embs = input_embs + position_embs.unsqueeze(0).expand(batch['input_ids'].shape[0],-1,-1) # [B, L, D]
        input_embs = self.embd_dropout(input_embs)

        outputs = self.GPT2Block(
            q_input=input_embs,
            k_input=input_embs,
            v_input=input_embs,
            attention_mask=batch['attention_mask'] # [B, L]
        )  # last_hidden_state: [B, L, D]

        final_states = outputs.last_hidden_state 
        outputs.final_states = final_states # [B, L, D]

        if return_loss:
            assert 'labels' in batch, "The batch must contain the labels."

            # label_mask 长度为 B * L, 用于筛出当前 batch 中有效监督位置.
            label_mask = batch['labels'].view(-1) != -100 # [B * L]
            selected_states = final_states.view(-1, self.config["n_embd"])[label_mask] # [N, D]
            selected_states = F.normalize(selected_states, dim=-1)
            # 对应正样本 item embedding 仅从当前 batch 的监督标签中采样.
            batch_items_embs = self.item_embs.weight[batch['labels'].view(-1)[label_mask]] # [N, D]
            batch_items_embs = F.normalize(batch_items_embs, dim=-1)

            item_logits = torch.matmul(
                selected_states, # [N, D]
                batch_items_embs.T # [D, N]
            )/self.temperature # [N, N]

            # 第 i 个位置的正样本位于第 i 列.
            pos_indices = torch.arange(batch['labels'].view(-1)[label_mask].shape[0], device=self.config['device'])

            loss = self.loss_fct(item_logits, pos_indices)
            outputs.loss = loss
        return outputs

    def generate(self, batch, n_return_sequences=1):
        """
        基于最后一个有效历史位置的隐藏状态, 生成 top-k 推荐结果.

        参数:
            batch: dict. 至少包含 `input_ids`, `attention_mask`, `seq_lens`.
            n_return_sequences: 返回的 top-k 个 item 数量.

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

        item_embs = self.item_embs.weight[1:] # [n_items - 1, D]
        item_embs = F.normalize(item_embs, dim=-1)

        item_logits = torch.matmul(
            states, # [B, D]
            item_embs.T # [D, n_items - 1]
        ) # [B, n_items - 1]
        preds = item_logits.topk(n_return_sequences, dim=-1).indices+1
        return preds # [B, n_return_sequences]
