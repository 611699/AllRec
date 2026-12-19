"""RecJPQ 本地保留原有的 SASRec 注意力块，避免跨模型导入。"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import ModelOutput


class CustomGPT2Block(nn.Module):
    """
    单层 GPT2 风格的因果自注意力块.

    记号约定:
        B: batch_size.
        L: 当前 batch 的序列长度, 对应 tokenizer 产出的历史序列长度.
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

        # 2. 自注意力中的 Q, K, V 投影与输出投影.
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

        # 5. 块末尾的额外 LayerNorm. 这不是标准 GPT2 block 的必选结构, 这里保留以匹配当前实现.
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
        将隐藏状态从 [B, L, D] 重排为多头表示 [B, H, L, Dh].

        参数:
            x: torch.FloatTensor, [B, L, D].

        返回:
            torch.FloatTensor, [B, H, L, Dh].
        """
        B, L, D = x.size()
        # 先 reshape 成 [B, L, H, Dh], 再交换到 [B, H, L, Dh].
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
        # transpose 后使用 contiguous, 避免 view 时跨步不连续.
        return x.transpose(1, 2).contiguous().view(B, L, nH*D)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        计算带因果约束和 padding 约束的缩放点积注意力.

        参数:
            q: torch.FloatTensor, [B, H, L, Dh].
            k: torch.FloatTensor, [B, H, L, Dh].
            v: torch.FloatTensor, [B, H, L, Dh].
            attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L]. 1 表示有效位置, 0 表示 padding.

        返回:
            tuple:
                out: torch.FloatTensor, [B, H, L, Dh]. 多头注意力聚合结果, 尚未 merge heads.
                attn_probs: torch.FloatTensor, [B, H, L, L]. softmax 后的注意力概率.
        """
        B, nH, L, D = q.size()
        # 1. 缩放点积注意力分数, 形状为 [B, H, L, L].
        attn_scores = torch.matmul(
            q, k.transpose(-1, -2))/math.sqrt(self.head_dim)
        # 2. 构造因果 mask. 仅允许位置 i 关注到 <= i 的历史位置.
        if not hasattr(self, "causal_mask"):
            mask = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool)).unsqueeze(
                0).unsqueeze(0)  # [1, 1, L, L]
            self.register_buffer("causal_mask", mask)
        # 3. 构造 padding mask. 无效位置不会被任何 query 看到.
        padding_mask = attention_mask.bool().unsqueeze(1).unsqueeze(
            2).expand(-1, nH, L, -1)  # [B, H, L, L]
        # 4. 同时满足因果约束和 padding 约束的位置才可见.
        combined_mask = self.causal_mask & padding_mask  # [B, H, L, L]
        # 5. 不可见位置填充为 -inf, 使其 softmax 后概率为 0.
        attn_scores = attn_scores.masked_fill(
            ~combined_mask, float("-inf"))  # [B, H, L, L]
        # 6. 对最后一个维度做 softmax, 再施加 attention dropout.
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, H, L, L]
        attn_probs = self.attn_dropout(attn_probs)  # [B, H, L, L]
        # 7. 用注意力概率对 V 做加权求和.
        out = torch.matmul(attn_probs, v)  # [B, H, L, Dh]
        return out, attn_probs

    def forward(self, q_input: torch.Tensor, k_input: torch.Tensor, v_input: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        执行单层 GPT2 风格 block.

        参数:
            q_input: torch.FloatTensor, [B, L, D].
            k_input: torch.FloatTensor, [B, L, D].
            v_input: torch.FloatTensor, [B, L, D].
            attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L]. 1 表示有效 token, 0 表示 padding.

        返回:
            CustomGPT2BlockOutput.
                last_hidden_state: torch.FloatTensor, [B, L, D].
                attn_probs: torch.FloatTensor, [B, H, L, L].
        """
        # 1. 第一段残差分支. 以 q_input 作为 block 主分支的残差输入.
        residual = q_input  # [B, L, D]
        q_norm = self.ln_1(q_input)  # [B, L, D]
        k_norm = self.ln_1(k_input)  # [B, L, D]
        v_norm = self.ln_1(v_input)  # [B, L, D]

        # 2. 线性投影后拆成多头表示.
        q = self._split_heads(self.c_attn_q(q_norm))
        k = self._split_heads(self.c_attn_k(k_norm))
        v = self._split_heads(self.c_attn_v(v_norm))

        # 3. 自注意力输出仍处于多头空间 [B, H, L, Dh].
        attn_output, attn_probs = self._attention(q, k, v, attention_mask)

        # 4. 合并多头, 再经过输出投影和残差 dropout.
        attn_output = self._merge_heads(
            attn_output)            # [B, L, D]
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(
            attn_output)           # [B, L, D]

        # 5. Attention 残差连接.
        x = residual + attn_output

        # 6. 第二段残差分支, 先归一化再过 MLP.
        residual = x  # [B, L, D]
        x = self.ln_2(x)
        # 维度流: [B, L, D] -> [B, L, n_inner] -> [B, L, D].
        x = self.mlp(x)

        # 7. MLP 残差连接.
        x = residual + x

        # 8. 块输出的最终归一化.
        x = self.ln_f(x)
        outputs = CustomGPT2BlockOutput(
            last_hidden_state=x,
            attn_probs=attn_probs,
        )
        return outputs


@dataclass
class CustomGPT2BlockOutput(ModelOutput):
    """
    自定义 block 与推荐模型共用的输出容器.

    字段形状约定:
        loss: torch.FloatTensor 标量, 仅在模型计算训练损失时写入.
        last_hidden_state: torch.FloatTensor, [B, L, D].
        attn_probs: torch.FloatTensor, [B, H, L, L].
        final_states: torch.FloatTensor, [B, L, D]. 当前模型中与 last_hidden_state 相同.
        loss_ce: torch.FloatTensor 标量或 None.
        loss_uniformity: torch.FloatTensor 标量或 None.
    """
    loss : Optional[torch.FloatTensor] =None
    last_hidden_state :Optional[torch.FloatTensor]   =None
    attn_probs :Optional[torch.FloatTensor] =None
    final_states :Optional[torch.FloatTensor] =None
    loss_ce :Optional[torch.FloatTensor] =None
    loss_uniformity :Optional[torch.FloatTensor] =None
