"""从 DuoRec 复制的 Transformer 编码器及其子层。"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    DuoRec 使用的多头自注意力模块.

    记号约定:
        B: batch_size.
        L: 序列长度.
        H: hidden_size.
        Nh: 注意力头数.
        Dh: 单头维度, 即 H / Nh.
    """
    def __init__(self, n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps):
        super().__init__()

        # hidden_size 必须能被 n_heads 整除, 才能均分到每个 attention head.
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"The hidden size ({hidden_size}) is not a multiple of the number of attention heads ({n_heads})"
            )
        # 注意力头数 Nh, 单头维度 Dh, 以及合并后的总维度 H.
        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # 三个线性层把输入 hidden state 投影成 Q, K, V.
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        # attention 概率上的 dropout.
        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        # 多头拼接后的输出投影.
        self.dense = nn.Linear(hidden_size, hidden_size)

        # 残差连接后的归一化.
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

        # 输出 dropout.
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        """
        将隐藏状态从 [B, L, H] 重排为 [B, Nh, L, Dh].
        """

        # 先拆出 head 维, 再把 head 维提前.
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)

        x = x.view(*new_x_shape)

        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        """
        参数:
            input_tensor: torch.FloatTensor, [B, L, H].
            attention_mask: torch.FloatTensor, [B, 1, L, L] 或兼容广播到该形状的 mask.

        返回:
            torch.FloatTensor, [B, L, H].
        """

        # 1. 线性映射得到 Q, K, V.
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        # 2. 拆成多头形式 [B, Nh, L, Dh].
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # 3. 计算缩放点积注意力分数 [B, Nh, L, L].
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        # 缩放, 防止点积过大导致 softmax 梯度不稳定.
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        # 4. 加上 mask. 被屏蔽位置会变成很大的负数.
        attention_scores = attention_scores + attention_mask

        # 5. 在最后一维做 softmax, 得到注意力概率.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)

        # 对注意力概率做 dropout.
        attention_probs = self.attn_dropout(attention_probs)

        # 6. 用 attention_probs 对 V 加权求和.
        context_layer = torch.matmul(attention_probs, value_layer)

        # 7. 把多头结果重新拼回 [B, L, H].
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()

        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        # 8. 输出投影 + dropout.
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)

        # 9. 残差连接 + LayerNorm.
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class FeedForward(nn.Module):
    """
    Transformer block 中的前馈网络.

    形状流:
        [B, L, hidden_size] -> [B, L, inner_size] -> [B, L, hidden_size].
    """
    def __init__(self, hidden_size, inner_size, hidden_dropout_prob, hidden_act, layer_norm_eps):
        super().__init__()

        # 第一层全连接, 最后一维从 hidden_size 映射到 inner_size.
        self.dense_1 = nn.Linear(hidden_size, inner_size)

        # 根据配置字符串选择激活函数.
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        # 第二层全连接, 最后一维从 inner_size 映射回 hidden_size.
        self.dense_2 = nn.Linear(inner_size, hidden_size)

        # LayerNorm 和 dropout 都不改变张量形状.
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        # 根据字符串返回对应的激活函数实现.
        ACT2FN = {
            "gelu": self.gelu,     # Gaussian Error Linear Unit
            "relu": F.relu,        # ReLU
            "swish": self.swish,   # Swish = x * sigmoid(x)
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):
        # GELU 的常见实现. 输入输出形状保持不变.
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        # Swish 激活函数. 输入输出形状保持不变.
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        """
        参数:
            input_tensor: torch.FloatTensor, [B, L, hidden_size].

        返回:
            torch.FloatTensor, [B, L, hidden_size].
        """

        # 1. 升维到 inner_size.
        hidden_states = self.dense_1(input_tensor)

        # 2. 激活函数.
        hidden_states = self.intermediate_act_fn(hidden_states)

        # 3. 降维回 hidden_size.
        hidden_states = self.dense_2(hidden_states)

        # 4. dropout.
        hidden_states = self.dropout(hidden_states)

        # 5. 残差连接 + LayerNorm.
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class TransformerLayer(nn.Module):
    """
    由一层多头自注意力和一层前馈网络组成的 Transformer block.
    """
    def __init__(
        self,
        n_heads,
        hidden_size,
        intermediate_size,
        hidden_dropout_prob,
        attn_dropout_prob,
        hidden_act,
        layer_norm_eps,
    ):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(
            n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
        )
        self.feed_forward = FeedForward(
            hidden_size, intermediate_size, hidden_dropout_prob, hidden_act, layer_norm_eps
        )

    def forward(self, hidden_states, attention_mask):
        """
        参数:
            hidden_states: torch.FloatTensor, [B, L, H].
            attention_mask: torch.FloatTensor, [B, 1, L, L] 或可广播到该形状.

        返回:
            torch.FloatTensor, [B, L, H].
        """
        attention_output = self.multi_head_attention(hidden_states, attention_mask)
        feedforward_output = self.feed_forward(attention_output)
        return feedforward_output


class TransformerEncoder(nn.Module):
    """
    堆叠多层 TransformerLayer 的编码器.
    """
    def __init__(
        self,
        n_layers=2,
        n_heads=2,
        hidden_size=64,
        inner_size=256,
        hidden_dropout_prob=0.5,
        attn_dropout_prob=0.5,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
    ):
        super().__init__()
        layer = TransformerLayer(
            n_heads, hidden_size, inner_size, hidden_dropout_prob, attn_dropout_prob, hidden_act, layer_norm_eps
        )
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        """
        参数:
            hidden_states: torch.FloatTensor, [B, L, H].
            attention_mask: torch.FloatTensor, [B, 1, L, L].
            output_all_encoded_layers: 是否返回所有层的输出列表.

        返回:
            list[torch.FloatTensor]. 每个元素形状均为 [B, L, H].
        """
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers
