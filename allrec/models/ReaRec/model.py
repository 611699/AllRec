from __future__ import annotations

import copy
from dataclasses import dataclass
from logging import getLogger
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


class MultiHeadAttention(nn.Module):
    """
    ReaRec 使用的多头自注意力层，结构接近 BERT/SASRec 的 Transformer attention。

    Args:
        input_tensor (torch.Tensor): 输入隐状态。
            - 历史编码 step=0 时: [B, L, D]
            - reasoning step>0 且带 KV cache 时: [B, 1, D]
        attention_mask (torch.Tensor): 加性 attention mask。
            - 历史编码时: [B, 1, L, L]
            - reasoning 时: [B, 1, 1, L + step]
            - 可见位置为 0，被 mask 位置为 -1e10。
        kv_cache (dict | None): 自回归 reasoning 用的缓存。
            - key/value 在拼接前后均保持未拆 head 的形状 [B, K, D]。

    Returns:
        hidden_states (torch.Tensor): 输出隐状态，形状与 input_tensor 一致。
        kv_cache (dict): 当前层更新后的 key/value 缓存。

    """

    def __init__(
        self,
        n_heads,
        hidden_size,
        hidden_dropout_prob,
        attn_dropout_prob,
        layer_norm_eps,
    ):
        super(MultiHeadAttention, self).__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (hidden_size, n_heads)
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = int(hidden_size / n_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.sqrt_attention_head_size = math.sqrt(self.attention_head_size)

        self.query_layer = nn.Linear(hidden_size, self.all_head_size)
        self.key_layer = nn.Linear(hidden_size, self.all_head_size)
        self.value_layer = nn.Linear(hidden_size, self.all_head_size)

        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(attn_dropout_prob)

        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x

    def forward(self, input_tensor, attention_mask, kv_cache=None):
        # input_tensor: [B, Q, D]。Q=L 表示历史全序列；Q=1 表示单步 reasoning token。
        query = self.query_layer(input_tensor)
        key = self.key_layer(input_tensor)
        value = self.value_layer(input_tensor)

        if kv_cache is not None:
            # print("shape of kv_cache['key']", kv_cache["key"].shape)
            # print("shape of key", key.shape)
            key = torch.cat([kv_cache["key"], key], dim=1)
            value = torch.cat([kv_cache["value"], value], dim=1)
        else:
            kv_cache = {}

        # 缓存保持未拆分 head 的形状，便于下一步继续在序列维 dim=1 上拼接。
        kv_cache["key"] = key
        kv_cache["value"] = value

        # query: [B, H, Q, d_h]；key: [B, H, d_h, K]；value: [B, H, K, d_h]。
        query = self.transpose_for_scores(query).permute(0, 2, 1, 3)
        key = self.transpose_for_scores(key).permute(0, 2, 3, 1)
        value = self.transpose_for_scores(value).permute(0, 2, 1, 3)

        # attention_scores: [B, H, Q, K]。
        attention_scores = torch.matmul(query, key)

        attention_scores = attention_scores / self.sqrt_attention_head_size

        # attention_mask 会广播到 head 维；被 mask 的位置加 -1e10，softmax 后接近 0。
        attention_scores = attention_scores + attention_mask

        # attention_probs: [B, H, Q, K]。
        attention_probs = self.softmax(attention_scores)

        attention_probs = self.attn_dropout(attention_probs)
        # context_layer: [B, H, Q, d_h] -> [B, Q, D]。
        context_layer = torch.matmul(attention_probs, value)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states, kv_cache


class FeedForward(nn.Module):
    """
    Transformer 的逐位置前馈网络 FFN。

    Args:
        input_tensor (torch.Tensor): [B, Q, D]，Q 可以是历史长度 L，也可以是 1。

    Returns:
        hidden_states (torch.Tensor): [B, Q, D]，残差连接 + LayerNorm 后输出。

    """

    def __init__(
        self, hidden_size, inner_size, hidden_dropout_prob, hidden_act, layer_norm_eps
    ):
        super(FeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": self.gelu,
            "relu": F.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def gelu(self, x):
        """Implementation of the gelu activation function.

        For information: OpenAI GPT's gelu is slightly different (and gives slightly different results)::

            0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

        Also see https://arxiv.org/abs/1606.08415
        """
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        # [B, Q, D] -> [B, Q, inner_size] -> [B, Q, D]。
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class TransformerLayer(nn.Module):
    """
    单层 Transformer：MultiHeadAttention + FeedForward。

    Args:
        hidden_states (torch.Tensor): [B, Q, D]。
        attention_mask (torch.Tensor): [B, 1, Q, K] 或可广播到该形状。
        kv_cache (dict | None): 当前层历史 key/value 缓存，用于 reasoning 增量计算。

    Returns:
        feedforward_output (torch.Tensor): [B, Q, D]。
        new_kv_cache (dict): 当前层更新后的 key/value。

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
        super(TransformerLayer, self).__init__()
        self.multi_head_attention = MultiHeadAttention(
            n_heads, hidden_size, hidden_dropout_prob, attn_dropout_prob, layer_norm_eps
        )
        self.feed_forward = FeedForward(
            hidden_size,
            intermediate_size,
            hidden_dropout_prob,
            hidden_act,
            layer_norm_eps,
        )

    def forward(self, hidden_states, attention_mask, kv_cache=None):
        attention_output, new_kv_cache = self.multi_head_attention(
            hidden_states, attention_mask, kv_cache
        )
        feedforward_output = self.feed_forward(attention_output)
        return feedforward_output, new_kv_cache


class TransformerEncoder(nn.Module):
    r"""多层 TransformerEncoder。

    Args:
        n_layers(int): Transformer 层数，类默认值为 2；ReaRec 配置默认见 config.yaml。
        n_heads(int): attention head 数，类默认值为 2。
        hidden_size(int): 输入/输出维度 D，类默认值为 64。
        inner_size(int): FFN 中间层维度，类默认值为 256。
        hidden_dropout_prob(float): 残差输出 dropout，类默认值为 0.5。
        attn_dropout_prob(float): attention 概率 dropout，类默认值为 0.5。
        hidden_act(str): FFN 激活函数，类默认值为 gelu。
        layer_norm_eps(float): LayerNorm 数值稳定项，类默认值为 1e-12。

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
        super(TransformerEncoder, self).__init__()
        layer = TransformerLayer(
            n_heads,
            hidden_size,
            inner_size,
            hidden_dropout_prob,
            attn_dropout_prob,
            hidden_act,
            layer_norm_eps,
        )
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(
        self,
        hidden_states,
        attention_mask,
        output_all_encoded_layers=False,
        kv_caches=None,
    ):
        """
        Args:
            hidden_states (torch.Tensor): [B, Q, D]。
            attention_mask (torch.Tensor): [B, 1, Q, K] 或可广播到该形状。
            output_all_encoded_layers (bool): 是否返回每一层输出。
            kv_caches (list | None): 长度为 n_layers；每层一个 key/value cache。
        Returns:
            all_encoder_layers (list[Tensor]): 默认只含最后一层输出，每个 Tensor 为 [B, Q, D]。
            present_kv_caches (list[dict]): 每层更新后的 cache。

        """
        all_encoder_layers = []
        present_kv_caches = []
        if kv_caches is None:
            kv_caches = [None] * len(self.layer)

        for i, layer_module in enumerate(self.layer):
            layer_kv_cache = kv_caches[i] if kv_caches[i] is not None else None
            if layer_kv_cache:
                # reasoning 阶段只把最新 token 输入当前层；历史 token 已在 cache 里。
                layer_outputs = layer_module(
                    hidden_states[:, -1:, :], attention_mask, layer_kv_cache
                )
            else:
                layer_outputs = layer_module(
                    hidden_states, attention_mask, layer_kv_cache
                )
            hidden_states = layer_outputs[0]
            present_kv_caches.append(layer_outputs[1])
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers, present_kv_caches


class SASRecGPT2BackboneBlock(nn.Module):
    """reason_step=0 时使用的 SASRec_batch_InfoNCE 风格 GPT2 block。

    该分支只负责历史编码主干对齐，不接管 ReaRec 的 loss 和 generate。
    结构与 allrec/models/SASRec_batch_InfoNCE/model.py 的 CustomGPT2Block 对齐：
    pre-LN attention、attention 残差、pre-LN MLP、MLP 残差、块尾 ln_f。
    """

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        inner_size: int,
        attn_dropout_prob: float,
        resid_dropout_prob: float,
        layer_norm_eps: float,
    ):
        super().__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})."
            )
        self.hidden_size = hidden_size
        self.num_heads = n_heads
        self.head_dim = hidden_size // n_heads

        self.ln_1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.c_attn_q = nn.Linear(hidden_size, hidden_size)
        self.c_attn_k = nn.Linear(hidden_size, hidden_size)
        self.c_attn_v = nn.Linear(hidden_size, hidden_size)
        self.c_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attn_dropout_prob, inplace=False)
        self.resid_dropout = nn.Dropout(resid_dropout_prob, inplace=False)

        self.ln_2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, inner_size),
            nn.GELU(),
            nn.Linear(inner_size, hidden_size),
            nn.Dropout(resid_dropout_prob, inplace=False),
        )
        self.ln_f = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_heads, seq_len, head_dim = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, n_heads * head_dim)

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # q/k/v: [B, H, L, d_h]；attn_scores: [B, H, L, L]。
        batch_size, n_heads, seq_len, _ = q.size()
        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        # causal_mask: [1, 1, L, L]，True 表示 query i 可见 key j<=i。
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)
        # padding_mask: [B, H, L, L]，只允许 attend 到 attention_mask==1 的 key 列。
        padding_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2).expand(
            batch_size,
            n_heads,
            seq_len,
            -1,
        )
        combined_mask = causal_mask & padding_mask
        attn_scores = attn_scores.masked_fill(~combined_mask, float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        return torch.matmul(attn_probs, v)

    def forward(self, input_embs: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # input_embs: [B, L, D]；attention_mask: [B, L]。
        residual = input_embs
        q_norm = self.ln_1(input_embs)
        k_norm = self.ln_1(input_embs)
        v_norm = self.ln_1(input_embs)

        q = self._split_heads(self.c_attn_q(q_norm))
        k = self._split_heads(self.c_attn_k(k_norm))
        v = self._split_heads(self.c_attn_v(v_norm))
        attn_output = self._attention(q, k, v, attention_mask)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return self.ln_f(hidden_states)


@dataclass
class ReaRecOutput:
    loss: torch.Tensor | None = None   # 训练时的标量 loss；推理时为 None。
    logits: torch.Tensor | None = None # 训练时为当前候选集 logits；推理时为全物品 logits，[B, N]。
    states: torch.Tensor | None = None # reasoning 全部状态，[B, T + 1, D]；带 noisy view 时训练中可为 [2B, T + 1, D]。


class ReaRec(AbstractModel):
    """AllRec 版 ReaRec。

    输入是 item id 历史序列，先用 causal Transformer 编码历史，再自回归生成
    T=reason_step 个隐式 reasoning state。训练目标支持：
    - PRL: final CE + progressive CE + optional noisy-view contrastive loss。
    - ERL: ensemble CE - KL diversity term。

    AllRec 训练 batch 里 labels 可以是 [B]、[B, 1] 或 [B, L]。训练时统一筛选
    labels != tokenizer.ignored_label 的有效监督位置，得到 M 个 next-item 目标：
    - slide_window 通常每行 1 个有效监督位置，因此 M=B。
    - compression 的首窗口可每行多个有效监督位置，因此 M 可大于 B。
    item CE 的候选集由 rearec_item_loss_type 控制，记候选数为 C：
    - allitem: C=N，候选为完整 item embedding 表，包含 padding item 0 这一列。
    - inbatch: C=M，候选为当前 batch 的有效 targets，不去重。
    - sampled: C=K+1，候选为每个样本自己的 [正样本 + K 个不重复随机负样本]。

    候选集打分函数按 AllRec/ReaRec 的训练分支被三种形状调用：
    - final CE / ERL ensemble CE: states [M, D] -> logits [M, C]。
    - PRL progressive CE: thinking states [M, T, D] -> logits [M, T, C]。
    - ERL KL: all states [M, T+1, D] -> logits [M, T+1, C]。
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        self.emb_size = int(config["emb_size"])
        self.hidden_size = self.emb_size
        self.max_history_len = int(config["max_item_seq_len"])
        self.reason_step = int(config["reason_step"])
        if self.reason_step < 0:
            raise ValueError("reason_step must be non-negative for ReaRec.")
        self.use_sasrec_zero_step_backbone = self.reason_step == 0

        self.temperature = float(config["temperature"])
        # rearec_learning_method 缺省为 prl；配置文件中也通常显式写 prl。
        self.learning_method = str(config.get("rearec_learning_method", "prl")).lower()
        if self.learning_method not in {"prl", "erl"}:
            raise ValueError("rearec_learning_method must be either 'prl' or 'erl'.")
        # rearec_item_loss_type 代码缺省为 allitem；当前实际值以 config.yaml 为准。
        self.item_loss_type = str(config.get("rearec_item_loss_type", "allitem")).lower()
        if self.item_loss_type not in {"allitem", "inbatch", "sampled"}:
            raise ValueError("rearec_item_loss_type must be one of: allitem, inbatch, sampled.")
        # sampled 模式的负样本个数 K；只影响训练候选集，不影响 generate 的全物品召回。
        self.num_negatives = int(config.get("rearec_num_negatives", 256))
        if self.item_loss_type == "sampled" and self.num_negatives <= 0:
            raise ValueError("rearec_num_negatives must be positive when rearec_item_loss_type='sampled'.")

        if self.use_sasrec_zero_step_backbone:
            # 对齐 SASRec_batch_InfoNCE：item id 0 虽然是 padding，但 embedding 表不设置 padding_idx。
            self.item_embedding = nn.Embedding(
                dataset.n_items,
                self.emb_size,
            )
            # reason_step=0 时对齐 SASRec_batch_InfoNCE：absolute position id 为 0..L-1，
            # padding 位置也使用对应绝对位置向量；padding key 由 attention_mask 屏蔽。
            self.position_embedding = nn.Embedding(
                self.max_history_len,
                self.emb_size,
            )
        else:
            # 原 ReaRec 分支保持 padding_idx=0；真实 item 为 1..N-1。
            self.item_embedding = nn.Embedding(
                dataset.n_items,
                self.emb_size,
                padding_idx=0,
            )
            # 官方 ReaRec 使用 MAX_ITEM_SEQ_LEN 作为 position padding id，
            # 有效位置是 0..MAX_ITEM_SEQ_LEN-1。AllRec 的 item padding 仍然是 0，
            # 但 position padding 需要单独放到 max_history_len，避免第一个有效位置和 padding 共用位置向量。
            self.position_embedding = nn.Embedding(
                self.max_history_len + 1,
                self.emb_size,
                padding_idx=self.max_history_len,
            )
        if self.reason_step > 0:
            # reasoning_position_embedding.weight: [T, D]，只给 z_0..z_{T-1} 生成下一步 query 用。
            self.reason_position_embedding = nn.Embedding(
                self.reason_step,
                self.emb_size,
            )
        else:
            self.reason_position_embedding = None

        dropout = float(config.get("dropout", config.get("dropout_rate", 0.5)))
        # 官方 ReaRec：AutoRegressiveWrapper 在 LayerNorm 之后、进入 Transformer 之前
        # 使用独立的 Dropout(p=0.2)，与 --dropout（子层内 attention/FFN）解耦。
        encoder_input_dropout = float(
            config.get("encoder_input_dropout", config.get("reason_input_dropout", 0.2))
        )
        if self.use_sasrec_zero_step_backbone:
            # zero-step 对齐 SASRec_batch_InfoNCE 主干，但保留 num_layers 可调；
            # 若要完全贴近 SASRec_batch_InfoNCE 的单层设置，把 num_layers 设为 1。
            sasrec_resid_dropout = float(config.get("resid_pdrop", 0.0))
            sasrec_attn_dropout = float(config.get("attn_pdrop", dropout))
            sasrec_layer_norm_eps = float(config.get("layer_norm_epsilon", 1e-6))
            self.sasrec_embedding_dropout = nn.Dropout(encoder_input_dropout, inplace=False)
            self.sasrec_encoder = nn.ModuleList(
                [
                    SASRecGPT2BackboneBlock(
                        hidden_size=self.hidden_size,
                        n_heads=int(config["num_heads"]),
                        inner_size=int(config["inner_size"]),
                        attn_dropout_prob=sasrec_attn_dropout,
                        resid_dropout_prob=sasrec_resid_dropout,
                        layer_norm_eps=sasrec_layer_norm_eps,
                    )
                    for _ in range(int(config["num_layers"]))
                ]
            )
            self.encoder = None
            self.input_norm = None
            self.input_dropout = None
        else:
            self.encoder = TransformerEncoder(
                n_layers=int(config["num_layers"]),
                n_heads=int(config["num_heads"]),
                hidden_size=self.hidden_size,
                inner_size=int(config["inner_size"]),
                hidden_dropout_prob=dropout,
                attn_dropout_prob=dropout,
                hidden_act=str(config.get("hidden_act", "gelu")),
                layer_norm_eps=float(config["layer_norm_eps"]),
            )
            self.input_norm = nn.LayerNorm(
                self.hidden_size,
                eps=float(config["layer_norm_eps"]),
            )
            self.input_dropout = nn.Dropout(encoder_input_dropout)
        self.loss_fct = nn.CrossEntropyLoss()

        self.apply(self._init_weights)
        if not self.use_sasrec_zero_step_backbone:
            with torch.no_grad():
                self.item_embedding.weight[0].zero_()

        self.log(
            f"[ReaRec] method={self.learning_method}, reason_step={self.reason_step}, "
            f"zero_step_sasrec_backbone={self.use_sasrec_zero_step_backbone}, "
            f"item_loss_type={self.item_loss_type}, num_negatives={self.num_negatives}, "
            f"emb_size={self.emb_size}, dropout={dropout}, encoder_input_dropout={encoder_input_dropout}"
        )

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = self.item_embedding.weight.numel() + self.position_embedding.weight.numel()
        if self.reason_position_embedding is not None:
            emb_params += self.reason_position_embedding.weight.numel()
        return (
            "[Model] Trainable Parameters\n"
            "------------------------------\n"
            f"Embedding     : {emb_params:,}\n"
            f"Non-Embedding : {total_params - emb_params:,}\n"
            f"Total         : {total_params:,}"
        )

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=float(self.config["initializer_range"]),
            )
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _extract_training_targets(
        self,
        batch: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按 AllRec/SASRec 风格从 labels 中统一抽取有效监督位置。

        支持三种 labels 形状：
        - [B]: 每行一个 target，监督位置是 seq_lens-1。
        - [B, 1]: 每行一个 target，监督位置是 seq_lens-1。
        - [B, L]: 保留所有 labels != ignored_label 的位置。

        Returns:
            valid_rows: [M]，有效监督位置所在 batch 行号。
            valid_pos: [M]，有效监督位置所在序列列号。
            targets: [M]，对应 next-item target id。
        """
        labels = batch["labels"]
        seq_lens = batch["seq_lens"].long()
        if labels.dim() == 2 and labels.size(1) == 1:
            labels = labels[:, 0]
        if labels.dim() == 1:
            valid_rows = torch.arange(labels.size(0), device=labels.device)
            valid_pos = (seq_lens - 1).clamp_min(0)
            targets = labels.long()
            return valid_rows, valid_pos, targets
        if labels.dim() == 2:
            valid_rows, valid_pos = labels.ne(self.tokenizer.ignored_label).nonzero(as_tuple=True)
            if valid_rows.numel() == 0:
                raise ValueError("ReaRec batch has no valid targets.")
            targets = labels[valid_rows, valid_pos].long()
            return valid_rows, valid_pos, targets
        raise ValueError(f"Unexpected labels shape for ReaRec: {tuple(labels.shape)}")

    def _history_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """构造历史输入 embedding。

        Args:
            input_ids: [B, L]，item id，0 为 padding。
            attention_mask: [B, L]，1 表示有效历史，0 表示 padding。

        Returns:
            hist_embs: [B, L, D]，item embedding + position embedding。
        """
        batch_size, seq_len = input_ids.shape
        if self.use_sasrec_zero_step_backbone:
            # reason_step=0 对齐 SASRec_batch_InfoNCE：位置编码直接使用绝对列号 0..L-1。
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0).expand(batch_size, -1, -1)
            return self.item_embedding(input_ids) + pos_embs

        # 有效位置从 0 开始计数；padding 位置统一用 max_history_len 作为 position padding id。
        valid_pos = torch.cumsum(attention_mask.long(), dim=1).clamp_min(1) - 1
        valid_pos = valid_pos.clamp_max(self.max_history_len - 1)
        pad_pos = torch.full_like(valid_pos, self.max_history_len)
        pos_ids = torch.where(attention_mask.bool(), valid_pos, pad_pos)
        return self.item_embedding(input_ids) + self.position_embedding(pos_ids)

    def _history_attention_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """历史编码阶段使用的 causal + padding mask。

        Args:
            attention_mask: [B, L]，1 为有效 item，0 为 padding。

        Returns:
            mask: [B, 1, L, L]。上三角未来位置和 padding key 位置为 -1e10。
        """
        batch_size, seq_len = attention_mask.shape
        # future_mask: [L, L]，上三角为 True，表示 query 位置 i 不能看未来 key 位置 j>i。
        future_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=attention_mask.device),
            diagonal=1,
        )
        # 扩展到 [B, 1, L, L]，第 2 维的 1 用于后续广播到 attention head 维。
        future_mask = future_mask.unsqueeze(0).unsqueeze(1).expand(batch_size, 1, -1, -1)
        # key_padding: [B, 1, L, L]，把每行 padding item 所在的 key 列标成 True。
        # unsqueeze 后的 [B, 1, 1, L] 会沿 query 长度 L 扩展，表示所有 query 都不能看 padding key。
        key_padding = attention_mask.eq(0).unsqueeze(1).unsqueeze(2).expand(-1, 1, seq_len, -1)
        # mask: [B, 1, L, L]，True 表示需要屏蔽，包括未来位置和 padding key。
        mask = future_mask | key_padding
        # 返回加性 mask：可见位置为 0；被屏蔽位置为 -1e10，softmax 后概率接近 0。
        return torch.zeros(
            batch_size,
            1,
            seq_len,
            seq_len,
            dtype=torch.float,
            device=attention_mask.device,
        ).masked_fill(mask, -1e10)

    def _reason_attention_mask(
        self,
        key_padding_base: torch.Tensor,
        reason_len: int,
    ) -> torch.Tensor:
        """reasoning 增量步骤使用的 mask。

        reasoning 阶段 query 长度为 1，key/value 来自历史 cache + 已生成 reasoning token。
        当前 step 只能 mask 历史 padding；已生成 reasoning token 全部可见。

        Args:
            key_padding_base: [B, L]，True 表示历史 padding。
            reason_len: 当前已经进入 cache 的 reasoning token 数量。

        Returns:
            mask: [B, 1, 1, L + reason_len]。
        """
        batch_size, hist_len = key_padding_base.shape
        total_len = hist_len + reason_len
        mask = torch.zeros(
            batch_size,
            1,
            1,
            total_len,
            dtype=torch.float,
            device=key_padding_base.device,
        )
        mask[..., :hist_len] = mask[..., :hist_len].masked_fill(
            key_padding_base.unsqueeze(1).unsqueeze(2),
            -1e10,
        )
        return mask

    @staticmethod
    def _select_kv_caches(kv_caches: list[dict], rows: torch.Tensor) -> list[dict]:
        """按有效监督位置复制/选择每一层 KV cache。

        Args:
            kv_caches: history encoder 产出的每层 cache；key/value 形状均为 [B, L, D]。
            rows: [M] 或 [2M]，要选择的 batch 行。

        Returns:
            selected_kv_caches: 每层 key/value 形状变为 [M, L, D] 或 [2M, L, D]。
        """
        selected_kv_caches = []
        for layer_cache in kv_caches:
            selected_kv_caches.append(
                {
                    "key": layer_cache["key"].index_select(0, rows),
                    "value": layer_cache["value"].index_select(0, rows),
                }
            )
        return selected_kv_caches

    @staticmethod
    def _prefix_key_padding_mask(
        attention_mask: torch.Tensor,
        valid_pos: torch.Tensor,
    ) -> torch.Tensor:
        """为每个有效监督位置构造 prefix 级别的 history key padding mask。

        Args:
            attention_mask: [M, L] 或 [2M, L]，1 表示原始有效历史位置。
            valid_pos: [M] 或 [2M]，当前监督位置所在列。

        Returns:
            key_padding: [M, L] 或 [2M, L]。
              True 表示 reasoning token 不允许 attend：
              - 原始 padding 位置；
              - valid_pos 之后的未来历史位置。
        """
        positions = torch.arange(attention_mask.size(1), device=attention_mask.device).unsqueeze(0)
        future_positions = positions > valid_pos.unsqueeze(1)
        return attention_mask.eq(0) | future_positions

    def _encode_sasrec_zero_step(
        self,
        batch: dict,
        valid_rows: torch.Tensor | None = None,
        valid_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """reason_step=0 时的 SASRec-style 历史编码。

        Args:
            batch:
                input_ids: [B, L]
                attention_mask: [B, L]
                seq_lens: [B]
            valid_rows: 训练时有效监督位置所在 batch 行号，[M]；推理时为 None。
            valid_pos: 训练时有效监督位置所在序列列号，[M]；推理时为 None。

        Returns:
            states:
                - 训练: [M, 1, D]
                - 推理: [B, 1, D]
        """
        if (valid_rows is None) != (valid_pos is None):
            raise ValueError("valid_rows and valid_pos must be both None or both provided.")

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        seq_lens = batch["seq_lens"].long()

        # hist_embs: [B, L, D]，absolute item + position embedding；再做 SASRec embedding dropout。
        hidden_states = self.sasrec_embedding_dropout(
            self._history_embeddings(input_ids, attention_mask)
        )
        # 多层 SASRec-style GPT2 block；每层输出仍为 [B, L, D]。
        for layer in self.sasrec_encoder:
            hidden_states = layer(hidden_states, attention_mask)

        if valid_rows is not None:
            # 训练时直接取 labels != ignored_label 的监督位置，形状 [M, D]。
            state = hidden_states[valid_rows, valid_pos, :]
        else:
            # 推理时取每条序列最后一个有效历史位置，形状 [B, D]。
            gather_idx = (seq_lens - 1).clamp_min(0)
            gather_idx = gather_idx.view(-1, 1, 1).expand(-1, 1, self.hidden_size)
            state = hidden_states.gather(dim=1, index=gather_idx).squeeze(1)
        return state.unsqueeze(1)

    def _encode_and_reason(
        self,
        batch: dict,
        noise_factor: float = 0.0,
        valid_rows: torch.Tensor | None = None,
        valid_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码历史并自回归生成 reasoning states。

        Args:
            batch:
                input_ids: [B, L]
                attention_mask: [B, L]
                seq_lens: [B]
            noise_factor: PRL warmup 后使用。reason_step>0 且 >0 时复制 clean/noisy 两个 view。
            valid_rows: 训练时有效监督位置所在 batch 行号，[M]；推理时为 None。
            valid_pos: 训练时有效监督位置所在序列列号，[M]；推理时为 None。

        Returns:
            states:
                - 推理或每行单目标训练: [B, T + 1, D]
                - compression 多目标训练: [M, T + 1, D]
                - reason_step>0 的 PRL noisy view: [2B, T + 1, D] 或 [2M, T + 1, D]
              其中第 0 个 state 来自对应监督 prefix 的最后位置，后续 T 个 state 来自隐式 reasoning。
        """
        if (valid_rows is None) != (valid_pos is None):
            raise ValueError("valid_rows and valid_pos must be both None or both provided.")
        if self.use_sasrec_zero_step_backbone:
            # reason_step=0 无额外 reasoning token；只返回 SASRec-style 历史编码 state z_0。
            return self._encode_sasrec_zero_step(
                batch,
                valid_rows=valid_rows,
                valid_pos=valid_pos,
            )

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        seq_lens = batch["seq_lens"].long()
        supervised_mode = valid_rows is not None

        hist_embs = self._history_embeddings(input_ids, attention_mask)
        # PRL noisy view: batch 扩成 clean + noisy 两份；target/loss 只用前半部分 clean 样本做 item CE。
        repeat_factor = 2 if noise_factor > 0.0 else 1
        original_batch_size = hist_embs.size(0)
        if repeat_factor > 1:
            # PRL noisy-view 训练把整批复制成 [clean batch, noisy batch]：
            # hist_embs [B, L, D] -> [2B, L, D]，顺序为 0..B-1, 0..B-1。
            # attention_mask [B, L] -> [2B, L]；seq_lens [B] -> [2B]。
            hist_embs = hist_embs.repeat(repeat_factor, 1, 1)
            attention_mask = attention_mask.repeat(repeat_factor, 1)
            seq_lens = seq_lens.repeat(repeat_factor)

        # current_input: step=0 时为历史输入 [B, L, D] 或 noisy-view 下 [2B, L, D]。
        current_input = self.input_dropout(self.input_norm(hist_embs))
        # states 收集 z_0..z_T；每个 state 是 [B, D]、[M, D] 或 noisy-view 下 [2B/2M, D]。
        states = []
        # key_padding_base: [B, L] 或 [2B, L]，True 表示历史 padding key 不能被 attend。
        key_padding_base = attention_mask.eq(0)
        # batch_size 是当前自回归分支数；step=0 后 compression 训练会从 B 变成 M。
        batch_size = hist_embs.size(0)
        # base_batch_size 是 clean 分支数；noisy-view 下用于切出前半部分 clean states。
        base_batch_size = original_batch_size
        # past_kvs 保存每一层的历史 key/value cache；step=0 后供 reasoning 增量复用。
        past_kvs = None

        for step in range(self.reason_step + 1):
            if step == 0:
                # 第 0 步处理完整历史序列 [B, L, D]，使用 causal mask。
                attention_mask_step = self._history_attention_mask(attention_mask)
            else:
                # 后续步骤只处理一个 reasoning token [B, 1, D]，历史内容来自 KV cache。
                attention_mask_step = self._reason_attention_mask(key_padding_base, step)

            encoded_layers, past_kvs = self.encoder(
                current_input,
                attention_mask_step,
                kv_caches=past_kvs,
            )
            encoded = encoded_layers[-1]
            if step == 0:
                if supervised_mode:
                    # 训练时对齐 SASRec_allitem_InfoNCE: 直接筛 labels != ignored_label 的监督位置。
                    # 对 compression 的首窗口，同一条原始序列可贡献多个 valid_pos。
                    if repeat_factor > 1:
                        selected_rows = torch.cat([valid_rows, valid_rows + original_batch_size], dim=0)
                        selected_pos = valid_pos.repeat(2)
                    else:
                        selected_rows = valid_rows
                        selected_pos = valid_pos

                    state = encoded[selected_rows, selected_pos, :]
                    past_kvs = self._select_kv_caches(past_kvs, selected_rows)
                    selected_attention_mask = attention_mask.index_select(0, selected_rows)
                    key_padding_base = self._prefix_key_padding_mask(
                        selected_attention_mask,
                        selected_pos,
                    )
                    batch_size = state.size(0)
                    base_batch_size = valid_rows.size(0)
                else:
                    # 推理时仍取每条序列最后一个有效历史位置作为 z_0。
                    gather_idx = (seq_lens - 1).clamp_min(0)
                    gather_idx = gather_idx.view(-1, 1, 1).expand(-1, 1, self.hidden_size)
                    state = encoded.gather(dim=1, index=gather_idx).squeeze(1)
            else:
                # reasoning 阶段 encoded: [B, 1, D]，直接取最后一个 token。
                state = encoded[:, -1, :]
            states.append(state)

            if step == self.reason_step:
                break

            if noise_factor > 0.0:
                # 对齐官方 PRL：noisy view 拥有自己的 KV cache，
                # 但下一步 query 总是基于 clean branch 当前 state，再加新噪声。
                clean_state = state[:base_batch_size]
                step_ids = torch.full(
                    (base_batch_size,),
                    fill_value=step,
                    dtype=torch.long,
                    device=hist_embs.device,
                )
            else:
                clean_state = state
                step_ids = torch.full(
                    (batch_size,),
                    fill_value=step,
                    dtype=torch.long,
                    device=hist_embs.device,
                )
            next_token = clean_state.unsqueeze(1) + self.reason_position_embedding(step_ids).unsqueeze(1)
            if noise_factor > 0.0:
                # next_token clean/noisy 拼接后形状为 [2B, 1, D]。
                noisy = next_token + torch.randn_like(next_token) * noise_factor
                next_token = torch.cat([next_token, noisy], dim=0)
            current_input = self.input_dropout(self.input_norm(next_token))

        return torch.stack(states, dim=1)

    def _logits_from_states(self, states: torch.Tensor) -> torch.Tensor:
        """全物品打分。

        Args:
            states: ReaRec state 张量，最后一维必须是 D。
                - final CE / ERL ensemble CE: [M, D]。
                - PRL progressive CE: [M, T, D]。
                - ERL KL: [M, T+1, D]。

        Returns:
            logits: 把归一化 states 投影到归一化完整 item 表后的分数。
                - [M, N] / [M, T, N] / [M, T+1, N]。
              N=dataset.n_items，包含 padding item 0 这一列。
        """
        normalized_states = F.normalize(states, dim=-1)
        normalized_item_embs = F.normalize(self.item_embedding.weight, dim=-1)
        return torch.matmul(normalized_states, normalized_item_embs.transpose(0, 1))

    def _sample_uniform_negative_item_ids(self, targets: torch.Tensor) -> torch.Tensor:
        """sampled 模式的无放回均匀负采样。

        Args:
            targets: [B]，每个样本的正样本 item id，范围为 1..N-1。

        Returns:
            negatives: [B, K]，K=rearec_num_negatives。

        采样空间是 1..N-1，逐行排除当前正样本 targets[b]，
        并保证同一行内部 K 个负样本不重复。不同样本之间允许采到同一个 item。
        """
        num_real_items = self.dataset.n_items - 1
        if num_real_items <= 1:
            raise ValueError("ReaRec sampled item loss requires at least 2 real items.")
        possible_negatives = num_real_items - 1
        if self.num_negatives > possible_negatives:
            raise ValueError(
                f"Cannot sample {self.num_negatives} unique negatives from "
                f"{possible_negatives} items after excluding each positive target."
            )

        target_offsets = targets.unsqueeze(1) - 1
        # 给每个真实 item 一个随机分数，正样本位置置为 -inf，再 topk 得到无放回均匀采样。
        sample_scores = torch.rand(targets.size(0), num_real_items, device=targets.device)
        sample_scores.scatter_(1, target_offsets, -torch.inf)
        neg_offsets = sample_scores.topk(self.num_negatives, dim=1).indices
        return neg_offsets + 1

    def _build_item_loss_candidates(self, targets: torch.Tensor) -> torch.Tensor | None:
        """构造 item CE 的候选集。

        allitem:
            返回 None，表示后续直接使用完整 item_embedding.weight。
        inbatch:
            返回 [M]，即当前有效监督位置的 targets，不去重。
        sampled:
            返回 [M, K + 1]，第 0 列是正样本，后 K 列是不重复随机负样本。
        """
        if self.item_loss_type == "allitem":
            return None
        if self.item_loss_type == "inbatch":
            return targets
        if self.item_loss_type == "sampled":
            negatives = self._sample_uniform_negative_item_ids(targets)
            return torch.cat([targets.unsqueeze(1), negatives], dim=1)
        raise RuntimeError(f"Unexpected ReaRec item loss type: {self.item_loss_type}")

    def _score_item_candidates(
        self,
        states: torch.Tensor,
        targets: torch.Tensor,
        candidate_item_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """对指定候选 item 集合打分，并返回 CrossEntropyLoss 所需 label。

        Args:
            states: ReaRec state 张量，按调用分支分为：
                - final CE / ERL ensemble CE: [M, D]。
                - PRL progressive CE: [M, T, D]。
                - ERL KL: [M, T+1, D]。
            targets: [M]，AllRec batch 中抽出的 next-item id。
            candidate_item_ids:
                - allitem: None。
                - inbatch: [M]，候选列为有效监督位置的 target。
                - sampled: [M, K+1]，每行独立候选，第 0 列为正样本。

        Returns:
            logits:
                令 C 为当前 item_loss_type 的候选数：
                - allitem: C=N。
                - inbatch: C=M。
                - sampled: C=K+1。
                则输出形状与 states 前缀维度一致：
                - states [M, D] -> logits [M, C]。
                - states [M, T, D] -> logits [M, T, C]。
                - states [M, T+1, D] -> logits [M, T+1, C]。
            labels:
                labels 的前缀维度与 logits 去掉候选维后的前缀一致：
                - [M] / [M, T] / [M, T+1]。
                每个位置的值是正样本在 C 个候选列中的列号。
        """
        if self.item_loss_type == "allitem":
            logits = self._logits_from_states(states)
            if states.dim() == 2:
                labels = targets
            else:
                labels = targets.unsqueeze(1).expand(-1, states.size(1))
            return logits, labels

        if candidate_item_ids is None:
            raise ValueError(f"{self.item_loss_type} item loss requires candidate item ids.")

        if self.item_loss_type == "inbatch":
            # candidate_embs: [M, D]；第 m 个有效监督位置的正样本列是 m。
            # 对齐 SASRec_batch_InfoNCE：inbatch logits 使用归一化后的 state/item embedding 点积。
            normalized_states = F.normalize(states, dim=-1)
            candidate_embs = F.normalize(self.item_embedding(candidate_item_ids), dim=-1)
            states = normalized_states
            logits = torch.matmul(states, candidate_embs.transpose(0, 1))
            labels_1d = torch.arange(targets.size(0), device=targets.device)
            if states.dim() == 2:
                labels = labels_1d
            else:
                labels = labels_1d.unsqueeze(1).expand(-1, states.size(1))
            return logits, labels

        if self.item_loss_type == "sampled":
            # candidate_embs: [M, K+1, D]；每个样本自己的候选集不同，正样本固定第 0 列。
            states = F.normalize(states, dim=-1)
            candidate_embs = F.normalize(self.item_embedding(candidate_item_ids), dim=-1)
            if states.dim() == 2:
                logits = torch.einsum("bd,bnd->bn", states, candidate_embs)
                labels = torch.zeros(targets.size(0), dtype=torch.long, device=targets.device)
            else:
                logits = torch.einsum("btd,bnd->btn", states, candidate_embs)
                labels = torch.zeros(
                    targets.size(0),
                    states.size(1),
                    dtype=torch.long,
                    device=targets.device,
                )
            return logits, labels

        raise RuntimeError(f"Unexpected ReaRec item loss type: {self.item_loss_type}")

    def _candidate_ce_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float | torch.Tensor,
    ) -> torch.Tensor:
        """统一计算候选集 softmax CE。

        Args:
            logits: 候选集打分，尚未除温度。
                - final CE / ERL ensemble CE: [M, C]。
                - PRL progressive CE: [M, T, C]。
                - ERL KL 不调用本函数。
            labels: 每行正样本列号。
                - final CE / ERL ensemble CE: [M]。
                - PRL progressive CE: [M, T]。
            temperature:
                - float: final CE / ERL ensemble CE 使用同一个温度。
                - Tensor[T]: PRL progressive CE 每个 thinking step 使用不同温度。

        Returns:
            loss: 标量。
        """
        if isinstance(temperature, torch.Tensor):
            logits = logits / temperature.view(1, -1, 1)
        else:
            logits = logits / temperature
        return self.loss_fct(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )

    def _prl_loss(self, states: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """PRL 训练目标。

        Args:
            states: [M, T+1, D]；warmup 后带 noisy view 时为 [2M, T+1, D]。
            targets: [M]。

        Returns:
            loss: 标量，final CE + pl_weight * progressive CE + cl_weight * contrastive CE。
            final_logits: [M, C]，C 由 item_loss_type 决定；训练日志/兼容输出使用。
        """
        batch_size = targets.size(0)
        candidate_item_ids = self._build_item_loss_candidates(targets)
        # final CE: 使用最后一个 reasoning state z_T 预测 next item。
        final_logits, final_labels = self._score_item_candidates(
            states[:batch_size, -1, :],
            targets,
            candidate_item_ids,
        )
        loss = self._candidate_ce_loss(final_logits, final_labels, self.temperature)

        thinking_states = states[:batch_size, :-1, :]
        n_thinking_steps = thinking_states.size(1)
        if n_thinking_steps > 0:
            # progressive CE: z_0..z_{T-1} 都预测同一个 target，温度从高到低逐步变化。
            thinking_logits, thinking_labels = self._score_item_candidates(
                thinking_states,
                targets,
                candidate_item_ids,
            )
            powers = torch.arange(
                n_thinking_steps,
                0,
                -1,
                dtype=torch.float,
                device=states.device,
            )
            temp_scales = self.temperature * (float(self.config["temp_scale"]) ** powers)
            pl_loss = self._candidate_ce_loss(thinking_logits, thinking_labels, temp_scales)
            loss = loss + float(self.config["pl_weight"]) * pl_loss

        if states.size(0) >= batch_size * 2 and self.reason_step > 0 and float(self.config["cl_weight"]) > 0:
            # noisy-view 对比项：候选是 batch 内 clean states，不受 item_loss_type 控制。
            # similarity: [M, T, M]，第 m 行正样本列为 m。
            view1 = states[:batch_size, 1:, :]
            view2 = states[batch_size : batch_size * 2, 1:, :]
            similarity = torch.einsum("btd,ktd->btk", view2, view1) / self.temperature
            cl_targets = torch.arange(batch_size, device=states.device)
            cl_loss = self.loss_fct(
                similarity.permute(0, 2, 1),
                cl_targets.unsqueeze(1).expand(-1, similarity.size(1)),
            )
            loss = loss + float(self.config["cl_weight"]) * cl_loss

        return loss, final_logits

    def _erl_loss(self, states: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ERL 训练目标。

        Args:
            states: [M, T+1, D]。
            targets: [M]。

        Returns:
            loss: 标量，ensemble CE - kl_weight * KL diversity。
            ensemble_logits: [M, C]，C 由 item_loss_type 决定。
        """
        candidate_item_ids = self._build_item_loss_candidates(targets)
        # logits_all: [M, T+1, C]，用于不同 reasoning step 分布之间的 KL 项。
        logits_all, _ = self._score_item_candidates(states, targets, candidate_item_ids)
        logits_all = logits_all / self.temperature
        # ERL 使用所有 reasoning state 的平均向量做最终预测。
        ensemble_state = states.mean(dim=1)
        ensemble_logits, ensemble_labels = self._score_item_candidates(
            ensemble_state,
            targets,
            candidate_item_ids,
        )
        loss = self._candidate_ce_loss(ensemble_logits, ensemble_labels, self.temperature)

        n_states = logits_all.size(1)
        if n_states > 1 and float(self.config["kl_weight"]) > 0:
            # 对每个样本的 T+1 个分布两两计算 KL；对角线不计入。
            probs = F.softmax(logits_all, dim=-1)
            log_probs_detached = F.log_softmax(logits_all.detach(), dim=-1)
            kl_div = F.kl_div(
                log_probs_detached.unsqueeze(2),
                probs.unsqueeze(1),
                reduction="none",
            ).sum(dim=-1)
            mask = ~torch.eye(n_states, dtype=torch.bool, device=states.device)
            kl_loss = kl_div[:, mask].mean()
            loss = loss - float(self.config["kl_weight"]) * kl_loss

        return loss, ensemble_logits

    def forward(
        self,
        batch: dict,
        return_loss: bool = True,
        epoch: int = 0,
        stage: str = "train",
    ) -> ReaRecOutput:
        """ReaRec 主前向。

        Args:
            batch:
                input_ids: [B, L]
                attention_mask: [B, L]
                seq_lens: [B]
                labels: [B] / [B, 1] / [B, L]，训练时必需。
            return_loss: True 表示训练，返回 loss；False 表示只返回全物品 logits。
            epoch: ReaRec_Trainer 传入的当前 epoch，用于 PRL noisy-view warmup。
            stage: "train" 时才允许 warmup 后打开 noisy view。

        Returns:
            ReaRecOutput:
                loss: 标量或 None。
                logits:
                    - 训练时: [M, C]，C 由 item_loss_type 决定。
                    - 推理时: [B, N]，始终为全物品打分。
                states: [M, T+1, D]；PRL noisy-view 训练中可为 [2M, T+1, D]。
        """
        valid_rows, valid_pos, targets = None, None, None
        if return_loss:
            # 与 SASRec_allitem_InfoNCE 一致: 统一筛 labels != ignored_label 的监督位置。
            valid_rows, valid_pos, targets = self._extract_training_targets(batch)

        if return_loss and torch.any(targets <= 0):
            raise ValueError("ReaRec targets must be positive item ids.")

        noise_factor = 0.0
        # 官方 PRL 只在 warmup 之后的训练阶段打开 noisy view：
        # noise_factor if epoch > warmup_epoch and stage == "train" else 0.0。
        if (
            return_loss
            and self.training
            and self.learning_method == "prl"
            and stage == "train"
            and epoch > int(self.config.get("warmup", 2))
        ):
            noise_factor = float(self.config.get("noise_factor", 0.0))

        # 训练: states [M, T+1, D]；reason_step>0 的 PRL noisy view 时为 [2M, T+1, D]；推理: [B, T+1, D]。
        # M 是 labels 中有效监督位置数，compression 下可大于原始 batch size B。
        states = self._encode_and_reason(
            batch,
            noise_factor=noise_factor,
            valid_rows=valid_rows,
            valid_pos=valid_pos,
        )

        if not return_loss:
            # 评估/推理始终用全物品 logits，保证 evaluator 的 top-k 是从所有 item 中取。
            if self.learning_method == "erl":
                logits = self._logits_from_states(states.mean(dim=1))
            else:
                logits = self._logits_from_states(states[:, -1, :])
            return ReaRecOutput(loss=None, logits=logits, states=states)

        if self.learning_method == "erl":
            loss, logits = self._erl_loss(states, targets)
        else:
            loss, logits = self._prl_loss(states, targets)
        return ReaRecOutput(loss=loss, logits=logits, states=states)

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences: int = 10):
        """生成 top-k 推荐。

        Args:
            batch: input_ids/attention_mask/seq_lens。
            n_return_sequences: top-k 的 k。

        Returns:
            indices: [B, k]，全物品空间中的 item id。
        """
        outputs = self.forward(batch, return_loss=False)
        if self.use_sasrec_zero_step_backbone:
            # 对齐 SASRec_batch_InfoNCE.generate：
            # normalize 最后历史 state 与真实 item embedding 表 weight[1:]，topk 后列索引 +1 还原 item id。
            states = F.normalize(outputs.states[:, -1, :], dim=-1)
            item_embs = F.normalize(self.item_embedding.weight[1:], dim=-1)
            logits = torch.matmul(states, item_embs.transpose(0, 1))
            return logits.topk(n_return_sequences, dim=-1).indices + 1

        logits = outputs.logits
        # item id 0 是 padding，推理时显式屏蔽。
        logits[:, 0] = -torch.inf
        return logits.topk(n_return_sequences, dim=-1).indices
