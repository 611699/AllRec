from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass
import heapq
from itertools import combinations
from logging import getLogger
from numbers import Integral
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


class MultiHeadAttention(nn.Module):
    """
    Multi-head Self-attention layers, a attention score dropout layer is introduced.

    Args:
        input_tensor (torch.Tensor): the input of the multi-head self-attention layer
        attention_mask (torch.Tensor): the attention mask for input tensor

    Returns:
        hidden_states (torch.Tensor): the output of the multi-head self-attention layer

    """

    def __init__(
        self,
        n_heads,
        hidden_size,
        hidden_dropout_prob,
        attn_dropout_prob,
        rms_norm_eps,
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
        self.RMSNorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x

    def forward(self, input_tensor, attention_mask, kv_cache=None):
        query = self.query_layer(input_tensor)
        key = self.key_layer(input_tensor)
        value = self.value_layer(input_tensor)

        if kv_cache is not None:
            key = torch.cat([kv_cache["key"], key], dim=1)
            value = torch.cat([kv_cache["value"], value], dim=1)
        else:
            kv_cache = {}

        kv_cache["key"] = key
        kv_cache["value"] = value

        query = self.transpose_for_scores(query).permute(0, 2, 1, 3)
        key = self.transpose_for_scores(key).permute(0, 2, 3, 1)
        value = self.transpose_for_scores(value).permute(0, 2, 1, 3)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query, key)

        attention_scores = attention_scores / self.sqrt_attention_head_size
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]

        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = self.softmax(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.

        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()

        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.RMSNorm(hidden_states + input_tensor)

        return hidden_states, kv_cache, attention_scores


class FeedForward(nn.Module):
    """
    Point-wise feed-forward layer is implemented by two dense layers.

    Args:
        input_tensor (torch.Tensor): the input of the point-wise feed-forward layer

    Returns:
        hidden_states (torch.Tensor): the output of the point-wise feed-forward layer

    """

    def __init__(
        self, hidden_size, inner_size, hidden_dropout_prob, hidden_act, rms_norm_eps
    ):
        super(FeedForward, self).__init__()
        self.dense_1 = nn.Linear(hidden_size, inner_size)
        self.intermediate_act_fn = self.get_hidden_act(hidden_act)

        self.dense_2 = nn.Linear(inner_size, hidden_size)
        self.RMSNorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": F.gelu,
            "relu": F.relu,
            "swish": self.swish,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def swish(self, x):
        return x * torch.sigmoid(x)

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.RMSNorm(hidden_states + input_tensor)

        return hidden_states


class TransformerLayer(nn.Module):
    """
    One transformer layer consists of a multi-head self-attention layer and a point-wise feed-forward layer.

    Args:
        hidden_states (torch.Tensor): the input of the multi-head self-attention sublayer
        attention_mask (torch.Tensor): the attention mask for the multi-head self-attention sublayer

    Returns:
        feedforward_output (torch.Tensor): The output of the point-wise feed-forward sublayer,
                                           is the output of the transformer layer.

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
        attention_output, new_kv_cache, attention_scores = self.multi_head_attention(
            hidden_states, attention_mask, kv_cache
        )
        feedforward_output = self.feed_forward(attention_output)
        return feedforward_output, new_kv_cache, attention_scores, attention_mask


class TransformerBlockv2(nn.Module):
    r"""One TransformerBlock consists of several TransformerLayers.

    Args:
        n_layers(num): num of transformer layers in transformer encoder. Default: 2
        n_heads(num): num of attention heads for multi-head attention layer. Default: 2
        hidden_size(num): the input and output hidden size. Default: 64
        inner_size(num): the dimensionality in feed-forward layer. Default: 256
        hidden_dropout_prob(float): probability of an element to be zeroed. Default: 0.5
        attn_dropout_prob(float): probability of an attention score to be zeroed. Default: 0.5
        hidden_act(str): activation function in feed-forward layer. Default: 'gelu'
                      candidates: 'gelu', 'relu', 'swish', 'tanh', 'sigmoid'
        layer_norm_eps(float): a value added to the denominator for numerical stability. Default: 1e-12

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
        rms_norm_eps=1e-12,
    ):
        super(TransformerBlockv2, self).__init__()
        layer = TransformerLayer(
            n_heads,
            hidden_size,
            inner_size,
            hidden_dropout_prob,
            attn_dropout_prob,
            hidden_act,
            rms_norm_eps,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(self, hidden_states, attn_mask, *,
            kv_caches=None, output_all_encoded_layers=False, fp16_kv=False):

        use_half = torch.float16 if fp16_kv else hidden_states.dtype
        out_list = [] if output_all_encoded_layers else None
        new_kv   = []
        x = hidden_states                    # will hold “current sequence” slice

        attention_scores_list = []
        attention_mask_list = []

        for i, layer in enumerate(self.layers):
            kvc = None if kv_caches is None else kv_caches[i]

            # ---- 1. choose the slice we send to this layer ----
            if kvc is None:                  # full pass (step‑0)
                inp = x                      # [B, S, D]
            else:                            # incremental step
                inp = x[:, -1:, :]           # [B, 1, D]

            # ---- 2. run the layer (no checkpoint inside incremental) ----
            h, kv, attention_scores, attention_mask = layer(inp, attn_mask, kvc)

            # ---- 3. cast KV once, store back as dict ----
            if kv is not None:
                kv = {"key": kv["key"].to(use_half), "value": kv["value"].to(use_half)}
            new_kv.append(kv)

            # ---- 4. update running sequence only AFTER last layer ----
            if i == len(self.layers) - 1:
                x = torch.cat([x, h], dim=1) if kvc is not None else h
            else:
                x = x if kvc is not None else h   # keep same length inside block

            if output_all_encoded_layers:
                out_list.append(x)
            attention_mask_list.append(attention_mask)
            attention_scores_list.append(attention_scores)
        if output_all_encoded_layers:
            return out_list, new_kv
        return x, new_kv, attention_scores_list, attention_mask_list


class ThoughtAdapter(nn.Module):
    """官方 ThoughtAdapter 的维度安全版。

    官方代码写死 ThoughtAdapter(256)。这里用 hidden_size 初始化，避免用户配置
    hidden_size != 256 时出现维度不匹配。
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))

    @torch.no_grad()
    def target_norm(self, emb_weight: torch.Tensor) -> torch.Tensor:
        return emb_weight.norm(dim=-1).mean()

    def forward(self, hidden: torch.Tensor, emb_weight: torch.Tensor) -> torch.Tensor:
        target_norm = self.target_norm(emb_weight).detach()
        hidden_norm = hidden.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return hidden * (target_norm / hidden_norm) * self.scale


@dataclass
class ManCAROutput:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None  # 训练时为当前 CE 候选集 logits；推理时为全物品 logits。
    states: torch.Tensor | None = None
    stop_t: torch.Tensor | None = None


class ManCAR(AbstractModel):
    """适配到 AllRec 接口的 ManCAR。

    这个版本保留 ManCAR 的核心组件：基于 Swing 图的 prompt、多步隐空间推理、
    基于 Swing 邻居 rank 的 teacher prior，以及测试阶段的 KL 自适应早停。

    序列布局：AllRec tokenizer 为右 padding；进入编码器前在模型内转为与官方一致的左 padding。

    注意力掩码：与官方 ``PromptReaRecBertWrapper`` 一致——``hist_pad`` 随 step 使用
    ``L = max_item_seq_len + step``（本实现以 ``self.max_history_len`` 对应官方的
    ``MAX_ITEM_SEQ_LEN``，与具体数值无关）；并构造同形状二维 causal mask；KV-cache
    增量步取完整矩阵最后一行以对齐单 query token。

    默认值说明：
    - “官方默认值”指 `ManCAR` 原始代码 argparse 里写死的默认值。
    - “官方 run.sh”指原始实验脚本 `ManCAR/ManCAR/run.sh` 显式传入的值。
    - “AllRec 适配项”指迁移到 AllRec 时新增的行为或开关，原仓库不一定有一一对应参数。
    """

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        # 编码器官方默认值：
        # emb_size=256, num_layers=2, num_heads=2, inner_size=300,
        # dropout=0.5, rms_norm_eps=1e-12, initializer_range=0.02。
        self.hidden_size = int(config["hidden_size"])

        # 官方 ManCAR 使用 MAX_ITEM_SEQ_LEN=50。如果 ManCAR/config.yaml 或命令行没有显式设置，
        # 这里会继承 AllRec common.yaml 里的默认序列长度。
        self.max_history_len = int(config["max_item_seq_len"])

        # prompt 官方默认值和官方 run.sh 实验值：
        # trigger_num_train=4, item_per_trigger_train=7。
        # trigger_num：从当前用户历史序列尾部取多少个最近 item 作为触发点。
        # item_per_trigger：每个触发点从 Swing 图里取多少个邻居 item。
        # prompt_len：最终拼接进 encoder 的图 prompt 总长度，即 trigger_num * item_per_trigger。
        self.trigger_num = int(config["trigger_num"])
        self.item_per_trigger = int(config["item_per_trigger"])
        self.prompt_len = self.trigger_num * self.item_per_trigger

        # teacher support 对齐原实现：真实 target item + 最后一个历史 item 的 top-10 Swing 邻居。
        self.teacher_topk = int(config["teacher_topk"])

        # 官方代码默认 reason_step=2；官方 run.sh 使用 reason_step=5。
        self.reason_steps = int(config["reason_steps"])
        if self.reason_steps <= 0:
            raise ValueError("reason_steps must be positive for ManCAR.")

        # 与 ReaRec 使用同名超参数控制 item CE 候选集。
        self.item_loss_type = str(config.get("rearec_item_loss_type", "allitem")).lower()
        if self.item_loss_type not in {"allitem", "inbatch", "sampled"}:
            raise ValueError("rearec_item_loss_type must be one of: allitem, inbatch, sampled.")
        self.num_negatives = int(config.get("rearec_num_negatives", 256))
        if self.item_loss_type == "sampled" and self.num_negatives <= 0:
            raise ValueError("rearec_num_negatives must be positive when rearec_item_loss_type='sampled'.")

        self.item_embedding = nn.Embedding(
            dataset.n_items,
            self.hidden_size,
            padding_idx=0,
        )
        self.position_embedding = nn.Embedding(
            self.max_history_len + 2,
            self.hidden_size,
            padding_idx=0,
        )

        self.encoder = TransformerBlockv2(
            n_layers=int(config["num_layers"]),
            n_heads=int(config["num_heads"]),
            hidden_size=self.hidden_size,
            inner_size=int(config["inner_size"]),
            hidden_dropout_prob=float(config["dropout_rate"]),
            attn_dropout_prob=float(config["dropout_rate"]),
            hidden_act=str(config.get("hidden_act", "gelu")),
            rms_norm_eps=float(config["layer_norm_epsilon"]),
        )

        self.reason_position_embedding = nn.Embedding(
            self.reason_steps,
            self.hidden_size,
        )
        self.wrapper_norm = nn.LayerNorm(
            self.hidden_size,
            eps=float(config["layer_norm_epsilon"]),
        )
        self.wrapper_dropout = nn.Dropout(float(config["dropout_rate"]))
        self.thought_adapter = ThoughtAdapter(self.hidden_size)

        self.loss_fct = nn.CrossEntropyLoss()
        self.swing_neighbors = self._build_swing_graph()
        self.all_item_embs: torch.Tensor | None = None

        self.apply(self._init_weights)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

        self.log(
            f"[ManCAR] Built {self.config.get('swing_version', 'ali')} Swing graph "
            f"for {len(self.swing_neighbors)} source items; "
            f"prompt_len={self.prompt_len}, reason_steps={self.reason_steps}, "
            f"item_loss_type={self.item_loss_type}, num_negatives={self.num_negatives}"
        )

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = (
            self.item_embedding.weight.numel()
            + self.position_embedding.weight.numel()
        )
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
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def _history_to_left_pad(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AllRec tokenizer 为右 padding；转为与官方 SwingReader 一致的左 padding。

        这样 ``key_padding``（左侧 pad）与 ``PromptReaRecBertWrapper._prepare_padding_mask``
        的几何一致；最后有效 item 恒落在历史段最右格 ``L-1``。
        """
        B, L = input_ids.shape
        if L <= 0:
            return input_ids, attention_mask
        device = input_ids.device
        sl = seq_lens.long().clamp(min=0, max=L).unsqueeze(1)
        cols = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        starts = (L - sl).clamp(min=0)
        src_col = cols - starts
        valid = (cols >= starts) & (src_col < sl) & (src_col >= 0)
        src_col_safe = src_col.clamp(0, L - 1)
        new_ids = torch.where(valid, input_ids.gather(1, src_col_safe), input_ids.new_zeros(B, L))
        new_mask = torch.where(
            valid,
            attention_mask.gather(1, src_col_safe),
            attention_mask.new_zeros(B, L),
        )
        return new_ids, new_mask

    def _iter_swing_sequence_per_user(self):
        """按 ``swing_data`` 生成每用户一条构图序列。

        不遍历 slide_window/compression 之后的样本，避免同一用户被重复计数。
        这里直接基于 ``all_item_seqs`` 的原始交互序列做用户级切分：

        - ``train_hist`` -> ``raw_seq[:-2]``
        - ``train``      -> ``raw_seq[:-1]``
        - ``train_val``  -> ``raw_seq``
        """
        swing_data = str(self.config.get("swing_data", "train_hist")).lower()
        for raw_seq in self.dataset.all_item_seqs.values():
            if swing_data == "train_hist":
                seq = raw_seq[:-2]
            elif swing_data == "train":
                seq = raw_seq[:-1]
            elif swing_data == "train_val":
                seq = raw_seq
            else:
                raise ValueError(f"Unsupported ManCAR swing_data: {swing_data}")
            if len(seq) >= 2:
                yield seq

    def _to_item_id_sequence(self, raw_seq) -> list[int]:
        out = []
        for item in raw_seq:
            if isinstance(item, Integral):
                item_id = item
            else:
                item_id = self.dataset.item2id.get(item, 0)
            if item_id > 0:
                out.append(int(item_id))
        # Swing 图使用滑窗前的完整训练历史，只保留 leave-one-out 的 train 前缀边界。
        return out

    def _collect_swing_sequences(self) -> list[tuple[int, list[int]]]:
        rows = []
        for user_idx, raw_seq in enumerate(self._iter_swing_sequence_per_user()):
            seq = self._to_item_id_sequence(raw_seq)
            if len(seq) >= 2:
                rows.append((user_idx, seq))
        return rows

    def _topk_per_item(self, counter: dict[tuple[int, int], float]) -> dict[int, list[tuple[int, float]]]:
        """与 SwingReader.topk_per_item 一致：heapq.nlargest 在 (score, nbr) 上比较。"""
        neigh: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for (i, j), score in counter.items():
            neigh[i].append((score, j))
            neigh[j].append((score, i))

        topk = int(self.config["swing_topk"])
        return {
            itm: [(j, w) for w, j in heapq.nlargest(topk, lst)]
            for itm, lst in neigh.items()
        }

    def _build_swing_simple(self, rows: list[tuple[int, list[int]]]) -> dict[int, list[tuple[int, float]]]:
        counter: dict[tuple[int, int], float] = defaultdict(float)

        for _, seq in rows:
            n_items = len(seq)
            if n_items < 2:
                continue
            # 对齐官方 SwingReader._build_swing_simple：m 为序列长度（含重复 item），
            # combinations 直接作用在 seq 上，不做去重。
            weight = 1.0 / float(n_items * (n_items - 1))
            for i, j in combinations(seq, 2):
                key = (i, j) if i < j else (j, i)
                counter[key] += weight

        return self._topk_per_item(counter)

    @torch.no_grad()
    def encode_all_items(self) -> torch.Tensor:
        """对齐官方流程：先编码全物品表征，再用于整轮打分。"""
        previous_mode = self.training
        self.eval()
        self.all_item_embs = self.item_embedding.weight.detach().clone()
        if self.all_item_embs.size(0) > 0:
            self.all_item_embs[0].zero_()
        if previous_mode:
            self.train()
        return self.all_item_embs

    def _get_all_item_embs(self) -> torch.Tensor:
        if self.all_item_embs is None:
            self.encode_all_items()
        if self.all_item_embs is None:
            raise RuntimeError("all_item_embs is not initialized.")
        if self.all_item_embs.device != self.item_embedding.weight.device:
            self.all_item_embs = self.all_item_embs.to(self.item_embedding.weight.device)
        return self.all_item_embs

    def _build_swing_ali(self, rows: list[tuple[int, list[int]]]) -> dict[int, list[tuple[int, float]]]:
        item2user: dict[int, set[int]] = defaultdict(set)
        user2item: dict[int, set[int]] = {}
        for user_idx, seq in rows:
            items = set(seq)
            if len(items) < 2:
                continue
            user2item[user_idx] = items
            for item in items:
                item2user[item].add(user_idx)

        # 官方 SwingReader 的 ali-Swing 默认值：
        # swing_alpha1=5.0, swing_alpha2=1.0, swing_beta=0.3,
        # swing_m=10, swing_min_u=2, swing_topk=100, swing_data="train_hist"。
        alpha1 = float(self.config.get("swing_alpha1", 5.0))
        alpha2 = float(self.config.get("swing_alpha2", 1.0))
        beta = float(self.config.get("swing_beta", 0.3))
        max_user_pairs = int(self.config.get("swing_m", 10))
        min_common_users = int(self.config.get("swing_min_u", 2))

        item_pop_weight = {
            item: 1.0 / math.sqrt(len(users))
            for item, users in item2user.items()
            if len(users) > 0
        }
        user_pair_cache: dict[tuple[int, int], float] = {}

        def sim(i: int, j: int) -> float:
            users = sorted(item2user.get(i, set()) & item2user.get(j, set()))
            if len(users) < min_common_users:
                return 0.0
            if len(users) > max_user_pairs:
                users = random.sample(users, max_user_pairs)

            item_weight = item_pop_weight.get(j)
            if item_weight is None:
                return 0.0

            score = 0.0
            for u, v in combinations(users, 2):
                key = (u, v) if u < v else (v, u)
                pair_weight = user_pair_cache.get(key)
                if pair_weight is None:
                    u_items = user2item[u]
                    v_items = user2item[v]
                    inter_size = len(u_items & v_items)
                    if inter_size == 0:
                        pair_weight = 0.0
                    else:
                        pair_weight = (
                            1.0
                            / ((len(u_items) + alpha1) ** beta * (len(v_items) + alpha1) ** beta)
                            / (inter_size + alpha2)
                        )
                    user_pair_cache[key] = pair_weight
                score += pair_weight * 2.0
            return score * item_weight

        counter: dict[tuple[int, int], float] = defaultdict(float)
        for _, seq in rows:
            if len(seq) < 2:
                continue
            # 对齐官方 SwingReader._build_swing_ali：pairs 取自原始 seq 的 combinations，不去重；
            # user2item / sim 内仍使用 set(seq)（与 longest 表里 set(lst) 一致）。
            for i, j in combinations(seq, 2):
                key = (i, j) if i < j else (j, i)
                score = sim(i, j)
                counter[key] += score

        return self._topk_per_item(counter)

    def _build_swing_graph(self) -> dict[int, list[tuple[int, float]]]:
        rows = self._collect_swing_sequences()

        # 官方 SwingReader 默认 swing_version="ali"。
        version = str(self.config.get("swing_version", "ali")).lower()
        if version == "ali":
            return self._build_swing_ali(rows)
        if version == "simple":
            return self._build_swing_simple(rows)
        raise ValueError(f"Unsupported ManCAR swing_version: {version}")

    def _extract_targets(self, batch: dict) -> torch.Tensor:
        labels = batch["labels"]
        if labels.dim() == 1:
            return labels.long()
        if labels.dim() == 2 and labels.size(1) == 1:
            return labels[:, 0].long()
        if labels.dim() == 2:
            idx = (batch["seq_lens"] - 1).view(-1, 1).clamp_min(0)
            return labels.gather(dim=1, index=idx).squeeze(1).long()
        raise ValueError(f"Unexpected labels shape for ManCAR: {tuple(labels.shape)}")

    def _has_multi_position_targets(self, batch: dict) -> bool:
        labels = batch["labels"]
        if labels.dim() != 2 or labels.size(1) <= 1:
            return False
        return bool(labels.ne(self.tokenizer.ignored_label).sum(dim=1).gt(1).any().item())

    def _expand_multi_position_batch(self, batch: dict) -> tuple[dict, torch.Tensor]:
        labels = batch["labels"]
        valid_rows, valid_pos = labels.ne(self.tokenizer.ignored_label).nonzero(as_tuple=True)
        if valid_rows.numel() == 0:
            raise ValueError("ManCAR compression batch has no valid targets.")

        input_ids = batch["input_ids"].index_select(0, valid_rows).clone()
        attention_mask = batch["attention_mask"].index_select(0, valid_rows).clone()
        seq_lens = valid_pos + 1

        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        prefix_mask = positions < seq_lens.unsqueeze(1)
        input_ids = input_ids.masked_fill(~prefix_mask, 0)
        attention_mask = (attention_mask.bool() & prefix_mask).long()

        expanded_batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "seq_lens": seq_lens,
        }
        targets = labels[valid_rows, valid_pos].long()
        return expanded_batch, targets

    def _build_prompt_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        prompt_rows = []
        for row_ids in input_ids.detach().cpu():
            trigger_items = row_ids[-self.trigger_num :].tolist() if self.trigger_num > 0 else []
            prompt_ids: list[int] = []
            for item_id in trigger_items:
                neighbours = [nbr for nbr, _ in self.swing_neighbors.get(int(item_id), [])]
                neighbours = neighbours[: self.item_per_trigger]
                if len(neighbours) < self.item_per_trigger:
                    neighbours = neighbours + [0] * (self.item_per_trigger - len(neighbours))
                prompt_ids.extend(neighbours)
            prompt_rows.append(prompt_ids)
        return torch.tensor(prompt_rows, dtype=torch.long, device=input_ids.device)

    def _build_teacher_ids(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        for row_ids in input_ids.detach().cpu():
            last_item = int(row_ids[-1]) if row_ids.numel() > 0 else 0
            neighbours = [nbr for nbr, _ in self.swing_neighbors.get(last_item, [])]
            neighbours = neighbours[: self.teacher_topk]
            if len(neighbours) < self.teacher_topk:
                neighbours = neighbours + [0] * (self.teacher_topk - len(neighbours))
            rows.append(neighbours)
        return torch.tensor(rows, dtype=torch.long, device=input_ids.device)

    def _embed_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hist_padding_mask = input_ids.ne(0)
        valid_pos_ids = torch.cumsum(hist_padding_mask.long(), dim=1)
        pos_ids = torch.where(hist_padding_mask, valid_pos_ids, torch.zeros_like(valid_pos_ids))
        hist_emb = self.item_embedding(input_ids) + self.position_embedding(pos_ids)

        if self.prompt_len > 0:
            prompt_emb = self.item_embedding(prompt_ids)
            input_emb = torch.cat([prompt_emb, hist_emb], dim=1)
            key_padding_mask = torch.cat(
                [prompt_ids.eq(0), attention_mask.eq(0)],
                dim=1,
            )
        else:
            prompt_emb = hist_emb[:, :0, :]
            input_emb = hist_emb
            key_padding_mask = attention_mask.eq(0)

        return input_emb, key_padding_mask, prompt_emb

    def _prepare_official_padding_mask(
        self,
        input_lens: torch.Tensor,
        prompt_ids: torch.Tensor,
        step: int,
        device: torch.device,
        max_hist_width: int,
    ) -> torch.Tensor:
        """与 ``PromptReaRecBertWrapper._prepare_padding_mask`` 同款（L=max_hist_width+step）。

        ``max_hist_width`` 应恒等于配置里的 ``max_item_seq_len``（左 pad 历史轴固定宽度），
        对应官方常量 ``MAX_ITEM_SEQ_LEN``：改序列最大长只改这一个尺度，几何与官方同源。
        """
        b = input_lens.size(0)
        L = max_hist_width + step
        prompt_pad = prompt_ids.eq(0)
        idx = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(b, L)
        hist_start = L - input_lens.unsqueeze(1)
        hist_pad = idx < hist_start
        combined = torch.cat([prompt_pad, hist_pad], dim=1)
        return combined.unsqueeze(1).unsqueeze(2)

    def _prepare_official_attention_mask(
        self,
        batch_size: int,
        seq_len: int,
        think_len: int,
        device: torch.device,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """与 ``PromptReaRecBertWrapper._prepare_attention_mask`` 同款二维 attention 偏置。"""
        total_len = seq_len + think_len
        mask = torch.zeros((total_len, total_len), device=device, dtype=torch.float32)
        mask[:seq_len, :seq_len] = 1.0
        if think_len > 0:
            mask[-think_len:, -think_len:] = torch.tril(
                torch.ones((think_len, think_len), device=device, dtype=torch.float32)
            )
            mask[seq_len:, :seq_len] = 1.0
        mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, total_len, total_len)
        mask = mask.masked_fill(mask == 0, -1e10).masked_fill(mask == 1, 0.0)
        return mask.masked_fill(padding_mask, -1e10)

    def _attention_mask_for_reason_step(
        self,
        input_lens: torch.Tensor,
        prompt_ids: torch.Tensor,
        seq_len_fixed: int,
        step: int,
        device: torch.device,
        max_hist_width: int,
    ) -> torch.Tensor:
        """Encoder 一步所需的 attention 偏置（step=0 为整段；step>0 为最后一 query 行）。"""
        pad = self._prepare_official_padding_mask(
            input_lens, prompt_ids, step, device, max_hist_width
        )
        full = self._prepare_official_attention_mask(
            input_lens.size(0), seq_len_fixed, step, device, pad
        )
        if step == 0:
            return full
        total = seq_len_fixed + step
        return full[:, :, total - 1 : total, :total]

    def _encode_and_reason(
        self,
        batch: dict,
        noise_factor: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prompt + KV-cache 推理；可选噪声视图对齐官方 PromptReaRecBertWrapper。

        noise_factor>0 时：prefix embedding 沿 batch 维复制一份，自回归步在
        ``cat([clean, clean+noise])`` 后再 LayerNorm/Dropout（与官方顺序一致）。
        损失仅使用干净半批的 states（与官方 ManCAR.loss 一致）。

        历史张量在模型内转为「左 pad」，与官方 ``ITEM_SEQ_ID`` 布局一致后再做 mask 与位置编码。
        """
        input_ids, attention_mask = self._history_to_left_pad(
            batch["input_ids"],
            batch["attention_mask"],
            batch["seq_lens"].long(),
        )
        base_batch_size = input_ids.size(0)
        hist_width = input_ids.size(1)
        if hist_width != self.max_history_len:
            raise ValueError(
                "ManCAR 要求左 pad 后 `input_ids` 宽度等于 `max_item_seq_len`（与官方固定 "
                "`MAX_ITEM_SEQ_LEN` 的张量几何一致）。当前 width="
                f"{hist_width}，配置 max_item_seq_len={self.max_history_len}。"
            )
        seq_lens = batch["seq_lens"].long()
        all_item_embs = self._get_all_item_embs()
        prompt_ids = self._build_prompt_ids(input_ids)
        prefix_emb, _prefix_padding_unused, _ = self._embed_inputs(
            input_ids,
            attention_mask,
            prompt_ids,
        )

        if noise_factor > 0.0:
            prefix_emb = prefix_emb.repeat(2, 1, 1)
            seq_lens = seq_lens.repeat(2)
            prompt_ids = prompt_ids.repeat(2, 1)

        # 与官方一致：seq_len = P + MAX（MAX 即 max_item_seq_len，不随张量偶然宽度变化）。
        seq_len_fixed = self.prompt_len + self.max_history_len
        states_clean: list[torch.Tensor] = []
        current_input = self.wrapper_dropout(self.wrapper_norm(prefix_emb))
        past_kvs = None

        for step in range(self.reason_steps + 1):
            attention_mask_ar = self._attention_mask_for_reason_step(
                seq_lens,
                prompt_ids,
                seq_len_fixed,
                step,
                input_ids.device,
                self.max_history_len,
            )

            encoded, past_kvs, _, _ = self.encoder(
                current_input,
                attention_mask_ar,
                kv_caches=past_kvs,
            )

            if step == 0:
                # 左 padding：历史段宽度为 max_history_len，最后有效列恒为 max_history_len-1。
                last_hist_idx = self.prompt_len + self.max_history_len - 1
                gather_idx = torch.full(
                    (encoded.size(0),),
                    last_hist_idx,
                    device=encoded.device,
                    dtype=torch.long,
                ).clamp_min(0).view(-1, 1, 1).expand(-1, 1, self.hidden_size)
                state_all = encoded.gather(dim=1, index=gather_idx).squeeze(1)
            else:
                state_all = encoded[:, -1, :]

            states_clean.append(state_all[:base_batch_size])

            if step == self.reason_steps:
                break

            feed_state = state_all[:base_batch_size]
            if bool(self.config.get("norm_rescale", True)):
                feed_state = self.thought_adapter(feed_state.unsqueeze(1), all_item_embs).squeeze(1)
            step_ids = torch.full(
                (base_batch_size,),
                fill_value=step,
                dtype=torch.long,
                device=input_ids.device,
            )
            next_token = feed_state.unsqueeze(1) + self.reason_position_embedding(step_ids).unsqueeze(1)
            if noise_factor > 0.0:
                noise = torch.randn_like(next_token) * noise_factor
                next_token = torch.cat([next_token, next_token + noise], dim=0)
            current_input = self.wrapper_dropout(self.wrapper_norm(next_token))

        states = torch.stack(states_clean, dim=1)
        normalized_states = F.normalize(states, dim=-1)
        normalized_item_embs = F.normalize(all_item_embs, dim=-1)
        logits = torch.einsum("btd,nd->btn", normalized_states, normalized_item_embs)
        return logits, states, self._build_teacher_ids(input_ids)

    def _teacher_kl_loss(
        self,
        logits_all: torch.Tensor,
        teacher_ids: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """基于归一化全物品 logits 计算 teacher KL。

        官方 ``loss()`` 里对该函数传入 ``temperature=1.0``；此处用 ``kl_temperature``（默认 1.0）对应。
        """
        batch_size, n_steps, _ = logits_all.shape
        K = teacher_ids.size(1)
        device = logits_all.device
        base_gamma = float(self.config["teacher_gamma"])
        kl_temp = max(float(self.config.get("kl_temperature", 1.0)), 1e-12)
        support_ids = torch.cat([targets.view(-1, 1), teacher_ids], dim=1)
        losses = []
        for step in range(n_steps):
            scores = logits_all[:, step, :] / kl_temp
            log_z = torch.logsumexp(scores, dim=-1)
            sup_scores = scores.gather(1, support_ids)
            logp_sup = sup_scores - log_z.unsqueeze(1)
            gamma = base_gamma * float(n_steps - step)
            rank = torch.arange(K + 1, device=device, dtype=torch.float32)
            teacher_logits = (-rank / max(gamma, 1e-6)).unsqueeze(0).expand(batch_size, -1)
            q_sup = F.softmax(teacher_logits, dim=1)
            logq_sup = torch.log(q_sup.clamp_min(1e-12))
            kl = (q_sup * (logq_sup - logp_sup)).sum(dim=1).mean()
            losses.append(kl)
        return torch.stack(losses).sum()

    def _sample_uniform_negative_item_ids(self, targets: torch.Tensor) -> torch.Tensor:
        """sampled 模式的无放回均匀负采样。"""
        num_real_items = self.dataset.n_items - 1
        if num_real_items <= 1:
            raise ValueError("ManCAR sampled item loss requires at least 2 real items.")
        possible_negatives = num_real_items - 1
        if self.num_negatives > possible_negatives:
            raise ValueError(
                f"Cannot sample {self.num_negatives} unique negatives from "
                f"{possible_negatives} items after excluding each positive target."
            )

        target_offsets = targets.unsqueeze(1) - 1
        sample_scores = torch.rand(targets.size(0), num_real_items, device=targets.device)
        sample_scores.scatter_(1, target_offsets, -torch.inf)
        neg_offsets = sample_scores.topk(self.num_negatives, dim=1).indices
        return neg_offsets + 1

    def _build_item_loss_candidates(self, targets: torch.Tensor) -> torch.Tensor | None:
        """构造 item CE 候选集，语义与 ReaRec 的同名逻辑一致。"""
        if self.item_loss_type == "allitem":
            return None
        if self.item_loss_type == "inbatch":
            return targets
        if self.item_loss_type == "sampled":
            negatives = self._sample_uniform_negative_item_ids(targets)
            return torch.cat([targets.unsqueeze(1), negatives], dim=1)
        raise RuntimeError(f"Unexpected ManCAR item loss type: {self.item_loss_type}")

    def _score_item_candidates(
        self,
        states: torch.Tensor,
        targets: torch.Tensor,
        candidate_item_ids: torch.Tensor | None,
        all_item_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """对 item CE 候选集打分，并返回 CrossEntropyLoss 标签。"""
        states = F.normalize(states, dim=-1)
        if self.item_loss_type == "allitem":
            candidate_embs = F.normalize(all_item_embs, dim=-1)
            logits = torch.einsum("...d,nd->...n", states, candidate_embs)
            if states.dim() == 2:
                labels = targets
            else:
                labels = targets.unsqueeze(1).expand(-1, states.size(1))
            return logits, labels

        if candidate_item_ids is None:
            raise ValueError(f"{self.item_loss_type} item loss requires candidate item ids.")

        if self.item_loss_type == "inbatch":
            candidate_embs = F.normalize(all_item_embs.index_select(0, candidate_item_ids), dim=-1)
            logits = torch.matmul(states, candidate_embs.transpose(0, 1))
            labels_1d = torch.arange(targets.size(0), device=targets.device)
            if states.dim() == 2:
                labels = labels_1d
            else:
                labels = labels_1d.unsqueeze(1).expand(-1, states.size(1))
            return logits, labels

        if self.item_loss_type == "sampled":
            candidate_embs = F.normalize(all_item_embs[candidate_item_ids], dim=-1)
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

        raise RuntimeError(f"Unexpected ManCAR item loss type: {self.item_loss_type}")

    def _candidate_ce_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float | torch.Tensor,
    ) -> torch.Tensor:
        """统一计算候选集 softmax CE。"""
        if isinstance(temperature, torch.Tensor):
            logits = logits / temperature.view(1, -1, 1)
        else:
            logits = logits / temperature
        return self.loss_fct(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )

    def forward(self, batch: dict, return_loss: bool = True) -> ManCAROutput:
        targets = None
        if return_loss and self._has_multi_position_targets(batch):
            batch, targets = self._expand_multi_position_batch(batch)
        elif return_loss:
            targets = self._extract_targets(batch)

        noise_factor = 0.0
        if return_loss and self.training:
            noise_factor = float(self.config.get("noise_factor", 0.0))

        logits_all, states, teacher_ids = self._encode_and_reason(
            batch,
            noise_factor=noise_factor,
        )
        final_logits = logits_all[:, -1, :]

        if not return_loss:
            return ManCAROutput(loss=None, logits=final_logits, states=states)

        if torch.any(targets <= 0):
            raise ValueError("ManCAR targets must be positive item ids.")

        # temp_scales = temperature * arange(1, T+1)**power。
        # item CE 的候选集由 rearec_item_loss_type 控制，候选数记为 C：
        # allitem: C=N；inbatch: C=B；sampled: C=K+1。
        # 仍保持一次 CrossEntropyLoss 聚合所有 reasoning step，不先按步再 mean。
        base_temp = float(self.config["temperature"])
        temp_power = float(self.config["ce_temperature_power"])
        n_steps = logits_all.size(1)
        device = logits_all.device
        dtype = logits_all.dtype
        steps = torch.arange(1, n_steps + 1, device=device, dtype=dtype)
        temp_scales = base_temp * (steps**temp_power)
        candidate_item_ids = self._build_item_loss_candidates(targets)
        item_logits, item_labels = self._score_item_candidates(
            states,
            targets,
            candidate_item_ids,
            self._get_all_item_embs(),
        )
        ce_loss = self._candidate_ce_loss(item_logits, item_labels, temp_scales)
        kl_loss = self._teacher_kl_loss(logits_all, teacher_ids, targets)

        # 对齐官方源码：最终 loss = pl_weight * progressive CE + thinking_sup KL。
        # run.sh 里虽然声明了 0.5，但脚本没有显式把该值传进 main.py。
        loss = float(self.config["ce_weight"]) * ce_loss + float(self.config["kl_weight"]) * kl_loss

        return ManCAROutput(loss=loss, logits=item_logits[:, -1, :], states=states)

    @torch.no_grad()
    def _adaptive_logits(self, logits_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, n_steps, _ = logits_all.shape
        kl_all = torch.full((batch_size, n_steps), float("inf"), device=logits_all.device)
        prev_probs = None
        for step in range(n_steps):
            probs = F.softmax(logits_all[:, step, :], dim=-1)
            if prev_probs is not None:
                kl_all[:, step] = F.kl_div(
                    torch.log(probs.clamp_min(1e-12)),
                    prev_probs,
                    reduction="none",
                ).sum(dim=-1)
            prev_probs = probs

        # 可选对齐官方 inference_test() helper：当相邻 student distribution 的 KL
        # 低于阈值时提前停止。默认评估路径仍走最后一步 logits。
        stop_mask = kl_all < float(self.config["kl_threshold"])
        min_steps = int(self.config["infer_min_steps"])
        if min_steps > 0:
            stop_mask[:, :min_steps] = False

        first_stop = stop_mask.float().argmax(dim=1)
        has_stop = stop_mask.any(dim=1)
        fallback = torch.full_like(first_stop, n_steps - 1)
        stop_t = torch.where(has_stop, first_stop, fallback)
        final_logits = logits_all[torch.arange(batch_size, device=logits_all.device), stop_t]
        return final_logits, stop_t

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences: int = 10):
        logits_all, _, _ = self._encode_and_reason(batch, noise_factor=0.0)
        if bool(self.config.get("adaptive_infer", False)):
            logits, _ = self._adaptive_logits(logits_all)
        else:
            logits = logits_all[:, -1, :]
        logits[:, 0] = -torch.inf
        return logits.topk(n_return_sequences, dim=-1).indices
