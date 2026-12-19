# DuoRec 在 AllRec 中的实现. 包含顺序编码器, 语义增强数据接口和对比学习分支.

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from logging import getLogger
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer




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


@dataclass
class DuoRecOutput:
    """
    DuoRec 前向输出容器.

    字段:
        loss: torch.FloatTensor 标量或 None.
    """
    loss: Optional[torch.Tensor] = None


class DuoRec(AbstractModel):
    """
    DuoRec 顺序推荐模型.

    主要包含三部分:
        - 基于 Transformer 的历史序列编码器.
        - next-item 主任务分类头.
        - 可选的 dropout view 与 semantic view 对比学习分支.

    记号约定:
        B: batch_size.
        L: 历史序列长度.
        H: hidden_size.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super().__init__(config, dataset, tokenizer)
        self.logger = getLogger()

        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise NotImplementedError(
                "DuoRec only supports tokenizer_datasets_mode='slide_window'."
            )

        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]
        self.inner_size = config["inner_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = config["layer_norm_eps"]

        # dropout view 对比分支的损失权重.
        self.lmd = config["lambda"]

        # semantic view 对比分支的损失权重.
        self.lmd_sem = config["lambda_sem"]
        self.initializer_range = config["initializer_range"]
        # 主任务损失类型. 当前实现仅支持 CE.
        self.main_loss_type = config["main_loss_type"]
        # 主任务候选物品范围: batch 表示当前 batch 内目标 item 集合, all 表示全物品.
        self.main_loss_candidate_scope = self._normalize_main_loss_candidate_scope(
            str(config.get("main_loss_candidate_scope", "batch"))
        )
        # 主任务 logits 的温度参数.
        self.item_tau = float(config["item_tau"])

        # item_embedding[0] 对应 [PAD].
        self.item_embedding = nn.Embedding(dataset.n_items, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(tokenizer.max_history_sequence_len, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
        )

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.main_loss_type == "CE":
            self.main_loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['CE']!")

        # contrast_mode 决定启用哪类对比学习分支.
        self.contrast_mode = config["contrast_mode"]

        # 用户表示对比的温度参数.
        self.user_tau = config["user_tau"]

        # 对比学习相似度函数类型, 支持 "dot" 与 "cos".
        self.sim = config["sim"]

        # 默认训练 batch size, 用于缓存标准尺寸的负样本 mask.
        self.batch_size = config["train_batch_size"]

        # 预先构造默认 batch_size 下的 InfoNCE 负样本 mask.
        self.mask_default = self.mask_correlated_samples(
            batch_size=self.batch_size
        )

        # 对比学习分支统一使用 CrossEntropyLoss. 每行第 0 列是正样本 logit.
        self.aug_nce_fct = nn.CrossEntropyLoss()


        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_attention_mask(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        为顺序推荐场景构造 padding + causal 联合 attention mask.

        参数:
            item_seq: torch.LongTensor, [B, L]. 0 表示 [PAD].

        返回:
            torch.FloatTensor, [B, 1, L, L]. 可直接加到 attention score 上.
        """
        # padding 位置为 0, 真实 item 位置为 1.
        attention_mask = (item_seq > 0).long()

        # 先扩成 [B, 1, 1, L], 便于与因果 mask 组合.
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # 序列长度 L.
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)

        # 构造因果 mask. 只能看当前位置和更早的位置.
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long().to(item_seq.device)

        # 组合 padding mask 与因果 mask.
        extended_attention_mask = extended_attention_mask * subsequent_mask

        # 转成与模型参数一致的 dtype.
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)

        # 可见位置变 0, 不可见位置变为很大负数.
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        return extended_attention_mask

    def forward_seq(self, item_seq: torch.Tensor, item_seq_len: torch.Tensor) -> torch.Tensor:
        """
        对一批历史 item 序列做编码, 返回每条序列最后一个有效位置的表示.

        参数:
            item_seq: torch.LongTensor, [B, L].
            item_seq_len: torch.LongTensor, [B]. 每条样本的有效历史长度.

        返回:
            torch.FloatTensor, [B, H].
        """
        # 生成位置 id: [L] -> [B, L].
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)

        # 位置 embedding: [B, L] -> [B, L, H].
        position_embedding = self.position_embedding(position_ids)

        # item embedding: [B, L] -> [B, L, H].
        item_emb = self.item_embedding(item_seq)

        # 融合 item embedding 和 position embedding.
        input_emb = item_emb + position_embedding

        # 输入层归一化 + dropout.
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        # 构造 attention mask, 同时屏蔽 PAD 和未来位置.
        extended_attention_mask = self.get_attention_mask(item_seq)

        # Transformer 编码器返回逐层输出列表.
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)

        # 取最后一层输出 [B, L, H].
        output = trm_output[-1]

        # gather 最后一个有效位置. item_seq_len - 1 是最后一个真实 item 的索引.
        idx = (item_seq_len - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))

        # 从 [B, L, H] 中取出最后有效位置, 得到 [B, H].
        output = output.gather(dim=1, index=idx).squeeze(1)

        return output

    def _extract_pos_items(self, batch: dict) -> torch.Tensor:
        """
        从 batch["labels"] 中抽取每条样本的目标 item id.

        支持:
            - [B]
            - [B, 1]
            - [B, L], 此时目标位于 `seq_lens - 1`.
        """
        # 从 batch["labels"] 中取出每条样本的目标 item id.
        labels = batch["labels"]

        # 情况 1:labels 形状是 [B]
        # 说明每条样本已经直接对应一个正样本 item
        if labels.ndim == 1:
            return labels.to(dtype=torch.long)

        # 情况 2:labels 形状是 [B, 1]
        # 说明每条样本虽然多了一维,但本质还是一个正样本 item
        if labels.ndim == 2 and labels.size(1) == 1:
            return labels[:, 0].to(dtype=torch.long)

        # 情况 3:labels 形状是 [B, L]
        # 对应 slide_window 模式
        # 每条样本的正样本 item 位于 seq_lens-1 这个位置
        if labels.ndim == 2:
            idx = (batch["seq_lens"] - 1).view(-1, 1)
            return labels.gather(dim=1, index=idx).squeeze(1).to(dtype=torch.long)

        # 其他形状不支持.
        raise ValueError(f"Unexpected labels shape: {tuple(labels.shape)}")

    def _normalize_main_loss_candidate_scope(self, main_loss_candidate_scope: str) -> str:
        """
        规范化主任务候选物品范围配置.

        支持:
            - "batch" / "in_batch": 仅使用当前 batch 的目标 item 作为候选.
            - "all" / "full": 使用全物品表作为候选.
        """
        normalized = main_loss_candidate_scope.strip().lower().replace("-", "_")
        if normalized in {"batch", "in_batch"}:
            return "batch"
        if normalized in {"all", "full"}:
            return "all"
        raise ValueError(
            "DuoRec main_loss_candidate_scope must be one of "
            "{'batch', 'in_batch', 'all', 'full'}."
        )

    def _compute_main_loss(self, seq_output: torch.Tensor, pos_items: torch.Tensor) -> torch.Tensor:
        """
        计算主任务 next-item 分类损失.

        - batch 模式: 仅在当前 batch 的目标 item 上做 softmax, 保留重复 item.
        - all 模式: 在全物品表上做 softmax.
        """
        if self.main_loss_candidate_scope == "all":
            # 全物品 embedding 表, 形状为 [n_items, H].
            candidate_item_emb = self.item_embedding.weight
            targets = pos_items
        else:
            # batch 模式直接使用当前 batch 的目标 item 作为候选, 保留重复 item.
            candidate_item_emb = self.item_embedding(pos_items)
            targets = torch.arange(pos_items.size(0), device=pos_items.device)

        # 主任务分类 logits:
        # - batch 模式: [B, B].
        # - all 模式:   [B, n_items].
        logits = torch.matmul(seq_output, candidate_item_emb.transpose(0, 1)) / self.item_tau

        # batch 模式下 targets 是 [0, B) 的列索引; all 模式下 targets 是原始 item id.
        return self.main_loss_fct(logits, targets)

    def forward(self, batch: dict, return_loss: bool = True) -> DuoRecOutput:
        """
        DuoRec 前向过程. 在需要时同时计算主任务损失与对比学习损失.

        参数:
            batch: dict.
                input_ids: torch.LongTensor, [B, L].
                seq_lens: torch.LongTensor, [B].
                labels: torch.LongTensor, [B], [B, 1] 或 [B, L].
                sem_aug: torch.LongTensor, [B, L]. 仅语义增强模式使用.
                sem_aug_lengths: torch.LongTensor, [B]. 仅语义增强模式使用.
            return_loss: bool. 为 False 时仅执行编码流程并返回空 loss 容器.

        返回:
            DuoRecOutput. `loss` 为标量张量或 None.
        """
        # 取输入序列和对应长度.
        item_seq = batch["input_ids"]
        item_seq_len = batch["seq_lens"]

        # 编码序列, 得到每条样本最后一个有效位置的表示 [B, H].
        seq_output = self.forward_seq(item_seq, item_seq_len)

        # 先构造输出对象.
        outputs = DuoRecOutput(loss=None)

        # 如果当前不需要 loss, 直接返回.
        if not return_loss:
            return outputs

        # 每条样本对应的目标 item id, 形状为 [B].
        pos_items = self._extract_pos_items(batch)

        # 主任务损失, 支持 batch 内候选或全物品候选两种模式.
        loss = self._compute_main_loss(seq_output, pos_items)

        # 1. dropout view 对比分支.
        if self.contrast_mode in ["dropout_and_semantic", "dropout_only"]:
            # 对同一输入再次编码, 依靠 dropout 差异形成第二视图.
            aug_seq_output = self.forward_seq(item_seq, item_seq_len)

            # 构造 InfoNCE 的 logits 与标签.
            nce_logits, nce_labels = self.info_nce(
                seq_output, aug_seq_output, temp=self.user_tau, batch_size=item_seq_len.shape[0], sim=self.sim
            )

            # 把无监督对比损失加到总损失上.
            loss = loss + self.lmd * self.aug_nce_fct(nce_logits, nce_labels)

        # 2. semantic view 对比分支.
        if self.contrast_mode in ["dropout_and_semantic", "semantic_only"]:
            # 语义增强样本来自相同 target item 的其他序列.
            sem_aug = batch["sem_aug"]
            sem_aug_lengths = batch["sem_aug_lengths"]

            # 编码语义正样本序列, 得到 [B, H].
            sem_aug_seq_output = self.forward_seq(sem_aug, sem_aug_lengths)

            # 原序列表示与语义正样本表示做 InfoNCE.
            sem_nce_logits, sem_nce_labels = self.info_nce(
                seq_output, sem_aug_seq_output, temp=self.user_tau, batch_size=item_seq_len.shape[0], sim=self.sim
            )

            # 把语义对比损失加到总损失上.
            loss = loss + self.lmd_sem * self.aug_nce_fct(sem_nce_logits, sem_nce_labels)

        # 3. dropout view 与 semantic view 的交叉对比分支.
        if self.contrast_mode == "dropout_vs_semantic":
            # 对原序列再次编码, 得到 dropout view.
            aug_seq_output = self.forward_seq(item_seq, item_seq_len)

            # 取语义正样本序列.
            sem_aug = batch["sem_aug"]
            sem_aug_lengths = batch["sem_aug_lengths"]

            # 编码语义正样本, 得到 semantic view.
            sem_aug_seq_output = self.forward_seq(sem_aug, sem_aug_lengths)

            # 此处对比的是 dropout view 与 semantic view.
            sem_nce_logits, sem_nce_labels = self.info_nce(
                aug_seq_output, sem_aug_seq_output, temp=self.user_tau, batch_size=item_seq_len.shape[0], sim=self.sim
            )

            # 把该分支的对比损失加到总损失上.
            loss = loss + self.lmd_sem * self.aug_nce_fct(sem_nce_logits, sem_nce_labels)

        # 写回最终 loss.
        outputs.loss = loss
        return outputs

    def mask_correlated_samples(self, batch_size):
        """
        构造 InfoNCE 的负样本布尔 mask.

        返回:
            torch.BoolTensor, [2B, 2B]. False 表示自己或正样本配对位置.
        """
        # 拼接 z_i 和 z_j 后总样本数为 N = 2B.
        N = 2 * batch_size

        # True 表示该位置默认可作为负样本.
        mask = torch.ones((N, N), dtype=bool)

        # 去掉自己和自己的主对角线位置.
        mask = mask.fill_diagonal_(0)

        # 去掉跨两组视图的正样本配对位置.
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0

        return mask

    def info_nce(self, z_i, z_j, temp, batch_size, sim="dot"):
        """
        计算一组对比视图的 InfoNCE 分类 logits 与标签.

        参数:
            z_i: torch.FloatTensor, [B, H].
            z_j: torch.FloatTensor, [B, H].
            temp: float. 温度系数.
            batch_size: 当前实际 batch 大小 B.
            sim: 相似度类型, 支持 "dot" 与 "cos".

        返回:
            tuple:
                logits: torch.FloatTensor, [2B, 2B - 1].
                labels: torch.LongTensor, [2B]. 所有值均为 0.
        """
        # 拼接两组视图后总样本数为 N = 2B.
        N = 2 * batch_size

        # 按 batch 维拼接成 [2B, H].
        z = torch.cat((z_i, z_j), dim=0)

        # 计算两两相似度矩阵 [2B, 2B].
        if sim == "cos":
            # 余弦相似度.
            sim_mat = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp
        elif sim == "dot":
            # 点积相似度.
            sim_mat = torch.mm(z, z.T) / temp
        else:
            raise ValueError(f"Invalid sim: {sim}")

        # 取正样本对的相似度. z_i 的第 i 个样本对应 z_j 的第 i 个样本.
        sim_i_j = torch.diag(sim_mat, batch_size)   # 上偏移 B 的对角线,形状 [B]
        sim_j_i = torch.diag(sim_mat, -batch_size)  # 下偏移 B 的对角线,形状 [B]

        # 组合两个方向的正样本相似度, 得到 [2B, 1].
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)

        # 构造负样本 mask, 去掉自己和对应正样本.
        if batch_size != self.batch_size:
            mask = self.mask_correlated_samples(batch_size)
        else:
            mask = self.mask_default

        # 取出所有负样本相似度, 形状为 [2B, 2B - 2].
        negative_samples = sim_mat[mask].reshape(N, -1)

        # 第 0 列放正样本, 其余列放负样本, 所以标签全为 0.
        labels = torch.zeros(N).to(positive_samples.device).long()

        # 拼接成最终分类 logits, 形状为 [2B, 2B - 1].
        logits = torch.cat((positive_samples, negative_samples), dim=1)

        return logits, labels

    def generate(self, batch: dict, n_return_sequences: int = 10):
        """
        评测接口. 返回每个样本的 top-k 推荐 item id.

        参数:
            batch: dict, 至少包含 `input_ids` 和 `seq_lens`.
            n_return_sequences: 返回的 top-k 个 item 数量.

        返回:
            torch.LongTensor, [B, K]. item id 范围为 [1, n_items - 1], 0 预留给 [PAD].
        """
        item_seq = batch["input_ids"]
        item_seq_len = batch["seq_lens"]
        seq_output = self.forward_seq(item_seq, item_seq_len)
        item_embs = self.item_embedding.weight[1:]
        scores = torch.matmul(seq_output, item_embs.transpose(0, 1))
        return scores.topk(n_return_sequences, dim=-1).indices + 1
