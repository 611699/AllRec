"""Local copy of AllRec SASRec_plus for GenPlugin CF retrieval."""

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
        # 2. 因果 mask 已按 AllRec 固定的历史窗口长度在初始化时创建。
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

from dataclasses import dataclass
from transformers.utils import ModelOutput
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


class CollaborativeSASRec(AbstractModel):
    """
    使用单层因果自注意力编码用户历史, 并对全量 item embedding 做 InfoNCE 分类的 SASRec 变体.

    张量记号:
        B: batch_size.
        L: 历史序列长度, 默认来自 config["max_item_seq_len"].
        D: item embedding 维度, 即 config["n_embd"].
        N: 当前 batch 中 labels != -100 的有效监督位置数.

    训练约定:
        item id 0 预留给 [PAD], 不参与候选集.
        因此全量候选矩阵使用 self.item_embs.weight[1:], 对应的监督标签也需要减 1.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(CollaborativeSASRec, self).__init__(config, dataset, tokenizer)
        self.logger = getLogger()
        self.log("CollaborativeSASRec init")
        self.config = config

        # item embedding 的第 0 行对应 [PAD]. 有效 item id 范围为 [1, dataset.n_items - 1].
        self.item_embs = nn.Embedding(dataset.n_items, config["n_embd"]).to(self.config['device'])
        # 位置 embedding 覆盖 [0, max_history_sequence_len - 1].
        self.position_embs = nn.Embedding(tokenizer.max_history_sequence_len, config["n_embd"]).to(self.config['device'])
        nn.init.normal_(self.item_embs.weight, mean=0.0, std=config["initializer_range"])
        nn.init.normal_(self.position_embs.weight, mean=0.0, std=config["initializer_range"])

        self.embd_dropout = nn.Dropout(config["embd_pdrop"], inplace=False)
        # 当前实现只堆叠 1 个自定义 GPT2 风格 block.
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
        # SASRec_plus saves this lazy buffer after its first forward. A fresh RAR
        # model must also accept trained weights before any collaborative forward.
        length = tokenizer.max_history_sequence_len
        mask = torch.ones((1, 1, length, length), dtype=torch.bool).tril()
        self.GPT2Block.register_buffer("causal_mask", mask)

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

        # 2. 统计 embedding 参数量, 包含 item embedding 和 position embedding.
        emb_params = sum(
            p.numel() for p in self.item_embs.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embs.parameters() if p.requires_grad
        )

        # 3. 统计非 embedding 参数量.
        non_emb_params = total_params - emb_params

        # 4. 以对齐格式返回摘要字符串.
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
        前向编码用户历史序列, 并在需要时计算全量 item 分类损失.

        参数:
            batch: dict.
                input_ids: torch.LongTensor, [B, L]. 0 表示 [PAD], 其余值是 item id.
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L]. 1 表示有效历史位置, 0 表示 padding.
                labels: torch.LongTensor, [B, L], 仅在 return_loss=True 时必需. 有效位置存储目标 item id, 无效位置为 -100.
                seq_lens: torch.LongTensor, [B]. 仅 generate 使用, 表示每个样本的有效历史长度.
            return_loss: bool. 为 True 时计算 InfoNCE 风格的全量 item 分类损失, 为 False 时只返回隐藏状态.

        返回:
            CustomGPT2BlockOutput.
                last_hidden_state: torch.FloatTensor, [B, L, D].
                final_states: torch.FloatTensor, [B, L, D].
                attn_probs: torch.FloatTensor, [B, H, L, L].
                loss: torch.FloatTensor 标量, 仅在 return_loss=True 时写入.
        """

        input_embs = self.item_embs(batch['input_ids']) # [B, L, D]

        # 按列生成位置索引, 再广播到整个 batch.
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

            # 仅保留 tokenizer 标记为有效监督的位置. label_mask 的长度为 B * L.
            label_mask = batch['labels'].view(-1) != -100 # [B * L]
            selected_states = final_states.view(-1, self.config["n_embd"])[label_mask] # [N, D]
            selected_states = F.normalize(selected_states, dim=-1)

            # 去掉第 0 行 [PAD] embedding, 保留真实 item 候选集.
            item_embs = self.item_embs.weight[1:] # [n_items - 1, D]
            item_embs = F.normalize(item_embs, dim=-1)

            item_logits = torch.matmul(
                selected_states, # [N, D]
                item_embs.T # [D, n_items - 1]
            )/self.temperature # [N, n_items - 1]

            # labels 原始取值范围为 [1, n_items - 1]. 减 1 后对齐到 logits 的列索引 [0, n_items - 2].
            item_labels = batch['labels'].view(-1)[label_mask]-1 # [N]

            loss = self.loss_fct(item_logits, item_labels)
            outputs.loss = loss
            # 这两个字段为兼容其他模型输出结构而保留, 当前实现不单独计算.
            outputs.loss_ce = None
            outputs.loss_uniformity = None

        return outputs

    def generate(self, batch, n_return_sequences=1,generate_heatmap: bool = False):
        """
        基于每个样本最后一个有效历史位置的隐藏状态, 检索 top-k 推荐结果.

        参数:
            batch: dict.
                input_ids: torch.LongTensor, [B, L].
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
                seq_lens: torch.LongTensor, [B]. 每个样本的有效历史长度, 不含 padding.
            n_return_sequences: int. 返回的 top-k 个 item 数量.
            generate_heatmap: bool. 当前未使用, 仅为接口兼容保留.

        返回:
            torch.LongTensor, [B, K]. 其中 K = n_return_sequences.
            返回值位于原始 item id 空间, 已跳过 [PAD] 的 id 0.
        """
        # 先复用 forward 得到整段历史的隐藏状态.
        outputs = self.forward(batch, return_loss=False)

        final_states = outputs.final_states # [B, L, D]
        states = final_states.gather(
            dim=1,
            index=(batch['seq_lens']-1).view(-1,1,1).expand(-1,1,self.config['n_embd'])
        ).squeeze(1) # [B, D], 取每条序列最后一个非 padding 位置.
        states = F.normalize(states, dim=-1)

        item_embs = self.item_embs.weight[1:] # [n_items - 1, D]
        item_embs = F.normalize(item_embs, dim=-1)

        item_logits = torch.matmul(
            states, # [B, D]
            item_embs.T # [D, n_items - 1]
        ) # [B, n_items - 1]
        preds = item_logits.topk(n_return_sequences, dim=-1).indices+1
        return preds # [B, n_return_sequences]
