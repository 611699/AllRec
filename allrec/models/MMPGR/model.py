from logging import getLogger
import math
from typing import Optional, List
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

# 这行代码导入了 Python 标准库中的 `dataclass` 装饰器,它用于简化类的定义,
# 自动为类生成一些常见的方法(如 `__init__`,`__repr__`,`__eq__` 等).
# 它通常用于表示一些数据结构类,减少样板代码,提高代码可读性和可维护性.
from dataclasses import dataclass
# 这行代码从 `transformers` 库中导入了 `ModelOutput` 类.
# `ModelOutput` 是 Hugging Face `transformers` 库中用于封装模型输出的基类,
# 它通常用来作为模型推理(如前向传播)返回值的基类,并提供便于扩展的接口,
# 使得返回的模型输出更具可读性,支持额外字段的添加(如损失,注意力概率等).
from transformers.utils import ModelOutput


@dataclass
class CustomGPT2BlockOutput(ModelOutput):
    # Optional[X] 等价于 Union[X, None],意思是"要么是 X 类型,要么是 None".
    loss: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    attn_scores: Optional[torch.FloatTensor] = None
    final_states: Optional[torch.FloatTensor] = None
    modal_fusion_final_states: Optional[torch.FloatTensor] = None
    loss_ce: Optional[torch.FloatTensor] = None
    loss_uniformity: Optional[torch.FloatTensor] = None
    loss_similarity_mse: Optional[torch.FloatTensor] = None
    v: Optional[torch.FloatTensor] = None  # [B, nH, L, D]


class ResBlock(nn.Module):
    """
    残差块 (Residual Block) 模块.

    功能:
        - 对输入张量 x 先做一次线性变换(Linear)
        - 再经过 SiLU 激活函数
        - 与原始输入 x 相加,形成残差连接 (residual connection)

    作用:
        - 保持输入和输出的维度一致
        - 通过残差结构避免深层网络训练中的梯度消失/梯度爆炸问题
        - 与 GPT/LLaMA 等模型的残差结构保持一致性

    参数:
        hidden_size (int): 输入和输出张量的隐藏维度 (d_model).
                          比如在 RPG 模型中等于 config['n_embd'].
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        torch.nn.init.zeros_(self.linear.weight)
        self.activation_fun = nn.SiLU()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        return x+self.activation_fun(self.linear(self.norm(x)))


class CustomGPT2Block(nn.Module):
    """
    MMPGR 中使用的单层 GPT2 风格自注意力块.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.hidden_size = config["n_embd"]
        self.num_heads = config["n_head"]
        self.head_dim = self.hidden_size//self.num_heads
        assert self.head_dim * \
            self.num_heads == self.hidden_size, "hidden_size must be divisible by num_heads"

        # === 1️⃣ LayerNorm 层 ===
        self.ln_1 = nn.LayerNorm(
            self.hidden_size, eps=config['layer_norm_epsilon'], elementwise_affine=True)

        # === 2️⃣ Attention 模块 ===
        self.c_attn_q = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_attn_k = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_attn_v = nn.Linear(self.hidden_size, self.hidden_size)
        self.c_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.attn_dropout = nn.Dropout(config['attn_pdrop'], inplace=False)
        self.resid_dropout = nn.Dropout(config['resid_pdrop'], inplace=False)

        # === 3️⃣ 第二个 LayerNorm 层 ===
        self.ln_2 = nn.LayerNorm(
            self.hidden_size, eps=config['layer_norm_epsilon'], elementwise_affine=True)

        # === 4️⃣ MLP 模块 ===
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, config['n_inner']),
            nn.GELU(),
            nn.Linear(config['n_inner'], self.hidden_size),
            nn.Dropout(config['resid_pdrop'], inplace=False)
        )

        # === 初始化(与 GPT2 相同) ===
        for module in [self.c_attn_q, self.c_attn_k, self.c_attn_v, self.c_proj, self.mlp[0], self.mlp[2]]:
            nn.init.normal_(module.weight, mean=0.0,
                            std=config['initializer_range'])
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量 x 按照最后一个维度拆分成多个头,每个头的维度为 head_dim.
        参数:
            x: torch.Tensor [B, L, hidden_size]
        返回:
            x: torch.Tensor [B, num_heads, L, head_dim]
        """
        B, L, D = x.size()
        # [B, num_heads, L, head_dim]
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量 x 按照第二个维度合并多个头,每个头的维度为 head_dim.
        参数:
            x: torch.Tensor [B, num_heads, L, head_dim]
        返回:
            x: torch.Tensor [B, L, hidden_size]
        """
        B, nH, L, D = x.size()
        # [B, L, hidden_size]
        return x.transpose(1, 2).contiguous().view(B, L, nH*D)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        参数:
            q: [B, num_heads, L, head_dim]
            k: [B, num_heads, L, head_dim]
            v: [B, num_heads, L, head_dim]
            attention_mask: optional, shape [B, L]
        返回:
            out: [B, L, D]
        """
        B, nH, L, D = q.size()
        # === 1️⃣ 注意力分数 ===
        # [B, num_heads, L, L]
        attn_scores = torch.matmul(
            q, k.transpose(-1, -2))/math.sqrt(self.head_dim)
        # === 2️⃣ 构造单向(causal)mask ===
        # causal_mask[i, j] = True if j <= i else False
        if not hasattr(self, "causal_mask"):
            mask = torch.tril(torch.ones((L, L), device=q.device, dtype=torch.bool)).unsqueeze(
                0).unsqueeze(0)  # [1, 1, L, L]
            self.register_buffer("causal_mask", mask)
        # === 3️⃣ 构造padding mask ===
        padding_mask = attention_mask.bool().unsqueeze(1).unsqueeze(
            2).expand(-1, nH, L, -1)  # [B, num_heads, L, L]
        # === 4️⃣ 合并mask ===
        combined_mask = self.causal_mask & padding_mask  # [B, num_heads, L, L]
        # === 5️⃣ 应用mask ===
        attn_scores = attn_scores.masked_fill(
            ~combined_mask, float("-inf"))  # [B, num_heads, L, L]
        # === 6️⃣ softmax+dropout ===
        attn_probs = F.softmax(attn_scores, dim=-1)  # [B, num_heads, L, L]
        attn_probs = self.attn_dropout(attn_probs)  # [B, num_heads, L, L]
        # === 7️⃣ 加权求和 ===
        out = torch.matmul(attn_probs, v)  # [B, num_heads, L, head_dim]
        return out, attn_scores

    def forward(self, q_input: torch.Tensor, k_input: torch.Tensor, v_input: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        参数:
            q_input: [B, L, D]
            k_input: [B, L, D]
            v_input: [B, L, D]
            attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L]. 1 表示有效 token, 0 表示 padding.
        返回:
            out: [B, L, D]
        """
        # === 1️⃣ LayerNorm ===
        residual = v_input
        q_norm = self.ln_1(q_input)  # [B, L, D]
        k_norm = self.ln_1(k_input)  # [B, L, D]
        v_norm = self.ln_1(v_input)  # [B, L, D]
        # === 2️⃣ Q/K/V 线性投影 ===
        # [B, num_heads, L, head_dim]
        q = self._split_heads(self.c_attn_q(q_norm))
        k = self._split_heads(self.c_attn_k(k_norm))
        v = self._split_heads(self.c_attn_v(v_norm))
        # === 3️⃣ 注意力计算 ===
        # [B, num_heads, L, head_dim], [B, num_heads, L, L]
        attn_output, attn_scores = self._attention(q, k, v, attention_mask)
        # === 4️⃣ 合并多头输出 ===
        attn_output = self._merge_heads(attn_output)  # [B,L,D]
        attn_output = self.c_proj(attn_output)  # [B,L,D]
        # attn_output = self.resid_dropout(attn_output)  # [B,L,D]
        # === 5️⃣ 残差连接 (Attention) ===
        x = residual + attn_output
        x = self.resid_dropout(x)
        # === 6️⃣ 第二层 LayerNorm + MLP ===
        x = x + self.mlp(self.ln_2(x))
        outputs = CustomGPT2BlockOutput(
            last_hidden_state=x,
            attn_scores=attn_scores,
            v=v,  # [B, nH, L, D]
        )
        return outputs


class CrossAttentionGPT2Block(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.hidden_size = config["n_embd"]
        self.num_heads = config["n_head"]
        self.head_dim = self.hidden_size//self.num_heads
        assert self.head_dim * \
            self.num_heads == self.hidden_size, "hidden_size must be divisible by num_heads"

        self.c_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.attn_dropout = nn.Dropout(config['attn_pdrop'], inplace=False)
        self.resid_dropout = nn.Dropout(config['resid_pdrop'], inplace=False)
        self.ln_1 = nn.LayerNorm(
            self.hidden_size, eps=config['layer_norm_epsilon'], elementwise_affine=True)

        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, config['n_inner']),
            nn.GELU(),
            nn.Linear(config['n_inner'], self.hidden_size),
            nn.Dropout(config['resid_pdrop'], inplace=False)
        )

        for module in [self.c_proj, self.mlp[0], self.mlp[2]]:
            nn.init.normal_(module.weight, mean=0.0,
                            std=config['initializer_range'])
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, v: torch.Tensor, attention_mask: torch.Tensor, attention_scores: Optional[torch.FloatTensor] = None) -> torch.Tensor:
        """
        参数:
            v: [B, nH, L, D]
            attention_mask: optional, shape [B, L]
            attention_scores: optional, shape [B, num_heads, L, L]
        返回:
            out: [B, L, D]
        """
        B, nH, L, D = v.size()
        # === 1️⃣ LayerNorm ===
        residual = v

        attn_probs = F.softmax(attention_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        out = torch.matmul(attn_probs, v)  # [B, nH, L, head_dim]
        out = self._merge_heads(out)  # [B, L, D]
        out = self.c_proj(out)  # [B, L, D]
        residual = self._merge_heads(residual)  # [B, L, D]
        out = residual + out  # [B, L, D]
        out = self.resid_dropout(out)  # [B, L, D]
        out = out + self.mlp(self.ln_1(out))  # [B, L, D]
        outputs = CustomGPT2BlockOutput(
            last_hidden_state=out,
        )
        return outputs

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量 x 按照最后一个维度拆分成多个头,每个头的维度为 head_dim.
        参数:
            x: torch.Tensor [B, L, hidden_size]
        返回:
            x: torch.Tensor [B, num_heads, L, head_dim]
        """
        B, L, D = x.size()
        # [B, num_heads, L, head_dim]
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量 x 按照第二个维度合并多个头,每个头的维度为 head_dim.
        参数:
            x: torch.Tensor [B, num_heads, L, head_dim]
        返回:
            x: torch.Tensor [B, L, hidden_size]
        """
        B, nH, L, D = x.size()
        # [B, L, hidden_size]
        return x.transpose(1, 2).contiguous().view(B, L, nH*D)


class MMPGR(AbstractModel):
    """
    融合多模态信息与 GPT2 风格时序编码器的生成式顺序推荐模型.
    """
    def __init__(self, config: dict, dataset: AbstractDataset, tokenizer: AbstractTokenizer):
        super(MMPGR, self).__init__(config, dataset, tokenizer)
        self.item_id2tokens = self._map_item_tokens().to(self.config['device'])
        self.logger = getLogger()
        self.model_name = 'MMPGR'
        self.log(f"MMPGR init")
        self.log(
            f'Item_id2tokens to tokens mapping matrix shape: {self.item_id2tokens.shape}')
        self.config = config
        # item 模态 embedding 的行号对应 item_id-1,shape 分别为 [n_items-1, D_text] 和 [n_items-1, D_image].
        # 训练时只按当前 target_item_ids 取子集实时计算 [N, N] 相似度,避免缓存全量相似度图.
        self.text_item_embs = torch.from_numpy(tokenizer.text_embs).to(torch.float32).to(self.config['device'])
        memory_bytes = self.text_item_embs.nelement() * self.text_item_embs.element_size()
        memory_mb = memory_bytes / 1024 / 1024
        self.log(f"text_item_embs cached on GPU, shape: {self.text_item_embs.shape}, memory: {memory_mb:.2f} MB")

        self.image_item_embs = torch.from_numpy(tokenizer.image_embs).to(torch.float32).to(self.config['device'])

        memory_bytes = self.image_item_embs.nelement() * self.image_item_embs.element_size()
        memory_mb = memory_bytes / 1024 / 1024
        self.log(f"image_item_embs cached on GPU, shape: {self.image_item_embs.shape}, memory: {memory_mb:.2f} MB")

        self.text_similarity_min = float(tokenizer.text_similarity_min)
        self.text_similarity_max = float(tokenizer.text_similarity_max)
        self.image_similarity_min = float(tokenizer.image_similarity_min)
        self.image_similarity_max = float(tokenizer.image_similarity_max)

        # 自定义所有token的嵌入矩阵,[n_tokens, d_model]
        self.token_embs = nn.Embedding(
            tokenizer.vocab_size, config["n_embd"],padding_idx=0).to(self.config['device'])
        # 自定义和GPT2一样的位置嵌入矩阵,[n_positions, d_model]
        self.position_embs = nn.Embedding(
            tokenizer.max_history_sequence_len, config["n_embd"]).to(self.config['device'])
        # === GPT-2 同款初始化 ===
        for module in [self.token_embs, self.position_embs]:
            nn.init.normal_(module.weight, mean=0.0,
                            std=config['initializer_range'])

        self.ln_f_text = nn.LayerNorm(
            config['n_embd'], eps=config['layer_norm_epsilon'], elementwise_affine=True)
        self.ln_f_image = nn.LayerNorm(
            config['n_embd'], eps=config['layer_norm_epsilon'], elementwise_affine=True)
        self.ln_f_image_to_text = nn.LayerNorm(
            config['n_embd'], eps=config['layer_norm_epsilon'], elementwise_affine=True)
        self.ln_f_text_to_image = nn.LayerNorm(
            config['n_embd'], eps=config['layer_norm_epsilon'], elementwise_affine=True)

        self.embd_dropout = nn.Dropout(config['embd_pdrop'], inplace=False)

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

        self.GPT2BlockForText = CustomGPT2Block(gpt2blockconfig)
        self.GPT2BlockForImage = CustomGPT2Block(gpt2blockconfig)
        self.GPT2BlockImageToText = CrossAttentionGPT2Block(gpt2blockconfig)
        self.GPT2BlockTextToImage = CrossAttentionGPT2Block(gpt2blockconfig)

        self.n_pred_head = self.tokenizer.n_digit  # 预测头的数量
        pred_head_list_for_text = []
        pred_head_list_for_image = []
        for i in range(self.n_pred_head//2):
            pred_head_list_for_text.append(ResBlock(self.config['n_embd']))
            pred_head_list_for_image.append(ResBlock(self.config['n_embd']))

        self.pred_heads_for_text = nn.ModuleList(pred_head_list_for_text)
        self.pred_heads_for_image = nn.ModuleList(pred_head_list_for_image)

        self.temperature = config["temperature"]
        self.loss_fct = torch.nn.CrossEntropyLoss(
            ignore_index=tokenizer.ignored_label
        )

    @property
    def n_parameters(self) -> str:
        # 1️⃣ 统计总参数量
        total_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

        # 2️⃣ 统计嵌入层参数量(token + position)
        emb_params = sum(
            p.numel() for p in self.token_embs.parameters() if p.requires_grad
        ) + sum(
            p.numel() for p in self.position_embs.parameters() if p.requires_grad
        )

        # 3️⃣ 计算非嵌入参数量
        non_emb_params = total_params - emb_params

        # 4️⃣ 格式化打印
        max_width = len(str(total_params))
        summary = (
            f'#Embedding parameters:     {emb_params:>{max_width}}\n'
            f'#Non-embedding parameters: {non_emb_params:>{max_width}}\n'
            f'#Total trainable parameters:{total_params:>{max_width}}\n'
        )
        return summary

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros((self.dataset.n_items, self.tokenizer.n_digit), dtype=torch.long)
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(
                self.tokenizer.item2tokens[item])
        return item_id2tokens

    def log(self, message, level='info'):
        from allrec.utils import log
        return log(message, self.config['accelerator'], self.logger, level=level)

    def _compute_realtime_similarity_scores(
        self,
        item_embs: torch.Tensor,
        target_item_ids: torch.Tensor,
        similarity_min: float,
        similarity_max: float,
    ) -> torch.Tensor:
        """
        按当前 batch 的 target_item_ids 实时计算归一化相似度子矩阵.

        参数:
            item_embs: torch.Tensor,shape = [n_items-1, D],行号等于 item_id-1.
            target_item_ids: torch.LongTensor,shape = [N],取值范围 [0, n_items-2].
            similarity_min/max: 排除对角线统计得到的全局 min/max,保持旧归一化公式不变.

        返回:
            torch.Tensor,shape = [N, N],与旧版全量 similarity_matrix 索引结果等价.
        """
        with torch.no_grad():
            target_embs = item_embs[target_item_ids]
            similarity_scores = torch.matmul(target_embs, target_embs.T)
            return 2 * (similarity_scores - similarity_min) / (similarity_max - similarity_min + 1e-12) - 1

    def forward(self, batch: dict, return_loss=True) -> CustomGPT2BlockOutput:
        # [B, L, n_codebook]
        input_tokens = self.item_id2tokens[batch['input_ids']]
        # [B, L, n_digit//2]
        text_input_tokens = input_tokens[:, :, :self.tokenizer.n_digit//2]
        # [B, L, n_digit//2]
        image_input_tokens = input_tokens[:, :, self.tokenizer.n_digit//2:]


        text_input_embs = self.token_embs(text_input_tokens).mean(
            dim=-2)  # [B, L, d_model] # 对每个token的嵌入取平均
        image_input_embs = self.token_embs(image_input_tokens).mean(
            dim=-2)  # [B, L, d_model] # 对每个token的嵌入取平均
        position_embs = self.position_embs(torch.arange(text_input_embs.shape[1], device=self.config['device']))  # [L, d_model]

        text_input_embs = text_input_embs + position_embs.unsqueeze(0).expand(text_input_embs.shape[0], -1, -1)  # [B, L, d_model]
        image_input_embs = image_input_embs + position_embs.unsqueeze(0).expand(image_input_embs.shape[0], -1, -1)  # [B, L, d_model]


        text_input_embs = self.embd_dropout(text_input_embs)
        image_input_embs = self.embd_dropout(image_input_embs)


        text_outputs = self.GPT2BlockForText(
            q_input=text_input_embs,
            k_input=text_input_embs,
            v_input=text_input_embs,
            attention_mask=batch['attention_mask']  # [B, L]
        )
        text_outputs.last_hidden_state = self.ln_f_text(text_outputs.last_hidden_state)


        image_outputs = self.GPT2BlockForImage(
            q_input=image_input_embs,
            k_input=image_input_embs,
            v_input=image_input_embs,
            attention_mask=batch['attention_mask']  # [B, L]
        )
        image_outputs.last_hidden_state = self.ln_f_image(image_outputs.last_hidden_state)


        image_to_text_outputs = self.GPT2BlockImageToText(
            v=text_outputs.v,
            attention_mask=batch['attention_mask'],
            attention_scores=image_outputs.attn_scores,
        )
        image_to_text_outputs.last_hidden_state = self.ln_f_image_to_text(image_to_text_outputs.last_hidden_state)


        text_to_image_outputs = self.GPT2BlockTextToImage(
            v=image_outputs.v,
            attention_mask=batch['attention_mask'],
            attention_scores=text_outputs.attn_scores,
        )
        text_to_image_outputs.last_hidden_state = self.ln_f_text_to_image(text_to_image_outputs.last_hidden_state)
        if return_loss:
            label_mask = batch['labels'].view(-1) != -100  # B*L
            text_outputs.last_hidden_state = text_outputs.last_hidden_state.view(-1, self.config['n_embd'])[label_mask] # [N, d_model]
            image_outputs.last_hidden_state = image_outputs.last_hidden_state.view(-1, self.config['n_embd'])[label_mask] # [N, d_model]
            image_to_text_outputs.last_hidden_state = image_to_text_outputs.last_hidden_state.view(-1, self.config['n_embd'])[label_mask] # [N, d_model]
            text_to_image_outputs.last_hidden_state = text_to_image_outputs.last_hidden_state.view(-1, self.config['n_embd'])[label_mask] # [N, d_model]
        if not return_loss:
            text_outputs.last_hidden_state = text_outputs.last_hidden_state.gather(
                dim = 1,
                index = (batch['seq_lens']-1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.config['n_embd'])
            ).squeeze(dim=1) # [B, d_model]
            image_outputs.last_hidden_state = image_outputs.last_hidden_state.gather(
                dim = 1,
                index = (batch['seq_lens']-1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.config['n_embd'])
            ).squeeze(dim=1) # [B, d_model]
            image_to_text_outputs.last_hidden_state = image_to_text_outputs.last_hidden_state.gather(
                dim = 1,
                index = (batch['seq_lens']-1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.config['n_embd'])
                .expand(-1, 1, self.config['n_embd'])
            ).squeeze(dim=1) # [B, d_model]
            text_to_image_outputs.last_hidden_state = text_to_image_outputs.last_hidden_state.gather(
                dim = 1,
                index = (batch['seq_lens']-1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, self.config['n_embd'])
            ).squeeze(dim=1) # [B, d_model]

        text_final_states = [
            self.pred_heads_for_text[i](
                text_outputs.last_hidden_state).unsqueeze(-2)  # [N, 1, d_model] or [B, 1, d_model]
            for i in range(self.n_pred_head//2)
        ]
        image_final_states = [
            self.pred_heads_for_image[i](
                image_outputs.last_hidden_state).unsqueeze(-2)  # [N, 1, d_model] or [B, 1, d_model]
            for i in range(self.n_pred_head//2)
        ]

        # [N, n_codebook, d_model] or [B, n_codebook, d_model]
        final_states = torch.cat(text_final_states+image_final_states, dim=-2)
        outputs = CustomGPT2BlockOutput()
        outputs.final_states = final_states
        

        image_to_text_final_states = [
            self.pred_heads_for_text[i](image_to_text_outputs.last_hidden_state).unsqueeze(-2)  # [N, 1, d_model] or [B, 1, d_model]
            for i in range(self.n_pred_head//2)
        ]
        text_to_image_final_states = [
            self.pred_heads_for_image[i](text_to_image_outputs.last_hidden_state).unsqueeze(-2)  # [N, 1, d_model] or [B, 1, d_model]
            for i in range(self.n_pred_head//2)
        ]

        modal_fusion_final_states = torch.cat(
            image_to_text_final_states+text_to_image_final_states, dim=-2)  # [N, n_codebook, d_model] or [B, n_codebook, d_model]
        outputs.modal_fusion_final_states = modal_fusion_final_states

        if return_loss:
            assert 'labels' in batch, "The batch must contain the labels."
            token_emb = self.token_embs.weight[1:-1]  # [n_tokens-2, d_model]
            token_emb = F.normalize(token_emb, dim=-1)
            token_embs = torch.chunk(token_emb, self.n_pred_head, dim=0)# 元组,每个元素是 [codebook_size, d_model]

            token_labels = self.item_id2tokens[batch['labels'].view(-1)[label_mask]]# [N, n_codebook]

            # ================================ 计算相似度损失 ================================
            # [N],物品ID,从0开始
            target_item_ids = batch['labels'].view(-1)[label_mask]-1
            # 检查target_item_ids是否在0到n_items-1之间
            assert torch.all(target_item_ids >= 0) and torch.all(target_item_ids < self.dataset.n_items-1), "target_item_ids must be in 0 to n_items-1"
            # [N, n_digit//2]
            target_text_token_labels = token_labels[:, :self.tokenizer.n_digit//2]
            # [N, n_digit//2]
            target_image_token_labels = token_labels[:, self.tokenizer.n_digit//2:]

            # [N, d_model]
            target_item_text_embs = self.token_embs(target_text_token_labels).mean(dim=-2)
            target_item_text_embs = F.normalize(target_item_text_embs, dim=-1)
            # [N, d_model]
            target_item_image_embs = self.token_embs(target_image_token_labels).mean(dim=-2)
            target_item_image_embs = F.normalize(target_item_image_embs, dim=-1)
            # [N, N]
            target_text_similarity_scores = torch.matmul(target_item_text_embs, target_item_text_embs.T)
            # [N, N]
            target_image_similarity_scores = torch.matmul(target_item_image_embs, target_item_image_embs.T)

            to_text_similarity_scores = self._compute_realtime_similarity_scores(
                self.text_item_embs,
                target_item_ids,
                self.text_similarity_min,
                self.text_similarity_max,
            )
            to_image_similarity_scores = self._compute_realtime_similarity_scores(
                self.image_item_embs,
                target_item_ids,
                self.image_similarity_min,
                self.image_similarity_max,
            )
            text_mse_loss = F.mse_loss(target_text_similarity_scores, to_text_similarity_scores)
            image_mse_loss = F.mse_loss(target_image_similarity_scores, to_image_similarity_scores)
            outputs.similarity_mse_loss = text_mse_loss + image_mse_loss

            # [N, n_codebook, d_model]
            single_modal_selected_states = final_states
            single_modal_selected_states = F.normalize(single_modal_selected_states, dim=-1)
            single_modal_selected_states = torch.chunk(single_modal_selected_states, self.n_pred_head, dim=1)  # 元组,每个元素是 [N, 1, d_model]
            single_modal_token_logits = [
                torch.matmul(
                    single_modal_selected_states[i].squeeze(dim=1),  # [N, d_model]
                    token_embs[i].T  # [d_model, codebook_size]
                )/self.temperature
                for i in range(self.n_pred_head)
            ]  # 列表,长度为n_codebook,每个元素是 [N, codebook_size]
            single_modal_losses = [
                self.loss_fct(
                    single_modal_token_logits[i],  # [N, codebook_size]
                    token_labels[:, i]-i*self.config['codebook_size']-1  # [N]
                )
                for i in range(self.n_pred_head)
            ]  # 列表,长度为n_codebook,每个元素是标量

            modal_fusion_selected_states = modal_fusion_final_states
            modal_fusion_selected_states = F.normalize(modal_fusion_selected_states, dim=-1)
            modal_fusion_selected_states = torch.chunk(modal_fusion_selected_states, self.n_pred_head, dim=1)  # 元组,每个元素是 [N, 1, d_model]

            modal_fusion_token_logits = [
                torch.matmul(
                    modal_fusion_selected_states[i].squeeze(
                        dim=1),  # [N, d_model]
                    token_embs[i].T  # [d_model, codebook_size]
                )/self.temperature
                for i in range(self.n_pred_head)
            ]  # 列表,长度为n_codebook,每个元素是 [N, codebook_size]
            modal_fusion_losses = [
                self.loss_fct(
                    modal_fusion_token_logits[i],  # [N, codebook_size]
                    token_labels[:, i]-i*self.config['codebook_size']-1  # [N]
                )
                for i in range(self.n_pred_head)
            ]  # 列表,长度为n_codebook,每个元素是标量

            outputs.loss = torch.mean(torch.stack(single_modal_losses+modal_fusion_losses))  # 标量
            outputs.loss_ce = None
            outputs.loss_uniformity = None
            outputs.loss += outputs.similarity_mse_loss*self.config['similarity_mse_loss_weight']
            outputs.loss_similarity_mse = outputs.similarity_mse_loss*self.config['similarity_mse_loss_weight']
        return outputs

    def generate(self, batch: dict, n_return_sequences: int = 1) -> torch.Tensor:
        token_emb = self.token_embs.weight[1:-1]  # [n_tokens-2, d_model]
        token_emb = F.normalize(token_emb, dim=-1)
        token_embs = torch.chunk(token_emb, self.n_pred_head, dim=0)# 元组,每个元素是 [codebook_size, d_model]


        # [B, n_codebook, d_model]
        outputs = self.forward(batch, return_loss=False)


        states = outputs.final_states # [B, n_codebook, d_model]
        states = F.normalize(states, dim=-1)

        # [B, n_codebook, d_model]
        modal_fusion_states = outputs.modal_fusion_final_states # [B, n_codebook, d_model]
        modal_fusion_states = F.normalize(modal_fusion_states, dim=-1)
        
        states = states+modal_fusion_states

        logits = [
            torch.matmul(
                states[:,i, :],  # [B, d_model]
                token_embs[i].T  # [d_model, codebook_size]
            )/self.temperature
            for i in range(self.n_pred_head)
        ]  # 列表,每个元素是 [B, codebook_size]
        token_logits = torch.cat(logits, dim=-1)  # [B, n_codebook*codebook_size]
        item_logits = torch.gather(
            input=token_logits.unsqueeze(-2).expand(-1,self.dataset.n_items-1, -1),# [B, n_items-1, n_digit*codebook_size]
            dim=-1,
            index=(self.item_id2tokens[1:, :]-1).unsqueeze(0).expand(token_logits.shape[0], -1, -1)# [B, n_items-1, n_digit]
        ).mean(dim=-1)  # [B, n_items-1]

        # [B, n_return_sequences]
        preds = item_logits.topk(n_return_sequences, dim=-1).indices+1
        return preds  # [B, n_return_sequences]
