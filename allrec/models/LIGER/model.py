

from typing import Optional, Callable, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    T5Config,
    LogitsProcessor,
    T5ForConditionalGeneration,
    StoppingCriteria,
    StoppingCriteriaList,
)


from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
import time

@dataclass
class Output:
    loss: torch.Tensor


class BeamActivePrefixRecorder(StoppingCriteria):
    """只读记录 beam search 每一步的活跃 beam SID 前缀, 不改变任何停止/选束逻辑.

    transformers>=5 的 beam search 会把 StoppingCriteria 作用在
    ``beams_to_keep = max(2, 1 + n_eos) * num_beams`` 条 top 候选上;
    HF 后续只会把其中排序最前的 ``num_beams`` 条当作正式活跃 beam
    (见 ``top_num_beam_mask`` / ``_get_running_beams_for_next_iteration``).
    因此这里始终截取 ``[:, :num_beams]`` 作为统计对象.
    """

    def __init__(self, batch_size: int, num_beams: int, decoder_prompt_len: int = 1):
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.decoder_prompt_len = decoder_prompt_len
        self.steps: List[torch.Tensor] = []

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs,
    ) -> torch.BoolTensor:
        batch_times_keep, seq_len = input_ids.shape
        if batch_times_keep % self.batch_size != 0:
            raise ValueError(
                f"BeamActivePrefixRecorder got input_ids shape {tuple(input_ids.shape)} "
                f"not divisible by batch_size={self.batch_size}."
            )
        beams_to_keep = batch_times_keep // self.batch_size
        if beams_to_keep < self.num_beams:
            raise ValueError(
                f"beams_to_keep={beams_to_keep} < num_beams={self.num_beams}."
            )
        reshaped = input_ids.view(self.batch_size, beams_to_keep, seq_len)
        active = reshaped[:, : self.num_beams, self.decoder_prompt_len :]
        self.steps.append(active.detach().clone())
        # 永远返回 False: 真正的停止仍由 MaxLengthCriteria / EosTokenCriteria 等决定.
        return torch.zeros(
            batch_times_keep, dtype=torch.bool, device=input_ids.device
        )

    def get_steps(self) -> List[torch.Tensor]:
        """返回每一步活跃 beam 前缀列表, 第 d 项形状为 [B, num_beams, d]."""
        return self.steps



class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        n_codebooks: int,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int =30,
        codebook_size: int = 256,
    ):
        """
        初始化 ConstrainedLogitsProcessor 类.

        参数:
            n_codebooks (int): 生成目标 item 时需要解码的语义 token 位数.
            prefix_allowed_tokens_fn (Callable): 函数,用于根据输入 ID 返回允许的 token 列表.
            num_beams (int): 用于 beam search 的 beam 数量.
            codebook_size (int, optional): 每个代码本的大小,默认为 256.
        """
        self.n_codebooks = n_codebooks  # 代码本的数量
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn  # 前缀允许的 tokens 函数
        self._num_beams = num_beams  # beam search 的 beam 数量
        self.codebook_size = codebook_size  # 代码本的大小
        self.prefix_length = 1  # 默认的前缀长度

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        处理 logits 以应用约束.

        参数:
            input_ids (torch.LongTensor): 输入的 token ID 张量,形状为 (batch_size, sequence_length).
            scores (torch.FloatTensor): 模型当前步的预测分数(logits),形状为 (batch_size, vocab_size).

        返回:
            torch.FloatTensor: 经过处理后的预测分数,形状为 (batch_size, vocab_size).
        """
        B, L = input_ids.shape  # 获取批大小 B 和序列长度 L
        scores = torch.nn.functional.log_softmax(scores, dim=-1)  # 对 logits 应用 log softmax 转换
        mask = torch.full_like(scores, -1000000)  # 创建一个与 scores 相同形状的 mask,初始化为 -1000000

        # 根据代码本数量和当前序列长度来更新 mask
        if L < self.n_codebooks:
            # 如果序列长度小于代码本数量,则允许相应位置的 token
            mask[:, self.codebook_size * (L - 1)+1:self.codebook_size * L+1] = 0
        else:
            # 如果序列长度大于或等于代码本数量,则允许序列末尾的 token
            mask[:, self.codebook_size * (L - 1)+1:] = 0

        # 如果序列长度大于前缀长度,则根据前缀限制允许的 tokens
        if L > self.prefix_length:
            prefix_allowed_tokens = self._prefix_allowed_tokens_fn(input_ids[:, self.prefix_length:])

            mask[~prefix_allowed_tokens] = -1000000  # 对不允许的 tokens 应用 -1000000

        # 将 mask 应用到 scores 上,从而阻止不合法的 tokens 被选择
        scores = scores + mask
        return scores  # 返回调整后的分数

class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim_list: List[int],
        latent_dim: int,
        dropout_rate: float = 0.1,
        layer_norm_epsilon: float = 1e-12
    ):
        super(MLP, self).__init__()
        self.mlp_blocks = nn.ModuleList()
        self.residual_connections = nn.ModuleList()

        self.input_dropout = nn.Dropout(dropout_rate)

        self.output_projection = nn.Linear(hidden_dim_list[-1], latent_dim)

        hidden_dim_list = [input_dim] + hidden_dim_list

        for idx, (input_dim, output_dim) in enumerate(zip(hidden_dim_list[:-1], hidden_dim_list[1:])):
            self.mlp_blocks.append(nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.LayerNorm(output_dim, eps=layer_norm_epsilon),
                nn.GELU(),
                nn.Dropout(dropout_rate)
            ))
            self.residual_connections.append(nn.Linear(input_dim, output_dim,bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_dropout(x)
        for i in range(len(self.mlp_blocks)):
            x = self.mlp_blocks[i](x) + self.residual_connections[i](x)
        x = self.output_projection(x)
        return x



class LIGER(AbstractModel):
    """
    融合多码本语义 token 与稠密 item 特征的生成式顺序推荐模型.
    """
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        super(LIGER, self).__init__(config, dataset, tokenizer)
        # 不可训练
        item_dense_features = torch.from_numpy(tokenizer.item_dense_features).float()
        item_dense_features = torch.cat(
            [torch.zeros(1, item_dense_features.shape[1]), item_dense_features],
            dim=0
        ) #[n_items, d_feature]
        self.register_buffer("item_dense_features", item_dense_features)
        self.item_dense_features_mlp = MLP(
            input_dim=self.item_dense_features.shape[1],
            hidden_dim_list=self.config['hidden_dim_list'],
            latent_dim=self.config['d_model'],
            dropout_rate=config['dropout_rate'],
            layer_norm_epsilon=config['layer_norm_epsilon']
        )
        self.item_id2tokens = self._map_item_tokens().to(self.config['device'])
        
        t5config = T5Config(
            vocab_size=tokenizer.vocab_size,
            d_model=config['d_model'],
            d_kv=config['d_kv'],
            d_ff=config['d_ff'],
            num_layers=config['num_layers'],
            num_decoder_layers=config['num_decoder_layers'],
            num_heads=config['num_heads'],
            dropout_rate=config['dropout_rate'],
            layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_factor=config['initializer_factor'],
            feed_forward_proj=config['feed_forward_proj'],
            is_encoder_decoder=True,
            use_cache=config['use_cache'],
            eos_token_id=tokenizer.eos_token,
            pad_token_id=tokenizer.pad_token,
            decoder_start_token_id=tokenizer.bos_token
        )

        self.num_beams = config['num_beams']
        self.t5 = T5ForConditionalGeneration(t5config)
        self.clp = ConstrainedLogitsProcessor(
            n_codebooks=config['n_codebook'],
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,  # 根据语义前缀约束生成候选 token
            num_beams=config['num_beams'],
            codebook_size=tokenizer.codebook_size
        )

        self.encoder_input_dropout = nn.Dropout(config['dropout_rate'])
        self.encoder_input_layernorm = nn.LayerNorm(config['d_model'], eps=config['layer_norm_epsilon'])

        self.semantic_position_embeddings = nn.Embedding(config['n_codebook'], config['d_model'])
        self.item_position_embeddings = nn.Embedding(tokenizer.max_history_sequence_len, config['d_model'])
        # 初始化权重
        nn.init.normal_(self.semantic_position_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.item_position_embeddings.weight, mean=0.0, std=0.02)

        

    def _map_item_tokens(self) -> torch.Tensor:
        """
        构造 `item_id -> semantic token` 的映射表.

        返回:
            item_id2tokens (torch.Tensor): [n_items, n_codebook]. 第 i 行是 item_id=i 的语义 token 序列.
        """
        item_id2tokens = torch.zeros((self.dataset.n_items, self.config['n_codebook']), dtype=torch.long)
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
        return item_id2tokens
        
    def _map_tokens_item(self, tokens) -> torch.Tensor:
        # 获取 item_id2tokens 的形状.item_id2tokens 是一个 (N, L) 的张量,
        # 其中 N 是项目的数量,L 是每个 token 表示的长度.
        N, L = self.item_id2tokens.shape
        
        # tokens 的形状为 (B, L2),B 是批次大小,L2 是 token 序列的长度.
        # 我们希望 L2 与 L 相同,以保证 token 的序列长度一致.
        B, L2 = tokens.shape
        
        # 验证输入的 tokens 的序列长度 L2 是否与 item_id2tokens 中的 L 相同.
        assert L == L2, "Sequence length mismatch!"

        # 将 tokens 扩展维度,使得它的形状变为 (B, 1, L),这样可以与 item_id2tokens 进行比较.
        tokens_exp = tokens.unsqueeze(1)  # (B, 1, L)
        
        # 将 item_id2tokens 扩展维度,使得它的形状变为 (1, N, L),
        # 这样可以与 tokens_exp 进行比较,批量处理所有 item.
        itemid2token_exp = self.item_id2tokens.unsqueeze(0)  # (1, N, L)

        # 比较 tokens_exp 和 itemid2token_exp 是否相等.
        # 使用 `.all(dim=2)` 在 token 的最后一个维度进行比较,即每个位置上的 token 是否完全匹配.
        matches = (tokens_exp == itemid2token_exp).all(dim=2)  # (B, N)

        # 在匹配位置放随机分数,非匹配位置放 -1.
        rand_scores = torch.rand((B, N), device=tokens.device)*0.9 + 0.1
        masked_scores = torch.where(
            matches,
            rand_scores,
            torch.full_like(rand_scores, -1.0)
        )

        item_ids = masked_scores.argmax(dim=1)
        has_match = matches.any(dim=1)
        item_ids = torch.where(
            has_match,
            item_ids,
            torch.full_like(item_ids, 0)
        )
        # 返回 item_ids,这个张量表示批次中的每个样本的对应 item ID,形状为 (B,).
        return item_ids  # (B,)

    @property
    def n_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = sum(
            p.numel()
            for p in self.t5.get_input_embeddings().parameters()
            if p.requires_grad
        )
        non_emb = total - emb

        return (
            "[Model] Trainable Parameters\n"
            "------------------------------\n"
            f"Embedding     : {emb:,}\n"
            f"Non-Embedding : {non_emb:,}\n"
            f"Total         : {total:,}"
        )


    def forward(self, batch: dict, return_loss=True) -> torch.Tensor:
        # 从输入的批次字典中提取数据
        input_ids = batch['input_ids']            # 输入的 item ID 序列
        attention_mask = batch['attention_mask']  # 输入的注意力掩码,通常用于标识哪些位置应该被关注
        labels_mask = batch['labels'].view(-1) != self.tokenizer.ignored_label
        labels = batch['labels'].view(-1)[labels_mask]                # 标签 item ID, 表示当前样本的目标物品

        B, L = input_ids.shape                    # B 是批大小,L 是每个序列的长度

        # 将输入的 item ID 序列映射为对应的语义 token 序列(离散语义编码)[B, L, n_codebook]
        input_tokens = self.item_id2tokens[input_ids]  # 将输入 item ID 映射为语义 token 序列
        # 将目标 item ID 映射为语义 token 序列 [B, n_codebook]
        labels_tokens = self.item_id2tokens[labels]  # 将目标 item ID 映射为语义 token 序列

        input_item_dense_features = self.item_dense_features[input_ids] # [B, L, d_feature]
        input_item_dense_features = input_item_dense_features.unsqueeze(2).expand(-1, -1, self.config['n_codebook'], -1) # [B, L, n_codebook, d_feature]
        input_item_dense_features = input_item_dense_features.reshape(B, L*self.config['n_codebook'], -1) #[B, L*n_codebook, d_feature]
        input_item_dense_features = self.item_dense_features_mlp(input_item_dense_features) # [B, L*n_codebook, d_model]
        item_position_ids = torch.arange(L, device=input_ids.device).unsqueeze(-1).expand(-1, self.config['n_codebook']).reshape(-1) # [L*n_codebook]
        item_position_embs = self.item_position_embeddings(item_position_ids) # [L*n_codebook, d_model]
        input_item_dense_features = input_item_dense_features + item_position_embs[None, :, :] # [B, L*n_codebook, d_model]


        # 获取输入序列的嵌入(embedding),并将其形状变为合适的维度 [B, L, n_codebook, d_model]
        input_semantic_token_embs = self.t5.get_input_embeddings()(input_tokens)
        input_semantic_token_embs = input_semantic_token_embs.view(B, L*self.config['n_codebook'], self.config['d_model']) #[B, L*n_codebook, d_model]

        semantic_position_ids = torch.arange(self.config['n_codebook'], device=input_ids.device).repeat(L).reshape(-1) # [L*n_codebook]
        semantic_position_embs = self.semantic_position_embeddings(semantic_position_ids) # [L*n_codebook, d_model]
        input_semantic_token_embs = input_semantic_token_embs + semantic_position_embs[None, :, :] # [B, L*n_codebook, d_model]
        input_semantic_token_embs = input_semantic_token_embs + input_item_dense_features # [B, L*n_codebook, d_model]
        input_semantic_token_embs = self.encoder_input_layernorm(input_semantic_token_embs)
        input_semantic_token_embs = self.encoder_input_dropout(input_semantic_token_embs)
        
        # 扩展 attention_mask,重复每个 token 对应的 mask,以适应每个数字的 token
        attention_mask = torch.repeat_interleave(attention_mask, repeats=self.config['n_codebook'], dim=1)

        # 使用 T5 模型进行前向传播,传入嵌入,注意力掩码,解码器的输入嵌入以及标签
        outputs = self.t5(
            inputs_embeds=input_semantic_token_embs,  # 编码器输入嵌入 [B, L*n_codebook, d_model]
            attention_mask=attention_mask,             # 编码器注意力掩码 [B, L*n_codebook]
            labels=labels_tokens,                      # 语义监督 token [B, n_codebook]
        )

        # 获取输出中的损失,logits(预测分数)和最后的编码器隐藏状态
        loss, logits, encoder_last_hidden_state = outputs.loss, outputs.logits, outputs.encoder_last_hidden_state
        gather_index = attention_mask.sum(dim=1)-1
        # [B, d_model]
        encoder_last_position_hidden_state = self.gather_encoder_last_hidden_state(encoder_last_hidden_state, gather_index)
        encoder_last_position_hidden_state = F.normalize(encoder_last_position_hidden_state, dim=-1)
        all_item_dense_representations = self.item_dense_features_mlp(self.item_dense_features[1:]) # [n_items-1, d_model]
        all_item_dense_representations = F.normalize(all_item_dense_representations, dim=-1)
        logits = torch.matmul(encoder_last_position_hidden_state, all_item_dense_representations.T)/self.config['temperature'] # [B, n_items-1]
        dense_loss = F.cross_entropy(logits, labels-1)
        loss = loss + dense_loss


        outputs = Output(loss=loss)

        # 返回包含损失和预测 logits 的输出
        return outputs

    def gather_encoder_last_hidden_state(self, input_tensor, gather_index):
        gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, self.config['d_model'])
        return input_tensor.gather(dim=1, index=gather_index).squeeze(1)

    def generate(self, batch, n_return_sequences=1, return_tokens=False, return_beam_stats=False):
        """使用模型生成候选推荐结果.
        参数:
            batch (dict):
                input_ids: torch.LongTensor, [B, L].
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
            n_return_sequences (int): 每个样本返回的候选 item 数 K.

        返回:
            torch.LongTensor: [B, K]. 经过生成与重排后的 item id 候选列表.
        """
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        B, L = input_ids.shape
        input_tokens = self.item_id2tokens[input_ids]
        input_item_dense_features = self.item_dense_features[input_ids] # [B, L, d_feature]
        input_item_dense_features = input_item_dense_features.unsqueeze(2).expand(-1, -1, self.config['n_codebook'], -1) # [B, L, n_codebook, d_feature]
        input_item_dense_features = input_item_dense_features.reshape(B, L*self.config['n_codebook'], -1)
        input_item_dense_features = self.item_dense_features_mlp(input_item_dense_features) # [B, L*n_codebook, d_model]
        item_position_ids = torch.arange(L, device=input_ids.device).unsqueeze(-1).expand(-1, self.config['n_codebook']).reshape(-1) # [L*n_codebook]
        item_position_embs = self.item_position_embeddings(item_position_ids) # [L*n_codebook, d_model]
        input_item_dense_features = input_item_dense_features + item_position_embs[None, :, :] # [B, L*n_codebook, d_model]
         
        input_semantic_token_embs = self.t5.get_input_embeddings()(input_tokens)
        input_semantic_token_embs = input_semantic_token_embs.view(B, L*self.config['n_codebook'], self.config['d_model'])

        semantic_position_ids = torch.arange(self.config['n_codebook'], device=input_ids.device).repeat(L).reshape(-1) # [L*n_codebook]
        semantic_position_embs = self.semantic_position_embeddings(semantic_position_ids) # [L*n_codebook, d_model]
        input_semantic_token_embs = input_semantic_token_embs + semantic_position_embs[None, :, :] # [B, L*n_codebook, d_model]
        input_semantic_token_embs = input_semantic_token_embs + input_item_dense_features # [B, L*n_codebook, d_model]
        input_semantic_token_embs = self.encoder_input_layernorm(input_semantic_token_embs)
        input_semantic_token_embs = self.encoder_input_dropout(input_semantic_token_embs)
        
        attention_mask = torch.repeat_interleave(attention_mask, repeats=self.config['n_codebook'], dim=1)

        t5_encoder = self.t5.get_encoder()
        encoder_outputs = t5_encoder(
            inputs_embeds=input_semantic_token_embs,
            attention_mask=attention_mask,
            return_dict=True
        )
        encoder_last_hidden_state = encoder_outputs.last_hidden_state
        gather_index = attention_mask.sum(dim=1)-1
        encoder_last_position_hidden_state = self.gather_encoder_last_hidden_state(encoder_last_hidden_state, gather_index)
        encoder_last_position_hidden_state = F.normalize(encoder_last_position_hidden_state, dim=-1)
        input_kwargs = {
            "encoder_outputs": encoder_outputs,
            "attention_mask": attention_mask
        }
        generate_kwargs = {
            "num_beams": self.num_beams,
            "num_return_sequences": n_return_sequences,
            "max_new_tokens": self.tokenizer.n_codebook,
            "logits_processor": [self.clp],
            "use_cache": True
        }
        beam_recorder = None
        if return_beam_stats:
            beam_recorder = BeamActivePrefixRecorder(
                batch_size=B,
                num_beams=self.num_beams,
                decoder_prompt_len=1,
            )
            generate_kwargs["stopping_criteria"] = StoppingCriteriaList([beam_recorder])
        # (B * n_return_sequences, max_length)
        outputs = self.t5.generate(
            **input_kwargs,
            **generate_kwargs
        )
        generated_tokens = outputs[:, 1:]             # [B*k, n_codebook]
        outputs = self._map_tokens_item(generated_tokens)      # [B*k]
        outputs = outputs.view(B, n_return_sequences) # [B, k]
        generated_tokens = generated_tokens.view(
            B, n_return_sequences, self.tokenizer.n_codebook
        )                                             # [B, k, n_codebook]

        candidate_item_embs = self.item_dense_features_mlp(
            self.item_dense_features[outputs]
        )                                             # [B, k, d_model]
        candidate_item_embs = F.normalize(candidate_item_embs, dim=-1)

        query_embs = encoder_last_position_hidden_state.unsqueeze(1)  # [B, 1, d_model]
        # [B, 1, d_model] @ [B, k, d_model] -> [B, k]
        scores = torch.matmul(query_embs, candidate_item_embs.transpose(1, 2)).squeeze(1)  # [B, k]

        rerank_indices = torch.argsort(scores, dim=-1, descending=True)  # [B, k]
        outputs = outputs.gather(1, rerank_indices)  # [B, k]

        beam_steps = None
        if return_beam_stats:
            beam_steps = beam_recorder.get_steps()
            expected_steps = self.tokenizer.n_codebook
            if len(beam_steps) != expected_steps:
                raise RuntimeError(
                    f"SID 统计期望记录 {expected_steps} 个 beam-search step, "
                    f"实际得到 {len(beam_steps)} 个."
                )

        if return_tokens:
            token_rerank_indices = rerank_indices.unsqueeze(-1).expand(
                -1, -1, generated_tokens.size(-1)
            )
            generated_tokens = generated_tokens.gather(1, token_rerank_indices)
            if return_beam_stats:
                return outputs, generated_tokens, beam_steps
            return outputs, generated_tokens
        if return_beam_stats:
            return outputs, beam_steps
        return outputs
