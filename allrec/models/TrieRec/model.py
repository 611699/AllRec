

from typing import Optional, Callable, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Config, LogitsProcessor, T5ForConditionalGeneration

from transformers.utils import add_start_docstrings

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.models.TrieRec.layers import TrieAbsoluteEncoding, TrieRelativeEncoding
import time

@dataclass
class Output:
    loss: torch.Tensor
    logits: torch.Tensor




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


class TrieRec(AbstractModel):
    """
    基于 T5 的语义 token 生成式顺序推荐模型.

    历史序列中的每个 item 会被映射为 `n_codebook` 个语义 token, 模型通过约束生成解码目标 item 的 token 序列.
    """
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        super(TrieRec, self).__init__(config, dataset, tokenizer)

        self.register_buffer('item_id2tokens', self._map_item_tokens())

        t5config = T5Config(
            vocab_size=tokenizer.vocab_size,
            d_model=config['d_model'],
            d_kv=config['d_kv'],
            d_ff=config['d_ff'],
            num_layers=config['num_layers'], #4
            num_decoder_layers=config['num_decoder_layers'], #6
            num_heads=config['num_heads'],
            dropout_rate=config['dropout_rate'],
            layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_factor=config['initializer_factor'],
            feed_forward_proj=config['feed_forward_proj'],
            is_encoder_decoder=True,
            use_cache=config['use_cache'],
            eos_token_id=tokenizer.eos_token,
            pad_token_id=tokenizer.pad_token
        )

        self.num_beams = config['num_beams']
        self.constrained_generation = bool(
            config.get('constrained_generation', False)
        )
        self.t5 = T5ForConditionalGeneration(t5config)
        self.tae = TrieAbsoluteEncoding(
            config['n_codebook'], config['d_model'], config['layer_norm_epsilon']
        )
        self.tre = TrieRelativeEncoding(config['n_codebook'])
        self.clp = ConstrainedLogitsProcessor(
            n_codebooks=config['n_codebook'],
            prefix_allowed_tokens_fn=tokenizer.exists_prefix,  # 根据语义前缀约束生成候选 token
            num_beams=config['num_beams'],
            codebook_size=tokenizer.codebook_size
        )
        self.log(
            f"[TrieRec] constrained_generation={self.constrained_generation}"
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A same-sized but different SID map silently changes all trie semantics.
        saved = state_dict.get(prefix + 'item_id2tokens')
        if saved is not None and not torch.equal(
            saved.detach().cpu(), self.item_id2tokens.detach().cpu()
        ):
            raise RuntimeError('TrieRec checkpoint SID mapping differs from the tokenizer.')
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _encode_history(self, input_ids, attention_mask, **encoder_kwargs):
        """Use identical TAE/TRE encoding in teacher forcing and beam generation.

        T5's encoder accepts an additive 4-D mask (Transformers 5.3). Its first
        attention layer adds this to the original 1-D relative bias, and passes
        the resulting position_bias through every subsequent encoder layer.
        The decoder receives only the ordinary 2-D padding mask.
        """
        item_tokens = self.item_id2tokens[input_ids]
        embeddings = self.t5.get_input_embeddings()(item_tokens)
        embeddings = self.tae(embeddings, attention_mask).flatten(1, 2)
        token_mask = attention_mask.repeat_interleave(self.config['n_codebook'], dim=1)
        topology_bias = self.tre(item_tokens, attention_mask).to(embeddings.dtype)
        encoder_mask = topology_bias.masked_fill(
            ~token_mask[:, None, None, :].bool(), torch.finfo(embeddings.dtype).min
        )
        encoder_outputs = self.t5.encoder(
            inputs_embeds=embeddings,
            attention_mask=encoder_mask,
            return_dict=True,
            **encoder_kwargs,
        )
        return encoder_outputs, token_mask

    def _map_item_tokens(self) -> torch.Tensor:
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
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.t5.get_input_embeddings().parameters() if p.requires_grad)

        result = (
            f"[Model] Trainable Parameters Breakdown:\n"
            f"==============================\n"
            f"Embedding Parameters: {emb_params:,}\n"
            f"Non-Embedding Parameters: {total_params - emb_params:,}\n"
            f"Total Trainable Parameters: {total_params:,}\n"
        )

        return result


    def forward(self, batch: dict, return_loss=True) -> torch.Tensor:
        # 从输入的批次字典中提取数据
        input_ids = batch['input_ids']            # 输入的 item ID 序列
        attention_mask = batch['attention_mask']  # 输入的注意力掩码,通常用于标识哪些位置应该被关注
        labels_mask = batch['labels'].view(-1) != self.tokenizer.ignored_label
        labels = batch['labels'].view(-1)[labels_mask]                # 标签 item ID, 表示当前样本的目标物品

        B, L = input_ids.shape                    # B 是批大小,L 是每个序列的长度

        # TAE/TRE only inspect the historical input, never the target path.
        encoder_outputs, attention_mask = self._encode_history(input_ids, attention_mask)
        labels_tokens = self.item_id2tokens[labels]
        bos_emb = self.t5.get_input_embeddings()(
            torch.tensor([self.tokenizer.bos_token], device=input_ids.device)
        )

        # 获取标签语义 token 的嵌入 [B, n_codebook, d_model]
        labels_embs = self.t5.get_input_embeddings()(labels_tokens)


        # 创建一个新的输入嵌入序列,首先重复 BOS 嵌入,然后将标签的嵌入拼接到一起
        input_embedding_fut = bos_emb.unsqueeze(0).repeat(B, 1, 1) # (B, 1, d_model)  # 将 BOS 嵌入重复 B 次,形成批量的输入
        input_embedding_fut = torch.cat([input_embedding_fut, labels_embs], axis=1)  # 将 BOS 嵌入和目标语义 token 嵌入拼接 [B, n_codebook+1, d_model]

        # 在标签的末尾添加一个特殊标记(-100),用于忽略损失计算时的某些位置
        labels_tokens = torch.cat([labels_tokens, -100 * torch.ones((B, 1),
                            dtype=torch.long,
                            device=labels_tokens.device)], axis=1)

        # 使用 T5 模型进行前向传播,传入嵌入,注意力掩码,解码器的输入嵌入以及标签
        outputs = self.t5(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,         # 编码器注意力掩码 [B, L*n_codebook]
            decoder_inputs_embeds=input_embedding_fut,  # 解码器输入嵌入 [B, n_codebook+1, d_model]
            labels=labels_tokens,                  # 解码监督 token [B, n_codebook+1]
        )

        # 获取输出中的损失,logits(预测分数)和最后的编码器隐藏状态
        loss, logits, encoder_last_hidden_state = outputs.loss, outputs.logits, outputs.encoder_last_hidden_state

        # 将输出封装为一个自定义的 Output 类
        outputs = Output(loss=loss, logits=logits)

        # 返回包含损失和预测 logits 的输出
        return outputs

    def generate(self, batch, n_return_sequences=1, generate_heatmap=False, return_tokens=False):
        """使用模型生成候选推荐结果.
        参数:
            batch (dict):
                input_ids: torch.LongTensor, [B, L].
                attention_mask: torch.LongTensor 或 torch.BoolTensor, [B, L].
            n_return_sequences (int): 每个样本返回的候选 item 数 K.
            generate_heatmap (bool): 预留调试参数, 当前实现未使用.
            return_tokens (bool): 是否同时返回最终候选对应的 semantic token 序列.

        返回:
            torch.LongTensor: [B, K]. 每行是映射回 item id 的候选列表.
            如果 return_tokens=True, 额外返回 torch.LongTensor [B, K, n_codebook].
        """
        # begin_time = time.time()
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        B, L = input_ids.shape
        encoder_outputs, attention_mask = self._encode_history(input_ids, attention_mask)
        generation_length = self.tokenizer.n_digit + 1  # decoder BOS + SID
        generation_kwargs = {
            'max_length': generation_length,
            'num_beams': self.num_beams,
            'num_return_sequences': n_return_sequences,
            'decoder_start_token_id': self.tokenizer.bos_token,
        }
        if self.constrained_generation:
            generation_kwargs['logits_processor'] = [self.clp]
        else:
            # 无约束时 EOS 可能提前出现。固定最短长度以确保始终得到完整 SID，
            # 但不限制每一位的 token 范围，也不执行语义前缀检查。
            generation_kwargs['min_length'] = generation_length

        # (B * n_return_sequences, max_length)
        outputs = self.t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=attention_mask,
            **generation_kwargs,
        ) # num_beams > num_return_sequences
        generated_tokens = outputs[:, 1:]  # Remove BOS token [B*k, n_codebook]
        outputs = self._map_tokens_item(generated_tokens) # [B*k]
        outputs = outputs.view(-1, n_return_sequences)  # B, k
        if return_tokens:
            generated_tokens = generated_tokens.view(
                B, n_return_sequences, self.tokenizer.n_codebook
            )
            return outputs, generated_tokens
        return outputs
