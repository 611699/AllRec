

from .moe_fusion import MoEFusion, CodebookPredictor, TagPredictor
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Config, LogitsProcessor, T5ForConditionalGeneration



from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class Output:
    loss: torch.Tensor
    logits: torch.Tensor




class ConstrainedLogitsProcessor(LogitsProcessor):
    """Only admit children of the current prefix, including on the last step."""
    def __init__(self, codes, size):
        self.size = size
        self.children = []
        self.temperatures = torch.ones_like(codes, dtype=torch.float)
        prefix = codes.new_zeros(len(codes))
        for layer, digit in enumerate(codes.T):
            keys, inverse = torch.unique(prefix, sorted=True, return_inverse=True)
            allowed = torch.zeros(len(keys), size, dtype=torch.bool, device=codes.device)
            allowed[inverse, digit] = True
            self.children.append((keys, allowed))
            if layer:
                density = allowed.sum(1)[inverse]
                self.temperatures[:, layer] = .7 + .1 * torch.exp(-.5 * density / 50.)
            prefix = prefix * size + digit
        self.temperatures /= self.temperatures.mean()
        self.keys, self.order = prefix.sort()

    def __call__(self, input_ids, scores):
        layer = input_ids.shape[1] - 1
        prefix = input_ids.new_zeros(len(input_ids))
        for i in range(layer):
            prefix = prefix * self.size + input_ids[:, i+1] - (1 + i*self.size)
        keys, allowed = self.children[layer]
        row = torch.searchsorted(keys, prefix).clamp_max(len(keys)-1)
        valid = allowed[row] & (keys[row] == prefix)[:, None]
        start = 1 + layer*self.size
        result = torch.full_like(scores, -torch.inf)
        result[:, start:start+self.size] = scores[:, start:start+self.size].masked_fill(~valid, -torch.inf)
        return result


class PRISM(AbstractModel):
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
        super(PRISM, self).__init__(config, dataset, tokenizer)

        self.item_id2tokens = self._map_item_tokens().to(self.config['device'])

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
        f = tokenizer.features
        codes = f["codes"].to(config["device"])
        self.clp = ConstrainedLogitsProcessor(codes, tokenizer.codebook_size)
        vectors = f["books"][torch.arange(3), f["codes"]]
        for name, values in (("content", f["content"]), ("collab", f["collab"]),
                             ("tags", f["tags"]), ("vectors", vectors),
                             ("temperature", self.clp.temperatures)):
            padded = torch.cat([torch.zeros_like(values[:1]), values])
            self.register_buffer(name, padded, persistent=False)
        dim, dropout = config["d_model"], config["dropout_rate"]
        length = config["max_item_seq_len"]
        self.item_pos = nn.Embedding(length, dim)
        self.layer_pos = nn.Embedding(3, dim)
        self.temporal = nn.Parameter(torch.randn(length, dim) * .02)
        self.position_scale = nn.Parameter(torch.tensor(.1))
        self.position = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout))
        self.fusion = MoEFusion(dim, num_experts=3, expert_hidden_dim=256, top_k=2,
                                load_balance_weight=.001, dropout=dropout,
                                use_improved_projection=True, codebook_dim=32)
        self.code_head = CodebookPredictor(dim, 3, 32, dropout)
        counts = (f["tags"].amax(0)+1).tolist()
        self.tag_head = TagPredictor(dim, counts, dropout)
        self.tag_weights = [(count/counts[0])**.5 for count in counts]

    def _map_item_tokens(self) -> torch.Tensor:
        item_id2tokens = torch.zeros((self.dataset.n_items, self.config['n_codebook']), dtype=torch.long)
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
        return item_id2tokens

    def _map_tokens_item(self, tokens):
        size = self.tokenizer.codebook_size
        digits = tokens - (1 + torch.arange(3, device=tokens.device)*size)
        keys = (digits[:, 0]*size + digits[:, 1])*size + digits[:, 2]
        row = torch.searchsorted(self.clp.keys, keys).clamp_max(len(self.clp.keys)-1)
        valid = ((digits >= 0) & (digits < size)).all(1) & (self.clp.keys[row] == keys)
        return torch.where(valid, self.clp.order[row]+1, 0)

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


    def _history(self, batch):
        ids = batch["input_ids"]
        mask = batch["attention_mask"].repeat_interleave(3, dim=1)
        emb = self.t5.get_input_embeddings()(self.item_id2tokens[ids]).flatten(1, 2)
        steps = torch.arange(emb.size(1), device=ids.device)
        pos = self.item_pos(steps // 3) + self.layer_pos(steps % 3) + self.temporal[steps // 3]
        enhanced = self.position(emb + pos) * mask.unsqueeze(-1)
        emb = emb + self.position_scale * (enhanced - emb)
        fused, stats = self.fusion(
            emb, self.content[ids].repeat_interleave(3, dim=1),
            self.collab[ids].repeat_interleave(3, dim=1),
            codebook_emb=self.vectors[ids].flatten(1, 2), attention_mask=mask, return_stats=True)
        return fused, mask, stats["load_balance_loss"]

    def forward(self, batch, return_loss=True):
        inputs, mask, balance = self._history(batch)
        labels = batch["labels"].reshape(inputs.size(0), -1)
        valid = labels.ne(self.tokenizer.ignored_label)
        if not valid.sum(1).eq(1).all():
            raise ValueError("PRISM requires one target per sliding window.")
        target = labels[valid]
        tokens = self.item_id2tokens[target]
        decoder = F.pad(tokens[:, :-1], (1, 0), value=self.tokenizer.bos_token)
        output = self.t5(inputs_embeds=inputs, attention_mask=mask, decoder_input_ids=decoder,
                         output_hidden_states=True, use_cache=False)
        logits = output.logits
        scaled = logits / self.temperature[target].unsqueeze(-1)
        main = F.cross_entropy(scaled.flatten(0, 1), tokens.flatten())
        hidden = output.decoder_hidden_states[-1]
        similarity = F.cosine_similarity(self.code_head(hidden), self.vectors[target], dim=-1)
        tag_loss = sum(w * F.cross_entropy(pred, self.tags[target, i])
                       for i, (w, pred) in enumerate(zip(self.tag_weights, self.tag_head(hidden))))
        loss = main + balance + .0005 * (1 - similarity.mean() + tag_loss / sum(self.tag_weights))
        return Output(loss=loss, logits=logits)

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
        input_embs, attention_mask, _ = self._history(batch)
        B = input_embs.size(0)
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
            inputs_embeds=input_embs,
            attention_mask=attention_mask,
            # decoder_inputs_embeds = input_embedding_fut,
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
