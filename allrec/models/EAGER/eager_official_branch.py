"""
官方 EncoderDecoder 骨干分支: 与 AllRec batch 对接, 不含 LIGER/T5.
"""
import math
from dataclasses import dataclass
from typing import Dict

import torch

from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer

from allrec.models.EAGER.official_hf_model import HFTransformerModel, compute_scores_official


@dataclass
class EAGERBranchOutput:
    loss: torch.Tensor
    guide_feat: torch.Tensor


def _pick_nhead(d_model: int, wanted: int) -> int:
    for h in (wanted, 8, 6, 4, 2, 1):
        if h > 0 and d_model % h == 0:
            return h
    return 1


def _build_item_code_tensor(dataset, item2tokens: Dict, n_codebook: int, device) -> torch.Tensor:
    """index 0 = PAD; 1..n_items-1 = items."""
    n = dataset.n_items
    t = torch.zeros(n, n_codebook, dtype=torch.long, device=device)
    for raw, eid in dataset.item2id.items():
        if eid == 0:
            continue
        seq = item2tokens[raw]
        t[eid] = torch.tensor(seq, dtype=torch.long, device=device)
    return t


def _build_code_to_item(item_codes: torch.Tensor, k: int, n_codebook: int, device) -> torch.Tensor:
    """leaf code -> item id; 未赋值位置为 0."""
    n_leaf = k ** n_codebook
    cti = torch.zeros(n_leaf, dtype=torch.long, device=device)
    for iid in range(item_codes.size(0)):
        path = item_codes[iid].long()
        code = 0
        for d in range(n_codebook):
            code = code * k + int(path[d].item())
        if 0 <= code < n_leaf:
            cti[code] = iid
    return cti


def _path_to_item_ids(paths: torch.Tensor, card: torch.Tensor, code_to_item: torch.Tensor) -> torch.Tensor:
    """paths: [B, K, L] 每位为树码."""
    c = (paths.float() * card.unsqueeze(0).unsqueeze(0)).sum(-1).long()
    c = torch.clamp(c, 0, code_to_item.numel() - 1)
    return code_to_item[c]


class EAGEROfficialBranch(AbstractModel):
    """
    单流官方 HFTransformerModel. branch_type: 0 协同, 1 文本模态.
    """

    def __init__(
        self,
        config: dict,
        dataset,
        item2tokens: Dict,
        branch_type: int,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.branch_type = int(branch_type)
        self.use_con = bool(config.get("use_con", False))
        self.use_guide = bool(config.get("use_guide", False))
        self.alignment_mode = str(config.get("eager_alignment_mode", "official")).lower()
        if self.alignment_mode not in {"official", "paper"}:
            raise ValueError(
                f"EAGER eager_alignment_mode must be 'official' or 'paper', got {self.alignment_mode}."
            )
        self.k = int(config['codebook_size'])
        self.n_codebook = int(config['n_codebook'])
        assert self.n_codebook == 2, "官方骨干当前要求 n_codebook=2 (与官方两级 dec_emb 对齐)."
        self.item_num = int(dataset.n_items - 1)
        self.src_voc_size = self.item_num * 2 + 1
        self.tgt_voc_size = self.k * self.k + 2 + self.k
        self.max_src_len = int(config['max_item_seq_len'])
        self.max_tgt_len = self.n_codebook + 1

        d_model = int(config['d_model'])
        nhead = _pick_nhead(d_model, int(config['num_heads']))
        dev = config['device']
        branch_dense = (
            tokenizer.item_dense_features_collaborative
            if self.branch_type == 0
            else tokenizer.item_dense_features_text
        )
        guide_dim = None
        if self.branch_type == 0 and self.alignment_mode == "official":
            guide_dim = tokenizer.item_dense_features_text.shape[1]

        self.hf = HFTransformerModel(
            src_voc_size=self.src_voc_size,
            tgt_voc_size=self.tgt_voc_size,
            max_src_len=self.max_src_len,
            max_tgt_len=self.max_tgt_len + 2,
            d_model=d_model,
            gct_dim=branch_dense.shape[1],
            guide_dim=guide_dim,
            nhead=nhead,
            device=config.get('device'),
            enc_num_layers=int(config['num_layers']),
            dec_num_layers=int(config.get('num_decoder_layers', config['num_layers'])),
            intermediate_size=int(config['d_ff']),
            item_num=self.item_num,
            alignment_mode=self.alignment_mode,
        )
        self.hf.recon_temperature = float(config.get('recon_temperature', 1.0))
        self.hf.gct_loss_weight = float(config.get('gct_loss_weight', 1.0))
        self.hf.stt_loss_weight = float(config.get('stt_loss_weight', 1.0))
        self.hf.gct_negative_sample_size = int(config.get('gct_negative_sample_size', 2048))
        self.hf.official_gct_temperature = float(config.get('official_gct_temperature', 0.3))
        self.hf.official_behavior_gct_weight = float(config.get('official_behavior_gct_weight', 1.0))
        self.hf.official_text_gct_weight = float(config.get('official_text_gct_weight', 10.0))
        dense = torch.zeros(
            (dataset.n_items, branch_dense.shape[1]),
            dtype=torch.float32,
            device=dev,
        )
        dense[1:] = torch.as_tensor(branch_dense, dtype=torch.float32, device=dev)
        self.register_buffer("item_dense_features", dense, persistent=False)
        self.item_to_code = _build_item_code_tensor(dataset, item2tokens, self.n_codebook, dev)
        ext = torch.zeros(1, self.n_codebook, dtype=torch.long, device=dev)
        ext[0, :] = self.hf.end_idx - 1
        self.item_to_code_ext = torch.cat([self.item_to_code, ext], dim=0)

        card = torch.tensor(
            [self.k ** (self.n_codebook - i - 1) for i in range(self.n_codebook)],
            dtype=torch.float32,
            device=dev,
        )
        self.register_buffer('_card', card, persistent=False)
        cti = _build_code_to_item(self.item_to_code.cpu(), self.k, self.n_codebook, torch.device('cpu'))
        self.register_buffer('code_to_item', cti.to(dev), persistent=False)

    def _map_pad(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = input_ids.clone()
        pad = self.hf.src_pad
        x[~attention_mask.bool()] = pad
        x[input_ids == 0] = pad
        return x

    def forward(self, batch: dict, return_loss=True, guide_feat=None):
        del return_loss
        ignored = self.config.get('ignored_label', -100)
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        if labels.dim() == 1:
            labels = labels.unsqueeze(-1)
        if labels.dim() != 2:
            raise ValueError(f"EAGER expects labels to be 2D, but got shape {tuple(labels.shape)}")

        valid_pos = labels != ignored
        valid_rows, valid_cols = torch.where(valid_pos)
        if valid_rows.numel() == 0:
            p = next(self.hf.trm.parameters())
            z = p.sum() * 0.0
            return EAGERBranchOutput(loss=z, guide_feat=torch.zeros((0,), device=p.device))

        if self.config.get('tokenizer_datasets_mode') == 'slide_window':
            valid_cnt = valid_pos.sum(dim=-1)
            non_empty = valid_cnt > 0
            if not torch.all(valid_cnt[non_empty] == 1):
                raise ValueError(
                    "EAGER with slide_window expects exactly one supervised label per sequence."
                )

        input_ids = input_ids[valid_rows]
        attention_mask = attention_mask[valid_rows]
        labels = labels[valid_rows, valid_cols]

        batch_x = self._map_pad(input_ids, attention_mask)
        seq_x = self.item_to_code_ext[input_ids]
        batch_y = self.item_to_code_ext[labels]

        z, _recon, out_guide_feat = self.hf(
            batch_x,
            seq_x,
            batch_y,
            data_emb=self.item_dense_features,
            orig_y=labels,
            type=self.branch_type,
            use_con=self.use_con,
            use_guide=self.use_guide,
            guide_feat=guide_feat,
        )

        return EAGERBranchOutput(loss=z.loss, guide_feat=out_guide_feat)

    @torch.no_grad()
    def beam_predict(
        self,
        batch: dict,
        topk: int,
        num_beams: int,
        return_scores: bool = False,
    ):
        """官方 Trm4Rec.predict 风格 beam 扩展."""
        batch_x = batch['input_ids']
        attention_mask = batch['attention_mask']
        batch_x = self._map_pad(batch_x, attention_mask)
        device = batch_x.device
        batch_size = batch_x.shape[0]
        end_idx = self.hf.end_idx
        max_tgt_len = self.max_tgt_len
        src_pad = self.hf.src_pad

        input_ids = torch.zeros((batch_size * num_beams, batch_x.shape[1]), device=device, dtype=torch.long)
        select_index = torch.arange(batch_size, device=device).view(-1, 1).repeat(1, num_beams)
        x = batch_x
        input_batch_size = x.shape[0]
        input_ids[0 : input_batch_size * num_beams] = x[select_index.reshape(-1)]
        am = (input_ids[0 : input_batch_size * num_beams] != src_pad).float()

        pred_scores = torch.full((input_batch_size, num_beams), -1e9, dtype=torch.float32, device=device)
        pred_scores[:, 0] = 0.0

        pred = torch.full(
            (input_batch_size * num_beams, 1),
            self.hf.trm.config.decoder_start_token_id,
            dtype=torch.long,
            device=device,
        )

        sqrt_k = int(math.sqrt(self.hf.tgt_voc_size))
        pred_last_token = (
            torch.arange(0, sqrt_k, device=device)
            .repeat(input_batch_size * num_beams)
            .view(input_batch_size, -1, 1)
        )

        for j in range(max_tgt_len - 1):
            input_x = input_ids[0 : input_batch_size * num_beams]
            emb_x = self.hf.remap_encoder_input_ids(input_x, self.branch_type)
            input_embeds = self.hf.trm.encoder.get_input_embeddings()(emb_x.long())
            output = self.hf.trm(
                inputs_embeds=input_embeds,
                attention_mask=am,
                decoder_input_ids=pred,
                output_hidden_states=True,
            )

            final_hidden = output.decoder_hidden_states[-1]
            if j == 0:
                dec_emb = self.hf.trm.decoder.get_input_embeddings().weight[:-3]
                cls_emb = dec_emb[:end_idx].unsqueeze(0)
            else:
                dec_emb = self.hf.trm.decoder.get_input_embeddings().weight[:-3]
                cls_emb = dec_emb[end_idx:].view(end_idx, end_idx, -1)[pred[:, -1]]

            logits = torch.matmul(final_hidden, cls_emb.transpose(1, 2))
            last_token_logits = logits[:, -1, :]
            last_token_logits = last_token_logits.view(input_batch_size, num_beams, -1)
            last_token_logits = torch.log_softmax(last_token_logits, dim=-1)
            pred_scores = (pred_scores.view(input_batch_size, num_beams, 1) + last_token_logits).view(
                input_batch_size, -1
            )

            pred = pred.view(input_batch_size * num_beams, 1, -1).repeat(1, sqrt_k, 1).view(
                input_batch_size, num_beams * sqrt_k, -1
            )
            pred = torch.cat([pred, pred_last_token], dim=-1)
            if pred.shape[-1] == max_tgt_len:
                pred_scores, index = pred_scores.topk(topk)
                index = index.unsqueeze(-1).expand(-1, -1, pred.shape[-1])
                pred = pred.gather(dim=1, index=index).view(input_batch_size * topk, -1)
            else:
                pred_scores, index = pred_scores.topk(num_beams)
                index = index.unsqueeze(-1).expand(-1, -1, pred.shape[-1])
                pred = pred.gather(dim=1, index=index).view(input_batch_size * num_beams, -1)

        all_pred = pred.view(batch_size, topk, -1)[:, :, 1:]
        out = _path_to_item_ids(all_pred, self._card, self.code_to_item)
        if return_scores:
            return out, pred_scores.view(batch_size, topk)
        return out

    def rerank_score_matrix(
        self,
        batch: dict,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """候选 item 的官方路径打分 [B, K]."""
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        batch_x = self._map_pad(input_ids, attention_mask)
        bsz, k = candidates.shape
        flat = candidates.reshape(-1)
        valid = flat > 0
        safe = flat.clone()
        safe[~valid] = 0
        temp_y = self.item_to_code_ext[safe]
        rep_x = batch_x.repeat_interleave(k, dim=0)

        with torch.no_grad():
            sc = compute_scores_official(
                self.hf,
                rep_x,
                temp_y,
                self.item_num,
                self.branch_type,
            )
        ssum = sc.sum(dim=-1)
        ssum = ssum.masked_fill(~valid, -1e9)
        return ssum.view(bsz, k)
