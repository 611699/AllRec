"""
官方 EAGER HFTransformerModel 的本地化实现 (Bert EncoderDecoder + 两级 dec_emb CE).
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, EncoderDecoderConfig, EncoderDecoderModel

from allrec.models.EAGER.transformer.decoder import TransformerDecoder
from allrec.models.EAGER.transformer.sinusoidal_positional_embedding import SinusoidalPositionalEmbedding


def _generate_pad_mask(x: torch.Tensor, pad: int) -> torch.Tensor:
    return (x != pad).float()


def info_nce(
    query,
    positive_key,
    negative_keys=None,
    temperature=0.1,
    reduction='mean',
    negative_mode='unpaired',
    mask=None,
    norm=True,
):
    if negative_keys is not None:
        if negative_mode == 'paired' and len(query) != len(negative_keys):
            raise ValueError("negative_keys batch mismatch")
    if norm:
        query, positive_key, negative_keys = normalize(query, positive_key, negative_keys)
    if negative_keys is not None:
        positive_logit = torch.sum(query * positive_key, dim=1, keepdim=True)
        if negative_mode == 'unpaired':
            negative_logits = query @ transpose(negative_keys)
        elif negative_mode == 'paired':
            query = query.unsqueeze(1)
            negative_logits = query @ transpose(negative_keys)
            negative_logits = negative_logits.squeeze(1)
        logits = torch.cat([positive_logit, negative_logits], dim=1)
        labels = torch.zeros(len(logits), dtype=torch.long, device=query.device)
    else:
        logits = query @ transpose(positive_key)
        labels = torch.arange(len(query), device=query.device)
    return F.cross_entropy(logits / temperature, labels, reduction=reduction)


def transpose(x):
    return x.transpose(-2, -1)


def normalize(*xs):
    return [None if x is None else F.normalize(x, dim=-1) for x in xs]


class HFTransformerModel(nn.Module):
    def __init__(
        self,
        src_voc_size=1000,
        tgt_voc_size=4,
        max_src_len=69,
        max_tgt_len=15,
        d_model=96,
        gct_dim=None,
        guide_dim=None,
        nhead=4,
        device=None,
        enc_num_layers=6,
        dec_num_layers=6,
        intermediate_size=1024,
        position_embedding_type='absolute',
        item_num=1,
        alignment_mode='official',
    ):
        super().__init__()
        alignment_mode = str(alignment_mode).lower()
        if alignment_mode not in {'official', 'paper'}:
            raise ValueError(f"EAGER alignment_mode must be 'official' or 'paper', got {alignment_mode}.")
        self.alignment_mode = alignment_mode
        self.src_voc_size = src_voc_size
        self.item_num = item_num
        self.tgt_voc_size = tgt_voc_size
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.device = device
        # AllRec uses 1-based item ids and 0 as PAD before branch remapping, so
        # keep the two item regions disjoint and place PAD at the dedicated tail id.
        self.src_pad = src_voc_size
        self.tgt_pad = tgt_voc_size - 1
        self.tgt_cls = tgt_voc_size

        config_encoder = BertConfig(
            vocab_size=src_voc_size + 2,
            hidden_size=d_model,
            num_hidden_layers=enc_num_layers,
            num_attention_heads=nhead,
            intermediate_size=intermediate_size,
            pad_token_id=self.src_pad,
            position_embedding_type=position_embedding_type,
            max_position_embeddings=max_src_len + 1,
        )
        config_decoder = BertConfig(
            vocab_size=tgt_voc_size + 1,
            hidden_size=d_model,
            num_hidden_layers=dec_num_layers,
            num_attention_heads=nhead,
            intermediate_size=intermediate_size,
            pad_token_id=self.tgt_pad,
            position_embedding_type=position_embedding_type,
            max_position_embeddings=max_tgt_len + 1 + 1,
        )
        config_decoder.is_decoder = True
        config_decoder.add_cross_attention = True
        config = EncoderDecoderConfig.from_encoder_decoder_configs(config_encoder, config_decoder)
        self.trm = EncoderDecoderModel(config=config)

        self.trm.config.decoder_start_token_id = tgt_voc_size - 2
        self.trm.config.pad_token_id = self.tgt_pad

        self.encoder_start_token_id = src_voc_size + 1
        self.decoder_start_token_id = tgt_voc_size - 1
        self.loss_fct = nn.CrossEntropyLoss()
        self.d_model = d_model
        self.gct_dim = d_model if gct_dim is None else int(gct_dim)
        self.fc_proj1 = nn.Linear(d_model, self.gct_dim)
        self.word_pos_encoder = SinusoidalPositionalEmbedding(d_model, 0, 10)
        if guide_dim is None:
            self.guide_proj = nn.Identity()
        else:
            self.guide_proj = nn.Linear(int(guide_dim), d_model)
        self.trans_d_rec = TransformerDecoder(num_layers=1, d_model=d_model, num_heads=nhead)
        self.fc_comp = nn.Linear(d_model, 1)
        self.start_vec = nn.Parameter(torch.zeros(d_model), requires_grad=True)
        self.mask_vec = nn.Parameter(torch.zeros(d_model), requires_grad=True)
        self.recon_temperature = 1.0
        self.gct_loss_weight = 1.0
        self.stt_loss_weight = 1.0
        self.gct_negative_sample_size = 2048
        self.official_gct_temperature = 0.3
        self.official_behavior_gct_weight = 1.0
        self.official_text_gct_weight = 10.0

        end_idx = int(math.sqrt(self.tgt_voc_size))
        self.end_idx = end_idx

    def remap_encoder_input_ids(self, input_ids: torch.Tensor, branch_type: int) -> torch.Tensor:
        """
        Map AllRec history ids to the encoder vocabulary space.

        - branch 0 (collaborative): item ids stay in [1, item_num]
        - branch 1 (text): item ids shift to [item_num + 1, 2 * item_num]
        - PAD always maps to self.src_pad
        """
        emb_x = input_ids.long().clone()
        if branch_type == 1:
            mask = emb_x != self.src_pad
            emb_x[mask] = emb_x[mask] + self.item_num
        return emb_x

    def forward(
        self,
        batch_x,
        seq_x,
        batch_y,
        data_emb=None,
        orig_y=None,
        type=0,
        use_con=False,
        use_guide=False,
        guide_feat=None,
        src_decoder_emb=None,
        src_y=None,
    ):
        x, y = batch_x, batch_y
        dev = x.device
        start_token = self.trm.config.decoder_start_token_id
        prompt_y = y + 1 - 1
        prompt_y[:, -1] = prompt_y[:, 0] * self.end_idx + prompt_y[:, -1] + self.end_idx
        st = torch.full((y.size(0), 1), start_token, device=dev, dtype=torch.long)
        cls = torch.full((y.size(0), 1), self.tgt_cls, device=dev, dtype=torch.long)
        prompt_y = torch.cat([st, prompt_y, cls], dim=-1)

        src_key_padding_mask = _generate_pad_mask(x, self.src_pad).to(dev)
        tgt_key_padding_mask = _generate_pad_mask(prompt_y, self.tgt_pad).to(dev)

        emb_x = self.remap_encoder_input_ids(x, type)
        input_embeds = self.trm.encoder.get_input_embeddings()(emb_x.long())

        decoder_embeds = self.trm.decoder.get_input_embeddings()(prompt_y.long())

        z = self.trm(
            inputs_embeds=input_embeds,
            attention_mask=src_key_padding_mask,
            decoder_inputs_embeds=decoder_embeds,
            decoder_attention_mask=tgt_key_padding_mask,
            output_hidden_states=True,
        )

        final_hidden = z.decoder_hidden_states[-1]

        if True or type == 0 or src_decoder_emb is not None:
            dec_emb = self.trm.decoder.get_input_embeddings().weight[:-3]
            dec_emb_l1 = dec_emb[: self.end_idx]
            dec_emb_l2 = dec_emb[self.end_idx :].view(self.end_idx, self.end_idx, -1)[y[:, 0]]
        else:
            cur_dec_emb = self.trm.decoder.get_input_embeddings().weight[:-3]
            dec_emb_l1 = cur_dec_emb[:: self.end_idx]
            dec_emb_l2 = src_decoder_emb.view(self.end_idx, self.end_idx, -1)[src_y[:, 0]]

        logits1 = torch.matmul(final_hidden, dec_emb_l1.unsqueeze(0).transpose(1, 2))
        logits2 = torch.matmul(final_hidden, dec_emb_l2.transpose(1, 2))
        loss1 = self.loss_fct(logits1[:, 0, :].contiguous().view(y.size(0), -1), y[:, 0])
        loss2 = self.loss_fct(logits2[:, 1, :].contiguous().view(y.size(0), -1), y[:, 1])
        z.loss = (loss1 + loss2) / 2
        global_feat = z.decoder_hidden_states[-1][:, -1]
        guide_output_feat = global_feat

        if self.alignment_mode == 'official':
            guide_output_feat = self.fc_proj1(F.normalize(global_feat, dim=-1))

        contra_loss = torch.zeros((), device=dev, dtype=torch.float32)
        if use_con and data_emb is not None and orig_y is not None:
            with torch.no_grad():
                de = data_emb.to(device=dev, dtype=torch.float32)
                positive_emb = de.index_select(0, orig_y.long())

            if self.alignment_mode == 'official':
                # The released code uses sampled negatives and InfoNCE here,
                # although the paper reports positive-only Smooth L1.
                negative_pool = de[1:] if de.size(0) > 1 else de
                n_neg = min(int(self.gct_negative_sample_size), negative_pool.size(0))
                sample_id = torch.randperm(negative_pool.size(0), device=dev)[:n_neg]
                sample_emb = negative_pool.index_select(0, sample_id)
                sample_emb = sample_emb.view(1, n_neg, -1).expand(len(guide_output_feat), -1, -1)
                contra_loss = info_nce(
                    guide_output_feat,
                    positive_emb.float(),
                    sample_emb.float(),
                    temperature=self.official_gct_temperature,
                    negative_mode='paired',
                )
                weight = (
                    self.official_behavior_gct_weight
                    if type == 0
                    else self.official_text_gct_weight
                )
                z.loss = z.loss + weight * contra_loss
            else:
                # Paper Eq. (3): positive-only summary-token distillation.
                gf = self.fc_proj1(global_feat)
                contra_loss = F.smooth_l1_loss(gf, positive_emb.float())
                z.loss = z.loss + self.gct_loss_weight * contra_loss

        recon_loss = torch.zeros((), device=dev, dtype=torch.float32)
        est_loss = torch.zeros((), device=dev, dtype=torch.float32)
        if use_guide and type == 0 and guide_feat is not None:
            decoder_emb = self.trm.decoder.get_input_embeddings()
            input_feat = decoder_emb(y)
            input_len = torch.ones([len(input_feat)], device=dev) * 2

            guide_feat = guide_feat.detach()
            guide_feat = self.guide_proj(guide_feat).unsqueeze(1)

            bsz, l, dim = input_feat.size()
            xx = torch.zeros([bsz, l + 1, dim], device=dev)
            xx[:, 0, :] = self.start_vec.clone()
            xx[:, 1:] = input_feat
            words_feat = xx
            words_pos = self.word_pos_encoder(words_feat)
            first_col = True
            if random.random() > 0.5:
                first_col = False
            mask_token = self.mask_vec.unsqueeze(0).unsqueeze(0)
            masked_pos = torch.zeros(words_feat.size(0), words_feat.size(1), device=dev)
            if first_col:
                masked_pos[:, 1] = 1
                words_feat = words_feat.clone()
                words_feat[:, 1] = mask_token.squeeze(0)
            else:
                masked_pos[:, 2] = 1
                words_feat = words_feat.clone()
                words_feat[:, 2] = mask_token.squeeze(0)
            words_feat = words_feat + words_pos

            h = self.trans_d_rec(guide_feat, None, words_feat, None)
            h = h.masked_select(masked_pos.unsqueeze(-1) == 1).view(-1, self.d_model)

            decoder_emb_w = self.trm.decoder.get_input_embeddings().weight[:-3]
            if first_col:
                pos_id = y[:, 0]
                pos_emb = decoder_emb_w[pos_id].detach()
                neg_emb = decoder_emb_w.detach()[: self.end_idx].unsqueeze(0).expand(len(pos_emb), -1, -1)
                recon_loss = info_nce(
                    h,
                    pos_emb,
                    neg_emb,
                    temperature=self.recon_temperature,
                    negative_mode='paired',
                    norm=False,
                )
            else:
                pos_id = y[:, 0] * self.end_idx + y[:, 1] + self.end_idx
                pos_emb = decoder_emb_w[pos_id].detach()
                neg_emb = decoder_emb_w.detach()[self.end_idx :].view(self.end_idx, self.end_idx, -1)[y[:, 0]]
                recon_loss = info_nce(
                    h,
                    pos_emb,
                    neg_emb,
                    temperature=self.recon_temperature,
                    negative_mode='paired',
                    norm=False,
                )
            first_col = True
            if random.random() > 0.5:
                first_col = False
            pos_words_feat = xx
            if first_col:
                neg_id = np.random.randint(0, self.end_idx, (pos_words_feat.size(0), pos_words_feat.size(1)))
            else:
                neg_id = np.random.randint(
                    self.end_idx,
                    self.end_idx ** 2 + self.end_idx,
                    (pos_words_feat.size(0), pos_words_feat.size(1)),
                )
            neg_id = torch.from_numpy(neg_id).long().to(dev)
            neg_vec = decoder_emb_w[neg_id]
            neg_words_feat, _neg_masked_pos = self._neg_words(pos_words_feat, input_len, first_col, neg_vec)

            pos_words_feat = pos_words_feat + words_pos
            neg_words_feat = neg_words_feat + words_pos

            pos_h = self.trans_d_rec(guide_feat, None, pos_words_feat, None)
            neg_h = self.trans_d_rec(guide_feat, None, neg_words_feat, None)
            pos_logit = self.fc_comp(pos_h)[:, 0]
            neg_logit = self.fc_comp(neg_h)[:, 0]
            logit = torch.cat([pos_logit, neg_logit], dim=0)
            label = torch.cat([torch.ones(len(pos_logit), device=dev), torch.zeros(len(neg_logit), device=dev)], dim=0).view(-1, 1)
            est_loss = F.binary_cross_entropy_with_logits(logit, label)
            z.loss = z.loss + self.stt_loss_weight * (recon_loss + est_loss)

        return z, recon_loss, guide_output_feat

    def _neg_words(self, words_feat, words_len, first_col, neg_vec):
        masked_words = []
        for i, l in enumerate(words_len):
            num_masked_words = 1
            masked_words.append(torch.zeros([words_feat.size(1)], dtype=torch.uint8, device=words_feat.device))
            if first_col:
                choices = np.random.choice(np.arange(1, 2), num_masked_words, replace=False)
            else:
                choices = np.random.choice(np.arange(2, 3), num_masked_words, replace=False)
            masked_words[-1][choices] = 1
        masked_words = torch.stack(masked_words, 0).unsqueeze(-1)
        masked_words_vec = words_feat.new_zeros(*words_feat.size()) + neg_vec
        masked_words_vec = masked_words_vec.masked_fill_(masked_words == 0, 0)
        words_feat1 = words_feat.masked_fill(masked_words == 1, 0) + masked_words_vec
        return words_feat1, masked_words


def compute_scores_official(
    hf: HFTransformerModel,
    batch_x: torch.Tensor,
    temp_y: torch.Tensor,
    item_num: int,
    branch_type: int,
):
    """
    对齐官方 Trm4Rec.compute_scores: 返回 [N, 2] 的逐位置负交叉熵.
    """
    attention_mask = (batch_x != hf.src_pad).float()
    dev = batch_x.device
    end_idx = hf.end_idx

    prompt_y = temp_y + 1 - 1
    prompt_y[:, 1] = end_idx * prompt_y[:, 0] + prompt_y[:, 1] + end_idx
    start_id = hf.trm.config.decoder_start_token_id
    st = torch.full((temp_y.size(0), 1), start_id, device=dev, dtype=torch.long)
    cls = torch.full((temp_y.size(0), 1), hf.tgt_cls, device=dev, dtype=torch.long)
    prompt_y = torch.cat([st, prompt_y, cls], dim=-1)
    tgt_key_padding_mask = (prompt_y != hf.tgt_pad).float()

    emb_x = hf.remap_encoder_input_ids(batch_x, branch_type)

    input_embeds = hf.trm.encoder.get_input_embeddings()(emb_x.long())
    output = hf.trm(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        decoder_input_ids=prompt_y.long(),
        decoder_attention_mask=tgt_key_padding_mask,
        output_hidden_states=True,
    )

    final_hidden = output.decoder_hidden_states[-1]
    dec_emb = hf.trm.decoder.get_input_embeddings().weight[:-3]
    dec_emb_l1 = dec_emb[:end_idx]
    dec_emb_l2 = dec_emb[end_idx:].view(end_idx, end_idx, -1)[temp_y[:, 0]]

    logits1 = torch.matmul(final_hidden, dec_emb_l1.unsqueeze(0).transpose(1, 2))
    logits2 = torch.matmul(final_hidden, dec_emb_l2.transpose(1, 2))
    loss1 = F.cross_entropy(
        logits1[:, 0, :].contiguous().view(temp_y.size(0), -1), temp_y[:, 0], reduction='none'
    )
    loss2 = F.cross_entropy(
        logits2[:, 1, :].contiguous().view(temp_y.size(0), -1), temp_y[:, 1], reduction='none'
    )
    loss = torch.cat([loss1.view(-1, 1), loss2.view(-1, 1)], dim=-1)
    return -loss
