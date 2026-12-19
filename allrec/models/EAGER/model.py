from dataclasses import dataclass

import torch

from allrec.model import AbstractModel
from allrec.models.EAGER.eager_official_branch import EAGEROfficialBranch


@dataclass
class EAGERTrainOutput:
    loss: torch.Tensor


class EAGER(AbstractModel):
    """
    EAGER 双流: 官方 EncoderDecoder 骨干 (非 LIGER/T5).
    协同分支 branch_type=0, 文本分支 branch_type=1; 可选共享 encoder.
    """

    def __init__(self, config: dict, dataset, tokenizer):
        super(EAGER, self).__init__(config, dataset, tokenizer)
        self.share_encoder = bool(config.get("share_encoder", True))
        self.use_con = bool(config.get("use_con", False))
        self.use_guide = bool(config.get("use_guide", False))
        self.alignment_mode = str(config.get("eager_alignment_mode", "official")).lower()
        self.inference_mode = str(config.get("eager_inference_mode", self.alignment_mode)).lower()
        if self.alignment_mode not in {"official", "paper"}:
            raise ValueError(
                f"EAGER eager_alignment_mode must be 'official' or 'paper', got {self.alignment_mode}."
            )
        if self.inference_mode not in {"official", "paper"}:
            raise ValueError(
                f"EAGER eager_inference_mode must be 'official' or 'paper', got {self.inference_mode}."
            )

        self.collaborative_branch = EAGEROfficialBranch(
            config, dataset, tokenizer.item2tokens_collaborative, 0, tokenizer
        )
        self.text_branch = EAGEROfficialBranch(
            config, dataset, tokenizer.item2tokens_text, 1, tokenizer
        )
        if self.share_encoder:
            self.text_branch.hf.trm.encoder = self.collaborative_branch.hf.trm.encoder

        self._disable_unused_branch_params(self.collaborative_branch)
        self._disable_unused_branch_params(self.text_branch)

    @staticmethod
    def _freeze_module(module):
        for param in module.parameters():
            param.requires_grad_(False)

    def _disable_unused_branch_params(self, branch):
        if not self.use_con:
            self._freeze_module(branch.hf.fc_proj1)

        if not self.use_guide:
            self._freeze_module(branch.hf.guide_proj)
            self._freeze_module(branch.hf.trans_d_rec)
            self._freeze_module(branch.hf.fc_comp)
            branch.hf.start_vec.requires_grad_(False)
            branch.hf.mask_vec.requires_grad_(False)

    @property
    def n_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"[EAGER] Total trainable parameters: {total:,}"

    def forward(self, batch: dict, return_loss=True):
        del return_loss
        out_t = self.text_branch(batch, guide_feat=None)
        out_c = self.collaborative_branch(batch, guide_feat=out_t.guide_feat)
        loss = out_c.loss + out_t.loss
        return EAGERTrainOutput(loss=loss)

    def _concat_unique_candidates(
        self, collab_preds: torch.Tensor, text_preds: torch.Tensor
    ) -> torch.Tensor:
        device = collab_preds.device
        bsz = collab_preds.size(0)
        max_candidates = collab_preds.size(1) + text_preds.size(1)
        merged = torch.zeros((bsz, max_candidates), dtype=torch.long, device=device)
        for i in range(bsz):
            candidates = torch.cat([collab_preds[i], text_preds[i]], dim=0).tolist()
            uniq = [item for item in list(set(candidates)) if item > 0]
            while len(uniq) < max_candidates:
                uniq.append(0)
            merged[i] = torch.tensor(uniq, dtype=torch.long, device=device)
        return merged

    def _concat_unique_candidates_with_scores(
        self,
        collab_preds: torch.Tensor,
        collab_scores: torch.Tensor,
        text_preds: torch.Tensor,
        text_scores: torch.Tensor,
    ):
        device = collab_preds.device
        bsz = collab_preds.size(0)
        max_candidates = collab_preds.size(1) + text_preds.size(1)
        merged = torch.zeros((bsz, max_candidates), dtype=torch.long, device=device)
        scores = torch.full((bsz, max_candidates), -1e9, dtype=torch.float32, device=device)

        for i in range(bsz):
            best = {}
            candidates = torch.cat([collab_preds[i], text_preds[i]], dim=0).tolist()
            candidate_scores = torch.cat([collab_scores[i], text_scores[i]], dim=0).tolist()
            for item, score in zip(candidates, candidate_scores):
                item = int(item)
                if item <= 0:
                    continue
                score = float(score)
                if item not in best or score > best[item]:
                    best[item] = score

            ordered = sorted(best.items(), key=lambda x: x[1], reverse=True)
            for j, (item, score) in enumerate(ordered[:max_candidates]):
                merged[i, j] = item
                scores[i, j] = score
        return merged, scores

    def generate(self, batch, n_return_sequences=1):
        num_beams = int(self.config.get("num_beams", 100))
        topk = int(n_return_sequences)
        if self.inference_mode == "paper":
            collab_preds, collab_scores = self.collaborative_branch.beam_predict(
                batch, topk=topk, num_beams=num_beams, return_scores=True
            )
            text_preds, text_scores = self.text_branch.beam_predict(
                batch, topk=topk, num_beams=num_beams, return_scores=True
            )
            merged, final_scores = self._concat_unique_candidates_with_scores(
                collab_preds, collab_scores, text_preds, text_scores
            )
        else:
            collab_preds = self.collaborative_branch.beam_predict(
                batch, topk=topk, num_beams=num_beams
            )
            text_preds = self.text_branch.beam_predict(batch, topk=topk, num_beams=num_beams)
            merged = self._concat_unique_candidates(collab_preds, text_preds)

            c_sc = self.collaborative_branch.rerank_score_matrix(batch, merged)
            t_sc = self.text_branch.rerank_score_matrix(batch, merged)
            final_scores = c_sc + t_sc
        rerank_indices = torch.argsort(final_scores, dim=-1, descending=True)[:, :n_return_sequences]
        return merged.gather(1, rerank_indices)
