"""MGSR adapted to AllRec's model contract.

The implementation follows the authors' released modules: semantic-ID sequence
encoding, behavior-conditioned contrastive learning with hard negatives, and
coarse-to-fine hierarchical generative retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer


@dataclass
class MGSROutput:
    loss: torch.Tensor
    retrieval_loss: torch.Tensor
    contrastive_loss: torch.Tensor
    tokenization_loss: torch.Tensor
    rankings: Optional[torch.Tensor] = None


def _masked_mean(values, mask, dim):
    weights = mask.to(values.dtype)
    while weights.dim() < values.dim():
        weights = weights.unsqueeze(-1)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


class UserBehaviorProfiler(nn.Module):
    """Paper Eq. (16): activity, temporal, modality and interest statistics."""

    def __init__(self, profile_dim, max_sequence_length):
        super().__init__()
        self.max_sequence_length = int(max_sequence_length)
        self.profile_encoder = nn.Sequential(
            nn.Linear(10, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, profile_dim),
            nn.LayerNorm(profile_dim),
        )

    @staticmethod
    def _category_entropy(category_ids, mask):
        values = []
        for categories, valid in zip(category_ids, mask):
            selected = categories[valid]
            if selected.numel() == 0:
                values.append(categories.new_zeros((), dtype=torch.float))
                continue
            _, counts = torch.unique(selected, return_counts=True)
            probabilities = counts.float() / counts.sum()
            values.append(
                -(probabilities * probabilities.clamp_min(1e-8).log()).sum()
            )
        return torch.stack(values)

    def forward(self, item_ids, mask, timestamps, category_ids):
        lengths = mask.sum(dim=1).float()
        feedback = torch.ones_like(timestamps)
        activity = torch.stack(
            [
                lengths / max(float(self.max_sequence_length), 1.0),
                torch.log1p(lengths),
                _masked_mean(feedback, mask, dim=1),
            ],
            dim=-1,
        )
        intervals = (timestamps[:, 1:] - timestamps[:, :-1]).clamp_min(0)
        interval_mask = mask[:, 1:] & mask[:, :-1]
        interval_mean = _masked_mean(intervals, interval_mask, dim=1)
        centered = (intervals - interval_mean.unsqueeze(1)).square()
        interval_std = _masked_mean(centered, interval_mask, dim=1).sqrt()
        latest = timestamps.masked_fill(~mask, float("-inf")).max(dim=1).values
        latest = torch.where(torch.isfinite(latest), latest, torch.zeros_like(latest))
        temporal = torch.stack(
            [
                torch.log1p(latest.clamp_min(0)),
                torch.log1p(interval_mean),
                torch.log1p(interval_std),
            ],
            dim=-1,
        )
        # Amazon exposes text and image. The third released-code slot is audio.
        modality = timestamps.new_tensor([0.5, 0.5, 0.0]).expand(item_ids.size(0), -1)
        entropy = self._category_entropy(category_ids, mask).unsqueeze(-1)
        statistics = torch.cat([activity, temporal, modality, entropy], dim=-1)
        return self.profile_encoder(statistics)


class AdaptiveStrategyGenerator(nn.Module):
    def __init__(self, profile_dim, temperature_min, temperature_max, hard_ratio, steps):
        super().__init__()
        self.temperature_min = float(temperature_min)
        self.temperature_max = float(temperature_max)
        self.target_hard_ratio = float(hard_ratio)
        self.curriculum_steps = max(1, int(steps))
        self.temperature_mlp = nn.Sequential(
            nn.Linear(profile_dim, 128), nn.ReLU(), nn.Linear(128, 1)
        )

    def forward(self, profiles, training_step):
        normalized = torch.sigmoid(self.temperature_mlp(profiles)).squeeze(-1)
        temperatures = self.temperature_min + (
            self.temperature_max - self.temperature_min
        ) * normalized
        progress = min(max(float(training_step) / self.curriculum_steps, 0.0), 1.0)
        ratios = profiles.new_full(
            (profiles.size(0),), self.target_hard_ratio * progress
        )
        return temperatures, ratios


class HardNegativeMiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.difficulty_estimator = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid()
        )
        self.lambda_logits = nn.Parameter(torch.zeros(3))

    def forward(self, users, items, positives, candidates, count):
        positive = items[positives]
        candidate = items[candidates]
        user_norm = F.normalize(users, dim=-1)
        positive_norm = F.normalize(positive, dim=-1)
        candidate_norm = F.normalize(candidate, dim=-1)
        user_negative = (user_norm.unsqueeze(1) * candidate_norm).sum(dim=-1)
        positive_negative = (positive_norm.unsqueeze(1) * candidate_norm).sum(dim=-1)
        user_positive = (user_norm * positive_norm).sum(dim=-1, keepdim=True)
        features = torch.stack(
            [user_negative, positive_negative, user_positive.expand_as(user_negative)],
            dim=-1,
        )
        learned = self.difficulty_estimator(features).squeeze(-1)
        weights = self.lambda_logits.softmax(dim=0)
        scores = (
            weights[0] * user_negative
            + weights[1] * positive_negative
            + weights[2] * learned
        )
        order = scores.topk(min(count, candidates.size(1)), dim=1).indices
        return candidates.gather(1, order)


class AdaptiveContrastiveLearning(nn.Module):
    def __init__(self, config, n_items, max_sequence_length):
        super().__init__()
        self.n_items = int(n_items)
        self.num_negatives = int(config["num_negatives"])
        self.candidate_multiplier = int(config["hard_negative_candidate_multiplier"])
        profile_dim = 64
        self.profiler = UserBehaviorProfiler(profile_dim, max_sequence_length)
        self.strategy = AdaptiveStrategyGenerator(
            profile_dim,
            config["temperature_min"],
            config["temperature_max"],
            config["hard_negative_ratio"],
            config["hard_negative_curriculum_steps"],
        )
        self.hard_negative_miner = HardNegativeMiner()

    def _sample_candidates(self, positives, histories, count):
        rows = []
        for row_index, positive in enumerate(positives):
            excluded = torch.zeros(
                self.n_items, dtype=torch.bool, device=positives.device
            )
            excluded[0] = True
            excluded[positive] = True
            history = histories[row_index]
            history = history[(history > 0) & (history < self.n_items)]
            excluded[history] = True
            allowed = torch.where(~excluded)[0]
            if allowed.numel() == 0:
                raise ValueError("MGSR found no negative item outside the user history.")
            draws = torch.randint(0, allowed.numel(), (count,), device=allowed.device)
            rows.append(allowed[draws])
        return torch.stack(rows)

    def forward(
        self,
        user_embeddings,
        item_embeddings,
        item_ids,
        mask,
        timestamps,
        category_ids,
        positives,
        training_step,
    ):
        profiles = self.profiler(item_ids, mask, timestamps, category_ids)
        temperatures, hard_ratios = self.strategy(profiles, training_step)
        ratio = float(hard_ratios.mean().detach().clamp(0, 1))
        hard_count = min(round(self.num_negatives * ratio), self.num_negatives)
        random_count = self.num_negatives - hard_count
        candidate_count = max(
            self.num_negatives,
            self.num_negatives * self.candidate_multiplier,
            hard_count,
        )
        candidates = self._sample_candidates(positives, item_ids, candidate_count)
        if hard_count:
            hard = self.hard_negative_miner(
                user_embeddings,
                item_embeddings,
                positives,
                candidates,
                hard_count,
            )[:, :hard_count]
        else:
            hard = candidates[:, :0]
        random = candidates[:, hard_count : hard_count + random_count]
        negatives = torch.cat([hard, random], dim=1)

        user = F.normalize(user_embeddings, dim=-1)
        positive = F.normalize(item_embeddings[positives], dim=-1)
        negative = F.normalize(item_embeddings[negatives], dim=-1)
        temperatures = temperatures.clamp_min(1e-6)
        positive_logits = (user * positive).sum(dim=-1) / temperatures
        negative_logits = (
            (user.unsqueeze(1) * negative).sum(dim=-1)
            / temperatures.unsqueeze(1)
        )
        logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
        labels = torch.zeros(user.size(0), dtype=torch.long, device=user.device)
        return F.cross_entropy(logits, labels)


class CoarseGenerator(nn.Module):
    def __init__(self, hidden_dim, coarse_size, eta):
        super().__init__()
        self.eta = float(eta)
        self.user_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim)
        )
        self.output_projection = nn.Linear(hidden_dim, coarse_size)

    def forward(self, users, targets=None):
        projected = self.user_projection(users)
        logits = self.output_projection(projected)
        loss = (
            F.cross_entropy(logits, targets)
            if targets is not None
            else users.new_zeros(())
        )
        return projected, logits, loss

    def item_scores(self, projected, logits, item_coarse):
        # Reuse the trained classifier weights as coarse-code representations.
        # The released implementation allocates a separate code embedding here,
        # but that parameter never participates in a training loss and therefore
        # makes inference depend on a permanently random tensor.
        codes = F.normalize(self.output_projection.weight[item_coarse], dim=-1)
        compatibility = F.normalize(projected, dim=-1) @ codes.transpose(0, 1)
        return logits.log_softmax(dim=-1)[:, item_coarse] + self.eta * compatibility


class FineGenerator(nn.Module):
    def __init__(self, hidden_dim, coarse_size, fine_size, eta):
        super().__init__()
        self.fine_size = int(fine_size)
        self.eta = float(eta)
        self.coarse_embedding = nn.Embedding(coarse_size, hidden_dim)
        self.conditional_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output_weights = nn.Parameter(
            torch.empty(coarse_size, fine_size, hidden_dim)
        )
        self.output_bias = nn.Parameter(torch.zeros(coarse_size, fine_size))
        nn.init.xavier_uniform_(self.output_weights)

    def conditional_user(self, users, coarse_ids):
        coarse = self.coarse_embedding(coarse_ids)
        if coarse_ids.dim() == 1:
            return self.conditional_projection(torch.cat([users, coarse], dim=-1))
        expanded = users.unsqueeze(1).expand(-1, coarse_ids.size(1), -1)
        return self.conditional_projection(torch.cat([expanded, coarse], dim=-1))

    def logits(self, conditional, coarse_ids):
        weights = self.output_weights[coarse_ids]
        bias = self.output_bias[coarse_ids]
        return torch.einsum("...h,...fh->...f", conditional, weights) + bias

    def loss(self, users, target_coarse, target_fine):
        conditional = self.conditional_user(users, target_coarse)
        logits = self.logits(conditional, target_coarse)
        return F.cross_entropy(logits, target_fine)

    def score_items(self, user, coarse_ids, fine_ids):
        # The conditional user state and its fine-vocabulary distribution are
        # identical for every item carrying the same coarse code. Compute them
        # once per distinct code instead of materializing [num_items, fine_vocab].
        unique_coarse, inverse = torch.unique(
            coarse_ids, sorted=False, return_inverse=True
        )
        users = user.expand(unique_coarse.size(0), -1)
        conditional_by_code = self.conditional_user(users, unique_coarse)
        logits_by_code = self.logits(conditional_by_code, unique_coarse)
        log_probabilities = logits_by_code.log_softmax(dim=-1)
        predicted = log_probabilities[inverse, fine_ids]
        conditional = conditional_by_code[inverse]
        # A fine code is conditional on its coarse code.  Its corresponding
        # classifier row is trained by the fine-generation cross entropy and is
        # therefore the appropriate representation for ranking and novelty.
        fine = F.normalize(self.output_weights[coarse_ids, fine_ids], dim=-1)
        compatibility = (F.normalize(conditional, dim=-1) * fine).sum(dim=-1)
        return predicted + self.eta * compatibility, conditional, fine


class MGSR(AbstractModel):
    _LEGACY_INFERENCE_KEYS = {
        "coarse_generator.code_embedding.weight",
        "fine_generator.fine_embedding.weight",
    }

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        hidden_dim = int(config["hidden_dim"])
        ffn_dim = int(config["ffn_dim"])
        semantic_dim = int(config["multimodal_embedding_dim"])
        heads = int(config["num_attention_heads"])
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by num_attention_heads")
        self.n_items = int(dataset.n_items)
        self.max_sequence_length = int(tokenizer.max_history_sequence_len)
        self.num_time_buckets = int(config["num_time_buckets"])
        self.retrieval_loss_weight = float(config["retrieval_loss_weight"])
        self.contrastive_loss_weight = float(config["contrastive_loss_weight"])

        self.register_buffer(
            "catalog_semantic_ids",
            tokenizer.catalog_semantic_ids.long().clone(),
            persistent=True,
        )
        self.register_buffer(
            "item_category_ids",
            tokenizer.item_category_ids.long().clone(),
            persistent=True,
        )
        real_semantic_ids = self.catalog_semantic_ids[1:]
        unique_id_count = real_semantic_ids.unique(dim=0).size(0)
        if unique_id_count != real_semantic_ids.size(0):
            raise ValueError(
                "MGSR requires one unique [coarse, fine] semantic ID per item, "
                f"but found {real_semantic_ids.size(0) - unique_id_count} "
                "collisions. Rebuild the MGSR semantic-ID cache with "
                "semantic_id_assignment=unique_codebook_v1."
            )
        self.coarse_semantic_embedding = nn.Embedding(
            int(config["coarse_vocab_size"]), semantic_dim
        )
        self.fine_semantic_embedding = nn.Embedding(
            int(config["fine_vocab_size"]), semantic_dim
        )
        self.semantic_aggregation = nn.Sequential(
            nn.Linear(semantic_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.position_embedding = nn.Embedding(self.max_sequence_length, hidden_dim)
        self.time_interval_embedding = nn.Embedding(self.num_time_buckets, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=float(config["sequence_dropout"]),
            batch_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(
            layer, int(config["num_sequence_layers"])
        )
        self.contrastive_learning = AdaptiveContrastiveLearning(
            config, self.n_items, self.max_sequence_length
        )
        self.coarse_generator = CoarseGenerator(
            hidden_dim, config["coarse_vocab_size"], config["eta_coarse"]
        )
        self.fine_generator = FineGenerator(
            hidden_dim,
            config["coarse_vocab_size"],
            config["fine_vocab_size"],
            config["eta_fine"],
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load pre-fix checkpoints and migrate the shared sequence length."""
        saved_semantic_ids = state_dict.get("catalog_semantic_ids")
        if saved_semantic_ids is not None and not torch.equal(
            saved_semantic_ids.detach().cpu(),
            self.catalog_semantic_ids.detach().cpu(),
        ):
            raise RuntimeError(
                "MGSR checkpoint semantic IDs do not match the current catalog. "
                "A checkpoint trained with collided or otherwise different SIDs "
                "cannot be reused; train the recommender again with the current "
                "semantic-ID cache."
            )
        legacy_keys = self._LEGACY_INFERENCE_KEYS.intersection(state_dict)
        position_key = "position_embedding.weight"
        saved_positions = state_dict.get(position_key)
        positions_need_resize = (
            saved_positions is not None
            and saved_positions.shape != self.position_embedding.weight.shape
        )
        if legacy_keys or positions_need_resize:
            state_dict = state_dict.copy()
            for key in legacy_keys:
                state_dict.pop(key)
        if positions_need_resize:
            expected = self.position_embedding.weight.shape
            if (
                saved_positions.dim() != 2
                or saved_positions.size(1) != expected[1]
                or saved_positions.size(0) < expected[0]
            ):
                raise RuntimeError(
                    "MGSR cannot migrate position embeddings with shape "
                    f"{tuple(saved_positions.shape)} to {tuple(expected)}."
                )
            state_dict[position_key] = saved_positions[: expected[0]].clone()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def semantic_item_representations(self, semantic_ids):
        coarse = self.coarse_semantic_embedding(semantic_ids[..., 0])
        fine = self.fine_semantic_embedding(semantic_ids[..., 1])
        return self.semantic_aggregation(torch.cat([coarse, fine], dim=-1))

    @staticmethod
    def _extract_targets(labels, ignored_label=-100):
        if labels.dim() == 1:
            labels = labels.unsqueeze(1)
        valid = labels.ne(ignored_label)
        if not torch.all(valid.sum(dim=1) == 1):
            raise ValueError("MGSR expects exactly one target item per training row.")
        return labels[valid].long()

    def encode_user(self, batch):
        item_ids = batch["input_ids"].long()
        mask = batch["attention_mask"].bool()
        semantic_ids = self.catalog_semantic_ids[item_ids]
        values = self.semantic_item_representations(semantic_ids)
        values = values * mask.unsqueeze(-1).to(values.dtype)
        positions = torch.arange(item_ids.size(1), device=item_ids.device)
        timestamps = batch["timestamps"].float()
        intervals = torch.zeros_like(timestamps)
        intervals[:, 1:] = (timestamps[:, 1:] - timestamps[:, :-1]).clamp_min(0)
        buckets = torch.floor(torch.log2(intervals + 1)).long()
        buckets = buckets.clamp(max=self.num_time_buckets - 1)
        inputs = (
            values
            + self.position_embedding(positions).unsqueeze(0)
            + self.time_interval_embedding(buckets)
        )
        inputs = inputs * mask.unsqueeze(-1).to(inputs.dtype)
        encoded = self.sequence_encoder(inputs, src_key_padding_mask=~mask)
        last_index = mask.sum(dim=1).clamp_min(1) - 1
        users = encoded[
            torch.arange(encoded.size(0), device=encoded.device), last_index
        ]
        return users, item_ids, mask, timestamps

    def _retrieval_loss(self, users, targets, item_coarse, item_fine):
        target_coarse = item_coarse[targets]
        target_fine = item_fine[targets]
        _, _, coarse_loss = self.coarse_generator(users, target_coarse)
        fine_loss = self.fine_generator.loss(users, target_coarse, target_fine)
        return coarse_loss + fine_loss

    def forward(self, batch: dict, return_loss=True, training_step=0):
        users, item_ids, mask, timestamps = self.encode_user(batch)
        item_embeddings = self.semantic_item_representations(self.catalog_semantic_ids)
        item_embeddings = item_embeddings.clone()
        item_embeddings[0].zero_()
        targets = self._extract_targets(batch["labels"], self.tokenizer.ignored_label)
        item_coarse = self.catalog_semantic_ids[:, 0]
        item_fine = self.catalog_semantic_ids[:, 1]
        retrieval_loss = self._retrieval_loss(users, targets, item_coarse, item_fine)
        category_ids = self.item_category_ids[item_ids]
        contrastive_loss = self.contrastive_learning(
            users,
            item_embeddings,
            item_ids,
            mask,
            timestamps,
            category_ids,
            targets,
            training_step,
        )
        loss = (
            self.retrieval_loss_weight * retrieval_loss
            + self.contrastive_loss_weight * contrastive_loss
        )
        return MGSROutput(
            loss=loss,
            retrieval_loss=retrieval_loss,
            contrastive_loss=contrastive_loss,
            tokenization_loss=loss.new_zeros(()),
        )

    def _hierarchical_rank(self, users, histories, requested_k):
        if requested_k < 1:
            raise ValueError("MGSR requires n_return_sequences to be positive.")
        item_coarse = self.catalog_semantic_ids[:, 0]
        item_fine = self.catalog_semantic_ids[:, 1]
        real_items = torch.arange(1, self.n_items, device=users.device)
        if real_items.numel() == 0:
            return torch.zeros(
                (users.size(0), requested_k), dtype=torch.long, device=users.device
            )
        real_coarse = item_coarse[1:]
        real_fine = item_fine[1:]
        projected, coarse_logits, _ = self.coarse_generator(users)
        all_coarse_scores = self.coarse_generator.item_scores(
            projected, coarse_logits, real_coarse
        )
        # Empty coarse codes cannot retrieve an item. Masking them before top-k
        # prevents sparse codebooks from wasting most of the coarse beam.
        occupied_codes = torch.zeros(
            coarse_logits.size(1), dtype=torch.bool, device=users.device
        )
        occupied_codes[real_coarse.unique()] = True
        top_code_count = min(
            int(self.config["top_n_coarse"]), int(occupied_codes.sum().item())
        )
        occupied_logits = coarse_logits.masked_fill(
            ~occupied_codes.unsqueeze(0), float("-inf")
        )
        top_codes = occupied_logits.topk(top_code_count, dim=-1).indices
        results = []
        for batch_index in range(users.size(0)):
            candidate_parts = []
            candidate_score_parts = []
            for code in top_codes[batch_index]:
                positions = torch.where(real_coarse == code)[0]
                if positions.numel() == 0:
                    continue
                items = real_items[positions]
                fine_scores, _, _ = self.fine_generator.score_items(
                    users[batch_index : batch_index + 1],
                    real_coarse[positions],
                    real_fine[positions],
                )
                # Items sharing a coarse code have the same coarse probability.
                # Use the trained conditional fine generator before truncating
                # the bucket instead of selecting an arbitrary tied subset.
                scores = all_coarse_scores[batch_index, positions] + fine_scores
                count = min(int(self.config["top_m_per_coarse"]), positions.numel())
                order = scores.topk(count).indices
                candidate_parts.append(items[order])
                candidate_score_parts.append(scores[order])
            candidates = (
                torch.cat(candidate_parts)
                if candidate_parts
                else real_items[:0]
            )
            candidate_scores = (
                torch.cat(candidate_score_parts)
                if candidate_score_parts
                else all_coarse_scores.new_empty((0,))
            )
            if candidates.numel() < requested_k:
                # Preserve a fixed [B, K] evaluator contract for sparse codebooks.
                missing = requested_k - candidates.numel()
                fallback_fine_scores, _, _ = self.fine_generator.score_items(
                    users[batch_index : batch_index + 1], real_coarse, real_fine
                )
                fallback_scores = (
                    all_coarse_scores[batch_index] + fallback_fine_scores
                )
                fallback_order = fallback_scores.argsort(descending=True)
                fallback = real_items[fallback_order]
                fallback_scores = fallback_scores[fallback_order]
                if candidates.numel():
                    unseen = ~torch.isin(fallback, candidates)
                    fallback = fallback[unseen]
                    fallback_scores = fallback_scores[unseen]
                candidates = torch.cat([candidates, fallback[:missing]])
                candidate_scores = torch.cat(
                    [candidate_scores, fallback_scores[:missing]]
                )

            keep = min(
                max(int(self.config["top_l_fine"]), requested_k),
                candidates.numel(),
            )
            selected_order = candidate_scores.topk(keep).indices
            selected = candidates[selected_order]
            relevance = candidate_scores[selected_order]
            selected_coarse = item_coarse[selected]
            selected_fine = item_fine[selected]
            _, _, fine_embeddings = self.fine_generator.score_items(
                users[batch_index : batch_index + 1],
                selected_coarse,
                selected_fine,
            )
            fine_embeddings = F.normalize(fine_embeddings, dim=-1)
            pairwise = fine_embeddings @ fine_embeddings.transpose(0, 1)
            reference_count = min(
                int(self.config.get("final_top_k", 20)), selected.numel()
            )
            reference = relevance.topk(reference_count).indices
            penalties = pairwise[:, reference].sum(dim=-1)
            is_reference = torch.isin(
                torch.arange(selected.numel(), device=selected.device), reference
            )
            penalties = penalties - is_reference.to(penalties.dtype)
            diversity = relevance - float(self.config["diversity_penalty"]) * penalties

            history = histories[batch_index]
            history = history[(history > 0) & (history < self.n_items)]
            if history.numel():
                history_fine = F.normalize(
                    self.fine_generator.output_weights[
                        item_coarse[history], item_fine[history]
                    ],
                    dim=-1,
                )
                novelty = 1.0 - (
                    fine_embeddings @ history_fine.transpose(0, 1)
                ).max(dim=-1).values
            else:
                novelty = torch.ones_like(relevance)
            balance = float(self.config["novelty_balance"])
            final_scores = balance * diversity + (1.0 - balance) * novelty
            order = final_scores.argsort(descending=True)[:requested_k]
            ranked = selected[order]
            if ranked.numel() < requested_k:
                # This can only happen when the entire catalog is smaller than K.
                ranked = F.pad(ranked, (0, requested_k - ranked.numel()), value=0)
            results.append(ranked)
        return torch.stack(results)

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences=1):
        users, histories, _, _ = self.encode_user(batch)
        return self._hierarchical_rank(users, histories, int(n_return_sequences))
