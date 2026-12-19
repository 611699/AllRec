"""DMMD4SR adapted to AllRec's model interface.

The model-private implementation follows the authors' released ACMMM 2025
code: domain-shift diffusion, intent-conditioned diffusion, uncertainty-guided
Top-K expert fusion, final sequence diffusion, and a causal SASRec encoder.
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
from allrec.models.DMMD4SR.diffusion import DiffusionProcess, SDNet


@dataclass
class DMMD4SROutput:
    loss: Optional[torch.Tensor] = None
    recommendation_loss: Optional[torch.Tensor] = None
    text_domain_loss: Optional[torch.Tensor] = None
    image_domain_loss: Optional[torch.Tensor] = None
    multilevel_diffusion_loss: Optional[torch.Tensor] = None
    scores: Optional[torch.Tensor] = None


class SequenceEncoderLayer(nn.Module):
    """Post-norm causal Transformer layer matching the released SASRec block."""

    def __init__(self, config: dict):
        super().__init__()
        hidden_size = int(config["hidden_size"])
        dropout = float(config["hidden_dropout_prob"])
        self.attention = nn.MultiheadAttention(
            hidden_size,
            int(config["num_attention_heads"]),
            dropout=float(config["attention_probs_dropout_prob"]),
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(
            hidden_size, eps=float(config["layer_norm_eps"])
        )
        self.feed_forward_in = nn.Linear(hidden_size, 4 * hidden_size)
        self.feed_forward_out = nn.Linear(4 * hidden_size, hidden_size)
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(
            hidden_size, eps=float(config["layer_norm_eps"])
        )
        activations = {"gelu": F.gelu, "relu": F.relu, "swish": F.silu}
        activation_name = str(config["hidden_act"]).lower()
        if activation_name not in activations:
            raise ValueError(f"Unsupported DMMD4SR activation: {activation_name}")
        self.activation = activations[activation_name]

    def forward(
        self,
        hidden: torch.Tensor,
        causal_mask: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            hidden,
            hidden,
            hidden,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        hidden = self.attention_norm(
            hidden + self.attention_dropout(attended)
        )
        feed_forward = self.feed_forward_out(
            self.activation(self.feed_forward_in(hidden))
        )
        return self.feed_forward_norm(
            hidden + self.feed_forward_dropout(feed_forward)
        )


class SequenceEncoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                SequenceEncoderLayer(config)
                for _ in range(int(config["num_hidden_layers"]))
            ]
        )

    def forward(
        self, hidden: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        length = hidden.size(1)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device),
            diagonal=1,
        )
        padding_mask = ~attention_mask.bool()
        for layer in self.layers:
            hidden = layer(hidden, causal_mask, padding_mask)
        return hidden


class UncertaintyGuidedFusion(nn.Module):
    """Released uncertainty prediction, Top-K routing, and expert fusion."""

    def __init__(self, config: dict):
        super().__init__()
        hidden_size = int(config["hidden_size"])
        self.expert_count = int(config["uncertainty_expert_count"])
        self.topk = int(config["uncertainty_topk"])
        if not 1 <= self.topk <= self.expert_count:
            raise ValueError("uncertainty_topk must be in [1, expert_count].")
        self.log_sigma_min = float(config["uncertainty_log_sigma_min"])
        self.log_sigma_max = float(config["uncertainty_log_sigma_max"])

        self.text_mu = nn.Linear(hidden_size, hidden_size)
        self.text_log_sigma = nn.Linear(hidden_size, hidden_size)
        self.image_mu = nn.Linear(hidden_size, hidden_size)
        self.image_log_sigma = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Linear(hidden_size, self.expert_count)
        self.text_experts = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(self.expert_count)]
        )
        self.image_experts = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(self.expert_count)]
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )

    def _route(self, latent: torch.Tensor) -> torch.Tensor:
        probabilities = F.softmax(self.gate(latent), dim=-1)
        top_weights, top_indices = probabilities.topk(self.topk, dim=-1)
        sparse = torch.zeros_like(probabilities)
        sparse.scatter_(-1, top_indices, top_weights)
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    @staticmethod
    def _mix(
        latent: torch.Tensor,
        routing: torch.Tensor,
        experts: nn.ModuleList,
    ) -> torch.Tensor:
        expert_outputs = torch.stack(
            [expert(latent) for expert in experts], dim=-2
        )
        return (expert_outputs * routing.unsqueeze(-1)).sum(dim=-2)

    def _distribution(
        self,
        features: torch.Tensor,
        mu_layer: nn.Linear,
        sigma_layer: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = mu_layer(features)
        log_sigma = sigma_layer(features).clamp(
            self.log_sigma_min, self.log_sigma_max
        )
        sigma = torch.exp(log_sigma)
        latent = mean + sigma * torch.randn_like(mean)
        return latent, mean, sigma

    def forward(
        self,
        text: torch.Tensor,
        image: torch.Tensor,
        id_sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        text_latent, text_mu, text_sigma = self._distribution(
            text, self.text_mu, self.text_log_sigma
        )
        image_latent, image_mu, image_sigma = self._distribution(
            image, self.image_mu, self.image_log_sigma
        )
        text_output = self._mix(
            text_latent, self._route(text_latent), self.text_experts
        )
        image_output = self._mix(
            image_latent, self._route(image_latent), self.image_experts
        )
        enhanced = id_sequence + self.fusion(
            torch.cat([text_output, image_output], dim=-1)
        )
        return enhanced, (text_mu, text_sigma, image_mu, image_sigma)


class DMMD4SR(AbstractModel):
    """Diffusion Model-based Multi-level Multimodal Denoising for SR."""

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)
        self.hidden_size = int(config["hidden_size"])
        self.max_length = int(config["max_item_seq_len"])
        self.intent_cluster_count = int(config["intent_cluster_count"])
        self.lambda_history = float(config["lambda_history"])
        self.lambda_intent = float(config["lambda_intent"])
        self.inference_steps = int(config["diffusion_inference_steps"])
        self.denoise_weight = float(config["denoise_weight"])

        self.recommendation_loss_weight = float(
            config["recommendation_loss_weight"]
        )
        self.domain_loss_weight = float(config["domain_diffusion_loss_weight"])
        self.multilevel_loss_weight = float(
            config["multilevel_diffusion_loss_weight"]
        )
        self.conditional_loss_weight = float(
            config["conditional_diffusion_loss_weight"]
        )
        self.final_loss_weight = float(config["final_diffusion_loss_weight"])
        self.kl_loss_weight = float(config["kl_loss_weight"])

        self.item_embedding = nn.Embedding(
            dataset.n_items, self.hidden_size, padding_idx=0
        )
        self.position_embedding = nn.Embedding(self.max_length, self.hidden_size)
        self.text_embedding = nn.Embedding(
            dataset.n_items, tokenizer.text_embeddings.size(1), padding_idx=0
        )
        self.image_embedding = nn.Embedding(
            dataset.n_items, tokenizer.image_embeddings.size(1), padding_idx=0
        )
        self.text_projection = nn.Linear(
            tokenizer.text_embeddings.size(1), self.hidden_size
        )
        self.image_projection = nn.Linear(
            tokenizer.image_embeddings.size(1), self.hidden_size
        )
        self.input_norm = nn.LayerNorm(
            self.hidden_size, eps=float(config["layer_norm_eps"])
        )
        self.input_dropout = nn.Dropout(float(config["hidden_dropout_prob"]))
        self.sequence_encoder = SequenceEncoder(config)

        time_size = int(config["diffusion_time_embedding_size"])
        diffusion_dropout = float(config["diffusion_dropout"])
        self.text_domain_denoiser = SDNet(
            self.hidden_size, time_size, diffusion_dropout
        )
        self.image_domain_denoiser = SDNet(
            self.hidden_size, time_size, diffusion_dropout
        )
        self.text_conditional_denoiser = SDNet(
            self.hidden_size, time_size, diffusion_dropout
        )
        self.image_conditional_denoiser = SDNet(
            self.hidden_size, time_size, diffusion_dropout
        )
        self.final_denoiser = SDNet(
            self.hidden_size, time_size, diffusion_dropout
        )
        self.diffusion = DiffusionProcess(
            noise_schedule=config["diffusion_noise_schedule"],
            noise_scale=config["diffusion_noise_scale"],
            noise_min=float(config["diffusion_noise_min"]),
            noise_max=float(config["diffusion_noise_max"]),
            steps=int(config["diffusion_steps"]),
        )

        self.intent_assignment = nn.Linear(
            self.hidden_size * self.max_length, self.intent_cluster_count
        )
        self.condition_fusion = nn.Sequential(
            nn.Linear(2 * self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.condition_gate = nn.Sequential(
            nn.Linear(2 * self.hidden_size, self.hidden_size), nn.Sigmoid()
        )
        self.uncertainty_fusion = UncertaintyGuidedFusion(config)

        self.apply(self._initialize_weights)
        with torch.no_grad():
            self.text_embedding.weight.copy_(tokenizer.text_embeddings)
            self.image_embedding.weight.copy_(tokenizer.image_embeddings)
            self.item_embedding.weight[0].zero_()

    def _initialize_weights(self, module: nn.Module) -> None:
        initializer_range = float(self.config["initializer_range"])
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(
                module.in_proj_weight, mean=0.0, std=initializer_range
            )
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def _extract_targets(labels: torch.Tensor) -> torch.Tensor:
        if labels.ndim == 1:
            return labels.long()
        valid = labels.ne(-100)
        counts = valid.sum(dim=1)
        if not torch.all(counts == 1):
            raise ValueError("DMMD4SR expects exactly one target item per row.")
        return labels[valid].long()

    def _input_embeddings(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        raw_id = self.item_embedding(input_ids)
        id_sequence = self.input_dropout(
            self.input_norm(raw_id + self.position_embedding(positions).unsqueeze(0))
        )
        text = F.normalize(
            self.text_projection(self.text_embedding(input_ids)), dim=-1
        )
        image = F.normalize(
            self.image_projection(self.image_embedding(input_ids)), dim=-1
        )
        return id_sequence, text, image, raw_id

    def _intent_centroids(
        self, raw_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flattened = raw_id.reshape(raw_id.size(0), -1)
        assignments = F.gumbel_softmax(
            self.intent_assignment(flattened), tau=0.1, hard=True, dim=-1
        )
        centroids = []
        for cluster_index in range(self.intent_cluster_count):
            selected = assignments[:, cluster_index].bool()
            if torch.any(selected):
                centroid = flattened[selected].mean(dim=0)
            else:
                random_index = torch.randint(
                    flattened.size(0), (1,), device=flattened.device
                )
                centroid = flattened[random_index].squeeze(0)
            centroids.append(centroid)
        return (
            torch.stack(centroids).reshape(
                self.intent_cluster_count, self.max_length, self.hidden_size
            ),
            assignments.argmax(dim=-1),
        )

    def _condition_modality(
        self, modality: torch.Tensor, id_condition: torch.Tensor
    ) -> torch.Tensor:
        combined = torch.cat([modality, id_condition], dim=-1)
        gate = self.condition_gate(combined)
        fused = self.condition_fusion(combined)
        return modality * (1.0 - gate) + fused * gate

    @staticmethod
    def _kl_loss(mean: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(
            torch.sum(
                1.0
                + torch.log(sigma.square() + 1e-8)
                - mean.square()
                - sigma.square(),
                dim=-1,
            )
        )

    def _denoise(
        self,
        id_sequence: torch.Tensor,
        text: torch.Tensor,
        image: torch.Tensor,
        raw_id: torch.Tensor,
        calculate_losses: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = id_sequence.new_zeros(())
        text_domain_loss = zero
        image_domain_loss = zero
        multilevel_loss = zero

        if calculate_losses:
            text_domain_loss = self.diffusion.calculate_loss(
                self.text_domain_denoiser, text
            )[0].mean()
            image_domain_loss = self.diffusion.calculate_loss(
                self.image_domain_denoiser, image
            )[0].mean()

        text_domain = self.diffusion.sample(
            self.text_domain_denoiser, text, self.inference_steps
        )
        image_domain = self.diffusion.sample(
            self.image_domain_denoiser, image, self.inference_steps
        )

        centroids, labels = self._intent_centroids(raw_id)
        id_condition = (
            self.lambda_history * raw_id
            + self.lambda_intent * centroids[labels]
        )
        text_conditioned = self._condition_modality(text_domain, id_condition)
        image_conditioned = self._condition_modality(image_domain, id_condition)

        if calculate_losses:
            text_condition_loss = self.diffusion.calculate_loss(
                self.text_conditional_denoiser, text_conditioned
            )[0].mean()
            image_condition_loss = self.diffusion.calculate_loss(
                self.image_conditional_denoiser, image_conditioned
            )[0].mean()
        else:
            text_condition_loss = zero
            image_condition_loss = zero

        text_denoised = self.diffusion.sample(
            self.text_conditional_denoiser, text_conditioned, self.inference_steps
        )
        image_denoised = self.diffusion.sample(
            self.image_conditional_denoiser, image_conditioned, self.inference_steps
        )
        enhanced, distribution_parameters = self.uncertainty_fusion(
            text_denoised, image_denoised, id_sequence
        )

        if calculate_losses:
            final_diffusion_loss = self.diffusion.calculate_loss(
                self.final_denoiser, enhanced
            )[0].mean()
            text_mu, text_sigma, image_mu, image_sigma = distribution_parameters
            kl_loss = self._kl_loss(text_mu, text_sigma) + self._kl_loss(
                image_mu, image_sigma
            )
            multilevel_loss = (
                self.conditional_loss_weight
                * (text_condition_loss + image_condition_loss)
                + self.final_loss_weight * final_diffusion_loss
                + self.kl_loss_weight * kl_loss
            )

        # Preserve the released training semantics: the recommendation loss
        # trains the ID-SASRec path, while the denoising stack is optimized by
        # its auxiliary objectives. The denoised sequence is injected only at
        # inference time with the released residual weight.
        if calculate_losses:
            final_sequence = id_sequence
        else:
            final_denoised = self.diffusion.sample(
                self.final_denoiser, enhanced, self.inference_steps
            )
            final_sequence = (
                (1.0 - self.denoise_weight) * id_sequence
                + self.denoise_weight * final_denoised
            )
        return (
            final_sequence,
            text_domain_loss,
            image_domain_loss,
            multilevel_loss,
        )

    def _representations(
        self, batch: dict, calculate_losses: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = batch["input_ids"].long()
        attention_mask = batch["attention_mask"].bool()
        id_sequence, text, image, raw_id = self._input_embeddings(input_ids)
        sequence, text_loss, image_loss, diffusion_loss = self._denoise(
            id_sequence, text, image, raw_id, calculate_losses
        )
        encoded = self.sequence_encoder(sequence, attention_mask)
        lengths = attention_mask.long().sum(dim=1).clamp_min(1)
        rows = torch.arange(encoded.size(0), device=encoded.device)
        final = encoded[rows, lengths - 1]
        scores = final @ self.item_embedding.weight.transpose(0, 1)
        scores[:, 0] = torch.finfo(scores.dtype).min
        return scores, text_loss, image_loss, diffusion_loss

    def forward(self, batch: dict, return_loss: bool = True) -> DMMD4SROutput:
        scores, text_loss, image_loss, diffusion_loss = self._representations(
            batch, calculate_losses=return_loss
        )
        if not return_loss:
            return DMMD4SROutput(scores=scores)

        targets = self._extract_targets(batch["labels"])
        recommendation_loss = F.cross_entropy(scores, targets)
        loss = (
            self.recommendation_loss_weight * recommendation_loss
            + self.domain_loss_weight * (text_loss + image_loss)
            + self.multilevel_loss_weight * diffusion_loss
        )
        return DMMD4SROutput(
            loss=loss,
            recommendation_loss=recommendation_loss,
            text_domain_loss=text_loss,
            image_domain_loss=image_loss,
            multilevel_diffusion_loss=diffusion_loss,
            scores=scores,
        )

    @torch.no_grad()
    def generate(self, batch: dict, n_return_sequences: int = 1):
        if not 1 <= int(n_return_sequences) < self.dataset.n_items:
            raise ValueError(
                "n_return_sequences must be positive and smaller than the catalog."
            )
        scores = self.forward(batch, return_loss=False).scores
        return scores.topk(int(n_return_sequences), dim=-1).indices
