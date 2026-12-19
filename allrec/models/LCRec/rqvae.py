"""Independent RQ-VAE and uniform semantic mapping used by LCRec."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def _mlp(widths: Sequence[int], final_activation: bool = False) -> nn.Sequential:
    modules: list[nn.Module] = []
    for index, (input_dim, output_dim) in enumerate(zip(widths[:-1], widths[1:])):
        modules.append(nn.Linear(input_dim, output_dim))
        if index < len(widths) - 2 or final_activation:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


class ResidualQuantizer(nn.Module):
    """Multi-level residual quantizer with straight-through gradients."""

    def __init__(
        self,
        levels: int,
        codebook_size: int,
        dim: int,
        beta: float,
        sk_epsilon: float,
        sk_iters: int,
        kmeans_init: bool,
        kmeans_iters: int,
        seed: int,
    ):
        super().__init__()
        self.levels = int(levels)
        self.codebook_size = int(codebook_size)
        self.dim = int(dim)
        self.beta = float(beta)
        self.sk_epsilons = [0.0] * max(self.levels - 1, 0) + [float(sk_epsilon)]
        self.sk_iters = int(sk_iters)
        self.kmeans_init = bool(kmeans_init)
        self.kmeans_iters = int(kmeans_iters)
        self.seed = int(seed)
        self.codebooks = nn.ModuleList(
            nn.Embedding(self.codebook_size, self.dim) for _ in range(self.levels)
        )
        self.initialized = [not self.kmeans_init for _ in range(self.levels)]
        for codebook in self.codebooks:
            if self.kmeans_init:
                nn.init.zeros_(codebook.weight)
            else:
                nn.init.uniform_(
                    codebook.weight,
                    -1.0 / self.codebook_size,
                    1.0 / self.codebook_size,
                )

    @torch.no_grad()
    def _initialize_level(self, level: int, residual: torch.Tensor) -> None:
        if residual.size(0) < self.codebook_size:
            raise ValueError(
                "LCRec official KMeans initialization needs at least codebook_size "
                f"samples in the first RQ batch ({residual.size(0)} < {self.codebook_size})."
            )
        estimator = KMeans(
            n_clusters=self.codebook_size,
            max_iter=self.kmeans_iters,
            random_state=self.seed + level,
            n_init=10,
        ).fit(residual.detach().float().cpu().numpy())
        centers = torch.from_numpy(estimator.cluster_centers_).to(
            device=self.codebooks[level].weight.device,
            dtype=self.codebooks[level].weight.dtype,
        )
        self.codebooks[level].weight.copy_(centers)
        self.initialized[level] = True

    @staticmethod
    def _nearest(residual: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        return ResidualQuantizer._distances(residual, codebook).argmin(dim=-1)

    @staticmethod
    def _distances(residual: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        return (
            residual.square().sum(dim=-1, keepdim=True)
            + codebook.square().sum(dim=-1).unsqueeze(0)
            - 2.0 * residual @ codebook.t()
        )

    @staticmethod
    def _center_distances(distances: torch.Tensor) -> torch.Tensor:
        maximum = distances.max()
        minimum = distances.min()
        middle = (maximum + minimum) / 2
        amplitude = maximum - middle + 1e-5
        return (distances - middle) / amplitude

    @torch.no_grad()
    def _sinkhorn_indices(self, distances: torch.Tensor, epsilon: float) -> torch.Tensor:
        transport = torch.exp(
            -self._center_distances(distances).double() / float(epsilon)
        )
        batch_size, codebook_size = transport.shape
        transport /= transport.sum().clamp_min(1e-30)
        for _ in range(self.sk_iters):
            transport /= transport.sum(dim=1, keepdim=True).clamp_min(1e-30)
            transport /= batch_size
            transport /= transport.sum(dim=0, keepdim=True).clamp_min(1e-30)
            transport /= codebook_size
        transport *= batch_size
        return transport.argmax(dim=-1)

    def _indices(
        self,
        residual: torch.Tensor,
        level: int,
        use_sinkhorn: bool,
    ) -> torch.Tensor:
        distances = self._distances(residual, self.codebooks[level].weight)
        epsilon = self.sk_epsilons[level]
        if use_sinkhorn and epsilon > 0:
            return self._sinkhorn_indices(distances, epsilon)
        return distances.argmin(dim=-1)

    def forward(self, latent: torch.Tensor, use_sinkhorn: bool = True):
        residual = latent
        quantized_sum = torch.zeros_like(latent)
        indices = []
        quantization_loss = latent.new_zeros(())
        for level, codebook in enumerate(self.codebooks):
            if self.training and not self.initialized[level]:
                self._initialize_level(level, residual)
            index = self._indices(residual, level, use_sinkhorn=use_sinkhorn)
            quantized = codebook(index)
            indices.append(index)
            level_loss = F.mse_loss(
                quantized, residual.detach()
            ) + self.beta * F.mse_loss(residual, quantized.detach())
            quantization_loss = quantization_loss + level_loss
            straight_through = residual + (quantized - residual).detach()
            quantized_sum = quantized_sum + straight_through
            residual = residual - straight_through
        quantization_loss = quantization_loss / self.levels
        return quantized_sum, torch.stack(indices, dim=-1), quantization_loss

    @torch.no_grad()
    def encode_indices(
        self, latent: torch.Tensor, use_sinkhorn: bool = False
    ) -> torch.Tensor:
        residual = latent
        indices = []
        for level, codebook in enumerate(self.codebooks):
            index = self._indices(residual, level, use_sinkhorn=use_sinkhorn)
            indices.append(index)
            residual = residual - codebook(index)
        return torch.stack(indices, dim=-1)

    @torch.no_grad()
    def residual_before_last(self, latent: torch.Tensor) -> torch.Tensor:
        residual = latent
        for codebook in self.codebooks[:-1]:
            index = self._nearest(residual, codebook.weight)
            residual = residual - codebook(index)
        return residual


class RQVAE(nn.Module):
    """MLP RQ-VAE matching LC-Rec's item-index objective."""

    def __init__(
        self,
        input_dim: int,
        levels: int,
        codebook_size: int,
        latent_dim: int,
        layers: Sequence[int],
        beta: float,
        quant_loss_weight: float,
        sk_epsilon: float,
        sk_iters: int,
        kmeans_init: bool,
        kmeans_iters: int,
        seed: int,
    ):
        super().__init__()
        encoder_widths = [int(input_dim), *[int(value) for value in layers], int(latent_dim)]
        decoder_widths = [int(latent_dim), *reversed([int(value) for value in layers]), int(input_dim)]
        self.encoder = _mlp(encoder_widths)
        self.decoder = _mlp(decoder_widths)
        self.rq = ResidualQuantizer(
            levels,
            codebook_size,
            latent_dim,
            beta,
            sk_epsilon=sk_epsilon,
            sk_iters=sk_iters,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            seed=seed,
        )
        self.quant_loss_weight = float(quant_loss_weight)

    def forward(self, inputs: torch.Tensor):
        latent = self.encoder(inputs)
        quantized, indices, quant_loss = self.rq(latent, use_sinkhorn=True)
        reconstruction = self.decoder(quantized)
        recon_loss = F.mse_loss(reconstruction, inputs)
        total_loss = recon_loss + self.quant_loss_weight * quant_loss
        return total_loss, recon_loss, quant_loss, indices

    @torch.no_grad()
    def get_indices(
        self, inputs: torch.Tensor, use_sinkhorn: bool = False
    ) -> torch.Tensor:
        return self.rq.encode_indices(
            self.encoder(inputs), use_sinkhorn=use_sinkhorn
        )


@dataclass(frozen=True)
class RQArtifacts:
    checkpoint: Path
    indices: np.ndarray
    collision_rate: float


def _collision_rate(indices: np.ndarray) -> float:
    unique = len({tuple(row) for row in indices.tolist()})
    return float((len(indices) - unique) / max(len(indices), 1))


@torch.no_grad()
def _evaluate_collision_rate(
    model: RQVAE,
    embeddings: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    """Count nearest-neighbor SID collisions over all items, before USM repair."""
    model.eval()
    unique = set()
    loader = DataLoader(TensorDataset(embeddings), batch_size=batch_size, shuffle=False)
    for (batch,) in loader:
        indices = model.get_indices(batch.to(device).float(), use_sinkhorn=False)
        unique.update(tuple(row) for row in indices.cpu().tolist())
    return float((len(embeddings) - len(unique)) / max(len(embeddings), 1))


@torch.no_grad()
def generate_unique_indices(
    model: RQVAE,
    embeddings: torch.Tensor,
    batch_size: int,
    device: torch.device,
    collision_rounds: int,
) -> np.ndarray:
    """Match official LC-Rec: nearest IDs, then Sinkhorn each collision group."""
    model.eval()
    loader = DataLoader(TensorDataset(embeddings), batch_size=batch_size, shuffle=False)
    index_parts = []
    for (batch,) in loader:
        index_parts.append(model.get_indices(batch.to(device).float()).cpu())
    indices = torch.cat(index_parts, dim=0).numpy().astype(np.int64, copy=False)

    for _ in range(int(collision_rounds)):
        groups: dict[tuple[int, ...], list[int]] = {}
        for item_index, code in enumerate(indices):
            full_key = tuple(int(v) for v in code)
            groups.setdefault(full_key, []).append(item_index)
        collisions = [members for members in groups.values() if len(members) > 1]
        if not collisions:
            break
        for members in collisions:
            batch = embeddings[torch.as_tensor(members, dtype=torch.long)].to(device)
            repaired = model.get_indices(batch.float(), use_sinkhorn=True)
            indices[members] = repaired.cpu().numpy()
    if _collision_rate(indices) > 0:
        raise RuntimeError(
            "LCRec USM still has colliding item indices after the configured rounds. "
            "Increase rq_collision_rounds or codebook_size."
        )
    return indices


def train_rqvae(
    embeddings: np.ndarray,
    config: dict,
    checkpoint_path: Path,
    device: torch.device,
    log,
) -> RQArtifacts:
    """Train or load LC-Rec RQ-VAE, then build collision-free four-level IDs."""
    epochs = int(config["rq_epochs"])
    if epochs < 1:
        raise ValueError("LCRec rq_epochs must be positive.")
    eval_step = int(config["rq_eval_step"])
    if eval_step < 1:
        raise ValueError("LCRec rq_eval_step must be positive.")
    tensor = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
    model = RQVAE(
        input_dim=tensor.size(1),
        levels=int(config["n_codebook"]),
        codebook_size=int(config["codebook_size"]),
        latent_dim=int(config["rq_e_dim"]),
        layers=config["rq_layers"],
        beta=float(config["rq_beta"]),
        quant_loss_weight=float(config["rq_quant_loss_weight"]),
        sk_epsilon=float(config["rq_sk_epsilon"]),
        sk_iters=int(config["rq_sk_iters"]),
        kmeans_init=True,
        kmeans_iters=int(config["rq_kmeans_iters"]),
        seed=int(config["rand_seed"]),
    ).to(device)
    payload = None
    if checkpoint_path.exists():
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError):
            log("[LCRec][RQ-VAE] Discarding unreadable checkpoint; restarting from epoch 1.")
    completed = (
        isinstance(payload, dict)
        and payload.get("training_complete") is True
        and payload.get("completed_epochs") == epochs
        and "collision_rate" in payload
    )
    if completed:
        model.load_state_dict(payload["state_dict"], strict=True)
        log(
            f"[LCRec][RQ-VAE] Loaded lowest-collision checkpoint: {checkpoint_path}; "
            f"collision_rate={payload['collision_rate']:.8f}"
        )
    else:
        if payload is not None:
            log("[LCRec][RQ-VAE] Discarding incomplete or incompatible checkpoint; restarting from epoch 1.")
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=min(int(config["rq_batch_size"]), len(tensor)),
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["rq_lr"]),
            weight_decay=float(config["rq_weight_decay"]),
        )
        total_steps = epochs * len(loader)
        warmup_steps = int(config["rq_warmup_epochs"]) * len(loader)

        def lr_scale(step: int) -> float:
            if step < warmup_steps:
                return float(step) / max(float(warmup_steps), 1.0)
            return max(
                0.0,
                float(total_steps - step)
                / max(float(total_steps - warmup_steps), 1.0),
            )

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        best_loss = float("inf")
        best_collision_rate = float("inf")
        best_state = None
        best_epoch = 0
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            sample_count = 0
            for (batch,) in loader:
                batch = batch.to(device, non_blocking=True)
                loss, _, _, _ = model(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["rq_max_grad_norm"])
                )
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.detach()) * batch.size(0)
                sample_count += batch.size(0)
            mean_loss = total_loss / max(sample_count, 1)
            if epoch == 1 or epoch % eval_step == 0 or epoch == epochs:
                collision_rate = _evaluate_collision_rate(
                    model, tensor, min(int(config["rq_batch_size"]), len(tensor)), device
                )
                if collision_rate < best_collision_rate:
                    best_collision_rate = collision_rate
                    best_loss = mean_loss
                    best_epoch = epoch
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                log(
                    f"[LCRec][RQ-VAE] epoch={epoch} loss={mean_loss:.8f} "
                    f"collision_rate={collision_rate:.8f} "
                    f"best_collision_rate={best_collision_rate:.8f} best_epoch={best_epoch}"
                )
        if best_state is None:
            raise RuntimeError("LCRec RQ-VAE did not produce a collision-rate checkpoint.")
        model.load_state_dict(best_state, strict=True)
        # Only a fully finished run can publish a reusable checkpoint.  An
        # interrupted run discards its in-memory best weights and starts over.
        temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        try:
            torch.save(
                {
                    "state_dict": best_state,
                    "epoch": best_epoch,
                    "loss": best_loss,
                    "collision_rate": best_collision_rate,
                    "training_complete": True,
                    "completed_epochs": epochs,
                },
                temporary,
            )
            temporary.replace(checkpoint_path)
        finally:
            temporary.unlink(missing_ok=True)

    indices = generate_unique_indices(
        model=model,
        embeddings=tensor,
        batch_size=min(int(config["rq_batch_size"]), len(tensor)),
        device=device,
        collision_rounds=int(config["rq_collision_rounds"]),
    )
    return RQArtifacts(
        checkpoint=checkpoint_path,
        indices=indices,
        collision_rate=_collision_rate(indices),
    )
