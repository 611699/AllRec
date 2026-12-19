"""Gaussian diffusion utilities adapted from the released DMMD4SR code."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(
    timesteps: torch.Tensor, dimension: int, max_period: int = 10000
) -> torch.Tensor:
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    arguments = timesteps[:, None].float() * frequencies[None]
    embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=-1)
    if dimension % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


def betas_from_linear_variance(
    steps: int, variance: np.ndarray, max_beta: float = 0.999
) -> np.ndarray:
    alpha_bar = 1.0 - variance
    betas = [1.0 - alpha_bar[0]]
    for index in range(1, steps):
        betas.append(
            min(1.0 - alpha_bar[index] / alpha_bar[index - 1], max_beta)
        )
    return np.asarray(betas)


class SDNet(nn.Module):
    """DMMD4SR reverse-process network for sequence representations."""

    def __init__(
        self,
        hidden_size: int,
        time_embedding_size: int,
        dropout: float,
        normalize_input: bool = False,
    ):
        super().__init__()
        self.time_embedding_size = int(time_embedding_size)
        self.normalize_input = bool(normalize_input)
        self.dropout = nn.Dropout(float(dropout))
        self.input_layer = nn.Linear(
            hidden_size + self.time_embedding_size, hidden_size
        )
        self.output_layer = nn.Linear(hidden_size, hidden_size)

    def forward(
        self, representations: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        time_vectors = timestep_embedding(timesteps, self.time_embedding_size)
        time_vectors = time_vectors[:, None, :].expand(
            -1, representations.size(1), -1
        )
        if self.normalize_input:
            representations = F.normalize(representations, dim=-1)
        hidden = torch.cat([self.dropout(representations), time_vectors], dim=-1)
        hidden = torch.tanh(self.input_layer(hidden))
        return self.output_layer(hidden)


class DiffusionProcess(nn.Module):
    """Forward corruption and deterministic reverse sampling used by DMMD4SR."""

    def __init__(
        self,
        noise_schedule: str,
        noise_scale: list[float],
        noise_min: float,
        noise_max: float,
        steps: int,
    ):
        super().__init__()
        self.noise_schedule = str(noise_schedule)
        self.noise_scale = tuple(float(value) for value in noise_scale)
        self.steps = int(steps)
        if self.steps < 2:
            raise ValueError("diffusion_steps must be at least 2.")
        if len(self.noise_scale) != 2:
            raise ValueError("diffusion_noise_scale must contain two values.")

        start = self.noise_scale[0] * float(noise_min)
        end = self.noise_scale[1] * float(noise_max)
        variance = np.linspace(start, end, self.steps, dtype=np.float64)
        if self.noise_schedule == "linear":
            betas = variance
        else:
            betas = betas_from_linear_variance(self.steps, variance)
        beta_tensor = torch.as_tensor(betas, dtype=torch.float64)
        if not torch.all((beta_tensor > 0) & (beta_tensor <= 1)):
            raise ValueError("DMMD4SR diffusion betas must be in (0, 1].")

        alphas = 1.0 - beta_tensor
        cumulative = torch.cumprod(alphas, dim=0)
        previous = torch.cat(
            [torch.ones(1, dtype=torch.float64), cumulative[:-1]], dim=0
        )
        posterior_variance = beta_tensor * (1.0 - previous) / (1.0 - cumulative)
        posterior_log_variance = torch.log(
            torch.cat([posterior_variance[1:2], posterior_variance[1:]], dim=0)
        )

        self.register_buffer("betas", beta_tensor)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(cumulative))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - cumulative)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance", posterior_log_variance)
        self.register_buffer(
            "posterior_mean_coef1",
            beta_tensor * torch.sqrt(previous) / (1.0 - cumulative),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - previous) * torch.sqrt(alphas) / (1.0 - cumulative),
        )

    @staticmethod
    def _extract(
        values: torch.Tensor, timesteps: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        return values[timesteps].float().reshape(batch_size, 1, 1)

    def forward_process(
        self,
        clean: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(clean)
        batch_size = clean.size(0)
        return (
            self._extract(self.sqrt_alphas_cumprod, timesteps, batch_size) * clean
            + self._extract(
                self.sqrt_one_minus_alphas_cumprod, timesteps, batch_size
            )
            * noise
        )

    def calculate_loss(
        self, model: nn.Module, clean: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        timesteps = torch.randint(
            0, self.steps, (clean.size(0),), device=clean.device
        )
        noisy = self.forward_process(clean, timesteps)
        predicted_clean = model(noisy, timesteps)
        per_example = (clean - predicted_clean).square().mean(dim=(1, 2))
        return per_example, predicted_clean

    def posterior_mean(
        self,
        predicted_clean: torch.Tensor,
        noisy: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = noisy.size(0)
        return (
            self._extract(self.posterior_mean_coef1, timesteps, batch_size)
            * predicted_clean
            + self._extract(self.posterior_mean_coef2, timesteps, batch_size)
            * noisy
        )

    def sample(
        self,
        model: nn.Module,
        clean: torch.Tensor,
        steps: int,
        sampling_noise: bool = False,
    ) -> torch.Tensor:
        steps = int(steps)
        if not 0 <= steps <= self.steps:
            raise ValueError("Inference diffusion steps are outside the trained range.")
        if steps == 0:
            return clean

        timesteps = torch.full(
            (clean.size(0),), steps - 1, dtype=torch.long, device=clean.device
        )
        noisy = self.forward_process(clean, timesteps)
        for index in reversed(range(steps)):
            timesteps.fill_(index)
            predicted_clean = model(noisy, timesteps)
            mean = self.posterior_mean(predicted_clean, noisy, timesteps)
            if sampling_noise and index > 0:
                variance = self._extract(
                    self.posterior_log_variance, timesteps, noisy.size(0)
                )
                noisy = mean + torch.exp(0.5 * variance) * torch.randn_like(noisy)
            else:
                noisy = mean
        return noisy
