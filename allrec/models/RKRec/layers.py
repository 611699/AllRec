# Adapted from https://github.com/TBI805/RKRec (MIT, see root NOTICE).
import math

import torch
from torch import nn
import torch.nn.functional as F


class RationalKernelLayer(nn.Module):
    def __init__(self, d_model, n_groups, n_poles, fir_order, kernel_size, pole_max, dropout):
        super().__init__()
        assert d_model % n_groups == 0, "d_model must be divisible by n_groups"

        self.d_model = d_model
        self.n_groups = n_groups
        self.group_dim = d_model // n_groups
        self.n_poles = n_poles
        self.fir_order = fir_order
        self.kernel_size = kernel_size
        self.pole_max = pole_max

        self.in_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Transfer-function parameters, shared per group
        self.pole_raw = nn.Parameter(torch.zeros(n_groups, n_poles))
        self.residue = nn.Parameter(0.01 * torch.randn(n_groups, n_poles))
        self.fir = nn.Parameter(torch.zeros(n_groups, fir_order + 1))

        with torch.no_grad():
            self.fir[:, 0] = 1.0
        self._init_poles()

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.aux_layer_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.ffn = InertialMixer(d_model=d_model, hidden_rate=4, dropout=dropout)

    def _init_poles(self):
        taus = torch.logspace(math.log10(2.0), math.log10(float(max(self.kernel_size, 2))), steps=self.n_poles)
        p0 = torch.exp(-1.0 / taus)  # (0, 1)
        p0 = torch.clamp(p0, max=self.pole_max * 0.95)
        p0 = torch.clamp(p0 / self.pole_max, min=-0.999, max=0.999)
        raw0 = 0.5 * torch.log((1 + p0) / (1 - p0))

        with torch.no_grad():
            for g in range(self.n_groups):
                self.pole_raw[g].copy_(raw0)

    def build_kernel(self, device, dtype, return_parts=False):
        n = torch.arange(self.kernel_size, device=device, dtype=torch.long)  # [K]
        poles = self.pole_max * torch.tanh(self.pole_raw)  # [G, P]
        poles = poles.to(dtype=dtype)
        residues = self.residue.to(dtype=dtype)  # [G, P]
        fir = self.fir.to(dtype=dtype)           # [G, M+1]

        # Long-memory pole-residue kernel
        pole_powers = torch.pow(poles.unsqueeze(-1), n.view(1, 1, -1))  # [G, P, K]
        long_kernel = (residues.unsqueeze(-1) * pole_powers).sum(dim=1)  # [G, K]

        # Short FIR kernel
        fir_kernel = torch.zeros(self.n_groups, self.kernel_size, device=device, dtype=dtype)
        fir_kernel[:, : self.fir_order + 1] = fir

        full_kernel = long_kernel + fir_kernel
        if return_parts:
            return full_kernel, fir_kernel, long_kernel
        return full_kernel

    def causal_group_conv(self, x, kernel):
        B, L, D = x.shape
        x = x.transpose(1, 2)  # [B, D, L]
        weight = kernel.repeat_interleave(self.group_dim, dim=0).unsqueeze(1)
        weight = weight.flip(-1).contiguous()
        y = F.conv1d(x, weight, bias=None, stride=1, padding=self.kernel_size - 1, groups=D)
        y = y[:, :, :L]
        y = y.transpose(1, 2)
        return y

    def output_block(self, hidden_states, residual):
        hidden_states = self.out_proj(hidden_states)
        hidden_states = self.layer_norm(self.dropout(hidden_states) + residual)
        hidden_states = self.ffn(hidden_states)
        return hidden_states

    def aux_output_block(self, hidden_states):
        hidden_states = self.out_proj(hidden_states)
        hidden_states = self.aux_layer_norm(hidden_states)
        return hidden_states

    def forward(self, input_tensor, return_aux=False):
        residual = input_tensor
        v = self.in_proj(input_tensor)
        g = torch.sigmoid(self.gate_proj(input_tensor))

        if return_aux:
            full_kernel, fir_kernel, long_kernel = self.build_kernel(
                device=input_tensor.device, dtype=input_tensor.dtype, return_parts=True
            )
            full_states = self.causal_group_conv(v, full_kernel)
            short_states = self.causal_group_conv(v, fir_kernel)
            long_states = self.causal_group_conv(v, long_kernel)

            full_states = full_states * g
            short_states = short_states * g
            long_states = long_states * g

            full_states = self.output_block(full_states, residual)
            # Kernel-only auxiliary views
            short_states = self.aux_output_block(short_states)
            long_states = self.aux_output_block(long_states)
            return full_states, short_states, long_states

        kernel = self.build_kernel(device=input_tensor.device, dtype=input_tensor.dtype)
        hidden_states = self.causal_group_conv(v, kernel)
        hidden_states = hidden_states * g
        hidden_states = self.output_block(hidden_states, residual)
        return hidden_states


class InertialMixer(nn.Module):
    def __init__(self, d_model, hidden_rate=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.x_k = nn.Parameter(torch.zeros(self.d_model))

        hidden_sz = int(hidden_rate * self.d_model)
        self.key = nn.Linear(self.d_model, hidden_sz, bias=True)
        self.value = nn.Linear(hidden_sz, self.d_model, bias=True)

        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def sequence_shift(self, x):
        xx = F.pad(x, (0, 0, 1, 0), mode="constant", value=0)
        return xx[:, :-1, :]

    def forward(self, input_tensor):
        delta = self.sequence_shift(input_tensor)
        x_processed = input_tensor.addcmul(delta, self.x_k)

        k = self.key(x_processed)
        k_activated = torch.square(torch.relu(k))
        kv = self.value(k_activated)

        hidden = self.dropout(kv)
        hidden = self.LayerNorm(hidden + input_tensor)
        return hidden
