# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Global inner-product retrieval over mean keys using FAISS Flat or IVF."""

import math
import os
from pathlib import Path
import tempfile

import faiss
import numpy as np
import torch


class GlobalIVFIndex:
    """FAISS Flat or IVF retrieval with optional persistent IVF clustering."""

    MIN_TRAINING_POINTS_PER_LIST = 39

    def __init__(
        self,
        keys: torch.Tensor,
        nlist: int,
        nprobe: int,
        candidates: int,
        seed: int,
        device: torch.device,
        backend: str = "ivf",
        index_path=None,
    ):
        if keys.ndim != 2 or not keys.size(0):
            raise ValueError("Global IVF keys must have shape [N,D] with N > 0.")
        if min(nlist, nprobe, candidates) < 1:
            raise ValueError("IVF nlist, nprobe and candidates must be positive.")

        self.keys = keys.detach().cpu().float().contiguous()
        self.size, self.dimension = self.keys.shape
        self.requested_nlist = int(nlist)
        self.candidates = min(int(candidates), self.size)
        self.resources = None
        self.index_path = Path(index_path) if index_path is not None else None
        self.cache_status = "disabled"
        backend = str(backend).lower()
        if backend not in {"ivf", "flat"}:
            raise ValueError("Global retrieval backend must be 'ivf' or 'flat'.")

        # Use exact Flat search when too few records are available to train IVF.
        maximum_trained_nlist = self.size // self.MIN_TRAINING_POINTS_PER_LIST
        scale_nlist = max(1, int(4 * math.sqrt(self.size)))
        self.nlist = min(
            self.requested_nlist,
            scale_nlist,
            maximum_trained_nlist,
        )
        self.uses_ivf = backend == "ivf" and self.nlist >= 2
        key_array = np.ascontiguousarray(self.keys.numpy(), dtype=np.float32)

        if self.uses_ivf:
            cpu_index = self._load_cached_ivf() if self.index_path is not None else None
            if cpu_index is None:
                quantizer = faiss.IndexFlatIP(self.dimension)
                cpu_index = faiss.IndexIVFFlat(
                    quantizer,
                    self.dimension,
                    self.nlist,
                    faiss.METRIC_INNER_PRODUCT,
                )
                cpu_index.cp.seed = int(seed)
                if device.type == "cuda" and faiss.get_num_gpus() > 0:
                    self.resources = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(
                        self.resources,
                        int(device.index or 0),
                        cpu_index,
                    )
                    self.backend = "gpu_ivf_flat"
                else:
                    index = cpu_index
                    self.backend = "cpu_ivf_flat"
                index.train(key_array)
                index.add(key_array)
                if self.index_path is not None:
                    cpu_to_save = (
                        faiss.index_gpu_to_cpu(index)
                        if self.backend == "gpu_ivf_flat" else index
                    )
                    existed = self.index_path.is_file()
                    if self._save_cached_ivf(cpu_to_save):
                        self.cache_status = "rebuilt_saved" if existed else "built_saved"
                    else:
                        self.cache_status = "built_not_saved"
            else:
                self.cache_status = "hit"
                if device.type == "cuda" and faiss.get_num_gpus() > 0:
                    self.resources = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(
                        self.resources,
                        int(device.index or 0),
                        cpu_index,
                    )
                    self.backend = "gpu_ivf_flat"
                else:
                    index = cpu_index
                    self.backend = "cpu_ivf_flat"
            index.nprobe = min(int(nprobe), self.nlist)
            self.nprobe = int(index.nprobe)
            self.index = index
        else:
            cpu_index = faiss.IndexFlatIP(self.dimension)
            if device.type == "cuda" and faiss.get_num_gpus() > 0:
                self.resources = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(
                    self.resources,
                    int(device.index or 0),
                    cpu_index,
                )
                self.backend = "gpu_flat_exact"
            else:
                self.index = cpu_index
                self.backend = "cpu_flat_exact"
            self.index.add(key_array)
            self.nlist = 1
            self.nprobe = 1

    def _load_cached_ivf(self):
        if self.index_path is None or not self.index_path.is_file():
            return None
        try:
            index = faiss.read_index(str(self.index_path))
        except (OSError, RuntimeError):
            return None
        if (
            not isinstance(index, faiss.IndexIVFFlat)
            or not index.is_trained
            or index.ntotal != self.size
            or index.d != self.dimension
            or index.nlist != self.nlist
            or index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            return None
        return index

    def _save_cached_ivf(self, index):
        if self.index_path is None:
            return False
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.index_path.parent,
                prefix=".tmgrec-ivf-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
            faiss.write_index(index, str(temporary_path))
            os.replace(temporary_path, self.index_path)
            return True
        except (OSError, RuntimeError):
            return False
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @property
    def description(self) -> str:
        return (
            f"backend={self.backend}, vectors={self.size}, dim={self.dimension}, "
            f"nlist={self.nlist}, nprobe={self.nprobe}, "
            f"rerank_candidates={self.candidates}, ivf_cache={self.cache_status}"
        )

    def search(
        self,
        queries: torch.Tensor,
        topk: int,
        threshold: float,
    ):
        """ANN shortlist, exact FP32 rescoring, strict threshold and Top-K."""
        rows = queries.size(0)
        if topk == 0:
            return {
                "indices": torch.zeros((rows, 0), dtype=torch.long),
                "scores": torch.zeros((rows, 0), dtype=torch.float32),
                "mask": torch.zeros((rows, 0), dtype=torch.bool),
                "passed": torch.zeros(rows, dtype=torch.long),
            }

        queries_cpu = queries.detach().cpu().float().contiguous()
        search_k = min(self.size, max(int(topk), self.candidates))
        _, approximate_indices = self.index.search(
            np.ascontiguousarray(queries_cpu.numpy(), dtype=np.float32),
            search_k,
        )
        approximate_indices = torch.from_numpy(approximate_indices).long()
        valid_ids = approximate_indices >= 0
        safe_indices = approximate_indices.masked_fill(~valid_ids, 0)
        exact_scores = (
            queries_cpu.unsqueeze(1) * self.keys[safe_indices]
        ).sum(dim=-1)
        exact_scores = exact_scores.masked_fill(~valid_ids, float("-inf"))
        exact_scores, order = exact_scores.sort(
            dim=1, descending=True, stable=True
        )
        exact_indices = safe_indices.gather(1, order)
        exact_valid = exact_scores > float(threshold)
        passed = exact_valid.sum(dim=1)

        exact_scores = exact_scores[:, :topk]
        exact_indices = exact_indices[:, :topk]
        mask = exact_valid[:, :topk]
        return {
            "indices": exact_indices.masked_fill(~mask, 0),
            "scores": exact_scores.masked_fill(~mask, 0),
            "mask": mask,
            # Count passing ANN candidates rather than all passing records in the bank.
            "passed": passed,
        }
