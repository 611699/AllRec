# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Training-window memory with local buckets and global Flat or IVF retrieval."""

import time
import torch

from .ann import GlobalIVFIndex


class HistoryMemory:
    def __init__(self, payload, threshold=0.95, bucket_max_samples=5,
                 global_max_samples=5, ivf_nlist=4096, ivf_nprobe=256,
                 ivf_candidates=64, ivf_seed=42, global_backend="ivf",
                 device=None, ivf_index_path=None):
        self.payload = payload
        self.history = payload["history_repr"].cpu().float()
        self.retrieval_keys = payload["retrieval_key"].cpu().float()
        self.confidence = payload["confidence"].cpu().float()
        self.target_items = payload["target_item_ids"].cpu().long()
        self.recent = payload["recent_item_ids"].cpu().long()
        self.items = payload["beam_item_ids"].cpu().long()
        n = self.history.size(0)
        if self.history.ndim != 2 or self.retrieval_keys.shape != self.history.shape:
            raise ValueError("History representations and retrieval keys must both be [N,D].")
        if self.confidence.shape != (n,):
            raise ValueError("Precomputed history confidence must have shape [N].")
        if (self.target_items.shape != (n,) or self.recent.shape != (n,)
                or self.items.shape != (n, 10)):
            raise ValueError(
                "Memory requires target/recent IDs [N] and Beam IDs [N,10]."
            )
        if bucket_max_samples < 0 or global_max_samples < 0:
            raise ValueError(
                "retrieval_bucket_max_samples and "
                "retrieval_global_max_samples must be non-negative."
            )
        if not -1 <= threshold <= 1:
            raise ValueError("retrieval_threshold must be between -1 and 1.")
        self.threshold = float(threshold)
        self.bucket_max_samples = int(bucket_max_samples)
        self.global_max_samples = int(global_max_samples)
        self.ivf_nlist = int(ivf_nlist)
        self.ivf_nprobe = int(ivf_nprobe)
        self.ivf_candidates = int(ivf_candidates)
        self.ivf_seed = int(ivf_seed)
        self.ivf_index_path = ivf_index_path
        self.global_backend = str(global_backend).lower()
        self.global_index = None
        self.runtime_stats = {
            "calls": 0,
            "bucket_seconds": 0.0,
            "global_seconds": 0.0,
        }
        self.buckets = {}
        for index, item in enumerate(self.recent.tolist()):
            self.buckets.setdefault(item, []).append(index)
        self.buckets = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in self.buckets.items()
        }

        if self.global_max_samples:
            self.prepare_global_index(
                torch.device("cpu") if device is None else torch.device(device)
            )

    def prepare_global_index(self, device):
        if not self.global_max_samples or self.global_index is not None:
            return
        self.global_index = GlobalIVFIndex(
            self.retrieval_keys,
            nlist=self.ivf_nlist,
            nprobe=self.ivf_nprobe,
            candidates=self.ivf_candidates,
            seed=self.ivf_seed,
            device=torch.device(device),
            backend=self.global_backend,
            index_path=self.ivf_index_path,
        )

    def _select_equal_size_buckets(self, queries, groups, k):
        """Batch the row-wise selection without changing dot products or Top-K ties."""
        row_groups, pools = zip(*groups)
        row_ids = torch.tensor(
            [row for group in row_groups for row in group], dtype=torch.long
        )
        parts = queries.index_select(0, row_ids).split([len(group) for group in row_groups])
        rows = row_ids.numel()
        indices = torch.zeros((rows, k), dtype=torch.long)
        best_scores = torch.full((rows, k), float("-inf"))
        passed = torch.zeros(rows, dtype=torch.long)
        size = pools[0].numel()
        for offset in range(0, size, 8192):
            blocks = pools if size <= 8192 else [pool[offset:offset + 8192] for pool in pools]
            # Keep the original CPU FP32 matmul shape per recent item. Padding
            # pools or using a batched GEMM can change threshold and tie cases.
            scores = torch.cat([
                part @ self.retrieval_keys.index_select(0, block).T
                for part, block in zip(parts, blocks)
            ])
            block_ids = torch.stack([
                block for group, block in zip(row_groups, blocks) for _ in group
            ])
            valid = scores > self.threshold
            passed += valid.sum(dim=1)
            scores = scores.masked_fill(~valid, float("-inf"))
            joined_scores = torch.cat((best_scores, scores), dim=1)
            joined_indices = torch.cat((indices, block_ids), dim=1)
            best_scores, positions = joined_scores.topk(k, dim=1)
            indices = joined_indices.gather(1, positions)
        mask = torch.isfinite(best_scores)
        return (
            row_ids, indices.masked_fill(~mask, 0),
            best_scores.masked_fill(~mask, 0), mask, passed,
        )

    @torch.no_grad()
    def select(self, queries, recent_items):
        """Combine local and global Top-K results while retaining overlapping evidence."""
        original_queries = queries.detach()
        queries = original_queries.cpu().float()
        recent_items = recent_items.detach().cpu().long()
        batch_size = queries.size(0)
        n_history = self.history.size(0)
        bucket_k = min(self.bucket_max_samples, n_history)
        global_k = min(self.global_max_samples, n_history)

        bucket_indices = torch.zeros((batch_size, bucket_k), dtype=torch.long)
        bucket_scores = torch.zeros((batch_size, bucket_k))
        bucket_mask = torch.zeros((batch_size, bucket_k), dtype=torch.bool)
        bucket_passed = torch.zeros(batch_size, dtype=torch.long)
        bucket_hits = torch.zeros(batch_size, dtype=torch.bool)
        bucket_start = time.perf_counter()
        if bucket_k:
            groups = {}
            for row, item in enumerate(recent_items.tolist()):
                groups.setdefault(item, []).append(row)
            by_size = {}
            for item, rows in groups.items():
                pool = self.buckets.get(item)
                if pool is not None:
                    by_size.setdefault(pool.numel(), []).append((rows, pool))
            for group in by_size.values():
                row_ids, indices, scores, mask, passed = self._select_equal_size_buckets(
                    queries, group, bucket_k,
                )
                bucket_hits[row_ids] = True
                bucket_indices[row_ids] = indices
                bucket_scores[row_ids] = scores
                bucket_mask[row_ids] = mask
                bucket_passed[row_ids] = passed
        self.runtime_stats["bucket_seconds"] += time.perf_counter() - bucket_start

        global_start = time.perf_counter()
        if global_k:
            self.prepare_global_index(original_queries.device)
            global_selected = self.global_index.search(
                original_queries,
                topk=global_k,
                threshold=self.threshold,
            )
        else:
            global_selected = {
                "indices": bucket_indices[:, :0],
                "scores": bucket_scores[:, :0],
                "mask": bucket_mask[:, :0],
                "passed": torch.zeros_like(bucket_passed),
            }
        self.runtime_stats["global_seconds"] += time.perf_counter() - global_start
        self.runtime_stats["calls"] += 1
        global_indices = global_selected["indices"]
        global_scores = global_selected["scores"]
        global_mask = global_selected["mask"]
        global_passed = global_selected["passed"]

        overlaps = torch.zeros(batch_size, dtype=torch.long)
        if bucket_k and global_k:
            matches = bucket_indices.unsqueeze(2) == global_indices.unsqueeze(1)
            matches &= global_mask.unsqueeze(1)
            overlaps = (matches.any(dim=2) & bucket_mask).sum(dim=1)

        if global_k:
            indices = torch.cat((bucket_indices, global_indices), dim=1)
            scores = torch.cat((bucket_scores, global_scores), dim=1)
            mask = torch.cat((bucket_mask, global_mask), dim=1)
        else:
            indices, scores, mask = bucket_indices, bucket_scores, bucket_mask
        return {
            "indices": indices,
            "scores": scores,
            "mask": mask,
            "passed": bucket_passed + global_passed,
            "bucket_passed": bucket_passed,
            "global_passed": global_passed,
            "bucket_mask": bucket_mask,
            "global_mask": global_mask,
            "bucket_hits": bucket_hits,
            "overlaps": overlaps,
        }

    def candidate_union(self, current_items, selection):
        """Keep the first positive occurrence in beam, (target, beam), ... order."""
        valid = selection["mask"]
        indices = selection["indices"].masked_fill(~valid, 0)
        records = torch.cat((
            self.target_items[indices].unsqueeze(-1), self.items[indices],
        ), dim=2)
        records.masked_fill_(~valid.unsqueeze(-1), 0)
        records = records.flatten(1).to(current_items.device, non_blocking=True)
        candidates = torch.cat((current_items.detach(), records), dim=1)

        # Stable sorting finds the first occurrence of each ID. Sorting those
        # positions restores insertion order, including ties in the final rank.
        ids, positions = candidates.sort(dim=1, stable=True)
        first = ids > 0
        first[:, 1:] &= ids[:, 1:] != ids[:, :-1]
        end = candidates.size(1)
        positions = positions.masked_fill(~first, end).sort(dim=1).values
        # Preserve the exact input width of the entropy and reranking kernels.
        width = int(first.sum(dim=1).max()) if candidates.size(0) else 0
        positions = positions[:, :width]
        mask = positions < end
        items = candidates.gather(1, positions.masked_fill(~mask, 0))
        return items.masked_fill(~mask, 0), mask
