"""MASR 公式 (1)：头部全局 FIFO 中心和长尾逐物品 FIFO；只保存训练特征。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def training_head_mask(dataset, mass: float) -> torch.Tensor:
    """按原始训练交互的累计频次划分头部，绝不统计验证/测试标签。"""
    if not 0.0 < mass < 1.0:
        raise ValueError("head_interaction_mass must lie in (0, 1).")
    if dataset.split_data is None or "train" not in dataset.split_data:
        raise ValueError("MASR needs the raw training split to divide head/tail items.")
    counts = torch.zeros(dataset.n_items, dtype=torch.long)
    for sequence in dataset.split_data["train"]["item_seq"]:
        for item in sequence:
            counts[dataset.item2id[item]] += 1
    if counts.sum() == 0:
        raise ValueError("MASR requires at least one training interaction.")
    order = torch.argsort(counts[1:], descending=True, stable=True) + 1
    cutoff = int(torch.searchsorted(counts[order].cumsum(0).double(),
                                   counts.sum().double() * mass)) + 1
    mask = torch.zeros(dataset.n_items, dtype=torch.bool)
    mask[order[:cutoff]] = True
    return mask


class BalancedMemory(nn.Module):
    def __init__(self, head_mask, dim: int, head_capacity: int, tail_capacity: int):
        super().__init__()
        if min(head_capacity, tail_capacity) < 1:
            raise ValueError("Memory capacities must be positive.")
        self.head_capacity = head_capacity
        self.tail_capacity = tail_capacity
        n_items = len(head_mask)
        tail_items = torch.arange(1, n_items)[~head_mask[1:]]
        tail_index = torch.full((n_items,), -1, dtype=torch.long)
        tail_index[tail_items] = torch.arange(len(tail_items))
        self.register_buffer("head_mask", head_mask.clone())
        self.register_buffer("tail_items", tail_items)
        self.register_buffer("tail_index", tail_index)
        self.register_buffer("head_features", torch.zeros(head_capacity, dim))
        self.register_buffer("head_labels", torch.zeros(head_capacity, dtype=torch.long))
        self.register_buffer("head_pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("head_sums", torch.zeros(n_items, dim))
        self.register_buffer("head_counts", torch.zeros(n_items, dtype=torch.long))
        self.register_buffer("tail_features", torch.zeros(len(tail_items), tail_capacity, dim))
        self.register_buffer("tail_valid", torch.zeros(len(tail_items), tail_capacity, dtype=torch.bool))
        self.register_buffer("tail_pointers", torch.zeros(len(tail_items), dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, features, labels):
        if not labels.numel():
            return
        if not bool(((labels > 0) & (labels < len(self.head_mask))).all()):
            raise ValueError("Only real item labels may enter MASR memory.")
        features = F.normalize(features.detach().float(), dim=-1)
        is_head = self.head_mask[labels]
        self._enqueue_head(features[is_head], labels[is_head])
        self._enqueue_tail(features[~is_head], labels[~is_head])

    @torch.no_grad()
    def _enqueue_head(self, features, labels):
        if not labels.numel():
            return
        # 超过整个容量的 batch 也只保留最近的 K 条，不发生越界。
        if len(labels) >= self.head_capacity:
            features, labels = features[-self.head_capacity:], labels[-self.head_capacity:]
            self.head_features.copy_(features)
            self.head_labels.copy_(labels)
            self.head_pointer.zero_()
            self.head_sums.zero_()
            self.head_counts.zero_()
            self.head_sums.index_add_(0, labels, features)
            self.head_counts.add_(torch.bincount(labels, minlength=len(self.head_mask)))
            return
        slots = (torch.arange(len(labels), device=labels.device) + self.head_pointer) % self.head_capacity
        old_labels = self.head_labels[slots]
        occupied = old_labels > 0
        self.head_sums.index_add_(0, old_labels[occupied], -self.head_features[slots[occupied]])
        self.head_counts.sub_(torch.bincount(old_labels[occupied], minlength=len(self.head_mask)))
        self.head_sums[self.head_counts == 0] = 0
        self.head_features[slots] = features
        self.head_labels[slots] = labels
        self.head_sums.index_add_(0, labels, features)
        self.head_counts.add_(torch.bincount(labels, minlength=len(self.head_mask)))
        self.head_pointer.copy_((self.head_pointer + len(labels)) % self.head_capacity)

    @torch.no_grad()
    def _enqueue_tail(self, features, labels):
        if not labels.numel():
            return
        # 稳定分组，直接定位每个物品最后 N 次出现；每个写入位置唯一。
        order = torch.argsort(labels, stable=True)
        labels, features = labels[order], features[order]
        items, counts = torch.unique_consecutive(labels, return_counts=True)
        starts = counts.cumsum(0) - counts
        offsets = torch.arange(len(labels), device=labels.device) - torch.repeat_interleave(starts, counts)
        rows = self.tail_index[labels]
        slots = (self.tail_pointers[rows] + offsets) % self.tail_capacity
        keep = offsets >= torch.repeat_interleave((counts - self.tail_capacity).clamp_min(0), counts)
        self.tail_features[rows[keep], slots[keep]] = features[keep]
        self.tail_valid[rows[keep], slots[keep]] = True
        item_rows = self.tail_index[items]
        self.tail_pointers[item_rows] = (self.tail_pointers[item_rows] + counts) % self.tail_capacity

    def head_entries(self):
        labels = torch.where(self.head_counts > 0)[0]
        # 每个中心是归一化训练特征的均值，检索时再算余弦。
        features = self.head_sums[labels] / self.head_counts[labels, None].clamp_min(1)
        return features.detach(), labels

    def tail_entries(self):
        labels = self.tail_items[:, None].expand(-1, self.tail_capacity)
        return self.tail_features[self.tail_valid].detach(), labels[self.tail_valid]

    def positive_entries(self, labels):
        rows = self.tail_index[labels]
        if bool((rows < 0).any()):
            raise ValueError("RanMCL positive lookup expects tail labels only.")
        # clone 确保同一前向中的后续入库不会破坏 autograd 保存的张量。
        return self.tail_features[rows].detach().clone(), self.tail_valid[rows].clone()
