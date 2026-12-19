# [DuoRec-Repro] 语义正样本采样封装,对齐:
# - DuoRec/recbole/data/dataset/sequential_dataset.py::semantic_augmentation
# - DuoRec/recbole/data/dataloader/sequential_dataloader.py::duorec_aug

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _extract_pos_item_id(sample: dict[str, Any], ignored_label: int) -> int:
    """
    从单个 tokenized 训练样本中提取目标 item id.

    约定:
        在 slide_window 模式下, 正样本位于 `labels[seq_lens - 1]`.
    """
    labels = sample["labels"]
    if isinstance(labels, torch.Tensor):
        if labels.ndim == 0:
            return int(labels.item())
        if labels.ndim == 1 and labels.numel() == 1:
            return int(labels[0].item())
        if labels.ndim == 1:
            seq_len = int(sample["seq_lens"].item()) if isinstance(sample["seq_lens"], torch.Tensor) else int(sample["seq_lens"])
            return int(labels[seq_len - 1].item())
        raise ValueError(f"Unexpected labels shape: {tuple(labels.shape)}")
    raise TypeError(f"Unexpected labels type: {type(labels)}")


class DuoRecSemanticTrainDataset(Dataset):
    """
    在原始 tokenized 训练集外再包一层语义增强视图.

    保留原样本字段的同时, 额外注入:
        sem_aug: 语义正样本的 `input_ids`, 形状为 [L].
        sem_aug_lengths: 语义正样本的 `seq_lens`, 标量或长度为 1 的张量.

    这里的语义正样本指拥有相同 target item 的其他序列.
    """

    def __init__(
        self,
        base_dataset: Any,
        cache_dir: str,
        ignored_label: int = -100,
    ):
        # 原始 tokenized 训练集.
        self.base_dataset = base_dataset

        # same_target_index 的缓存目录.
        self.cache_dir = cache_dir

        # 忽略标签值, 主要用于兼容不同 tokenization 产物.
        self.ignored_label = int(ignored_label)

        # 对于每个样本 idx, 记录与其 target 相同的其他样本下标.
        self._same_target_index = self._load_or_build_same_target_index()

    def __len__(self) -> int:
        # 数据集长度与原始训练集一致.
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # 先取原始样本并转成普通 dict.
        sample = dict(self.base_dataset[idx])

        # 当前样本可用的语义正样本候选下标.
        candidates = self._same_target_index[idx]

        # 如果没有同 target 的其他样本, 就退化为取自己.
        if candidates.size == 0:
            pos_idx = idx
        else:
            # 否则从候选里随机采一个语义正样本.
            pos_idx = int(np.random.choice(candidates))

        # 取出语义正样本.
        pos_sample = self.base_dataset[pos_idx]

        # 注入语义正样本序列.
        sample["sem_aug"] = pos_sample["input_ids"]

        # 注入语义正样本的有效长度.
        sample["sem_aug_lengths"] = pos_sample["seq_lens"]

        # 返回原样本 + 语义正样本字段.
        return sample

    def _load_or_build_same_target_index(self) -> np.ndarray:
        """
        预计算 same_target_index 并缓存到磁盘.

        返回:
            np.ndarray[object], 长度为样本数 n.
            第 i 个元素是一个 `np.ndarray[int64]`, 存放与样本 i 目标 item 相同的其他样本下标.
        """
        # 这样下次启动时就不用重新遍历全数据集.
        os.makedirs(self.cache_dir, exist_ok=True)
        aug_path = os.path.join(self.cache_dir, "semantic_augmentation.npy")

        # allow_pickle=True 是因为保存的是 object array.
        if os.path.exists(aug_path):
            same_target_index = np.load(aug_path, allow_pickle=True)
            if len(same_target_index) == len(self.base_dataset):
                return same_target_index

        # 样本总数.
        n = len(self.base_dataset)

        # targets[i] 保存第 i 个样本的目标 item id.
        targets = np.zeros(n, dtype=np.int64)

        # 遍历整个训练集, 为每个样本抽取目标 item id.
        for i in range(n):
            targets[i] = _extract_pos_item_id(self.base_dataset[i], self.ignored_label)

        # item2indices: target item id -> 样本下标列表.
        item2indices: dict[int, list[int]] = {}
        for i, t in enumerate(targets):
            item2indices.setdefault(int(t), []).append(int(i))

        # same_target_index[i] 保存与第 i 个样本目标 item 相同, 但不是它自己的样本下标.
        same_target_index: list[np.ndarray] = []

        for i, t in enumerate(targets):
            # 当前目标 item 对应的全部样本下标.
            all_idx = item2indices[int(t)]

            # 如果该目标只有一个样本, 就没有可用语义正样本.
            if len(all_idx) <= 1:
                same_target_index.append(np.array([], dtype=np.int64))
                continue

            # 去掉自己, 只保留其他同 target 样本.
            others = [j for j in all_idx if j != i]
            same_target_index.append(np.asarray(others, dtype=np.int64))

        # 转成 numpy object array. 每个样本的候选数量不固定.
        same_target_index_arr = np.array(same_target_index, dtype=object)

        # 落盘缓存.
        np.save(aug_path, same_target_index_arr)

        return same_target_index_arr
