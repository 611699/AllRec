"""只从训练前缀采样相同目标的语义正例；O(N) 索引，不保存权重相关缓存。"""
from collections import defaultdict

import numpy as np
from torch.utils.data import Dataset


class SemanticTrainDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset
        self.groups = defaultdict(list)
        self.targets = np.asarray(base_dataset.select_columns(['labels'])[:]['labels']).reshape(-1)
        self.offsets = np.empty(len(base_dataset), dtype=np.int64)
        for idx, target in enumerate(self.targets):
            self.offsets[idx] = len(self.groups[int(target)])
            self.groups[int(target)].append(idx)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sample = dict(self.base_dataset[idx])
        candidates = self.groups[int(self.targets[idx])]
        if len(candidates) == 1:
            pos_idx = idx
        else:
            offset = int(np.random.randint(len(candidates) - 1))
            offset += offset >= self.offsets[idx]
            pos_idx = candidates[offset]
        positive = self.base_dataset[pos_idx]
        sample['sem_aug'] = positive['input_ids']
        sample['sem_aug_lengths'] = positive['seq_lens']
        return sample
