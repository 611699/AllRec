import numpy as np
import torch
from torch.utils.data import Dataset


class EmbDataset(Dataset):
    """官方 LETTER EmbDataset：支持 ``np.load(path)`` 或内存 ``ndarray``."""

    def __init__(self, source):
        if isinstance(source, str):
            self.embeddings = np.load(source)
        elif isinstance(source, np.ndarray):
            self.embeddings = np.asarray(source, dtype=np.float32)
        else:
            raise TypeError("EmbDataset expects file path str or numpy.ndarray")
        self.dim = int(self.embeddings.shape[-1])

    def __getitem__(self, index):
        emb = self.embeddings[index]
        return torch.FloatTensor(emb), index

    def __len__(self):
        return len(self.embeddings)
