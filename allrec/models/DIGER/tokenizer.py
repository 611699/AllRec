import shlex
from pathlib import Path

import torch

from allrec.tokenizer import AbstractTokenizer


class DIGER_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('DIGER requires one next-item target per window (slide_window)')
        self.item2id = dataset.item2id
        root = Path(dataset.processed_dir)
        self.features = torch.as_tensor(self._encode_text_embs(dataset, str(root)), dtype=torch.float32)
        if self.features.ndim != 2 or len(self.features) != dataset.n_items - 1:
            raise ValueError('DIGER expects one feature vector per non-padding item')
        if not torch.isfinite(self.features).all():
            raise ValueError('Non-finite DIGER text features')

    @property
    def max_history_sequence_len(self):
        return self.config['max_item_seq_len']

    @property
    def rq_path(self):
        c = self.config
        name = f"rq{c['n_quantizers']}x{c['codebook_size']}_d{c['e_dim']}.pt"
        extractor = c['text_feature_extractor'].replace('/', '-')
        return Path(self.dataset.processed_dir) / 'DIGER' / extractor / name

    def tokenize_datasets(self, datasets):
        if not self.rq_path.is_file():
            c = self.config
            command = shlex.join([
                'python', '-m', 'allrec.models.DIGER.pretrain',
                *self.dataset.preprocessing_args(),
                *(f'--{key}={c[key]}' for key in ('dataset', 'category', 'cache_dir',
                  'text_feature_extractor', 'n_quantizers', 'codebook_size', 'e_dim', 'rq_layers', 'rand_seed')),
            ])
            raise FileNotFoundError(
                f'DIGER 缺少预训练权重 {self.rq_path}。请先独立预训练 RQ-VAE：\n{command}'
            )
        return super().tokenize_datasets(datasets)
