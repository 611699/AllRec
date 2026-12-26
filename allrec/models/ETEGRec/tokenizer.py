import json
import shlex
from pathlib import Path

import torch

from allrec.tokenizer import AbstractTokenizer


class ETEGRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('ETEGRec requires one next-item target per window (slide_window)')
        self.item2id = dataset.item2id
        root = Path(dataset.processed_dir)
        cf_path = root / 'SASRec_plus_item_collaborative_embs.json'
        if not cf_path.is_file():
            command = shlex.join([
                'python', 'main.py', '--model=SASRec_plus', f"--dataset={config['dataset']}",
                f"--category={config['category']}", f"--cache_dir={config['cache_dir']}",
                *dataset.preprocessing_args(),
                '--save_item_collaborative_embs=True',
            ])
            raise FileNotFoundError(
                f'ETEGRec 缺少协同向量文件 {cf_path}。请先运行 SASRec_plus 导出协同向量：\n{command}'
            )
        with cf_path.open() as stream:
            cf = torch.tensor(json.load(stream), dtype=torch.float32)
        if cf.ndim != 2 or cf.size(0) != dataset.n_items or cf.size(1) == 0:
            raise ValueError('Expected one SASRec_plus vector per item including row 0')
        self.cf = cf[1:].contiguous()
        if not torch.isfinite(self.cf).all():
            raise ValueError('Non-finite ETEGRec collaborative features')

    @property
    def max_history_sequence_len(self):
        return self.config['max_item_seq_len']

    @property
    def rq_path(self):
        c = self.config
        name = f"rq{c['n_quantizers']}x{c['codebook_size']}_d{c['e_dim']}.pt"
        return Path(self.dataset.processed_dir) / 'ETEGRec' / name

    def tokenize_datasets(self, datasets):
        if not self.rq_path.is_file():
            c = self.config
            command = shlex.join([
                'python', '-m', 'allrec.models.ETEGRec.pretrain',
                *self.dataset.preprocessing_args(),
                *(f'--{key}={c[key]}' for key in ('dataset', 'category', 'cache_dir',
                  'n_quantizers', 'codebook_size', 'e_dim', 'rq_layers', 'rand_seed')),
            ])
            raise FileNotFoundError(
                f'ETEGRec 缺少预训练权重 {self.rq_path}。请先独立预训练 RQ-VAE：\n{command}'
            )
        return super().tokenize_datasets(datasets)
