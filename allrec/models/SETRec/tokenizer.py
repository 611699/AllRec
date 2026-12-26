import json
import shlex
from pathlib import Path

import torch

from allrec.tokenizer import AbstractTokenizer


class SETRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('SETRec requires one next-item target per window (slide_window)')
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
                f'SETRec 缺少协同向量文件 {cf_path}。请先运行 SASRec_plus 导出协同向量：\n{command}'
            )
        with cf_path.open() as stream:
            cf = torch.tensor(json.load(stream), dtype=torch.float32)
        if cf.ndim != 2 or cf.size(0) != dataset.n_items or cf.size(1) == 0:
            raise ValueError('Expected one SASRec_plus vector per item including row 0')
        self.cf = cf[1:].contiguous()
        self.text = torch.as_tensor(self._encode_text_embs(dataset, str(root)), dtype=torch.float32)
        if self.text.ndim != 2 or self.text.size(0) != dataset.n_items - 1:
            raise ValueError('Expected one text vector per non-padding item')
        if not torch.isfinite(self.cf).all() or not torch.isfinite(self.text).all():
            raise ValueError('Non-finite SETRec item features')

    @property
    def max_history_sequence_len(self):
        return self.config['max_item_seq_len']
