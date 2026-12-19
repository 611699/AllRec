"""AllRec item-ID windows with train-only history-aware negative sampling."""

import torch
from torch.utils.data import default_collate

from allrec.tokenizer import AbstractTokenizer


class AdaRetrieval_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('AdaRetrieval uses one target per history; set tokenizer_datasets_mode=slide_window.')
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']
        self.n_items = int(dataset.n_items)
        self.n_neg = int(config['n_sample_neg_train'])
        self.train_history = {}
        if dataset.split_data is None or 'train' not in dataset.split_data:
            raise ValueError('Split the dataset before constructing AdaRetrieval_Tokenizer.')
        for row in dataset.split_data['train']:
            uid = int(self.user2id[row['user']])
            self.train_history[uid] = torch.tensor(sorted({int(self.item2id[i]) for i in row['item_seq']}), dtype=torch.long)
        self.collate_fn['train'] = self._collate_train

    @property
    def max_history_sequence_len(self):
        return int(self.config['max_item_seq_len'])

    @property
    def padding_token(self):
        return 0

    def _init_tokenizer(self, dataset=None):
        pass

    def slide_window_tokenize_function(self, example, split):
        result = super().slide_window_tokenize_function(example, split)
        result['user_ids'] = [int(self.user2id[example['user'][0]])] * len(result['seq_lens'])
        return result

    def tokenize_datasets(self, datasets):
        return self._tokenize_with_cache(datasets, "AdaRetrieval")

    def _sample_negatives(self, user_id, positive):
        # 与官方一致：均匀、有放回采样，排除正例和该用户的训练集交互。
        history = self.train_history[int(user_id)]
        excluded = torch.unique(torch.cat([history, torch.tensor([0, int(positive)])]))
        if excluded.numel() >= self.n_items:
            raise ValueError(f'User {user_id} has no eligible negative item.')
        negatives = torch.randint(1, self.n_items, (self.n_neg,))
        for _ in range(100):
            invalid = torch.isin(negatives, excluded)
            if not invalid.any():
                return negatives
            negatives[invalid] = torch.randint(1, self.n_items, (int(invalid.sum()),))
        # 小物品集/高覆盖用户直接从剩余集合采样，避免官方重试失败后回填 PAD。
        invalid = torch.isin(negatives, excluded)
        eligible = torch.arange(1, self.n_items)
        eligible = eligible[~torch.isin(eligible, excluded)]
        negatives[invalid] = eligible[torch.randint(eligible.numel(), (int(invalid.sum()),))]
        return negatives

    def _collate_train(self, samples):
        batch = default_collate(samples)
        labels = batch['labels']
        valid = labels.ne(self.ignored_label)
        if labels.ndim != 2 or not torch.all(valid.sum(-1) == 1):
            raise ValueError('Each slide-window training example needs exactly one target.')
        positives = labels.masked_fill(~valid, 0).sum(-1)
        negatives = torch.stack([self._sample_negatives(uid, pos) for uid, pos in zip(batch['user_ids'], positives)])
        batch['sampled_item_ids'] = torch.cat([positives[:, None], negatives], dim=-1)
        return batch
