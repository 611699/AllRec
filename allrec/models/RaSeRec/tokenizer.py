"""RaSeRec 专用下一物品窗口；缓存布局参照 REDS，额外保存检索过滤所需用户 ID。"""
import os

from datasets import load_from_disk

from allrec.tokenizer import AbstractTokenizer


class RaSeRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('RaSeRec requires slide_window with one next-item target per prefix.')
        if self.max_history_sequence_len < 1:
            raise ValueError('max_item_seq_len must be positive.')
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']

    @property
    def max_history_sequence_len(self):
        return int(self.config['max_item_seq_len'])

    @property
    def padding_token(self):
        return 0

    def slide_window_tokenize_function(self, example, split):
        sequence = example['item_seq'][0]
        user_id = self.user2id[example['user'][0]]
        result = {key: [] for key in ('input_ids', 'attention_mask', 'labels', 'seq_lens', 'user_ids')}
        targets = range(1, len(sequence)) if split == 'train' else [len(sequence) - 1]
        for target in targets:
            if target < 1:
                continue
            history = sequence[max(0, target - self.max_history_sequence_len):target]
            ids = [self.item2id[item] for item in history]
            length = len(ids)
            pad = self.max_history_sequence_len - length
            result['input_ids'].append(ids + [0] * pad)
            result['attention_mask'].append([1] * length + [0] * pad)
            result['labels'].append([self.item2id[sequence[target]]])
            result['seq_lens'].append(length)
            result['user_ids'].append(user_id)
        return result

    def tokenize_datasets(self, datasets):
        cache_name = f'slide_window_len{self.max_history_sequence_len}'
        root = os.path.join(self.dataset.cache_dir, 'processed', 'RaSeRec', 'tokenized_datasets', cache_name)
        os.makedirs(root, exist_ok=True)
        tokenized = {}
        for split, dataset in datasets.items():
            path = os.path.join(root, split)
            if os.path.exists(path):
                tokenized[split] = load_from_disk(path)
                self.log(f'[RaSeRec Tokenizer] Loaded {split} cache from {path}')
            else:
                tokenized[split] = dataset.map(
                    lambda examples: self.slide_window_tokenize_function(examples, split),
                    batched=True, batch_size=1, remove_columns=dataset.column_names,
                    num_proc=None, desc=f'Tokenizing RaSeRec {split}',
                )
                tokenized[split].save_to_disk(path)
                self.log(f'[RaSeRec Tokenizer] Saved {split} cache to {path}')
            tokenized[split].set_format(type='torch')
        return tokenized
