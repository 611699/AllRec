"""ReAd 专属下一物品窗口；按 REDS 隔离缓存，额外保留用户和完整前缀位置。"""
import os

from allrec.tokenizer import AbstractTokenizer


class ReAd_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('ReAd requires slide_window: one target per prefix.')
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
        user = self.user2id[example['user'][0]]
        result = {key: [] for key in (
            'input_ids', 'attention_mask', 'labels', 'seq_lens', 'user_ids', 'prefix_positions')}
        targets = range(1, len(sequence)) if split == 'train' else [len(sequence) - 1]
        for target in targets:
            if target < 1:
                continue
            history = sequence[max(0, target - self.max_history_sequence_len):target]
            ids = [self.item2id[item] for item in history]
            length = len(ids)
            padding = self.max_history_sequence_len - length
            result['input_ids'].append(ids + [0] * padding)
            result['attention_mask'].append([1] * length + [0] * padding)
            result['labels'].append([self.item2id[sequence[target]]])
            result['seq_lens'].append(length)
            result['user_ids'].append(user)
            # 截断后的 seq_lens 可能相等，不能用它区分同用户的先后前缀。
            result['prefix_positions'].append(target)
        return result

    def tokenize_datasets(self, datasets):
        def validate_loaded(dataset, split):
            required = {'input_ids', 'attention_mask', 'labels', 'seq_lens', 'user_ids', 'prefix_positions'}
            if not required.issubset(dataset.column_names):
                path = os.path.join(self._sequence_cache_dir("ReAd"), split)
                raise ValueError(f'Incompatible ReAd cache: regenerate {path}.')

        return self._tokenize_with_cache(datasets, "ReAd", validate_loaded=validate_loaded)
