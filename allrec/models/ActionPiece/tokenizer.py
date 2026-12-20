# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted for AllRec from google-deepmind/action_piece.
from collections import defaultdict
from functools import partial
from pathlib import Path

import faiss
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.nn.utils.rnn import pad_sequence

from allrec.tokenizer import AbstractTokenizer
from .core import ActionPieceCore


class ActionPiece_Tokenizer(AbstractTokenizer):
    padding_token = 0

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('ActionPiece requires slide_window for next-item targets')
        ensemble = config['n_inference_ensemble']
        if ensemble != -1 and ensemble < 1:
            raise ValueError('n_inference_ensemble must be positive or -1')
        self.item2id = dataset.item2id
        self.actionpiece = self._init_tokenizer()
        self.bos_token = self.actionpiece.vocab_size
        self.eos_token = self.bos_token + 1
        self.vocab_size = self.eos_token + 1
        self.max_token_seq_len = self.actionpiece.n_categories * self.max_history_sequence_len + 2
        self.tokens = np.zeros((dataset.n_items, self.actionpiece.n_categories), dtype=np.int64)
        for i, row in enumerate(self.features, 1):
            self.tokens[i] = [self.actionpiece.rank[pair] for pair in enumerate(row)]
        self.tokens2item = {tuple(row): i for i, row in enumerate(self.tokens[1:], 1)}
        if len(self.tokens2item) != dataset.n_items - 1:
            raise ValueError('Duplicate ActionPiece item representations')
        self.encoded_labels = {}
        self.collate_fn = {s: partial(self.collate, split=s) for s in ('train', 'val', 'test')}

    @property
    def max_history_sequence_len(self):
        return self.config['max_item_seq_len']

    def _build_features(self, root, corpus):
        cfg = self.config
        x = self._encode_text_embs(self.dataset, str(root))
        if x.shape[0] != self.dataset.n_items - 1:
            raise ValueError('Text embedding rows must correspond to non-padding items')
        if cfg['sent_emb_pca'] != -1:
            x = PCA(n_components=cfg['sent_emb_pca'], whiten=True,
                    random_state=cfg['rand_seed']).fit_transform(x)
        x = np.ascontiguousarray(x, dtype=np.float32)
        seen = sorted({self.item2id[item] - 1 for seq in corpus for item in seq})
        m = cfg['pq_n_codebooks']
        if x.shape[1] % m or cfg['pq_codebook_size'] != 256:
            raise ValueError('OPQ requires divisible dimensions and this byte decoder needs 256 codes')
        if len(seen) < 256:
            raise ValueError('OPQ requires at least 256 distinct training items')
        index = faiss.index_factory(x.shape[1], f'OPQ{m},IVF1,PQ{m}x8', faiss.METRIC_INNER_PRODUCT)
        threads = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(cfg['n_threads'])
            index.train(x[seen])
            index.add(x)
            lists = faiss.extract_index_ivf(index).invlists
            codes = faiss.rev_swig_ptr(lists.get_codes(0), len(x) * m).reshape(len(x), m).copy()
        finally:
            faiss.omp_set_num_threads(threads)

        rng = np.random.RandomState(cfg['rand_seed'])
        counts = defaultdict(int)
        buckets = {}
        features = []
        for code in codes.tolist():
            key = tuple(code)
            if key not in buckets:
                buckets[key] = rng.permutation(cfg['n_hash_buckets'])
            if counts[key] >= len(buckets[key]):
                raise ValueError('Too many PQ collisions, increase n_hash_buckets')
            features.append(code + [int(buckets[key][counts[key]])])
            counts[key] += 1
        return np.asarray(features)

    def _init_tokenizer(self):
        c = self.config
        root = Path(self.dataset.cache_dir) / 'processed'
        extractor = c['text_feature_extractor'].replace('/', '-')
        folder = root / 'ActionPiece' / extractor / (
            f"p{c['sent_emb_pca']}_pq{c['pq_n_codebooks']}x{c['pq_codebook_size']}"
            f"_h{c['n_hash_buckets']}_s{c['rand_seed']}")
        folder.mkdir(parents=True, exist_ok=True)
        features = folder / 'features.npy'
        vocab = folder / f"v{c['actionpiece_vocab_size']}.json"
        corpus = self.dataset.split_data['train']['item_seq']
        if features.exists():
            self.features = np.load(features)
            if len(self.features) != self.dataset.n_items - 1:
                raise ValueError('ActionPiece feature cache does not match item count')
            if vocab.exists():
                return ActionPieceCore.from_pretrained(vocab)
        else:
            self.features = self._build_features(root, corpus)
            np.save(features, self.features)
        states = {self.dataset.id_mapping['id2item'][i]: row
                  for i, row in enumerate(self.features.tolist(), 1)}
        core = ActionPieceCore(state2feat=states)
        core.train(corpus, c['actionpiece_vocab_size'])
        core.save(vocab)
        return ActionPieceCore.from_pretrained(vocab)

    def collate(self, batch, split):
        train = split == 'train'
        ensemble = self.config['n_inference_ensemble']
        repeats = max(1, ensemble) if split == 'test' else 1
        shuffle = self.config['train_shuffle'] if train else ('none' if ensemble == -1 else 'feature')
        inputs, labels = [], []
        for row in batch:
            history = self.tokens[row['input_ids'][:int(row['seq_lens'])].tolist()]
            target = int(row['labels'][int(row['seq_lens']) - 1 if train else 0])
            for _ in range(repeats):
                ids = self.actionpiece.encode(history, shuffle=shuffle)
                inputs.append(torch.tensor([self.bos_token, *ids, self.eos_token]))
            if train:
                if target not in self.encoded_labels:
                    ids = self.actionpiece.encode(self.tokens[target:target+1], shuffle='none')
                    self.encoded_labels[target] = torch.tensor([*ids, self.eos_token])
                labels.append(self.encoded_labels[target])
            else:
                labels.append(torch.tensor([target]))
        inputs = pad_sequence(inputs, batch_first=True, padding_value=self.padding_token)
        if not train:
            inputs = inputs.reshape(len(batch), repeats, -1)
        return dict(input_ids=inputs, attention_mask=inputs.ne(self.padding_token).long(),
                    labels=pad_sequence(labels, batch_first=True, padding_value=self.ignored_label))
