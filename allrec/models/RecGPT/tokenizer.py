"""Unnormalized AllRec text features -> upstream tanh FSQ -> four tokens."""

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from allrec.tokenizer import AbstractTokenizer
from allrec.models.RecGPT.quantizer import FSQAutoEncoder


class RecGPT_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        if config['tokenizer_datasets_mode'] != 'slide_window':
            raise ValueError('RecGPT requires tokenizer_datasets_mode=slide_window.')
        super().__init__(config, dataset)
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']
        self.levels = tuple(config['fsq_levels'])
        self.n_codebook = int(config['fsq_n_tokens'])
        self.n_digit = self.n_codebook
        self.codebook_size = math.prod(self.levels)
        self.pad_token = self.codebook_size
        self.bos_token = self.pad_token
        self.eos_token = self.pad_token
        self.ordered_items = [self.id2item[i] for i in range(1, dataset.n_items)]
        self.item2tokens = self._init_tokenizer(dataset)

    @property
    def vocab_size(self):
        return self.codebook_size + 1

    @property
    def max_history_sequence_len(self):
        return self.config['max_item_seq_len']

    def _training_item_ids(self, dataset):
        items = {self.item2id[item]
                 for sequence in dataset.split_data['train']['item_seq'] for item in sequence}
        items.discard(0)
        if not items:
            raise ValueError('RecGPT FSQ fitting requires at least one training item.')
        return sorted(items)

    def _encode_raw_text_embs(self, dataset):
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.models import Normalize

        feature_tag = self.config['text_feature_extractor'].replace('/', '-')
        cache_path = Path(dataset.processed_dir) / 'RecGPT' / f'text_raw_{feature_tag}.npy'
        if cache_path.exists():
            self.log(f'[RecGPT] Loaded unnormalized text features: {cache_path}')
            return np.load(cache_path, allow_pickle=False)

        # Sentence-T5 includes a Normalize module: encode(normalize_embeddings=False)
        # alone would still return unit vectors. Keep the same encoder/pooling/dense
        # layers and remove only the final L2 normalization.
        encoder = SentenceTransformer(self.config['text_feature_extractor']).to(self.config['device'])
        names = [name for name, module in encoder._modules.items() if isinstance(module, Normalize)]
        if names and names != [next(reversed(encoder._modules))]:
            raise ValueError('RecGPT expects L2 Normalize only at the end of the text encoder.')
        for name in names:
            del encoder._modules[name]
        texts = [dataset.item2meta.get(self.id2item[i]) or '' for i in range(1, dataset.n_items)]
        self.log(f'[RecGPT] Extracting unnormalized text features; removed {len(names)} final L2 Normalize layer(s).')
        features = np.asarray(encoder.encode(
            texts, convert_to_numpy=True, batch_size=64,
            show_progress_bar=self.config['accelerator'].is_main_process,
            device=self.config['device'], normalize_embeddings=False,
        ), dtype=np.float32)
        del encoder
        if features.ndim != 2 or features.shape[0] != dataset.n_items - 1 or not np.isfinite(features).all():
            raise ValueError('RecGPT text encoder returned invalid unnormalized features.')
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(f'.tmp-{os.getpid()}')
        try:
            with temporary.open('wb') as stream:
                np.save(stream, features, allow_pickle=False)
            os.replace(temporary, cache_path)
        finally:
            temporary.unlink(missing_ok=True)
        self.log(f'[RecGPT] Saved unnormalized text features: {cache_path}')
        return features

    def _init_tokenizer(self, dataset):
        # Use AllRec's text encoder, with dedicated raw features instead of unit vectors.
        features = np.asarray(self._encode_raw_text_embs(dataset), dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != dataset.n_items - 1:
            raise ValueError('RecGPT text features must have one row per real item, excluding PAD.')
        if not np.isfinite(features).all():
            raise ValueError('RecGPT text features contain non-finite values.')
        dimension = features.shape[1]
        if dimension % self.n_codebook:
            raise ValueError('Text dimension must be divisible by fsq_n_tokens.')
        self.item_text_features = torch.cat([
            torch.zeros(1, dimension), torch.from_numpy(features)
        ], dim=0)
        train_ids = self._training_item_ids(dataset)
        keys = ('fsq_train_epochs', 'fsq_train_lr', 'fsq_train_batch_size',
                'fsq_decoder_layers', 'fsq_decoder_heads', 'fsq_decoder_dropout', 'rand_seed')
        cache_metadata = {
            'item_keys': self.ordered_items,
            'feature_extractor': self.config['text_feature_extractor'],
            'feature_normalization': 'none',
            'feature_dimension': dimension,
            'n_tokens': self.n_codebook,
            'levels': list(self.levels),
            'train_item_ids': train_ids,
        }
        # 训练参数仅用于推荐检查点校验。
        self.metadata = {
            'format': 'RecGPT-official-tanh-rawtext-fsq-v1',
            **cache_metadata,
            'fit_settings': {key: self.config[key] for key in keys},
        }
        feature_tag = self.config['text_feature_extractor'].replace('/', '-')
        levels_tag = '-'.join(map(str, self.levels))
        self.fsq_cache_path = Path(dataset.processed_dir) / 'RecGPT' / (
            f'fsq_tanh_raw_{feature_tag}_k{self.n_codebook}_l{levels_tag}_d{dimension}.pt'
        )
        checkpoint = self.config.get('_recgpt_checkpoint_path')
        if checkpoint:
            # A supplied recommendation checkpoint never triggers FSQ retraining.
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state.get('_extra_state') != self.metadata:
                raise ValueError('RecGPT checkpoint text/item/FSQ metadata does not match this dataset/configuration.')
            tokens = state['item_id2tokens'][1:].clone()
        elif self.fsq_cache_path.exists():
            saved = torch.load(self.fsq_cache_path, map_location='cpu', weights_only=True)
            if saved.get('metadata') != cache_metadata:
                raise ValueError(
                    f'RecGPT FSQ cache failed metadata validation: {self.fsq_cache_path}'
                )
            tokens = saved['item_tokens']
            self.log(f'[RecGPT] Loaded official FSQ cache: {self.fsq_cache_path}')
        else:
            tokens, state = self._fit_fsq(dimension, train_ids)
            self.fsq_cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.fsq_cache_path.with_suffix(f'.tmp-{os.getpid()}')
            try:
                torch.save({'metadata': cache_metadata, 'item_tokens': tokens,
                            'autoencoder': state}, temporary)
                os.replace(temporary, self.fsq_cache_path)
            finally:
                temporary.unlink(missing_ok=True)
            self.log(f'[RecGPT] Saved official FSQ cache: {self.fsq_cache_path}')
        if tokens.shape != (dataset.n_items - 1, self.n_codebook):
            raise ValueError('RecGPT FSQ cache token shape differs from the item catalog.')
        if tokens.dtype != torch.long or (tokens < 0).any() or (tokens >= self.codebook_size).any():
            raise ValueError('RecGPT FSQ cache contains invalid discrete tokens.')
        mapping = {item: tuple(tokens[i].tolist()) for i, item in enumerate(self.ordered_items)}
        collision_count = len(mapping) - len(set(mapping.values()))
        self.log(f'[RecGPT] FSQ items={len(mapping)}, duplicate paths={collision_count}; '
                 'no collision digit is appended; decoding keeps the last catalog item per path.')
        _, path_counts = torch.unique(tokens, dim=0, return_counts=True)
        position_sizes = [int(tokens[:, i].unique().numel()) for i in range(self.n_codebook)]
        self.log(f'[RecGPT] FSQ unique paths={len(path_counts)}, '
                 f'tokens per position={position_sizes}, max items per path={int(path_counts.max())}')
        return mapping

    def _fit_fsq(self, dimension, train_ids):
        device = torch.device(self.config['device'])
        epochs = int(self.config['fsq_train_epochs'])
        batch_size = int(self.config['fsq_train_batch_size'])
        if epochs < 1 or batch_size < 1:
            raise ValueError('FSQ training epochs and batch size must be positive.')
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(self.config['rand_seed'])
            autoencoder = FSQAutoEncoder(
                dimension, self.n_codebook, self.levels,
                layers=self.config['fsq_decoder_layers'], heads=self.config['fsq_decoder_heads'],
                dropout=self.config['fsq_decoder_dropout'],
            ).to(device)
            optimizer = torch.optim.Adam(autoencoder.parameters(), lr=self.config['fsq_train_lr'])
            training_ids = torch.tensor(train_ids, dtype=torch.long)
            for epoch in range(epochs):
                autoencoder.train()
                order = training_ids[torch.randperm(len(training_ids))]
                total_loss = 0.0
                for ids in order.split(batch_size):
                    target = self.item_text_features[ids].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    # FSQ rounding and SID construction always use FP32.
                    with torch.autocast(device_type=device.type, enabled=False):
                        loss = F.l1_loss(autoencoder(target.float()), target.float())
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite RecGPT FSQ reconstruction loss.')
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(ids)
                if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                    self.log(f'[RecGPT] FSQ epoch={epoch + 1}/{epochs}, '
                             f'train_L1={total_loss / len(training_ids):.6f}')
            autoencoder.eval()
            paths = []
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                for features in self.item_text_features[1:].split(batch_size):
                    _, indices = autoencoder.encode(features.to(device).float())
                    paths.append(indices.cpu())
            state = {key: value.detach().cpu() for key, value in autoencoder.state_dict().items()}
            return torch.cat(paths), state
