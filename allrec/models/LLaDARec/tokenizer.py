import json
import os
from collections import defaultdict

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from tqdm import tqdm

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer

from .vqvae.layers import MultiHeadVQVAE


class EmbDataset(torch.utils.data.Dataset):
    def __init__(self, embeddings: torch.Tensor):
        self.embeddings = embeddings
        self.dim = int(self.embeddings.shape[-1])

    def __getitem__(self, index):
        return torch.as_tensor(self.embeddings[index], dtype=torch.float32)

    def __len__(self):
        return int(self.embeddings.shape[0])


class LLaDARec_Tokenizer(AbstractTokenizer):
    """
    AllRec adaptation of the official LLaDA-Rec tokenizer.

    Key constraints kept from the source repo:
    - Semantic IDs are produced by Multi-Head VQ-VAE with parallel codebooks.
    - Training/eval windows use left padding instead of AllRec's default right padding.
    - The model consumes item-id histories online and maps labels to semantic IDs internally.
    """

    CACHE_VERSION = 2

    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.config = config
        self.dataset = dataset

        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError(
                "LLaDARec only supports tokenizer_datasets_mode='slide_window', "
                "which matches the official prefix-window training."
            )
        if self.modality not in {"text", "image", "multimodal"}:
            raise ValueError(
                f"LLaDARec only supports modality in {{'text', 'image', 'multimodal'}}, got {self.modality}."
            )
        if self.modality in {"text", "multimodal"} and self.config.get("metadata") != "sentence":
            raise ValueError(
                "LLaDARec requires metadata='sentence' when modality uses text embeddings."
            )

        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]
        self.collate_fn = {"train": None, "val": None, "test": None}
        self.ignored_label = -100

        self.item2tokens = self._init_tokenizer(dataset)
        self.eos_token = int(sum(self.codebook_sizes) + 1)
        self.mask_token = self.eos_token + 1

    @property
    def n_digit(self) -> int:
        return int(self.config["vq_n_codebooks"])

    @property
    def modality(self) -> str:
        return str(self.config.get("modality", "text"))

    @property
    def codebook_sizes(self) -> list[int]:
        codebook_size = self.config["vq_codebook_size"]
        if isinstance(codebook_size, list):
            if len(codebook_size) != self.n_digit:
                raise ValueError(
                    f"vq_codebook_size list length must equal vq_n_codebooks={self.n_digit}, "
                    f"but got {len(codebook_size)}."
                )
            return [int(size) for size in codebook_size]
        return [int(codebook_size)] * self.n_digit

    @property
    def max_history_sequence_len(self) -> int:
        return int(self.config["max_item_seq_len"])

    @property
    def padding_token(self) -> int:
        return 0

    @property
    def vocab_size(self) -> int:
        return int(self.mask_token + 1)

    def _model_cache_dir(self) -> str:
        cache_dir = os.path.join(self.dataset.cache_dir, "processed", "LLaDARec")
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _tokenized_cache_dir(self) -> str:
        cache_dir = os.path.join(
            self._model_cache_dir(),
            "tokenized_datasets",
            f"slide_window_leftpad_len{self.max_history_sequence_len}",
        )
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def _text_feature_extractor_tag(self) -> str:
        return self.config["text_feature_extractor"].replace("/", "-")

    def _image_feature_extractor_tag(self) -> str:
        return self.config["image_feature_extractor"].replace("/", "-")

    def _semantic_cache_stem(self) -> str:
        codebook_tag = "-".join(str(size) for size in self.codebook_sizes)
        if self.modality == "text":
            modality_tag = f"{self._text_feature_extractor_tag()}_text"
        elif self.modality == "image":
            modality_tag = f"{self._image_feature_extractor_tag()}_image"
        else:
            modality_tag = (
                f"{self._text_feature_extractor_tag()}_"
                f"{self._image_feature_extractor_tag()}_multimodal"
            )
        return (
            f"LLaDARec_{modality_tag}"
            f"_pca{int(self.config['sent_emb_pca'])}"
            f"_vq{self.n_digit}x{codebook_tag}"
            f"_edim{int(self.config['vqvae_e_dim'])}"
        )

    def _semantic_cache_metadata(self) -> dict:
        metadata = {
            "cache_version": self.CACHE_VERSION,
            "model": "LLaDARec",
            "modality": self.modality,
            "metadata": self.config["metadata"],
            "sent_emb_pca": int(self.config["sent_emb_pca"]),
            "vq_n_codebooks": self.n_digit,
            "vq_codebook_size": self.codebook_sizes,
            "vqvae_hidden_sizes": [int(v) for v in self.config["vqvae_hidden_sizes"]],
            "vqvae_e_dim": int(self.config["vqvae_e_dim"]),
            "vqvae_dropout": float(self.config["vqvae_dropout"]),
            "vqvae_beta": float(self.config["vqvae_beta"]),
            "vqvae_quant_weight": float(self.config["vqvae_quant_weight"]),
            "vqvae_batch_size": int(self.config["vqvae_batch_size"]),
            "vqvae_epoch": int(self.config["vqvae_epoch"]),
            "vqvae_sk_epsilon": float(self.config["vqvae_sk_epsilon"]),
            "vqvae_sk_iters": int(self.config["vqvae_sk_iters"]),
            "vqvae_save_method": str(self.config["vqvae_save_method"]).lower(),
            "kmeans_init": bool(self.config["kmeans_init"]),
            "kmeans_iters": int(self.config["kmeans_iters"]),
        }
        if self.modality in {"text", "multimodal"}:
            metadata["text_feature_extractor"] = self.config["text_feature_extractor"]
        if self.modality in {"image", "multimodal"}:
            metadata["image_feature_extractor"] = self.config["image_feature_extractor"]
        return metadata

    def _semantic_id_path(self) -> str:
        return os.path.join(self._model_cache_dir(), f"{self._semantic_cache_stem()}_sem_ids.json")

    def _semantic_meta_path(self) -> str:
        return os.path.join(self._model_cache_dir(), f"{self._semantic_cache_stem()}_sem_ids.meta.json")

    def _tokenizer_meta_path(self) -> str:
        return os.path.join(self._tokenized_cache_dir(), "tokenizer_meta.json")

    def _write_json(self, path: str, payload: dict) -> None:
        with open(path, "w") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)

    def _is_cache_metadata_compatible(self, meta_path: str, expected_metadata: dict) -> bool:
        if not os.path.exists(meta_path):
            return False
        with open(meta_path, "r") as f:
            cached_metadata = json.load(f)
        return cached_metadata == expected_metadata

    def _tokenizer_cache_metadata(self) -> dict:
        return {
            "cache_version": self.CACHE_VERSION,
            "model": "LLaDARec",
            "tokenizer_datasets_mode": self.config["tokenizer_datasets_mode"],
            "max_item_seq_len": self.max_history_sequence_len,
            "padding_side": "left",
            "label_mode": "item_id",
        }

    def _load_text_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        processed_dir = os.path.join(dataset.cache_dir, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        return self._encode_text_embs(dataset, processed_dir).astype(np.float32, copy=False)

    def _load_image_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        processed_dir = os.path.join(dataset.cache_dir, "processed")
        os.makedirs(processed_dir, exist_ok=True)
        return self._encode_img_embs(dataset, processed_dir).astype(np.float32, copy=False)

    @staticmethod
    def _l2_normalize_rows(features: np.ndarray) -> np.ndarray:
        return features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)

    def _apply_pca(self, features: np.ndarray, n_components: int, branch_name: str) -> np.ndarray:
        if n_components <= 0:
            return features.astype(np.float32, copy=False)
        self.log(f"[Tokenizer] Applying PCA to {branch_name} embeddings with dim={n_components}")
        pca = PCA(n_components=n_components, whiten=True)
        return pca.fit_transform(features).astype(np.float32, copy=False)

    def _prepare_semantic_embeddings(self, dataset: AbstractDataset) -> np.ndarray:
        pca_dim = int(self.config["sent_emb_pca"])

        if self.modality == "text":
            text_embeddings = self._load_text_embeddings(dataset)
            text_embeddings = self._apply_pca(text_embeddings, pca_dim, "text")
            self.log(f"[Tokenizer] Text semantic embeddings shape: {text_embeddings.shape}")
            return text_embeddings

        if self.modality == "image":
            image_embeddings = self._load_image_embeddings(dataset)
            image_embeddings = self._l2_normalize_rows(image_embeddings)
            image_embeddings = self._apply_pca(image_embeddings, pca_dim, "image")
            self.log(f"[Tokenizer] Image semantic embeddings shape: {image_embeddings.shape}")
            return image_embeddings

        text_embeddings = self._load_text_embeddings(dataset)
        image_embeddings = self._load_image_embeddings(dataset)
        text_embeddings = self._l2_normalize_rows(text_embeddings)
        image_embeddings = self._l2_normalize_rows(image_embeddings)

        if pca_dim > 0:
            if pca_dim < 2:
                raise ValueError(
                    "LLaDARec multimodal requires sent_emb_pca >= 2 so text/image branches can each keep at least 1 dim."
                )
            text_pca_dim = pca_dim // 2
            image_pca_dim = pca_dim - text_pca_dim
            text_embeddings = self._apply_pca(text_embeddings, text_pca_dim, "multimodal-text")
            image_embeddings = self._apply_pca(image_embeddings, image_pca_dim, "multimodal-image")
            text_embeddings = self._l2_normalize_rows(text_embeddings)
            image_embeddings = self._l2_normalize_rows(image_embeddings)

        multimodal_embeddings = np.concatenate([text_embeddings, image_embeddings], axis=1).astype(
            np.float32,
            copy=False,
        )
        self.log(f"[Tokenizer] Multimodal semantic embeddings shape: {multimodal_embeddings.shape}")
        return multimodal_embeddings

    def _get_items_for_training(self, dataset: AbstractDataset) -> np.ndarray:
        items_for_training = set()
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)
        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        self.log(f"[Tokenizer] Items for training: {int(mask.sum())} of {dataset.n_items - 1}")
        return mask

    @property
    def _sinkhorn_epsilons(self) -> list[float]:
        epsilon = float(self.config["vqvae_sk_epsilon"])
        return [0.0] * max(0, self.n_digit - 1) + [epsilon]

    @torch.no_grad()
    def _valid_collision(self, vqvae_model: MultiHeadVQVAE, dataloader: DataLoader) -> float:
        vqvae_model.eval()
        all_indices = []
        for data in dataloader:
            data = data.to(self.config["device"])
            indices = vqvae_model.get_indices(data).view(-1, self.n_digit).cpu()
            all_indices.append(indices)
        all_indices = torch.cat(all_indices, dim=0)
        if all_indices.numel() == 0:
            return 0.0
        unique_count = torch.unique(all_indices, dim=0).size(0)
        return float((all_indices.size(0) - unique_count) / all_indices.size(0))

    def _train_vqvae_epoch(
        self,
        model: MultiHeadVQVAE,
        train_data: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[float, float, float, float]:
        model.train()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_quant_loss = 0.0
        total_unused = 0.0

        for data in train_data:
            data = data.to(self.config["device"])
            optimizer.zero_grad()
            out, vq_loss, _, unused_cnt = model(data)
            loss, loss_recon, quant_loss = model.compute_loss(out, vq_loss, xs=data)
            if torch.isnan(loss):
                raise ValueError("LLaDARec tokenizer VQ-VAE loss became NaN.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_recon_loss += float(loss_recon.item())
            total_quant_loss += float(quant_loss.item())
            total_unused += float(unused_cnt)

        return total_loss, total_recon_loss, total_quant_loss, total_unused

    def _train_vqvae(self, sentence_embeddings: torch.Tensor, model_path: str) -> MultiHeadVQVAE:
        data = EmbDataset(sentence_embeddings.cpu())
        vqvae_model = MultiHeadVQVAE(
            in_dim=data.dim,
            num_emb_list=self.codebook_sizes,
            e_dim=int(self.config["vqvae_e_dim"]),
            layers=[int(v) for v in self.config["vqvae_hidden_sizes"]],
            dropout_prob=float(self.config["vqvae_dropout"]),
            bn=bool(self.config["vqvae_bn"]),
            loss_type="mse",
            quant_loss_weight=float(self.config["vqvae_quant_weight"]),
            beta=float(self.config["vqvae_beta"]),
            kmeans_init=bool(self.config["kmeans_init"]),
            kmeans_iters=int(self.config["kmeans_iters"]),
            sk_epsilons=self._sinkhorn_epsilons,
            sk_iters=int(self.config["vqvae_sk_iters"]),
        ).to(self.config["device"])
        self.log(vqvae_model)

        if str(self.config["vqvae_optimizer"]).lower() == "adam":
            optimizer = torch.optim.Adam(
                vqvae_model.parameters(),
                lr=float(self.config["vqvae_lr"]),
                weight_decay=float(self.config["vqvae_l2"]),
            )
        elif str(self.config["vqvae_optimizer"]).lower() == "adamw":
            optimizer = torch.optim.AdamW(
                vqvae_model.parameters(),
                lr=float(self.config["vqvae_lr"]),
                weight_decay=float(self.config["vqvae_l2"]),
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.config['vqvae_optimizer']}")

        dataloader = DataLoader(
            data,
            num_workers=4,
            batch_size=int(self.config["vqvae_batch_size"]),
            shuffle=True,
            pin_memory=True,
        )

        best_loss = float("inf")
        best_collision_rate = float("inf")
        best_collision_epoch = 0
        verbose = int(self.config["vqvae_verbose"])
        num_epochs = int(self.config["vqvae_epoch"])
        save_method = str(self.config["vqvae_save_method"]).lower()

        self.log("[Tokenizer] Training Multi-Head VQ-VAE...")
        for epoch in tqdm(range(num_epochs), disable=not self.config["accelerator"].is_main_process):
            train_loss, train_recon_loss, train_quant_loss, total_unused = self._train_vqvae_epoch(
                vqvae_model,
                dataloader,
                optimizer,
            )

            if (epoch + 1) % verbose != 0:
                continue

            collision_rate = self._valid_collision(vqvae_model, dataloader)
            should_save = False
            if save_method == "loss":
                should_save = train_loss < best_loss
            elif save_method == "collision":
                should_save = collision_rate < best_collision_rate
            else:
                raise ValueError(f"Unsupported vqvae_save_method: {save_method}")

            if should_save:
                best_loss = train_loss
                best_collision_rate = collision_rate
                best_collision_epoch = epoch + 1
                torch.save(vqvae_model.state_dict(), model_path)

            self.log(
                "[Tokenizer] VQ-VAE epoch {} / {} | train_loss={:.6f} | recon={:.6f} | "
                "quant={:.6f} | unused_codebooks={:.2f} | collision={:.6f}".format(
                    epoch + 1,
                    num_epochs,
                    train_loss,
                    train_recon_loss,
                    train_quant_loss,
                    total_unused / max(len(dataloader), 1),
                    collision_rate,
                )
            )

        self.log(
            "[Tokenizer] Best VQ-VAE checkpoint at epoch {} with collision {:.6f} and loss {:.6f}".format(
                best_collision_epoch,
                best_collision_rate,
                best_loss,
            )
        )
        vqvae_model.load_state_dict(torch.load(model_path, map_location=self.config["device"], weights_only=False))
        return vqvae_model

    def _check_collision(self, semantic_ids: np.ndarray) -> bool:
        if semantic_ids.shape[0] == 0:
            return True
        unique_count = np.unique(semantic_ids, axis=0).shape[0]
        collision_rate = (semantic_ids.shape[0] - unique_count) / semantic_ids.shape[0]
        self.log(f"[Tokenizer] Collision rate: {collision_rate}")
        return unique_count == semantic_ids.shape[0]

    def _get_collision_item_groups(self, semantic_ids: np.ndarray) -> list[list[int]]:
        semantic_id_to_items = defaultdict(list)
        for index, semantic_id in enumerate(semantic_ids.tolist()):
            semantic_id_to_items[tuple(int(v) for v in semantic_id)].append(index)
        return [items for items in semantic_id_to_items.values() if len(items) > 1]

    def _generate_semantic_id(
        self,
        vqvae_model: MultiHeadVQVAE,
        sentence_embeddings: torch.Tensor,
        sem_ids_path: str,
    ) -> None:
        vqvae_model.eval()
        data = EmbDataset(sentence_embeddings.cpu())
        dataloader = DataLoader(
            data,
            num_workers=4,
            batch_size=int(self.config["vqvae_batch_size"]),
            shuffle=False,
            pin_memory=True,
        )

        all_indices = []
        for batch in tqdm(dataloader, disable=not self.config["accelerator"].is_main_process):
            batch = batch.to(self.config["device"])
            indices = vqvae_model.get_indices(batch, use_sk=False).view(-1, self.n_digit).cpu().numpy()
            all_indices.append(indices)
        all_indices = np.concatenate(all_indices, axis=0)

        use_sinkhorn_retry = (
            float(self.config["vqvae_sk_epsilon"]) > 0 and int(self.config["vqvae_sk_iters"]) > 0
        )
        if use_sinkhorn_retry:
            for _ in range(30):
                if self._check_collision(all_indices):
                    break
                collision_groups = self._get_collision_item_groups(all_indices)
                for collision_items in collision_groups:
                    batch = data[collision_items].to(self.config["device"])
                    indices = vqvae_model.get_indices(batch, use_sk=True).view(-1, self.n_digit).cpu().numpy()
                    all_indices[collision_items] = indices

        if all_indices.shape[0] != self.dataset.n_items - 1:
            raise ValueError(
                "Generated semantic IDs do not match item cardinality: "
                f"{all_indices.shape[0]} vs expected {self.dataset.n_items - 1}."
            )

        item2sem_ids = {}
        for item_offset, semantic_id in enumerate(all_indices.tolist(), start=1):
            item = self.id2item[item_offset]
            item2sem_ids[item] = [int(v) for v in semantic_id]

        self.log(f"[Tokenizer] Saving semantic IDs to {sem_ids_path}")
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids, f, ensure_ascii=False)

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict[str, tuple[int, ...]]:
        sem_id_offsets = [0]
        for digit in range(1, self.n_digit):
            sem_id_offsets.append(sem_id_offsets[-1] + self.codebook_sizes[digit - 1])

        item2tokens = {}
        for item, semantic_ids in item2sem_ids.items():
            tokens = [int(v) for v in semantic_ids]
            for digit in range(self.n_digit):
                tokens[digit] += sem_id_offsets[digit] + 1
            item2tokens[item] = tuple(tokens)
        return item2tokens

    def _load_item2tokens(self, sem_ids_path: str) -> dict[str, tuple[int, ...]]:
        with open(sem_ids_path, "r") as f:
            item2sem_ids = json.load(f)
        return self._sem_ids_to_tokens(item2sem_ids)

    def _init_tokenizer(self, dataset: AbstractDataset) -> dict[str, tuple[int, ...]]:
        sem_ids_path = self._semantic_id_path()
        sem_meta_path = self._semantic_meta_path()
        expected_meta = self._semantic_cache_metadata()

        if os.path.exists(sem_ids_path) and self._is_cache_metadata_compatible(sem_meta_path, expected_meta):
            self.log(f"[Tokenizer] Loaded cached semantic IDs from {sem_ids_path}")
            return self._load_item2tokens(sem_ids_path)

        sentence_embeddings = self._prepare_semantic_embeddings(dataset)
        training_item_mask = self._get_items_for_training(dataset)
        embeddings_for_training = torch.as_tensor(sentence_embeddings[training_item_mask], device=self.config["device"])
        sentence_embeddings_tensor = torch.as_tensor(sentence_embeddings, device=self.config["device"])

        model_path = os.path.join(self._model_cache_dir(), f"{self._semantic_cache_stem()}_vqvae.pth")
        vqvae_model = self._train_vqvae(embeddings_for_training, model_path)
        self._generate_semantic_id(vqvae_model, sentence_embeddings_tensor, sem_ids_path)
        self._write_json(sem_meta_path, expected_meta)
        return self._load_item2tokens(sem_ids_path)

    def _tokenize_items(self, item_seq: list[str]) -> tuple[list[int], list[int], list[int], int]:
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens

        pad_lens = self.max_history_sequence_len - seq_lens
        input_ids = [self.padding_token] * pad_lens + input_ids
        attention_mask = [0] * pad_lens + attention_mask
        labels = [self.item2id[item_seq[-1]]]
        return input_ids, attention_mask, labels, seq_lens

    def tokenize_function(self, example: dict, split: str) -> dict:
        max_item_seq_len = self.max_history_sequence_len
        item_seq = example["item_seq"][0]

        if split == "train":
            all_input_ids = []
            all_attention_mask = []
            all_labels = []
            all_seq_lens = []
            for end_idx in range(2, len(item_seq) + 1):
                cur_item_seq = item_seq[max(0, end_idx - max_item_seq_len - 1):end_idx]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_items(cur_item_seq)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)
            return {
                "input_ids": all_input_ids,
                "attention_mask": all_attention_mask,
                "labels": all_labels,
                "seq_lens": all_seq_lens,
            }

        input_ids, attention_mask, labels, seq_lens = self._tokenize_items(
            item_seq[-(max_item_seq_len + 1):]
        )
        return {
            "input_ids": [input_ids],
            "attention_mask": [attention_mask],
            "labels": [labels],
            "seq_lens": [seq_lens],
        }

    def tokenize_datasets(self, datasets: dict) -> dict:
        tokenized_datasets = {}
        cache_dir = self._tokenized_cache_dir()
        meta_path = self._tokenizer_meta_path()
        expected_meta = self._tokenizer_cache_metadata()

        if not os.path.exists(meta_path):
            self._write_json(meta_path, expected_meta)
        elif not self._is_cache_metadata_compatible(meta_path, expected_meta):
            raise ValueError(
                f"Incompatible cached tokenized dataset metadata at {meta_path}. "
                "Please remove the LLaDARec tokenized cache manually if you want to regenerate it."
            )

        for split in datasets:
            save_path = os.path.join(cache_dir, split)
            if os.path.exists(save_path):
                tokenized_datasets[split] = load_from_disk(save_path)
                self.log(f"[Tokenizer] Loaded cached LLaDARec tokenized dataset from {save_path}")
                continue

            tokenized_dataset = datasets[split].map(
                lambda t: self.tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=None,
                desc=f"Tokenizing {split} set",
            )
            tokenized_dataset.save_to_disk(save_path)
            tokenized_datasets[split] = tokenized_dataset
            self.log(f"[Tokenizer] Saved LLaDARec tokenized dataset to {save_path}")

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")
        return tokenized_datasets
