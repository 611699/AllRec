from __future__ import annotations

import json
import os
from dataclasses import dataclass
from logging import getLogger
from typing import Any, Literal

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.MACRec.cross_rqvae import CrossRQVAE


TASK2ID = {
    "seqrec": 0,
    "seqimage": 1,
    "item2image": 2,
    "image2item": 3,
    "seqimage2item": 4,
    "seqitem2image": 5,
}

# Slid-window tasks vs item-level alignment (one sample per train-seen item per direction).
_MACREC_SEQ_WINDOW_TASK_NAMES = frozenset({"seqrec", "seqimage", "seqimage2item", "seqitem2image"})
_MACREC_ALIGN_TASK_NAMES = frozenset({"item2image", "image2item"})
_MACREC_PREFIX_TASK_NAMES = frozenset({"item2image", "image2item", "seqimage2item", "seqitem2image"})


@dataclass(frozen=True)
class _MacRecSample:
    history_ids: tuple[int, ...]
    target_id: int
    task_id: int


class MACRecTrainDataset(Dataset):
    def __init__(self, hf_dataset: Any, tokenizer: "MACRec_Tokenizer"):
        self.tokenizer = tokenizer
        self.samples: list[_MacRecSample] = []
        configured = list(tokenizer.config["macrec_tasks"])
        seq_task_ids = [TASK2ID[t] for t in configured if t in _MACREC_SEQ_WINDOW_TASK_NAMES]
        align_task_ids = [TASK2ID[t] for t in configured if t in _MACREC_ALIGN_TASK_NAMES]
        max_len = int(tokenizer.config["max_item_seq_len"])
        train_item_ids: set[int] = set()
        for item_seq in hf_dataset["item_seq"]:
            for item in item_seq:
                iid = int(tokenizer.item2id[item])
                if iid > 0:
                    train_item_ids.add(iid)
        for item_seq in hf_dataset["item_seq"]:
            item_ids = [tokenizer.item2id[item] for item in item_seq]
            for i in range(1, len(item_ids)):
                history = tuple(item_ids[max(0, i - max_len):i])
                target = int(item_ids[i])
                for task_id in seq_task_ids:
                    self.samples.append(_MacRecSample(history, target, task_id))
        for item_id in sorted(train_item_ids):
            for task_id in align_task_ids:
                self.samples.append(_MacRecSample((), item_id, task_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return self.tokenizer.encode_train_sample(sample.history_ids, sample.target_id, sample.task_id)


class MACRecEvalDataset(Dataset):
    def __init__(self, hf_dataset: Any, tokenizer: "MACRec_Tokenizer"):
        self.tokenizer = tokenizer
        self.samples: list[tuple[tuple[int, ...], int]] = []
        max_len = int(tokenizer.config["max_item_seq_len"])
        for item_seq in hf_dataset["item_seq"]:
            item_ids = [tokenizer.item2id[item] for item in item_seq]
            history = tuple(item_ids[max(0, len(item_ids) - 1 - max_len):len(item_ids) - 1])
            target = int(item_ids[-1])
            self.samples.append((history, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        history, target = self.samples[idx]
        return self.tokenizer.encode_eval_sample(history, target)


class MACRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.logger = getLogger()
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.pad_token = 0
        self.bos_token = 0
        self.ignored_label = -100
        self.cache_dir = os.path.join(
            dataset.processed_dir,
            "MACRec",
            f"{config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}",
            config["text_feature_extractor"].replace("/", "-"),
            config["image_feature_extractor"].replace("/", "-"),
            f"text_image_{self.n_codebook}_{self.codebook_size}",
        )
        os.makedirs(self.cache_dir, exist_ok=True)
        self.text_item2tokens, self.image_item2tokens = self._init_tokenizer(dataset)
        self.item_id2text_tokens = self._map_item_tokens(self.text_item2tokens)
        self.item_id2image_tokens = self._map_item_tokens(self.image_item2tokens)
        self.pt_text_tokens = self.item_id2text_tokens[1:].to(self.config["device"])
        self.pt_image_tokens = self.item_id2image_tokens[1:].to(self.config["device"])
        self.text_token_tuple_to_item_id = self._token_tuple_map(self.item_id2text_tokens)
        self.image_token_tuple_to_item_id = self._token_tuple_map(self.item_id2image_tokens)
        self.collate_fn = {"train": None, "val": None, "test": None}
        self.compute_semantic_conflicts_and_utilization(
            self.item_id2text_tokens[1:].detach().cpu().numpy(), "text"
        )
        self.compute_semantic_conflicts_and_utilization(
            self.item_id2image_tokens[1:].detach().cpu().numpy(), "image"
        )

    @property
    def n_codebook(self):
        return int(self.config["n_codebook"])

    @property
    def n_digit(self):
        return self.n_codebook

    @property
    def codebook_size(self):
        return int(self.config["codebook_size"])

    @property
    def max_history_sequence_len(self):
        return int(self.config["max_item_seq_len"])

    @property
    def max_encoder_token_len(self):
        return self.max_history_sequence_len * self.n_codebook + 1

    @property
    def eos_token(self):
        return 2 * self.n_codebook * self.codebook_size + 1

    @property
    def task_token_start(self):
        return self.eos_token + 1

    @property
    def vocab_size(self):
        return self.task_token_start + len(TASK2ID)

    def tokenize_datasets(self, datasets: dict) -> dict:
        return {
            "train": MACRecTrainDataset(datasets["train"], self),
            "val": MACRecEvalDataset(datasets["val"], self),
            "test": MACRecEvalDataset(datasets["test"], self),
        }

    def encode_train_sample(self, history_ids: tuple[int, ...], target_id: int, task_id: int) -> dict[str, torch.Tensor]:
        if task_id == TASK2ID["seqrec"]:
            input_tokens = self._history_tokens(history_ids, "text")
            target_tokens = self.item_id2text_tokens[target_id]
        elif task_id == TASK2ID["seqimage"]:
            input_tokens = self._history_tokens(history_ids, "image")
            target_tokens = self.item_id2image_tokens[target_id]
        elif task_id == TASK2ID["item2image"]:
            input_tokens = self.item_id2text_tokens[target_id]
            target_tokens = self.item_id2image_tokens[target_id]
        elif task_id == TASK2ID["image2item"]:
            input_tokens = self.item_id2image_tokens[target_id]
            target_tokens = self.item_id2text_tokens[target_id]
        elif task_id == TASK2ID["seqimage2item"]:
            input_tokens = self._history_tokens(history_ids, "image")
            target_tokens = self.item_id2text_tokens[target_id]
        elif task_id == TASK2ID["seqitem2image"]:
            input_tokens = self._history_tokens(history_ids, "text")
            target_tokens = self.item_id2image_tokens[target_id]
        else:
            raise ValueError(f"Unknown MACRec task id: {task_id}")
        input_ids, attention_mask = self._pad_encoder_tokens(input_tokens, task_id)
        decoder_labels = torch.cat(
            [target_tokens.to(torch.long), torch.tensor([self.eos_token], dtype=torch.long)]
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoder_labels": decoder_labels,
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }

    def encode_eval_sample(self, history_ids: tuple[int, ...], target_id: int) -> dict[str, torch.Tensor]:
        text_ids, text_mask = self._pad_encoder_tokens(self._history_tokens(history_ids, "text"), TASK2ID["seqrec"])
        image_ids, image_mask = self._pad_encoder_tokens(self._history_tokens(history_ids, "image"), TASK2ID["seqimage"])
        return {
            "input_ids": text_ids,
            "attention_mask": text_mask,
            "text_input_ids": text_ids,
            "text_attention_mask": text_mask,
            "image_input_ids": image_ids,
            "image_attention_mask": image_mask,
            "labels": torch.tensor([target_id], dtype=torch.long),
            "seq_lens": torch.tensor(len(history_ids), dtype=torch.long),
        }

    def _history_tokens(self, history_ids: tuple[int, ...], modality: str) -> torch.Tensor:
        token_table = self.item_id2text_tokens if modality == "text" else self.item_id2image_tokens
        if len(history_ids) == 0:
            return torch.empty(0, dtype=torch.long)
        ids = torch.tensor(history_ids, dtype=torch.long)
        return token_table[ids].reshape(-1)

    def _task_token(self, task_id: int) -> torch.Tensor:
        task_name = next(name for name, tid in TASK2ID.items() if tid == int(task_id))
        if task_name not in _MACREC_PREFIX_TASK_NAMES:
            return torch.empty(0, dtype=torch.long)
        return torch.tensor([self.task_token_start + int(task_id)], dtype=torch.long)

    def _pad_encoder_tokens(self, tokens: torch.Tensor, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.to(torch.long)
        prompt_tokens = self._task_token(task_id)
        max_len = self.max_encoder_token_len
        history_capacity = max_len - prompt_tokens.numel()
        semantic_tokens = tokens[-history_capacity:] if tokens.numel() > history_capacity else tokens
        tokens = torch.cat([prompt_tokens, semantic_tokens], dim=0) if prompt_tokens.numel() > 0 else semantic_tokens
        out = torch.zeros(max_len, dtype=torch.long)
        mask = torch.zeros(max_len, dtype=torch.long)
        out[:tokens.numel()] = tokens
        mask[:tokens.numel()] = 1
        return out, mask

    def _map_item_tokens(self, item2tokens: dict[str, tuple[int, ...]]) -> torch.Tensor:
        mapped = torch.zeros((self.dataset.n_items, self.n_codebook), dtype=torch.long)
        for raw_item, tokens in item2tokens.items():
            mapped[self.item2id[raw_item]] = torch.tensor(tokens, dtype=torch.long)
        return mapped

    @staticmethod
    def _token_tuple_map(item_id2tokens: torch.Tensor) -> dict[tuple[int, ...], int]:
        mapping = {}
        for item_id in range(1, item_id2tokens.size(0)):
            mapping[tuple(int(x) for x in item_id2tokens[item_id].tolist())] = item_id
        return mapping

    def _shift_codes_to_tokens(self, item2codes: dict[str, list[int] | tuple[int, ...]], modality: str) -> dict[str, tuple[int, ...]]:
        offset_digit = 0 if modality == "text" else self.n_codebook
        shifted = {}
        for item, codes in item2codes.items():
            tokens = []
            for digit, code in enumerate(codes):
                tokens.append((offset_digit + digit) * self.codebook_size + int(code) + 1)
            shifted[item] = tuple(tokens)
        return shifted

    def _init_tokenizer(self, dataset: AbstractDataset):
        text_sem_path = os.path.join(self.cache_dir, "text_sem_ids.json")
        image_sem_path = os.path.join(self.cache_dir, "image_sem_ids.json")
        if os.path.exists(text_sem_path) and os.path.exists(image_sem_path):
            with open(text_sem_path, "r") as f:
                text_codes = json.load(f)
            with open(image_sem_path, "r") as f:
                image_codes = json.load(f)
            self.log(f"[MACRec] Loaded cached semantic IDs from {self.cache_dir}")
            return self._shift_codes_to_tokens(text_codes, "text"), self._shift_codes_to_tokens(image_codes, "image")

        emb_dir = dataset.processed_dir
        text_embs = self._encode_text_embs(dataset, emb_dir)
        image_embs = self._encode_img_embs(dataset, emb_dir)
        text_codes, image_codes = self._train_rqvae_and_generate_codes(text_embs, image_embs)
        with open(text_sem_path, "w") as f:
            json.dump(text_codes, f, indent=4, ensure_ascii=False)
        with open(image_sem_path, "w") as f:
            json.dump(image_codes, f, indent=4, ensure_ascii=False)
        self.log(f"[MACRec] Saved semantic IDs to {self.cache_dir}")
        return self._shift_codes_to_tokens(text_codes, "text"), self._shift_codes_to_tokens(image_codes, "image")

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    def _l2_normalize_for_rq_training(self, embs: np.ndarray, modality: str) -> np.ndarray:
        """CrossRQ-VAE（warmup/training/class_info）前对每个模态整块矩阵按行 L2。"""
        x = self._normalize(np.asarray(embs, dtype=np.float32))
        self.log(
            f"[MACRec] {modality}: embeddings row-wise L2 normalized before RQ-VAE, "
            f"shape={tuple(x.shape)}"
        )
        return x

    def _build_class_info(self, embeddings: np.ndarray, name: str) -> dict[int, list[int]]:
        n_clusters = min(int(self.config["macrec_pseudo_k"]), embeddings.shape[0])
        labels_path = os.path.join(self.cache_dir, f"{name}_pseudo_k{n_clusters}.json")
        if os.path.exists(labels_path):
            with open(labels_path, "r") as f:
                labels = np.asarray(json.load(f), dtype=np.int64)
        else:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            with open(labels_path, "w") as f:
                json.dump(labels.tolist(), f, indent=2)
        class2items: dict[int, list[int]] = {}
        for item_idx, label in enumerate(labels):
            class2items.setdefault(int(label), []).append(int(item_idx))
        return {item_idx: class2items[int(label)] for item_idx, label in enumerate(labels)}

    def _build_rqvae(self, text_embs: np.ndarray, image_embs: np.ndarray, text_class_info, image_class_info) -> CrossRQVAE:
        return CrossRQVAE(
            text_in_dim=text_embs.shape[1],
            image_in_dim=image_embs.shape[1],
            num_emb_list=[self.codebook_size] * self.n_codebook,
            align_dim=int(self.config["macrec_rqvae_align_dim"]),
            e_dim=int(self.config["macrec_rqvae_e_dim"]),
            layers=list(self.config["macrec_rqvae_layers"]),
            dropout_prob=float(self.config["macrec_rqvae_dropout_prob"]),
            bn=bool(self.config["macrec_rqvae_bn"]),
            loss_type=self.config["macrec_rqvae_loss_type"],
            quant_loss_weight=float(self.config["macrec_rqvae_quant_loss_weight"]),
            kmeans_init=bool(self.config["macrec_rqvae_kmeans_init"]),
            kmeans_iters=int(self.config["macrec_rqvae_kmeans_iters"]),
            sk_epsilons=list(self.config["macrec_rqvae_sk_epsilons"]),
            sk_iters=int(self.config["macrec_rqvae_sk_iters"]),
            use_linear=int(self.config["macrec_rqvae_use_linear"]),
            begin_cross_layer=int(self.config["macrec_rqvae_begin_cross_layer"]),
            text_class_info=text_class_info,
            image_class_info=image_class_info,
            text_contrast_weight=float(self.config["macrec_text_contrast_weight"]),
            image_contrast_weight=float(self.config["macrec_image_contrast_weight"]),
            recon_contrast_weight=float(self.config["macrec_recon_contrast_weight"]),
            temperature=float(self.config["macrec_rqvae_temperature"]),
        )

    def _train_rqvae_and_generate_codes(self, text_embs: np.ndarray, image_embs: np.ndarray):
        text_embs = self._l2_normalize_for_rq_training(np.asarray(text_embs), "text")
        image_embs = self._l2_normalize_for_rq_training(np.asarray(image_embs), "image")

        text_ckpt_path = os.path.join(self.cache_dir, "best_text_collision_model.pth")
        image_ckpt_path = os.path.join(self.cache_dir, "best_image_collision_model.pth")

        text_class_info = self._build_class_info(text_embs, "text")
        image_class_info = self._build_class_info(image_embs, "image")
        model = self._build_rqvae(text_embs, image_embs, text_class_info, image_class_info)
        device = self.config["device"]
        model.to(device)
        if bool(self.config.get("macrec_rqvae_kmeans_init", True)):
            warm_n = self.config.get("macrec_rq_kmeans_max_fit_samples", None)
            model.warmup_kmeans_codebooks_from_embs(
                text_embs,
                image_embs,
                device=device,
                encoder_batch_size=int(self.config["macrec_rqvae_batch_size"]),
                max_fit_samples=warm_n,
            )
            self.log(
                "[MACRec] CrossRQ-VAE kmeans warmup on full align+encoder latents done "
                f"(max_fit_samples={warm_n if warm_n is not None else 'full'})"
            )
        data = TensorDataset(torch.from_numpy(text_embs).float(), torch.from_numpy(image_embs).float(), torch.arange(text_embs.shape[0]))
        loader = DataLoader(
            data,
            batch_size=int(self.config["macrec_rqvae_batch_size"]),
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.config["macrec_rqvae_lr"]),
            weight_decay=float(self.config["macrec_rqvae_weight_decay"]),
        )
        best_text_collision = float("inf")
        best_image_collision = float("inf")
        stale_epochs = 0
        epochs = int(self.config["macrec_rqvae_epochs"])
        eval_step = max(1, int(self.config["macrec_rqvae_eval_step"]))
        patience = self.config.get("macrec_rqvae_patience")
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for text_x, image_x, item_idx in tqdm(loader, desc=f"MACRec RQ-VAE {epoch + 1}", disable=not self.config["accelerator"].is_main_process):
                text_x = text_x.to(device)
                image_x = image_x.to(device)
                optimizer.zero_grad()
                out = model(text_x, image_x, item_index=item_idx.tolist(), use_sk=True)
                loss, _ = model.compute_loss(out[0], out[1], out[2], out[3], text_x, image_x, out[8])
                if torch.isnan(loss):
                    raise ValueError("MACRec RQ-VAE training loss is NaN")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu())
            if (epoch + 1) % eval_step == 0:
                text_collision, image_collision = self._rqvae_collision_rates(model, text_embs, image_embs)
                self.log(
                    f"[MACRec] RQ-VAE epoch {epoch + 1}: loss={total_loss:.4f}, "
                    f"text_semantic_tuple_collision(pre_resolve)={text_collision:.6f}, "
                    f"image_semantic_tuple_collision(pre_resolve)={image_collision:.6f}"
                )
                improved = False
                if text_collision < best_text_collision:
                    best_text_collision = text_collision
                    improved = True
                    torch.save({"epoch": epoch + 1, "state_dict": model.state_dict()}, text_ckpt_path)
                    self.log(f"[MACRec] Saved best text-collision checkpoint to {text_ckpt_path}")
                if image_collision < best_image_collision:
                    best_image_collision = image_collision
                    improved = True
                    torch.save({"epoch": epoch + 1, "state_dict": model.state_dict()}, image_ckpt_path)
                    self.log(f"[MACRec] Saved best image-collision checkpoint to {image_ckpt_path}")
                if improved:
                    stale_epochs = 0
                else:
                    stale_epochs += eval_step
                    if patience is not None and stale_epochs >= int(patience):
                        break
        if not os.path.exists(text_ckpt_path):
            torch.save({"epoch": epochs, "state_dict": model.state_dict()}, text_ckpt_path)
        if not os.path.exists(image_ckpt_path):
            torch.save({"epoch": epochs, "state_dict": model.state_dict()}, image_ckpt_path)

        text_state = torch.load(text_ckpt_path, map_location=device)
        model.load_state_dict(text_state["state_dict"])
        text_item2codes = self._generate_codes_from_rqvae(model, text_embs, image_embs, modality="text")

        image_state = torch.load(image_ckpt_path, map_location=device)
        model.load_state_dict(image_state["state_dict"])
        image_item2codes = self._generate_codes_from_rqvae(model, text_embs, image_embs, modality="image")
        return text_item2codes, image_item2codes

    @torch.no_grad()
    def _rqvae_collision_rates(self, model: CrossRQVAE, text_embs: np.ndarray, image_embs: np.ndarray) -> tuple[float, float]:
        text_codes, image_codes, _, _ = self._collect_indices_and_distances(model, text_embs, image_embs)
        return self._collision_rate(text_codes), self._collision_rate(image_codes)

    @staticmethod
    def _collision_rate(codes: np.ndarray) -> float:
        return 1.0 - (len({tuple(row.tolist()) for row in codes}) / max(1, codes.shape[0]))

    def compute_semantic_conflicts_and_utilization(
        self, semantic_ids: np.ndarray, modality: Literal["text", "image"]
    ) -> tuple[float, dict]:
        """
        与 ``TIGER_Tokenizer`` / MQL4GRec 同口径：整行码字冲突率 + 每层码本利用率与前 10 token 频次。
        ``semantic_ids`` 须为 `_shift_codes_to_tokens` 后的整数 id。
        """

        digit_offset = 0 if modality == "text" else self.n_codebook
        n_items, num_digits = semantic_ids.shape
        if num_digits != self.n_codebook:
            raise ValueError(
                f"semantic_ids last dim {num_digits} != n_codebook {self.n_codebook}"
            )
        uniq = np.unique(semantic_ids.astype(np.int64, copy=False), axis=0)
        conflict_rate = 1.0 - (len(uniq) / max(1, n_items))
        self.log(f"[MACRec] {modality} semantic ID conflict rate: {conflict_rate:.4f}")

        codebook_utilization: dict = {}
        for digit in range(self.n_codebook):
            codebook_utilization[digit] = {}
            level_tokens = semantic_ids[:, digit]

            basis = np.int64((digit_offset + digit) * self.codebook_size + 1)
            token_usage = np.zeros(self.codebook_size, dtype=np.float64)
            for i in range(n_items):
                li = int(level_tokens[i]) - int(basis)
                if 0 <= li < self.codebook_size:
                    token_usage[li] += 1

            utilization = np.count_nonzero(token_usage) / self.codebook_size
            codebook_utilization[digit]["utilization"] = utilization
            codebook_utilization[digit]["token_usage"] = token_usage / max(1, n_items)

            self.log(
                f"[MACRec] {modality} codebook {digit} utilization: "
                f"{codebook_utilization[digit]['utilization']:.4f}"
            )
            sorted_usage = sorted(
                enumerate(codebook_utilization[digit]["token_usage"]),
                key=lambda x: x[1],
                reverse=True,
            )
            self.log(f"[MACRec] {modality} top 10 tokens in codebook {digit}:")
            for tid, usage in sorted_usage[:10]:
                self.log(f"[MACRec]   token_id {tid}: {usage:.4f}")

        return conflict_rate, codebook_utilization

    @torch.no_grad()
    def _collect_indices_and_distances(self, model: CrossRQVAE, text_embs: np.ndarray, image_embs: np.ndarray):
        device = self.config["device"]
        model.eval()
        data = TensorDataset(torch.from_numpy(text_embs).float(), torch.from_numpy(image_embs).float())
        loader = DataLoader(data, batch_size=int(self.config["macrec_rqvae_batch_size"]), shuffle=False, num_workers=0)
        text_codes, image_codes = [], []
        text_distances = [[] for _ in range(self.n_codebook)]
        image_distances = [[] for _ in range(self.n_codebook)]
        for text_x, image_x in loader:
            text_x = text_x.to(device)
            image_x = image_x.to(device)
            t_idx, i_idx, t_dist, i_dist = model.get_indices(text_x, image_x, use_sk=False)
            text_codes.append(t_idx.cpu().numpy())
            image_codes.append(i_idx.cpu().numpy())
            for level in range(self.n_codebook):
                text_distances[level].append(t_dist[:, level, :].cpu().numpy())
                image_distances[level].append(i_dist[:, level, :].cpu().numpy())
        text_distances = [np.concatenate(parts, axis=0) for parts in text_distances]
        image_distances = [np.concatenate(parts, axis=0) for parts in image_distances]
        return np.concatenate(text_codes, axis=0), np.concatenate(image_codes, axis=0), text_distances, image_distances

    def _generate_codes_from_rqvae(
        self,
        model: CrossRQVAE,
        text_embs: np.ndarray,
        image_embs: np.ndarray,
        modality: Literal["text", "image"],
    ):
        text_codes, image_codes, text_distances, image_distances = self._collect_indices_and_distances(model, text_embs, image_embs)
        if modality == "text":
            codes = text_codes
            distances = text_distances
        else:
            codes = image_codes
            distances = image_distances
        pre_collision = self._collision_rate(codes)
        self.log(
            f"[MACRec] full-catalog semantic tuple collision before resolve — {modality}={pre_collision:.6f}"
        )
        codes = self._resolve_collisions(codes, distances)
        post_collision = self._collision_rate(codes)
        self.log(
            f"[MACRec] full-catalog semantic tuple collision after resolve — {modality}={post_collision:.6f}"
        )
        item2codes = {}
        for i in range(codes.shape[0]):
            raw_item = self.id2item[i + 1]
            item2codes[raw_item] = [int(x) for x in codes[i].tolist()]
        return item2codes

    def _resolve_collisions(self, codes: np.ndarray, distances: list[np.ndarray]) -> np.ndarray:
        codes = codes.astype(np.int64, copy=True)
        distance_orders = [np.argsort(d, axis=1) for d in distances]
        item_min_dis = np.stack([d.min(axis=1) for d in distances], axis=1)
        all_code_str = [str(row.tolist()) for row in codes]
        code_set = set(all_code_str)
        max_num = self.codebook_size
        level = self.n_codebook - 1
        for _ in range(2):
            groups: dict[str, list[int]] = {}
            for item_idx, code_str in enumerate(all_code_str):
                groups.setdefault(code_str, []).append(item_idx)
            collision_groups = [items for items in groups.values() if len(items) > 1]
            if not collision_groups:
                break
            for group in collision_groups:
                rank_order = np.argsort(np.asarray([item_min_dis[item_idx, level] for item_idx in group]))
                for rank, group_pos in enumerate(rank_order):
                    if rank == 0:
                        continue
                    item_idx = group[int(group_pos)]
                    new_code = codes[item_idx].copy()
                    num = rank
                    while str(new_code.tolist()) in code_set and num < max_num:
                        new_code[level] = distance_orders[level][item_idx][num]
                        num += 1
                    if str(new_code.tolist()) in code_set and self.n_codebook > 1:
                        prev_level = self.n_codebook - 2
                        for prev_alt in range(1, max_num):
                            new_code = codes[item_idx].copy()
                            new_code[prev_level] = distance_orders[prev_level][item_idx][prev_alt]
                            num = 0
                            while str(new_code.tolist()) in code_set and num < max_num:
                                new_code[level] = distance_orders[level][item_idx][num]
                                num += 1
                            if str(new_code.tolist()) not in code_set:
                                break
                    codes[item_idx] = new_code
                    all_code_str[item_idx] = str(new_code.tolist())
                    code_set.add(all_code_str[item_idx])
        final_collision = self._collision_rate(codes)
        if final_collision > 0:
            self.log(f"[MACRec] Warning: unresolved semantic ID collision rate {final_collision:.6f}", level="warning")
        return codes

    def _exists_prefix_with_cache(self, sem_id_prefix: torch.Tensor, prefix_cache: torch.Tensor) -> torch.Tensor:
        batch_size = 256
        out = torch.zeros(*sem_id_prefix.shape[:-1], dtype=torch.bool, device=sem_id_prefix.device)
        import math

        for i in range(math.ceil(sem_id_prefix.shape[0] / batch_size)):
            prefixes = sem_id_prefix[i * batch_size:min((i + 1) * batch_size, sem_id_prefix.shape[0])]
            matches = (prefixes.unsqueeze(-2) == prefix_cache[:, :prefixes.shape[-1]].unsqueeze(0)).all(dim=-1).any(dim=-1)
            out[i * batch_size:min((i + 1) * batch_size, sem_id_prefix.shape[0])] = matches
        return out

    @torch.no_grad()
    def exists_prefix_text(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        return self._exists_prefix_with_cache(sem_id_prefix, self.pt_text_tokens)

    @torch.no_grad()
    def exists_prefix_image(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        return self._exists_prefix_with_cache(sem_id_prefix, self.pt_image_tokens)
