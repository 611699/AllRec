from __future__ import annotations

import json
import os
import random
import copy
from dataclasses import dataclass
from logging import getLogger
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from allrec.dataset import AbstractDataset
from allrec.tokenizer import AbstractTokenizer
from allrec.models.MQL4GRec.rqvae import RQVAE


# 数值与 MACRec 共用同一编码；``fusionseqrec`` 不是独立 Id，训练中随机落成 4 或 5。
TASK2ID = {
    "seqrec": 0,
    "seqimage": 1,
    "item2image": 2,
    "image2item": 3,
    "seqimage2item": 4,
    "seqitem2image": 5,
}

# 与 MACRec ``_MACREC_SEQ_WINDOW_TASK_NAMES`` 对应（不含 fusion；fusion 单独一段逻辑）。
_MQL_SEQ_SLIDING_TASK_NAMES = frozenset({"seqrec", "seqimage", "seqimage2item", "seqitem2image"})
_MQL_FUSION_TASK_NAME = "fusionseqrec"
_MQL_ALIGN_TASK_NAMES = frozenset({"item2image", "image2item"})
# ``mql4grec_tasks`` 合法项：`TASK2ID` 六项 + （可选）官方单字段 fusion
_ALLOWED_MQL4GREC_TASK_KEYS = frozenset(TASK2ID) | {_MQL_FUSION_TASK_NAME}


@dataclass(frozen=True)
class _MqlTrainRef:
    kind: Literal["seq", "fus", "align"]
    history_ids: tuple[int, ...]
    target_id: int
    task_id: int  # meaningless for fus; keep 0


class MQL4GRecTrainDataset(Dataset):
    """
    构造顺序与 ``MACRecTrainDataset`` 对齐：

    1. 先按 ``mql4grec_tasks`` 里 **出现顺序** 过滤出滑窗任务 id 列表 ``seq_task_ids``；
    2. 每条滑窗 ``for task_id in seq_task_ids`` 追加样本（与 MACRec 内层循环一致）；
    3. 若配置含 ``fusionseqrec``，在该滑窗末尾再追加一条融合样本（官方 MQL 单字段，非 MACRec 默认）；
    4. 最后 ``for item_id in sorted(train_item_ids): for task_id in align_task_ids`` 追加对齐样本。
    """

    def __init__(self, hf_dataset: Any, tokenizer: "MQL4GRec_Tokenizer"):
        self.tokenizer = tokenizer
        self.refs: list[_MqlTrainRef] = []
        configured = list(tokenizer.config["mql4grec_tasks"])
        unk = [t for t in configured if t not in _ALLOWED_MQL4GREC_TASK_KEYS]
        if unk:
            raise ValueError(f"mql4grec_tasks 含未知条目 {unk}，允许取值为 {_ALLOWED_MQL4GREC_TASK_KEYS}")
        use_fusion = _MQL_FUSION_TASK_NAME in configured
        if use_fusion and (
            {"seqimage2item", "seqitem2image"} & set(configured)
        ):
            raise ValueError(
                "mql4grec_tasks 不可同时包含 fusionseqrec 与 seqimage2item / seqitem2image，"
                "否则同一条滑窗会被展开两次跨模序列（应与 config 注释约定一致）。"
            )
        seq_task_ids = [TASK2ID[t] for t in configured if t in _MQL_SEQ_SLIDING_TASK_NAMES]
        align_task_ids = [TASK2ID[t] for t in configured if t in _MQL_ALIGN_TASK_NAMES]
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
                    self.refs.append(_MqlTrainRef("seq", history, target, task_id))
                if use_fusion:
                    self.refs.append(_MqlTrainRef("fus", history, target, 0))
        for item_id in sorted(train_item_ids):
            for task_id in align_task_ids:
                self.refs.append(_MqlTrainRef("align", (), item_id, task_id))

    def __len__(self):
        return len(self.refs)

    def __getitem__(self, idx):
        ref = self.refs[idx]
        if ref.kind == "fus":
            # 与 MACRec 任务 Id 对齐：TEXT→IMAGE 用 seqitem2image；IMAGE→TEXT 用 seqimage2item。
            fusion_t2i = random.random() < 0.5
            fusion_task_id = (
                TASK2ID["seqitem2image"] if fusion_t2i else TASK2ID["seqimage2item"]
            )
            return self.tokenizer.encode_train_sample(ref.history_ids, ref.target_id, fusion_task_id)
        return self.tokenizer.encode_train_sample(ref.history_ids, ref.target_id, ref.task_id)


class MQL4GRecEvalDataset(Dataset):
    def __init__(self, hf_dataset: Any, tokenizer: "MQL4GRec_Tokenizer"):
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


class MQL4GRec_Tokenizer(AbstractTokenizer):
    def __init__(self, config: dict, dataset: AbstractDataset):
        super().__init__(config, dataset)
        self.logger = getLogger()
        self.item2id = dataset.item2id
        self.id2item = dataset.id_mapping["id2item"]
        self.pad_token = 0
        self.bos_token = 0
        self.ignored_label = -100
        sizes = config["mql4grec_rq_num_emb_list"]
        if len(sizes) != self.n_codebook:
            raise ValueError("mql4grec_rq_num_emb_list 长度必须等于 n_codebook")
        if len(set(sizes)) != 1:
            raise ValueError(
                "MQL4GRec 仅支持等宽码本，请将 mql4grec_rq_num_emb_list 中各层的码本大小设为相同值。"
                f"当前配置为 {sizes}。"
            )
        size_tag = str(sizes[0])
        if sizes[0] != self.codebook_size:
            size_tag += f"_vocab{self.codebook_size}"
        self.cache_dir = os.path.join(
            dataset.processed_dir,
            "MQL4GRec",
            f"{config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}",
            config["text_feature_extractor"].replace("/", "-"),
            config["image_feature_extractor"].replace("/", "-"),
            f"dual_rq_{self.n_codebook}_{size_tag}",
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
        # 与 ``TIGER_Tokenizer.compute_semantic_conflicts_and_utilization`` 同口径：双模分开统计。
        text_sem = self.item_id2text_tokens[1:].detach().cpu().numpy()
        image_sem = self.item_id2image_tokens[1:].detach().cpu().numpy()
        self.compute_semantic_conflicts_and_utilization(text_sem, "text")
        self.compute_semantic_conflicts_and_utilization(image_sem, "image")

    @property
    def n_codebook(self):
        return int(self.config["n_codebook"])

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
            "train": MQL4GRecTrainDataset(datasets["train"], self),
            "val": MQL4GRecEvalDataset(datasets["val"], self),
            "test": MQL4GRecEvalDataset(datasets["test"], self),
        }

    def encode_train_sample(
        self,
        history_ids: tuple[int, ...],
        target_id: int,
        task_id: int,
    ) -> dict[str, torch.Tensor]:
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
            raise ValueError(f"Unknown MQL4GRec task id: {task_id}")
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

    def _task_id_token(self, task_id: int) -> torch.Tensor:
        return torch.tensor([self.task_token_start + int(task_id)], dtype=torch.long)

    def _pad_encoder_tokens(self, tokens: torch.Tensor, task_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.to(torch.long)
        tokens = torch.cat([self._task_id_token(task_id), tokens], dim=0)
        max_len = self.max_encoder_token_len
        if tokens.numel() > max_len:
            task_token = self._task_id_token(task_id)
            history_capacity = max_len - 1
            tokens = torch.cat([task_token, tokens[1:][-history_capacity:]], dim=0)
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
            self.log(f"[MQL4GRec] Loaded cached semantic IDs from {self.cache_dir}")
            return self._shift_codes_to_tokens(text_codes, "text"), self._shift_codes_to_tokens(image_codes, "image")

        emb_dir = dataset.processed_dir
        text_embs = self._encode_text_embs(dataset, emb_dir)
        image_embs = self._encode_img_embs(dataset, emb_dir)
        text_codes, image_codes = self._train_dual_rqvae_and_emit_codes(text_embs, image_embs)
        with open(text_sem_path, "w") as f:
            json.dump(text_codes, f, indent=4, ensure_ascii=False)
        with open(image_sem_path, "w") as f:
            json.dump(image_codes, f, indent=4, ensure_ascii=False)
        self.log(f"[MQL4GRec] Saved semantic IDs to {self.cache_dir}")
        return self._shift_codes_to_tokens(text_codes, "text"), self._shift_codes_to_tokens(image_codes, "image")

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    def _l2_normalize_for_rq_training(self, embs: np.ndarray, modality: str) -> np.ndarray:
        """RQ-VAE（含 KMeans warmup）前对整块表征矩阵按行 L2；文本与图像各自在进入训练前调用。"""
        x = self._normalize(np.asarray(embs, dtype=np.float32))
        self.log(
            f"[MQL4GRec] {modality}: embeddings row-wise L2 normalized for RQ-VAE, "
            f"shape={tuple(x.shape)}"
        )
        return x

    def _make_rqvae(self, in_dim: int) -> RQVAE:
        num_emb = list(self.config["mql4grec_rq_num_emb_list"])
        sk_eps = list(self.config["mql4grec_rq_sk_epsilons"])
        if len(num_emb) != self.n_codebook or len(sk_eps) != self.n_codebook:
            raise ValueError(
                "mql4grec_rq_num_emb_list and mql4grec_rq_sk_epsilons length must equal n_codebook"
            )
        return RQVAE(
            in_dim=in_dim,
            num_emb_list=num_emb,
            e_dim=int(self.config["mql4grec_rq_e_dim"]),
            layers=list(self.config["mql4grec_rq_layers"]),
            dropout_prob=float(self.config["mql4grec_rq_dropout_prob"]),
            bn=bool(self.config["mql4grec_rq_bn"]),
            loss_type=self.config["mql4grec_rq_loss_type"],
            quant_loss_weight=float(self.config["mql4grec_rq_quant_loss_weight"]),
            kmeans_init=bool(self.config["mql4grec_rq_kmeans_init"]),
            kmeans_iters=int(self.config["mql4grec_rq_kmeans_iters"]),
            sk_epsilons=sk_eps,
            sk_iters=int(self.config["mql4grec_rq_sk_iters"]),
            use_linear=int(self.config["mql4grec_rq_use_linear"]),
        )

    def _collision_rate_numpy(self, codes: np.ndarray) -> float:
        return 1.0 - (len({tuple(row.tolist()) for row in codes}) / max(1, codes.shape[0]))

    def compute_semantic_conflicts_and_utilization(
        self,
        semantic_ids: np.ndarray,
        modality: Literal["text", "image"],
    ) -> tuple[float, dict]:
        """
        移植自 ``TIGER_Tokenizer.compute_semantic_conflicts_and_utilization``：
        冲突率（整行码字重复）与各层码本利用率 / token 频次。
        ``semantic_ids`` 须为 `_shift_codes_to_tokens` 后的词表整数 id，形状 ``(n_items, n_codebook)``。
        文本模态 digit 偏移 0；图像模态偏移 ``n_codebook``（参见 ``_shift_codes_to_tokens``）。
        """

        digit_offset = 0 if modality == "text" else self.n_codebook
        n_items, num_digits = semantic_ids.shape
        if num_digits != self.n_codebook:
            raise ValueError(
                f"semantic_ids last dim {num_digits} != n_codebook {self.n_codebook}"
            )
        uniq = np.unique(semantic_ids.astype(np.int64, copy=False), axis=0)
        conflict_rate = 1.0 - (len(uniq) / max(1, n_items))
        self.log(f"[MQL4GRec] {modality} semantic ID conflict rate: {conflict_rate:.4f}")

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
                f"[MQL4GRec] {modality} codebook {digit} utilization: "
                f"{codebook_utilization[digit]['utilization']:.4f}"
            )
            sorted_usage = sorted(
                enumerate(codebook_utilization[digit]["token_usage"]),
                key=lambda x: x[1],
                reverse=True,
            )
            self.log(f"[MQL4GRec] {modality} top 10 tokens in codebook {digit}:")
            for tid, usage in sorted_usage[:10]:
                self.log(f"[MQL4GRec]   token_id {tid}: {usage:.4f}")

        return conflict_rate, codebook_utilization

    @torch.no_grad()
    def _collect_codes_distances_single(self, model: RQVAE, embs: np.ndarray):
        device = self.config["device"]
        model.eval()
        ds = TensorDataset(torch.from_numpy(embs).float())
        loader = DataLoader(
            ds,
            batch_size=int(self.config["mql4grec_rqvae_batch_size"]),
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        codes_list = []
        dist_buckets: list[list[np.ndarray]] = [[] for _ in range(self.n_codebook)]
        for (x,) in loader:
            x = x.to(device)
            indices, distances = model.get_indices(x, use_sk=False)
            codes_list.append(indices.cpu().numpy())
            for level in range(self.n_codebook):
                dist_buckets[level].append(distances[:, level, :].cpu().numpy())
        codes = np.concatenate(codes_list, axis=0)
        dist_concat = [np.concatenate(parts, axis=0) for parts in dist_buckets]
        return codes, dist_concat

    def _train_one_rqvae(self, modality: str, embs: np.ndarray) -> RQVAE:
        device = self.config["device"]
        ckpt_path = os.path.join(self.cache_dir, f"{modality}_rqvae_best.pth")
        model = self._make_rqvae(embs.shape[1])
        model.to(device)
        if bool(self.config.get("mql4grec_rq_kmeans_init", True)):
            warm_n = self.config.get("mql4grec_rq_kmeans_max_fit_samples", None)
            model.warmup_kmeans_codebooks_from_embs(
                embs,
                device=device,
                encoder_batch_size=int(self.config["mql4grec_rqvae_batch_size"]),
                max_fit_samples=warm_n,
            )
            self.log(
                f"[MQL4GRec] {modality} RQ-VAE: kmeans warmup on encoder latents done "
                f"(max_fit_samples={warm_n if warm_n is not None else 'full'})"
            )
        ds = TensorDataset(torch.from_numpy(embs).float())
        loader = DataLoader(
            ds,
            batch_size=int(self.config["mql4grec_rqvae_batch_size"]),
            shuffle=True,
            num_workers=0,
            pin_memory=False,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(self.config["mql4grec_rqvae_lr"]),
            weight_decay=float(self.config["mql4grec_rqvae_weight_decay"]),
        )
        best_collision = float("inf")
        best_epoch = -1
        stale_epochs = 0
        epochs = int(self.config["mql4grec_rqvae_epochs"])
        eval_step = max(1, int(self.config["mql4grec_rqvae_eval_step"]))
        patience = self.config.get("mql4grec_rqvae_patience")
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for (x,) in tqdm(
                loader,
                desc=f"[MQL4GRec] {modality} RQ-VAE {epoch + 1}",
                disable=not self.config["accelerator"].is_main_process,
            ):
                x = x.to(device)
                optimizer.zero_grad()
                out, rq_loss, _ = model(x, use_sk=True)
                loss, _ = model.compute_loss(out, rq_loss, xs=x)
                if torch.isnan(loss):
                    raise ValueError(f"[MQL4GRec] {modality} RQ-VAE training loss is NaN")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu())

            if (epoch + 1) % eval_step == 0:
                codes_full, distances_full = self._collect_codes_distances_single(model, embs)
                coll = self._collision_rate_numpy(codes_full)
                self.log(
                    f"[MQL4GRec] {modality} epoch {epoch + 1}: loss={total_loss:.4f}, "
                    f"semantic_tuple_collision(pre_resolve)={coll:.6f}"
                )
                if coll < best_collision:
                    best_collision = coll
                    best_epoch = epoch + 1
                    stale_epochs = 0
                    torch.save({"epoch": best_epoch, "state_dict": model.state_dict()}, ckpt_path)
                    self.log(f"[MQL4GRec] Saved best {modality} RQ-VAE to {ckpt_path}")
                else:
                    stale_epochs += eval_step
                    if patience is not None and stale_epochs >= int(patience):
                        break

        if not os.path.exists(ckpt_path):
            torch.save({"epoch": epochs, "state_dict": model.state_dict()}, ckpt_path)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["state_dict"])
        return model

    def _train_dual_rqvae_and_emit_codes(self, text_embs: np.ndarray, image_embs: np.ndarray):
        """
        「论文级」双流残差 RQ：文本与视觉表征 **分别**训练两个 RQVAE，
        MACRec/MQL4-GRec-plus 则用 CrossRQ 联合建模；除此以外与 MACRec 适配结构一致。

        在进入训练 / KMeans warmup / 离线量化取码路径前对两模态表征各做一次行方向 L2
        （含从磁盘读出的 embedding cache，亦为原始量级）。
        """

        text_embs = self._l2_normalize_for_rq_training(np.asarray(text_embs), "text")
        image_embs = self._l2_normalize_for_rq_training(np.asarray(image_embs), "image")

        text_model = self._train_one_rqvae("text", text_embs)
        image_model = self._train_one_rqvae("image", image_embs)
        text_codes, text_distances = self._collect_codes_distances_single(text_model, text_embs)
        image_codes, image_distances = self._collect_codes_distances_single(image_model, image_embs)
        text_codes = self._resolve_collisions(text_codes, text_distances)
        image_codes = self._resolve_collisions(image_codes, image_distances)
        text_item2codes = {}
        image_item2codes = {}
        for i in range(text_codes.shape[0]):
            raw_item = self.id2item[i + 1]
            text_item2codes[raw_item] = [int(x) for x in text_codes[i].tolist()]
            image_item2codes[raw_item] = [int(x) for x in image_codes[i].tolist()]
        return text_item2codes, image_item2codes

    def _resolve_collisions(self, codes: np.ndarray, distances: list[np.ndarray]) -> np.ndarray:
        """
        Port of ``MQL4GRec/index/generate_indices_distance.py`` collision resolution.

        Survivor ordering: ascending ``item_min_dis[item][deepest_vq_layer]``.
        Alternate codes from ``np.argsort(distances, axis=K)``.
        Outer ``tt`` terminates at collision-free or ``tt == 2`` (same loop structure).
        Adapted tensors: ``codes`` (N, L), ``distances[lev]`` (N, K).
        """

        codes = codes.astype(np.int64, copy=True)
        n_samples, num_levels = codes.shape

        stacked = np.stack(distances, axis=1)
        sort_distances_index = np.argsort(stacked, axis=2)

        item_min_dis: dict[int, list[float]] = {}
        for item in range(n_samples):
            item_min_dis[item] = [
                float(np.min(distances[lev][item])) for lev in range(num_levels)
            ]

        all_indices_str = [str(list(codes[i])) for i in range(n_samples)]
        indices_str_set = set(all_indices_str)

        deepest = num_levels - 1
        first_level_codebook_width = stacked.shape[2]
        max_num = min(first_level_codebook_width, self.codebook_size)

        tt = 0
        while True:
            unique = len(set(all_indices_str))
            if unique == len(all_indices_str) or tt == 2:
                break

            groups: dict[str, list[int]] = {}
            for idx, s in enumerate(all_indices_str):
                groups.setdefault(s, []).append(idx)
            collision_item_groups = [g for g in groups.values() if len(g) > 1]

            for collision_items in collision_item_groups:
                min_distances = [item_min_dis[item][deepest] for item in collision_items]
                min_index = np.argsort(np.asarray(min_distances))

                for i_rank, m_index in enumerate(min_index):
                    if i_rank == 0:
                        continue
                    item_id = collision_items[int(m_index)]
                    ori_code = copy.deepcopy(list(codes[item_id]))

                    num = i_rank
                    while str(ori_code) in indices_str_set and num < max_num:
                        ori_code[deepest] = int(sort_distances_index[item_id, deepest, num])
                        num += 1

                    if deepest > 0:
                        for prev_alt in range(1, max_num):
                            if str(ori_code) in indices_str_set:
                                ori_code = copy.deepcopy(list(codes[item_id]))
                                ori_code[deepest - 1] = int(sort_distances_index[item_id, deepest - 1, prev_alt])

                            num = 0
                            while str(ori_code) in indices_str_set and num < max_num:
                                ori_code[deepest] = int(sort_distances_index[item_id, deepest, num])
                                num += 1

                            if str(ori_code) not in indices_str_set:
                                break

                    codes[item_id] = np.asarray(ori_code, dtype=np.int64)
                    all_indices_str[item_id] = str(ori_code)
                    indices_str_set.add(str(ori_code))

            tt += 1

        collision_rate_final = self._collision_rate_numpy(codes)
        if collision_rate_final > 0:
            self.log(
                f"[MQL4GRec] Warning: unresolved semantic ID collision rate {collision_rate_final:.6f}",
                level="warning",
            )
        return codes

    def _exists_prefix_with_cache(self, sem_id_prefix: torch.Tensor, prefix_cache: torch.Tensor) -> torch.Tensor:
        import math

        batch_size = 256
        out = torch.zeros(*sem_id_prefix.shape[:-1], dtype=torch.bool, device=sem_id_prefix.device)
        for i in range(math.ceil(sem_id_prefix.shape[0] / batch_size)):
            prefixes = sem_id_prefix[i * batch_size : min((i + 1) * batch_size, sem_id_prefix.shape[0])]
            matches = (prefixes.unsqueeze(-2) == prefix_cache[:, : prefixes.shape[-1]].unsqueeze(0)).all(dim=-1).any(dim=-1)
            out[i * batch_size : min((i + 1) * batch_size, sem_id_prefix.shape[0])] = matches
        return out

    @torch.no_grad()
    def exists_prefix_text(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        return self._exists_prefix_with_cache(sem_id_prefix, self.pt_text_tokens)

    @torch.no_grad()
    def exists_prefix_image(self, sem_id_prefix: torch.Tensor) -> torch.Tensor:
        return self._exists_prefix_with_cache(sem_id_prefix, self.pt_image_tokens)
