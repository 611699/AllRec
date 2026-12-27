import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from allrec.dataset import AbstractDataset
from .base_tokenizer import TIGER_Tokenizer


class LETTER_Tokenizer(TIGER_Tokenizer):
    """
    LETTER 语义 ID：**仅**使用论文/官方的 **Residual RQ-VAE**（重构 + CF 对齐 + diversity），不再使用 RQ-KMeans。

    缓存目录：``processed/LETTER/{mode}_len{L}/[提取器目录]/{modality}_rqvae_{n_codebook}_{码本大小}/``，
    内含 ``item_embeddings.npy``、``rqvae_best.pth``、``sem_ids.json``。若已有 ``sem_ids.json`` 则直接加载；
    否则在主进程训练 RQ-VAE 并推断离散码，其余进程 ``wait_for_everyone`` 后读取缓存。
    """

    def _letter_rqvae_cache_dir(self, dataset: AbstractDataset) -> str:
        modality = self.config["modality"]
        extractors = []
        if modality in {"text", "multimodal"}:
            extractors.append(self.config["text_feature_extractor"].replace("/", "-"))
        if modality in {"image", "multimodal"}:
            extractors.append(self.config["image_feature_extractor"].replace("/", "-"))
        sizes = self.config.get("letter_rqvae_num_emb_list")
        if sizes is None:
            sizes = [self.codebook_size] * int(self.config["n_codebook"])
        if len(sizes) != int(self.config["n_codebook"]):
            raise ValueError("letter_rqvae_num_emb_list 长度必须等于 n_codebook")
        size_tag = str(sizes[0]) if len(set(sizes)) == 1 else "-".join(map(str, sizes))
        if sizes and max(sizes) != self.codebook_size:
            size_tag += f"_vocab{self.codebook_size}"
        root = os.path.join(
            dataset.processed_dir,
            "LETTER",
            f"{self.config['tokenizer_datasets_mode']}_len{self.max_history_sequence_len}",
            *extractors,
            f"{modality}_rqvae_{self.config['n_codebook']}_{size_tag}",
        )
        os.makedirs(root, exist_ok=True)
        return root

    def _ordered_item_keys(self, num_rows: int):
        return [self.id2item[i + 1] for i in range(num_rows)]

    def _validate_semantic_width(self, item2sem_ids: dict):
        sample = next(iter(item2sem_ids.values()))
        if len(sample) != self.config["n_codebook"]:
            raise ValueError(
                f"语义码长度 {len(sample)} 与 config n_codebook={self.config['n_codebook']} 不一致；"
                f"请使 letter_rqvae_num_emb_list 长度为 n_codebook。"
            )

    def _apply_overflow_patch(self, item2sem_ids: dict) -> dict:
        import random

        limit = int(self.codebook_size)
        if any(max(item2sem_ids[item]) >= limit for item in item2sem_ids):
            overflow_items = [item for item in item2sem_ids if max(item2sem_ids[item]) >= limit]
            self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            self.log(
                f"item2sem_ids contains tokens >= {limit},超过的数量为{len(overflow_items)},占比为{len(overflow_items)/len(item2sem_ids):.4f}"
            )
            self.log(f"溢出处理: 将超过{limit}的token替换为0-{limit - 1}的随机数")
            for item in overflow_items:
                item2sem_ids[item] = tuple(
                    token if token < limit else random.randint(0, limit - 1)
                    for token in item2sem_ids[item]
                )
            self.log("溢出处理完成！")
            self.log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return item2sem_ids

    def _load_sem_ids_from_cache(self, sem_ids_path: str):
        with open(sem_ids_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        item2sem_ids = {k: tuple(v) for k, v in raw.items()}
        self._validate_semantic_width(item2sem_ids)
        item2sem_ids = self._apply_overflow_patch(item2sem_ids)
        self.log(f"[LETTER][RQ-VAE] Loaded semantic IDs from {sem_ids_path}")
        return self._sem_ids_to_tokens(item2sem_ids)

    def _build_all_embs_numpy(self, dataset: AbstractDataset, emb_dir: str) -> np.ndarray:
        if self.config["modality"] == "image":
            img_embs = self._encode_img_embs(dataset, emb_dir)
        elif self.config["modality"] == "text":
            text_embs = self._encode_text_embs(dataset, emb_dir)
        elif self.config["modality"] == "multimodal":
            img_embs = self._encode_img_embs(dataset, emb_dir)
            text_embs = self._encode_text_embs(dataset, emb_dir)
        elif self.config["modality"] == "collaborative":
            item_collaborative_embs = self._read_sasrec_plus_embeddings(emb_dir)
            item_collaborative_embs = item_collaborative_embs[1:]
            item_collaborative_embs = item_collaborative_embs / (
                np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True) + 1e-12
            )
        else:
            raise ValueError(f"Invalid modality: {self.config['modality']}")

        if self.config["use_pca"]:
            from sklearn.decomposition import PCA

            n_components = self.config["PCA_n_components"]
            pca_modality = self.config["modality"]
            if pca_modality == "text":
                pca = PCA(n_components=n_components, whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                all_embs = text_embs
            elif pca_modality == "image":
                pca = PCA(n_components=n_components, whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = img_embs
            elif pca_modality == "multimodal":
                pca = PCA(n_components=n_components // 2, whiten=True, random_state=2026)
                text_embs = pca.fit_transform(text_embs)
                text_embs = text_embs / (np.linalg.norm(text_embs, axis=1, keepdims=True) + 1e-12)
                self.log(f"[Tokenizer] PCA applied, text_embs shape:{text_embs.shape}")
                pca = PCA(n_components=n_components // 2, whiten=True, random_state=2026)
                img_embs = pca.fit_transform(img_embs)
                img_embs = img_embs / (np.linalg.norm(img_embs, axis=1, keepdims=True) + 1e-12)
                self.log(f"[Tokenizer] PCA applied, img_embs shape:{img_embs.shape}")
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
            elif pca_modality == "collaborative":
                pca = PCA(n_components=n_components, whiten=True, random_state=2026)
                item_collaborative_embs = pca.fit_transform(item_collaborative_embs)
                item_collaborative_embs = item_collaborative_embs / (
                    np.linalg.norm(item_collaborative_embs, axis=1, keepdims=True) + 1e-12
                )
                self.log(
                    f"[Tokenizer] PCA applied, item_collaborative_embs shape:{item_collaborative_embs.shape}"
                )
                all_embs = item_collaborative_embs
            else:
                raise ValueError(f"Invalid modality for PCA: {pca_modality}")
        else:
            if self.config["modality"] == "text":
                all_embs = text_embs
            elif self.config["modality"] == "image":
                all_embs = img_embs
            elif self.config["modality"] == "collaborative":
                all_embs = item_collaborative_embs
            elif self.config["modality"] == "multimodal":
                all_embs = np.concatenate([text_embs, img_embs], axis=1)
            else:
                raise ValueError(f"Invalid modality: {self.config['modality']}")

        return np.asarray(all_embs, dtype=np.float32)

    def _load_cf_for_rqvae(self, dataset: AbstractDataset) -> np.ndarray:
        from allrec.models.LETTER.rqvae.inference_semantic_ids import load_cf_embedding_matrix

        emb_dir = dataset.processed_dir
        path = self.config.get("letter_rqvae_cf_emb_path") or os.path.join(
            emb_dir, "SASRec_plus_item_collaborative_embs.json"
        )
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"LETTER RQ-VAE 需要协同嵌入文件: {path}（可先训练 SASRec_plus 导出，或配置 letter_rqvae_cf_emb_path）"
            )
        if not self.config.get("letter_rqvae_cf_emb_path"):
            return self._read_sasrec_plus_embeddings(emb_dir)
        return load_cf_embedding_matrix(path)

    def _letter_rqvae_training_args(self, *, ckpt_dir: str, data_path: str) -> SimpleNamespace:
        c = self.config
        nc = int(c["n_codebook"])
        nlist = c.get("letter_rqvae_num_emb_list")
        if nlist is None:
            nlist = [int(c["codebook_size"])] * nc
        elif len(nlist) != nc:
            raise ValueError("letter_rqvae_num_emb_list 长度必须等于 n_codebook")

        sk = c.get("letter_rqvae_sk_epsilons")
        if sk is None:
            sk = [0.0] * (nc - 1) + [0.003]
        elif len(sk) != nc:
            raise ValueError("letter_rqvae_sk_epsilons 长度必须等于 n_codebook")

        layers = c.get("letter_rqvae_layers")
        if layers is None:
            layers = [2048, 1024, 512, 256, 128, 64]

        e_dim = c.get("letter_rqvae_e_dim")
        if e_dim is None:
            e_dim = int(c["d_model"])

        epochs = int(c["letter_rqvae_epochs"])
        eval_step = int(c["letter_rqvae_eval_step"])
        eval_step = max(1, min(eval_step, epochs))

        return SimpleNamespace(
            lr=float(c["letter_rqvae_lr"]),
            epochs=epochs,
            batch_size=int(c["letter_rqvae_batch_size"]),
            num_workers=int(c["letter_rqvae_num_workers"]),
            eval_step=eval_step,
            learner=str(c["letter_rqvae_learner"]),
            data_path=data_path,
            weight_decay=float(c["letter_rqvae_weight_decay"]),
            dropout_prob=float(c["letter_rqvae_dropout_prob"]),
            bn=bool(c["letter_rqvae_bn"]),
            loss_type=str(c["letter_rqvae_loss_type"]),
            kmeans_init=bool(c["letter_rqvae_kmeans_init"]),
            kmeans_iters=int(c["letter_rqvae_kmeans_iters"]),
            sk_epsilons=list(sk),
            sk_iters=int(c["letter_rqvae_sk_iters"]),
            device=str(c.get("letter_rqvae_device") or c["device"]),
            num_emb_list=list(nlist),
            e_dim=int(e_dim),
            quant_loss_weight=float(c["letter_rqvae_quant_loss_weight"]),
            alpha=float(c["letter_rqvae_alpha"]),
            beta=float(c["letter_rqvae_beta"]),
            n_clusters=int(c["letter_rqvae_n_clusters"]),
            sample_strategy=str(c["letter_rqvae_sample_strategy"]),
            layers=list(layers),
            ckpt_dir=ckpt_dir,
            flat_ckpt_dir=True,
            best_collision_ckpt_name="rqvae_best.pth",
            early_stop_patience_evals=c.get("letter_rqvae_early_stop_patience_evals"),
        )

    def _init_tokenizer(self, dataset: AbstractDataset):
        if self.config["tokenizer_datasets_mode"] != "slide_window":
            raise ValueError("LETTER requires tokenizer_datasets_mode='slide_window'.")
        cache_dir = self._letter_rqvae_cache_dir(dataset)
        sem_ids_path = os.path.join(cache_dir, "sem_ids.json")
        emb_path = os.path.join(cache_dir, "item_embeddings.npy")
        ckpt_path = os.path.join(cache_dir, "rqvae_best.pth")
        emb_dir = dataset.processed_dir
        acc = self.config["accelerator"]

        acc.wait_for_everyone()
        if os.path.isfile(sem_ids_path):
            return self._load_sem_ids_from_cache(sem_ids_path)

        if acc.is_main_process:
            all_embs = self._build_all_embs_numpy(dataset, emb_dir)
            np.save(emb_path, all_embs)
            cf_emb = self._load_cf_for_rqvae(dataset)
            if cf_emb.shape[0] == all_embs.shape[0] + 1:
                cf_emb = cf_emb[1:]
            if cf_emb.shape[0] != all_embs.shape[0]:
                raise ValueError(
                    f"CF 嵌入行数 {cf_emb.shape[0]} 与 item 向量行数 {all_embs.shape[0]} 不一致。"
                )

            for old in glob.glob(os.path.join(cache_dir, "rqvae_best*.pth")):
                try:
                    os.remove(old)
                except OSError:
                    pass

            args_ns = self._letter_rqvae_training_args(ckpt_dir=cache_dir, data_path=emb_path)

            from allrec.models.LETTER.rqvae.embeddings_dataset import EmbDataset
            from allrec.models.LETTER.rqvae.rqvae import RQVAE
            from allrec.models.LETTER.rqvae.trainer_rqvae import LetterRQVAETrainer

            data_ds = EmbDataset(emb_path)
            loader = DataLoader(
                data_ds,
                num_workers=args_ns.num_workers,
                batch_size=args_ns.batch_size,
                shuffle=True,
                pin_memory=torch.cuda.is_available(),
            )

            model = RQVAE(
                in_dim=data_ds.dim,
                num_emb_list=args_ns.num_emb_list,
                e_dim=args_ns.e_dim,
                layers=args_ns.layers,
                dropout_prob=args_ns.dropout_prob,
                bn=args_ns.bn,
                loss_type=args_ns.loss_type,
                quant_loss_weight=args_ns.quant_loss_weight,
                kmeans_init=args_ns.kmeans_init,
                kmeans_iters=args_ns.kmeans_iters,
                sk_epsilons=args_ns.sk_epsilons,
                sk_iters=args_ns.sk_iters,
                beta=args_ns.beta,
                alpha=args_ns.alpha,
                n_clusters=args_ns.n_clusters,
                sample_strategy=args_ns.sample_strategy,
                cf_embedding=cf_emb,
            )
            self.log(f"[LETTER][RQ-VAE] Training in {cache_dir} ...")
            trainer = LetterRQVAETrainer(args_ns, model)
            trainer.fit(loader)

            if not os.path.isfile(ckpt_path):
                raise RuntimeError(f"RQ-VAE 训练结束但未找到 checkpoint: {ckpt_path}")

            from allrec.models.LETTER.rqvae.inference_semantic_ids import (
                infer_semantic_id_mapping_from_checkpoint,
            )

            item_keys = self._ordered_item_keys(all_embs.shape[0])
            infer_device = str(self.config.get("letter_rqvae_infer_device") or self.config["device"])
            batch_size = int(self.config.get("letter_rqvae_infer_batch_size", 64))
            n_clu = int(self.config["letter_rqvae_n_clusters"])

            item2sem_ids = infer_semantic_id_mapping_from_checkpoint(
                all_embs,
                ckpt_path,
                infer_device,
                item_keys,
                batch_size=batch_size,
                n_clusters=n_clu,
            )
            self._validate_semantic_width(item2sem_ids)
            serializable = {k: list(v) for k, v in item2sem_ids.items()}
            with open(sem_ids_path, "w", encoding="utf-8") as f:
                json.dump(serializable, f, indent=4, ensure_ascii=False)
            self.log(f"[LETTER][RQ-VAE] Wrote semantic IDs to {sem_ids_path}")

        acc.wait_for_everyone()
        if not os.path.isfile(sem_ids_path):
            raise RuntimeError(
                "LETTER sem_ids.json 未生成；请确认主进程 RQ-VAE 训练成功且分布式环境下各 rank 可见同一 cache 目录。"
            )
        return self._load_sem_ids_from_cache(sem_ids_path)
