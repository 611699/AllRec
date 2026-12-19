import logging
import os
from time import time

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .embeddings_dataset import EmbDataset
from .rqvae_utils import ensure_dir, get_local_time, KMEANS_CONSTRAINED_INSTALL_HINT


class LetterRQVAETrainer(object):

    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.logger = logging.getLogger()

        self.lr = args.lr
        self.learner = args.learner
        self.weight_decay = args.weight_decay
        self.epochs = args.epochs
        self.eval_step = max(1, min(args.eval_step, self.epochs))
        self.device = torch.device(args.device)
        self.flat_ckpt = getattr(args, "flat_ckpt_dir", False)
        if self.flat_ckpt:
            self.ckpt_dir = args.ckpt_dir
            ensure_dir(self.ckpt_dir)
        else:
            saved_model_dir = "{}".format(get_local_time())
            self.ckpt_dir = os.path.join(args.ckpt_dir, saved_model_dir)
            ensure_dir(self.ckpt_dir)
        self.best_collision_ckpt = getattr(args, "best_collision_ckpt_name", "best_collision_model.pth")
        self.labels = {str(i): [] for i in range(len(model.rq.vq_layers))}
        self.best_loss = np.inf
        self.best_collision_rate = np.inf
        self.best_loss_ckpt = "best_loss_model.pth"
        self.optimizer = self._build_optimizer()
        self.model = self.model.to(self.device)
        self.trained_loss = {"total": [], "rqvae": [], "recon": [], "cf": []}
        self.valid_collision_rate = {"val": []}


    def _build_optimizer(self):

        params = self.model.parameters()
        learner =  self.learner
        learning_rate = self.lr
        weight_decay = self.weight_decay

        if learner.lower() == "adam":
            optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "sgd":
            optimizer = optim.SGD(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "adagrad":
            optimizer = optim.Adagrad(
                params, lr=learning_rate, weight_decay=weight_decay
            )
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(self.device)
        elif learner.lower() == "rmsprop":
            optimizer = optim.RMSprop(
                params, lr=learning_rate, weight_decay=weight_decay
            )
        elif learner.lower() == 'adamw':
            optimizer = optim.AdamW(
                params, lr=learning_rate, weight_decay=weight_decay
            )
        else:
            self.logger.warning(
                "Received unrecognized optimizer, set default Adam optimizer"
            )
            optimizer = optim.Adam(params, lr=learning_rate)
        return optimizer
    def _check_nan(self, loss):
        if torch.isnan(loss):
            raise ValueError("Training loss is nan")

    def constrained_km(self, data, n_clusters=10):
        """与官方 ``LETTER/RQ-VAE/trainer.py`` 一致：对码本权重矩阵做约束 KMeans，更新 pseudo-label。"""
        try:
            from k_means_constrained import KMeansConstrained
        except ImportError as exc:
            raise ImportError(KMEANS_CONSTRAINED_INSTALL_HINT) from exc

        x = np.asarray(data)
        size_min = min(len(x) // (n_clusters * 2), 10)
        clf = KMeansConstrained(
            n_clusters=n_clusters,
            size_min=size_min,
            size_max=n_clusters * 6,
            init="random",
            max_iter=10,
            n_init=10,
            random_state=2026,
            n_jobs=1,
            verbose=False,
        )
        clf.fit(x)
        t_centers = torch.from_numpy(np.asarray(clf.cluster_centers_, dtype=np.float32))
        t_labels = np.asarray(clf.labels_).tolist()
        return t_centers, t_labels

    def _refresh_labels_from_embeddings(self) -> None:
        embs = [
            layer.embedding.weight.cpu().detach().numpy()
            for layer in self.model.rq.vq_layers
        ]
        nc = int(getattr(self.args, "n_clusters", 10))
        for idx, emb in enumerate(embs):
            _, labels = self.constrained_km(emb, n_clusters=nc)
            self.labels[str(idx)] = labels

    def vq_init(self):
        """与官方一致：``batch_size=len(dataset)`` 的全量 batch 初始化码本。"""
        self.model.eval()
        original_data = EmbDataset(self.args.data_path)
        init_loader = DataLoader(
            original_data,
            num_workers=self.args.num_workers,
            batch_size=len(original_data),
            shuffle=True,
            pin_memory=True,
        )
        iter_data = tqdm(
            init_loader,
            total=len(init_loader),
            ncols=100,
            desc="LETTER RQ-VAE Initialization of vq",
        )
        for _batch_idx, data in enumerate(iter_data):
            data, _emb_idx = data[0], data[1]
            data = data.to(self.device)
            self.model.vq_initialization(data)

    def _train_epoch(self, train_data, epoch_idx):

        self.model.train()

        total_loss = 0
        total_recon_loss = 0
        total_cf_loss = 0
        total_quant_loss = 0
        n_batches = max(1, len(train_data))
        iter_data = tqdm(
                    train_data,
                    total=len(train_data),
                    ncols=100,
                    desc=f"LETTER RQ-VAE Train epoch {epoch_idx}",
                    )
        self._refresh_labels_from_embeddings()

        for batch_idx, data in enumerate(iter_data):
            data, emb_idx = data[0], data[1]
            data = data.to(self.device)
            self.optimizer.zero_grad()
            out, rq_loss, indices, dense_out = self.model(data, self.labels)

            loss, cf_loss, loss_recon, quant_loss = self.model.compute_loss(out, rq_loss, emb_idx, dense_out, xs=data)
            self._check_nan(loss)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            total_recon_loss += loss_recon.item()
            total_cf_loss += (cf_loss.item() if cf_loss != 0 else cf_loss)
            total_quant_loss += quant_loss.item()

        return (
            total_loss / n_batches,
            total_recon_loss / n_batches,
            total_cf_loss / n_batches,
            total_quant_loss / n_batches,
        )

    @staticmethod
    def _collision_rate_from_indices(indices: np.ndarray) -> float:
        """整行语义码字重复占比，与 TIGER compute_semantic_conflicts 定义一致：1 - uniq_rows / N。"""
        n = int(indices.shape[0])
        if n <= 0:
            return 0.0
        uniq = np.unique(indices.astype(np.int64, copy=False), axis=0)
        return float(1.0 - (uniq.shape[0] / n))

    @torch.no_grad()
    def _infer_all_indices(self, loader) -> np.ndarray:
        """全表推断离散码，形状 (N, n_rq_layers)。"""
        self.model.eval()
        self._refresh_labels_from_embeddings()
        parts: list[np.ndarray] = []
        iter_data = tqdm(
            loader,
            total=len(loader),
            ncols=100,
            desc="LETTER RQ-VAE infer indices",
        )
        for _batch_idx, batch in enumerate(iter_data):
            data, _emb_idx = batch[0], batch[1]
            data = data.to(self.device)
            indices = self.model.get_indices(data, self.labels)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            parts.append(indices)
        if not parts:
            return np.zeros((0, len(self.model.rq.vq_layers)), dtype=np.int64)
        return np.concatenate(parts, axis=0)

    def _log_semantic_statistics(self, indices: np.ndarray) -> None:
        """训练结束后打印一次：冲突率 + 各码本利用率 + codeword Top10（风格对齐 TIGER tokenizer）。"""
        n_items, n_digits = indices.shape
        if n_items <= 0:
            self.logger.info("[LETTER RQ-VAE] semantic stats skipped (empty index tensor)")
            return
        cr = self._collision_rate_from_indices(indices)
        self.logger.info("[LETTER RQ-VAE] Semantic ID conflict rate: %.4f", cr)

        num_list = list(self.args.num_emb_list)
        for digit in range(n_digits):
            k = int(num_list[digit]) if digit < len(num_list) else int(num_list[0])
            level_tokens = indices[:, digit].astype(np.int64, copy=False)
            util = float(np.unique(level_tokens).size / max(1, k))
            self.logger.info("[LETTER RQ-VAE] Codebook %d utilization (/%d): %.4f", digit, k, util)
            clip = np.clip(level_tokens, 0, k - 1)
            counts = np.bincount(clip, minlength=k).astype(np.float64)
            token_usage = counts / max(1, n_items)
            top10 = sorted(enumerate(token_usage), key=lambda x: x[1], reverse=True)[:10]
            self.logger.info("[LETTER RQ-VAE] Top 10 most used codewords in codebook %d:", digit)
            for tid, usage in top10:
                self.logger.info("[LETTER RQ-VAE]   codeword %d: %.4f", int(tid), float(usage))

    @torch.no_grad()
    def _valid_epoch(self, valid_data) -> float:
        indices = self._infer_all_indices(valid_data)
        return self._collision_rate_from_indices(indices)

    def _save_checkpoint(self, epoch, collision_rate=1, ckpt_file=None):

        ckpt_path = os.path.join(self.ckpt_dir,ckpt_file) if ckpt_file \
            else os.path.join(self.ckpt_dir, 'epoch_%d_collision_%.4f_model.pth' % (epoch, collision_rate))
        state = {
            "args": self.args,
            "epoch": epoch,
            "best_loss": self.best_loss,
            "best_collision_rate": self.best_collision_rate,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, ckpt_path, pickle_protocol=4)

        self.logger.info("LETTER RQ-VAE Saving checkpoint: %s", ckpt_path)

    @staticmethod
    def _format_train_log(epoch_idx: int, s_time: float, e_time: float, loss, recon_loss, cf_loss, quant_loss) -> str:
        return (
            f"[LETTER RQ-VAE] epoch {epoch_idx} train | "
            f"time: {e_time - s_time:.2f}s | "
            f"loss: {loss:.4f} | recon: {recon_loss:.4f} | "
            f"quant: {quant_loss:.4f} | cf: {cf_loss:.4f}"
        )

    def fit(self, data):
        stale_evals = 0
        patience_evals = getattr(self.args, "early_stop_patience_evals", None)
        best_ckpt_path = os.path.join(self.ckpt_dir, self.best_collision_ckpt)

        self.vq_init()
        self.logger.info(
            "LETTER RQ-VAE pseudo-label 调度与官方 LETTER/RQ-VAE 一致："
            "每个 train epoch 开始前、每次 eval 开始前对码本权重做 constrained KMeans。"
        )
        for epoch_idx in range(self.epochs):
            training_start_time = time()
            train_loss, train_recon_loss, cf_loss, quant_loss = self._train_epoch(data, epoch_idx)

            training_end_time = time()
            self.logger.info(
                self._format_train_log(
                    epoch_idx,
                    training_start_time,
                    training_end_time,
                    train_loss,
                    train_recon_loss,
                    cf_loss,
                    quant_loss,
                )
            )

            if train_loss < self.best_loss:
                self.best_loss = train_loss

            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                collision_rate = self._valid_epoch(data)

                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    stale_evals = 0
                    self._save_checkpoint(
                        epoch_idx, collision_rate=collision_rate, ckpt_file=self.best_collision_ckpt
                    )
                else:
                    stale_evals += 1
                    if patience_evals is not None and stale_evals >= patience_evals:
                        self.logger.info(
                            "LETTER RQ-VAE early stop (collision 无提升), patience_evals=%s",
                            patience_evals,
                        )
                        break

                valid_end_time = time()
                self.logger.info(
                    "[LETTER RQ-VAE] epoch %d eval | time: %.2fs | collision_rate: %f",
                    epoch_idx,
                    valid_end_time - valid_start_time,
                    collision_rate,
                )

        if self.flat_ckpt and not os.path.isfile(best_ckpt_path):
            self.logger.warning(
                "未因碰撞率保存过 checkpoint，写入当前模型到 %s",
                best_ckpt_path,
            )
            self._save_checkpoint(self.epochs - 1, ckpt_file=self.best_collision_ckpt)

        summary_weights = "in-memory (training last state)"
        if os.path.isfile(best_ckpt_path):
            try:
                try:
                    payload = torch.load(
                        best_ckpt_path, map_location=self.device, weights_only=False
                    )
                except TypeError:
                    payload = torch.load(best_ckpt_path, map_location=self.device)
                self.model.load_state_dict(payload["state_dict"])
                summary_weights = f"checkpoint {best_ckpt_path}"
            except Exception as exc:
                self.logger.warning(
                    "LETTER RQ-VAE final summary: failed to load %s (%s); using in-memory weights",
                    best_ckpt_path,
                    exc,
                )
        else:
            self.logger.warning(
                "LETTER RQ-VAE final summary: %s missing; statistics use in-memory weights",
                best_ckpt_path,
            )

        self.logger.info(
            "[LETTER RQ-VAE] ===== final semantic summary (%s) =====",
            summary_weights,
        )
        final_indices = self._infer_all_indices(data)
        self._log_semantic_statistics(final_indices)

        return self.best_loss, self.best_collision_rate

