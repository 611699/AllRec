# 本文件是 MiniOneRec 的本地 SID 构造实现:
# 支持 RQ-VAE 与 RQ-Kmeans+，缺少 torch/sklearn/k-means-constrained 时会给出明确报错。
from __future__ import annotations

from collections import defaultdict
import os
import sys
import warnings

import numpy as np


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError(
            "MiniOneRec SID training requires torch. Install the MiniOneRec/AllRec "
            "deep learning environment before using sid_method='rqvae' or 'rqkmeans_plus'."
        ) from exc


def _prefix(level: int) -> str:
    if level < 26:
        return chr(ord("a") + level)
    return f"z{level}"


def _should_show_terminal_progress(config: dict | None = None) -> bool:
    accelerator = (config or {}).get("accelerator")
    if accelerator is not None and not getattr(accelerator, "is_main_process", True):
        return False
    return sys.stderr is not None and sys.stderr.isatty()


def _terminal_tqdm(iterable, *, enabled: bool, **kwargs):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, file=sys.stderr, dynamic_ncols=True, **kwargs)


def codes_to_index(
    codes: np.ndarray,
    item_ids: list[int],
    deduplicate: bool = True,
    code_offset: int = 0,
) -> dict[str, list[str]]:
    # 方法说明：把离散 code 矩阵转成 item_id -> SID token 列表。
    # codes 形状 [n_items-1, n_codebook]；item_ids 与 codes 行一一对应。
    codes = np.asarray(codes, dtype=np.int64) + int(code_offset)
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for row_idx, code in enumerate(codes):
        groups[tuple(int(x) for x in code)].append(row_idx)
    # groups: dict[code_tuple, list[row_idx]]，用于检测多个 item 拥有完全相同 code path 的碰撞。

    out: dict[str, list[str]] = {}
    for row_idx, item_id in enumerate(item_ids):
        code_tuple = tuple(int(x) for x in codes[row_idx])
        tokens = [f"<{_prefix(level)}_{val}>" for level, val in enumerate(code_tuple)]
        if deduplicate and len(groups[code_tuple]) > 1:
            # 碰撞去重：相同 code path 的多个 item 追加一层 rank token，例如 <d_2>。
            rank = groups[code_tuple].index(row_idx) + 1
            tokens.append(f"<{_prefix(len(code_tuple))}_{rank}>")
        out[str(item_id)] = tokens
    return out


def _collision_rate(codes: np.ndarray) -> float:
    codes = np.asarray(codes, dtype=np.int64)
    if codes.shape[0] == 0:
        return 0.0
    unique_paths = {tuple(int(x) for x in row) for row in codes}
    return float((codes.shape[0] - len(unique_paths)) / codes.shape[0])


def _state_dict_cpu(model) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _log_rq(logger, message: str) -> None:
    if logger is not None:
        logger.info(message)


def _infer_rq_codes(model, tensor, batch_size: int, num_workers: int, device: str) -> np.ndarray:
    # 方法说明：批量推理 RQVAE code；输入 tensor 形状 [n_items-1, d]，输出 codes 形状 [n_items-1, n_codebook]。
    from torch.utils.data import DataLoader

    model.eval()
    all_codes = []
    infer_loader = DataLoader(
        _ArrayDataset(tensor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    with _require_torch().no_grad():
        for batch in infer_loader:
            indices = model.get_indices(batch.to(device), use_sk=False)
            all_codes.append(indices.view(-1, indices.shape[-1]).cpu().numpy())
    return np.concatenate(all_codes, axis=0)


def residual_kmeans(
    embeddings: np.ndarray,
    n_codebook: int,
    codebook_size: int,
    max_iter: int,
    seed: int,
    use_constrained: bool = False,
    show_progress: bool = True,
):
    # 方法说明：逐层 KMeans 拟合残差，得到 RQKMeans+ 初始 codebooks 和每层 code。
    # embeddings 形状 [n_items-1, d]，返回 codes [n_items-1, n_codebook] 与 codebooks list[np.ndarray]。
    x = np.asarray(embeddings, dtype=np.float32)
    residual = x.copy()
    codes = np.zeros((x.shape[0], n_codebook), dtype=np.int64)
    codebooks = []
    # x/residual: np.ndarray[float32]，形状 [N, d]，N=n_items-1；
    # codes: np.ndarray[int64]，形状 [N, n_codebook]；
    # codebooks: list[np.ndarray]，每个元素形状 [codebook_size, d]。

    constrained_cls = None
    if use_constrained:
        try:
            from k_means_constrained import KMeansConstrained
            constrained_cls = KMeansConstrained
        except ImportError as exc:
            raise ImportError(
                "MiniOneRec sid_method='rqkmeans_plus' with "
                "rqkmeans_plus_use_constrained=True requires k-means-constrained. "
                "Install it or set rqkmeans_plus_use_constrained=False to use sklearn KMeans."
            ) from exc

    level_iter = _terminal_tqdm(
        range(n_codebook),
        enabled=show_progress,
        desc="MiniOneRec RQKMeans+ init",
        total=n_codebook,
        unit="codebook",
        leave=False,
    )
    for level in level_iter:
        # 超参数说明：codebook_size 是每层聚类中心数；rqkmeans_plus_max_iter 是每层 KMeans 最大迭代数。
        if constrained_cls is not None and x.shape[0] >= codebook_size:
            min_size = max(1, x.shape[0] // codebook_size - 1)
            max_size = x.shape[0] // codebook_size + 1
            km = constrained_cls(
                n_clusters=codebook_size,
                size_min=min_size,
                size_max=max_size,
                max_iter=max_iter,
                random_state=seed + level,
                n_init=3,
                n_jobs=16,
            )
        else:
            try:
                from sklearn.cluster import KMeans
            except ImportError as exc:
                raise ImportError(
                    "MiniOneRec RQ SID construction requires scikit-learn for KMeans."
                ) from exc
            km = KMeans(
                n_clusters=min(codebook_size, x.shape[0]),
                max_iter=max_iter,
                random_state=seed + level,
                n_init=3,
            )
        labels = km.fit_predict(residual)
        centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        # labels: [N]，当前层每个 item 的 cluster id；centers: [num_clusters, d]。
        if centers.shape[0] < codebook_size:
            pad = np.zeros((codebook_size - centers.shape[0], centers.shape[1]), dtype=np.float32)
            centers = np.concatenate([centers, pad], axis=0)
        codes[:, level] = labels
        codebooks.append(centers)
        residual = residual - centers[labels]
        # 下一层只量化上一层未解释的 residual。
        if hasattr(level_iter, "set_postfix"):
            level_iter.set_postfix(level=level + 1)

    return codes, codebooks


class _ArrayDataset:
    def __init__(self, array):
        self.array = array

    def __len__(self):
        return self.array.shape[0]

    def __getitem__(self, idx):
        return self.array[idx]


def train_rqvae_codes(
    embeddings: np.ndarray,
    config: dict,
    codebooks: list[np.ndarray] | None = None,
    residual_encoder: bool = False,
    checkpoint_dir: str | None = None,
    logger=None,
):
    # 方法说明：训练 RQVAE 或带残差 encoder 的 RQKMeans+ refine 模型，并返回最佳碰撞率对应的 code。
    torch = _require_torch()
    import torch.nn as nn
    from torch.utils.data import DataLoader

    try:
        from allrec.models.MiniOneRec.rq.models.rqvae import RQVAE
    except ImportError as exc:
        raise ImportError(
            "MiniOneRec RQVAE SID training requires the vendored RQVAE dependencies, "
            "including torch and scikit-learn."
        ) from exc

    x = np.asarray(embeddings, dtype=np.float32)
    # x: [N, d]，N 是非 padding item 数，d 是 text/image/collaborative/multimodal embedding 维度。
    n_codebook = int(config["n_codebook"])
    codebook_size = int(config["codebook_size"])
    # 超参数说明：n_codebook 是量化层数；codebook_size 是每层离散码本大小。
    device = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    e_dim = config.get("rq_e_dim")
    if e_dim is None:
        e_dim = x.shape[1] if residual_encoder else min(64, x.shape[1])
    e_dim = int(e_dim)

    layers = list(config.get("rq_layers") or [])
    # 超参数说明：rq_layers 是 encoder MLP 隐藏层维度列表；rq_e_dim 是量化隐空间维度。
    if residual_encoder and e_dim != x.shape[1]:
        warnings.warn(
            f"MiniOneRec RQKmeans+ auto-adjust rq_e_dim from {e_dim} to embedding dim {x.shape[1]}.",
            RuntimeWarning,
        )
        e_dim = int(x.shape[1])

    sk_eps = list(config.get("rq_sk_epsilons") or [0.0] * n_codebook)
    if len(sk_eps) < n_codebook:
        sk_eps = sk_eps + [0.0] * (n_codebook - len(sk_eps))
    sk_eps = sk_eps[:n_codebook]

    can_kmeans_init = bool(config.get("rq_kmeans_init", True)) and codebooks is None and x.shape[0] >= codebook_size
    model = RQVAE(
        in_dim=x.shape[1],
        num_emb_list=[codebook_size] * n_codebook,
        e_dim=e_dim,
        layers=layers,
        dropout_prob=float(config.get("rq_dropout_prob", 0.0)),
        bn=bool(config.get("rq_bn", False)),
        loss_type=str(config.get("rq_loss_type", "mse")),
        quant_loss_weight=float(config.get("rq_quant_loss_weight", 1.0)),
        beta=float(config.get("rq_beta", 0.25)),
        kmeans_init=can_kmeans_init,
        kmeans_iters=int(config.get("rq_kmeans_iters", 100)),
        sk_epsilons=sk_eps,
        sk_iters=int(config.get("rq_sk_iters", 50)),
    )

    if residual_encoder:
        class ResidualEncoderWrapper(nn.Module):
            def __init__(self, original_encoder):
                super().__init__()
                self.mlp = original_encoder

            def forward(self, value):
                return value + self.mlp(value)

        model.encoder = ResidualEncoderWrapper(model.encoder)
        last_linear = None
        for module in reversed(list(model.encoder.mlp.modules())):
            if isinstance(module, nn.Linear):
                last_linear = module
                break
        if last_linear is not None:
            with torch.no_grad():
                last_linear.weight.zero_()
                if last_linear.bias is not None:
                    last_linear.bias.zero_()

    if codebooks is not None:
        with torch.no_grad():
            for i, cb in enumerate(codebooks):
                if i >= len(model.rq.vq_layers):
                    break
                emb = model.rq.vq_layers[i].embedding
                # cb: np.ndarray[codebook_size, e_dim]，来自 residual_kmeans 的聚类中心；
                # 这里直接拷贝到第 i 个 VQ 层，作为 RQKMeans+ refine 的初始化。
                emb.weight.copy_(torch.from_numpy(np.asarray(cb, dtype=np.float32)))
                model.rq.vq_layers[i].initted = True

    model = model.to(device)
    tensor = torch.from_numpy(x).float()
    # tensor: FloatTensor[N, d]，DataLoader 每次取 batch: [rq_batch_size, d]。
    data_loader = DataLoader(
        _ArrayDataset(tensor),
        batch_size=int(config.get("rq_batch_size", 2048)),
        shuffle=True,
        num_workers=int(config.get("data_loader_num_workers", 0)),
        pin_memory=bool(config.get("pin_memory", False)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("rqkmeans_plus_lr" if residual_encoder else "rq_lr", 1e-3)),
        weight_decay=float(config.get("rq_weight_decay", 0.0)),
    )
    epochs = int(config.get("rqkmeans_plus_epochs" if residual_encoder else "rq_epochs", 100))
    eval_step = min(max(1, int(config.get("rq_eval_step", 50))), max(1, epochs))
    # 超参数说明：rq_epochs/rqkmeans_plus_epochs 控制训练轮数；rq_eval_step 控制碰撞率评估与 checkpoint 间隔。
    batch_size = int(config.get("rq_batch_size", 2048))
    num_workers = int(config.get("data_loader_num_workers", 0))
    best_collision_rate = float("inf")
    best_collision_loss = float("inf")
    best_loss = float("inf")
    best_state = None
    # best_state 保存“碰撞率最优”的模型参数，而不是单纯 loss 最低。
    # 对 SID 构造来说，低碰撞率通常比重构误差更关键，因为碰撞会导致多个 item 共享同一生成目标。
    show_progress = _should_show_terminal_progress(config)
    stage_name = "MiniOneRec RQKMeans+ RQVAE" if residual_encoder else "MiniOneRec RQ-VAE"
    stage_id = "rqkmeans_plus_rqvae" if residual_encoder else "rqvae"
    stage_checkpoint_dir = None
    if checkpoint_dir:
        stage_checkpoint_dir = os.path.join(checkpoint_dir, stage_id)
        os.makedirs(stage_checkpoint_dir, exist_ok=True)

    _log_rq(
        logger,
        f"[MiniOneRec][{stage_name}] start: epochs={epochs}, eval_step={eval_step}, "
        f"batch_size={batch_size}, lr={optimizer.param_groups[0]['lr']:.8f}, "
        f"checkpoint_dir={stage_checkpoint_dir or 'disabled'}",
    )

    epoch_iter = _terminal_tqdm(
        range(epochs),
        enabled=show_progress,
        desc=stage_name,
        total=epochs,
        unit="epoch",
        leave=False,
    )
    for epoch_idx in epoch_iter:
        model.train()
        train_loss = 0.0
        for batch in data_loader:
            # batch 形状 [batch_size, d]，out 同形状，rq_loss 是多层量化损失标量。
            batch = batch.to(device)
            optimizer.zero_grad()
            out, rq_loss, _ = model(batch)
            loss, _ = model.compute_loss(out, rq_loss, xs=batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach().cpu())

        avg_loss = train_loss / max(1, len(data_loader))
        postfix = {"loss": f"{avg_loss:.4f}"}
        should_eval = (epoch_idx + 1) % eval_step == 0 or (epoch_idx + 1) == epochs
        if should_eval:
            codes = _infer_rq_codes(model, tensor, batch_size, num_workers, device)
            # codes: np.ndarray[int64]，形状 [N, n_codebook]；用于统计 SID 碰撞率并最终写 index.json。
            collision_rate = _collision_rate(codes)
            postfix["collision"] = f"{collision_rate:.6f}"
            updated_best_collision = False
            updated_best_loss = False
            if (
                collision_rate < best_collision_rate
                or (collision_rate == best_collision_rate and avg_loss < best_collision_loss)
            ):
                best_collision_rate = collision_rate
                best_collision_loss = avg_loss
                best_state = _state_dict_cpu(model)
                updated_best_collision = True
            if avg_loss < best_loss:
                best_loss = avg_loss
                updated_best_loss = True
            postfix["best_collision"] = f"{best_collision_rate:.6f}"
            if stage_checkpoint_dir:
                checkpoint = {
                    "stage": stage_id,
                    "epoch": epoch_idx + 1,
                    "epochs": epochs,
                    "train_loss": float(train_loss),
                    "avg_loss": float(avg_loss),
                    "collision_rate": float(collision_rate),
                    "best_collision_rate": float(best_collision_rate),
                    "best_collision_loss": float(best_collision_loss),
                    "best_loss": float(best_loss),
                    "state_dict": _state_dict_cpu(model),
                    "config": {
                        "n_codebook": n_codebook,
                        "codebook_size": codebook_size,
                        "e_dim": e_dim,
                        "layers": layers,
                        "residual_encoder": residual_encoder,
                    },
                }
                last_eval_path = os.path.join(stage_checkpoint_dir, "last_eval_model.pth")
                torch.save(checkpoint, last_eval_path)
                if updated_best_collision:
                    torch.save(checkpoint, os.path.join(stage_checkpoint_dir, "best_collision_model.pth"))
                if updated_best_loss:
                    torch.save(checkpoint, os.path.join(stage_checkpoint_dir, "best_loss_model.pth"))
            _log_rq(
                logger,
                f"[MiniOneRec][{stage_name}][Epoch {epoch_idx + 1}/{epochs}] "
                f"loss={train_loss:.6f}, avg_loss={avg_loss:.6f}, "
                f"collision={collision_rate:.6f}, best_collision={best_collision_rate:.6f}, "
                f"best_collision_updated={updated_best_collision}, best_loss_updated={updated_best_loss}",
            )
        if hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix(postfix)

    if best_state is not None:
        model.load_state_dict(best_state)
    _log_rq(
        logger,
        f"[MiniOneRec][{stage_name}] finish: best_collision={best_collision_rate:.6f}, "
        f"best_collision_loss={best_collision_loss:.6f}, best_loss={best_loss:.6f}",
    )
    return _infer_rq_codes(model, tensor, batch_size, num_workers, device)


def build_rqvae_index(
    embeddings: np.ndarray,
    item_ids: list[int],
    config: dict,
    checkpoint_dir: str | None = None,
    logger=None,
) -> dict[str, list[str]]:
    # 方法说明：直接训练 RQ-VAE 生成 SID，code_offset 默认为 rqvae_code_offset。
    codes = train_rqvae_codes(
        embeddings,
        config,
        codebooks=None,
        residual_encoder=False,
        checkpoint_dir=checkpoint_dir,
        logger=logger,
    )
    return codes_to_index(codes, item_ids, code_offset=int(config.get("rqvae_code_offset", 0)))


def build_rqkmeans_plus_index(
    embeddings: np.ndarray,
    item_ids: list[int],
    config: dict,
    checkpoint_dir: str | None = None,
    logger=None,
) -> dict[str, list[str]]:
    # 方法说明：先残差 KMeans 初始化 codebook，再可选训练残差 RQVAE refine，最后生成 SID。
    _log_rq(
        logger,
        "[MiniOneRec][RQKMeans+] start residual KMeans init: "
        f"n_codebook={int(config['n_codebook'])}, codebook_size={int(config['codebook_size'])}, "
        f"max_iter={int(config.get('rqkmeans_plus_max_iter', 100))}",
    )
    codes, codebooks = residual_kmeans(
        embeddings,
        n_codebook=int(config["n_codebook"]),
        codebook_size=int(config["codebook_size"]),
        max_iter=int(config.get("rqkmeans_plus_max_iter", 100)),
        seed=int(config.get("rand_seed", 2026)),
        use_constrained=bool(config.get("rqkmeans_plus_use_constrained", True)),
        show_progress=_should_show_terminal_progress(config),
    )
    init_collision_rate = _collision_rate(codes)
    _log_rq(
        logger,
        f"[MiniOneRec][RQKMeans+] residual KMeans init finish: collision={init_collision_rate:.6f}",
    )
    if checkpoint_dir:
        init_checkpoint_dir = os.path.join(checkpoint_dir, "rqkmeans_plus_init")
        os.makedirs(init_checkpoint_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(init_checkpoint_dir, "residual_kmeans_init.npz"),
            codes=np.asarray(codes, dtype=np.int64),
            codebooks=np.asarray(codebooks, dtype=np.float32),
            collision_rate=np.asarray([init_collision_rate], dtype=np.float32),
        )
    if int(config.get("rqkmeans_plus_epochs", 0)) > 0:
        codes = train_rqvae_codes(
            embeddings,
            config,
            codebooks=codebooks,
            residual_encoder=True,
            checkpoint_dir=checkpoint_dir,
            logger=logger,
        )
    return codes_to_index(codes, item_ids, code_offset=int(config.get("rqkmeans_plus_code_offset", 1)))
