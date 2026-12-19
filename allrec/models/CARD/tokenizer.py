"""NU-RQ-VAE preprocessing, isolated artifacts, and AllRec item-ID tokenization."""
from contextlib import contextmanager
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from allrec.tokenizer import AbstractTokenizer
from .features import atomic_numpy, cache_lock, prepare_card_features
from .cache_paths import collaborative_name, card_collaborative_path, quantizer_directory
from .quantization import NURQVAE


@contextmanager
def preprocessing_rng(seed, device):
    """Cache hits and main-process-only preprocessing must not alter model RNG."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def load_collaborative(dataset, path):
    """Load SASRec features, checking source name, item order and matrix shape."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"CARD requires SASRec_allitem_InfoNCE features: {path}. First run "
            "python -m allrec.models.CARD.prepare_collaborative "
            f"--dataset=AmazonReviews2014 --category={dataset.category}")
    with np.load(path, allow_pickle=False) as data:
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        item_ids = data["item_ids"].tolist()
        source_model = str(data["source_model"].item())
    if source_model != "SASRec_allitem_InfoNCE":
        raise ValueError("CARD collaborative source must be SASRec_allitem_InfoNCE")
    if item_ids != list(map(str, dataset.id_mapping["id2item"][1:])):
        raise ValueError("Collaborative feature item order does not match this AllRec dataset")
    if embeddings.ndim != 2 or embeddings.shape[0] != dataset.n_items - 1 or embeddings.shape[1] < 1:
        raise ValueError("Collaborative features have an incompatible shape")
    if not np.isfinite(embeddings).all():
        raise ValueError("Collaborative features contain NaN/Inf")
    return embeddings, collaborative_name(dataset, path)


def build_quantizer(config, in_dim):
    return NURQVAE(
        in_dim=in_dim, num_emb_list=list(config["card_codebook_sizes"]),
        e_dim=config["card_rq_dim"], layers=list(config["card_rq_layers"]),
        dropout_prob=config["card_rq_dropout"], bn=config["card_rq_batch_norm"],
        loss_type=config["card_rq_loss_type"], beta=config["card_rq_beta"],
        quant_loss_weight=config["card_rq_quant_loss_weight"],
        kmeans_init=config["card_rq_kmeans_init"], kmeans_iters=config["card_rq_kmeans_iters"],
        sk_epsilons=list(config["card_rq_sk_epsilons"]), sk_iters=config["card_rq_sk_iters"],
        nvq_loss_weight=config["card_nvq_loss_weight"], nvq_nonlinearity=config["card_nvq_nonlinearity"],
    )


@torch.no_grad()
def encode_codes(model, features, batch_size, device, show_progress=False):
    model.eval()
    return torch.cat([model.get_indices(batch.to(device), use_sk=False).cpu()
                      for batch in tqdm(features.split(batch_size), desc="CARD 3/4 SID encoding",
                                        unit="batch", leave=False, disable=not show_progress)]).numpy().astype(np.int64)


@torch.no_grad()
def resolve_collisions(model, features, codes, rounds, device, show_progress=False):
    """Official last-codebook Sinkhorn collision refinement; never add SID digits."""
    for layer in model.rq.vq_layers[:-1]:
        layer.sk_epsilon = 0.0
    for _ in tqdm(range(rounds), desc="CARD 3/4 SID collision refinement", unit="round",
                  leave=False, disable=not show_progress):
        _, inverse, counts = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
        groups = [np.flatnonzero(inverse == group) for group in np.flatnonzero(counts > 1)]
        if not groups:
            break
        previous = codes.copy()
        for group in groups:
            codes[group] = model.get_indices(features[group].to(device), use_sk=True).cpu().numpy()
        if np.array_equal(previous, codes):
            break
    return codes


def train_quantizer(features, config, log):
    """Train only the semantic tokenizer; recommendation uses the shared Trainer.

    As in CARD's released pipeline, quantization uses all item content features,
    not validation/test interactions or recommendation targets.
    """
    features = torch.as_tensor(features, dtype=torch.float32)
    device = config["device"]
    show_progress = getattr(config.get("accelerator"), "is_main_process", True)
    epochs, batch_size = int(config["card_rq_epochs"]), int(config["card_rq_batch_size"])
    export_batch = int(config["card_rq_export_batch_size"])
    interval = int(config["card_rq_eval_interval"])
    if min(epochs, batch_size, export_batch, interval, len(features)) < 1:
        raise ValueError("CARD quantizer epochs, batches, eval interval and item count must be positive")
    if config["card_rq_batch_norm"] and (len(features) < 2 or batch_size < 2):
        raise ValueError("Batch normalization needs at least two items per training batch")
    drop_last = bool(config["card_rq_batch_norm"] and len(features) % batch_size == 1)
    loader = DataLoader(features, batch_size=batch_size, shuffle=True, drop_last=drop_last,
                        num_workers=0, generator=torch.Generator().manual_seed(config["rand_seed"]))
    model = build_quantizer(config, features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["card_rq_lr"],
                                  weight_decay=config["card_rq_weight_decay"])
    steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(config["card_rq_warmup_epochs"] * len(loader), max(0, steps - 1)),
        num_training_steps=steps)
    best_collision, best_state, best_epoch = float("inf"), None, None
    with tqdm(range(epochs), desc="CARD 3/4 NU-RQ-VAE", unit="epoch", disable=not show_progress) as epoch_progress:
        for epoch in epoch_progress:
            model.train()
            total_loss = 0.0
            with tqdm(loader, desc=f"Quantizer epoch {epoch + 1}/{epochs}", unit="batch",
                      leave=False, disable=not show_progress) as batch_progress:
                for batch in batch_progress:
                    batch = batch.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    reconstructed, quant_loss, _ = model(batch, use_sk=True)
                    loss, _ = model.compute_loss(reconstructed, quant_loss, xs=batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("CARD NU-RQ-VAE loss is non-finite")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    batch_loss = float(loss.detach())
                    total_loss += batch_loss * len(batch)
                    batch_progress.set_postfix(loss=f"{batch_loss:.6f}", refresh=False)
            epoch_progress.set_postfix(loss=f"{total_loss / len(features):.6f}", refresh=False)
            if (epoch + 1) % interval == 0 or epoch + 1 == epochs:
                codes = encode_codes(model, features, export_batch, device, show_progress)
                collision = 1.0 - len(np.unique(codes, axis=0)) / len(codes)
                log(f"[CARD] NU-RQ-VAE epoch={epoch + 1} loss={total_loss / len(features):.6f} "
                    f"collision_rate={collision:.6f}")
                epoch_progress.set_postfix(loss=f"{total_loss / len(features):.6f}",
                                           collision=f"{collision:.6f}", refresh=False)
                if collision < best_collision:
                    best_collision, best_epoch = collision, epoch + 1
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    codes = encode_codes(model, features, export_batch, device, show_progress)
    codes = resolve_collisions(model, features, codes, config["card_rq_collision_rounds"], device, show_progress)
    return codes, {"state_dict": best_state, "epoch": best_epoch, "collision_rate": best_collision}


class CARD_Tokenizer(AbstractTokenizer):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if config["dataset"] != "AmazonReviews2014":
            raise ValueError("CARD currently supports AllRec AmazonReviews2014 only")
        self.item2id, self.user2id = dataset.item2id, dataset.user2id
        self.codebook_sizes = list(map(int, config["card_codebook_sizes"]))
        if not self.codebook_sizes or min(self.codebook_sizes) < 1:
            raise ValueError("card_codebook_sizes must contain positive integers")
        if len(config["card_rq_sk_epsilons"]) != self.n_digit:
            raise ValueError("card_rq_sk_epsilons must match card_codebook_sizes in length")
        self.pad_token = self.bos_token = 0
        # Upstream shares PAD/BOS/EOS at 0; only offset SID tokens occupy 1..sum(K).
        self.eos_token = 0
        with preprocessing_rng(config["rand_seed"], config["device"]):
            self.item2tokens = self._init_tokenizer()

    @property
    def n_digit(self):
        return len(self.codebook_sizes)

    @property
    def n_codebook(self):
        return self.n_digit

    @property
    def vocab_size(self):
        return sum(self.codebook_sizes) + 1

    @property
    def max_history_sequence_len(self):
        return self.config["max_item_seq_len"]

    def _init_tokenizer(self):
        base = Path(self.dataset.cache_dir) / "processed" / "CARD"
        source = card_collaborative_path(self.dataset, self.config)
        collaborative, source_name = load_collaborative(self.dataset, source)
        features, features_name = prepare_card_features(self, collaborative, source_name)
        settings = {key: value for key, value in self.config.items()
                    if key.startswith(("card_rq_", "card_nvq_")) or key == "card_codebook_sizes"}
        directory = quantizer_directory(base / "features" / features_name, self.config)
        self.card_cache_dir = directory
        with cache_lock(directory):
            path = directory / "codes.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as data:
                    codes = data["codes"]
                    expected_items = list(map(str, self.dataset.id_mapping["id2item"][1:]))
                    if data["item_ids"].tolist() != expected_items:
                        raise ValueError(f"CARD SID cache item order mismatch: {path}")
                self.log(f"[CARD] Reusing semantic IDs from {directory}")
            else:
                # Feature encoder construction may consume RNG on a cache miss.
                # Quantizer initialization must be independent of that cache state.
                with preprocessing_rng(self.config["rand_seed"], self.config["device"]):
                    codes, state = train_quantizer(features, self.config, self.log)
                with tempfile.NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
                    temporary = handle.name
                    torch.save(dict(state, settings=settings), handle)
                os.replace(temporary, directory / "quantizer.pt")
                atomic_numpy(path, codes=codes, item_ids=np.asarray(self.dataset.id_mapping["id2item"][1:], dtype=str))
        if codes.shape != (self.dataset.n_items - 1, self.n_digit):
            raise ValueError("Cached CARD semantic IDs have an incompatible shape")
        if not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0) or np.any(codes >= np.asarray(self.codebook_sizes)):
            raise ValueError("Cached CARD semantic IDs are outside the codebook ranges")
        collisions = len(codes) - len(np.unique(codes, axis=0))
        self.log(f"[CARD] SID length={self.n_digit}, collision_rate={collisions / len(codes):.6f}")
        if collisions:
            self.log("[CARD] Residual SID collisions: tied items use deterministic item-ID order at evaluation.",
                     level="warning")
        offsets = 1 + np.cumsum([0] + self.codebook_sizes[:-1])
        return {item: (code + offsets).tolist()
                for item, code in zip(self.dataset.id_mapping["id2item"][1:], codes)}
