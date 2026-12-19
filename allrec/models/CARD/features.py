"""CARD visual semantic units using AllRec's Amazon IDs and configured encoder.

Based on HAI-UESTC/CARD, commit b8ce0976af253a2056b11acc05617abcd9b1f0f9.
Cards are not interchangeable with cached embeddings of individual item images.
"""
from contextlib import contextmanager
import io
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
import torch
from tqdm import tqdm
from .cache_paths import feature_name


@contextmanager
def cache_lock(directory):
    """Serialize independent launches as well as accelerator ranks on Linux."""
    import fcntl
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_numpy(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def cosine_neighbors(embeddings, eligible, topk=3, candidates=50, block_size=1024, show_progress=False):
    """Official candidate-then-image-filter policy; O(block_size * N) memory.

    Input/output indices exclude PAD. Missing neighbor slots are -1.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    eligible = np.asarray(eligible, dtype=bool)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Collaborative embeddings must be a finite matrix")
    n = len(embeddings)
    if eligible.shape != (n,) or topk < 1 or block_size < 1:
        raise ValueError("Invalid neighbor parameters or image eligibility mask")
    result = np.full((n, topk), -1, dtype=np.int64)
    if n <= 1:
        return result
    vectors = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    candidates = min(max(int(candidates), topk), n - 1)
    for start in tqdm(range(0, n, block_size), desc="CARD 2/4 Collaborative neighbors",
                      unit="block", disable=not show_progress):
        end = min(start + block_size, n)
        scores = vectors[start:end] @ vectors.T
        scores[np.arange(end - start), np.arange(start, end)] = -np.inf
        candidates_by_row = np.argpartition(-scores, kth=candidates - 1, axis=1)[:, :candidates]
        for local, row in enumerate(scores):
            # Deterministic item-ID tie breaking within the top candidate subset.
            subset = candidates_by_row[local]
            ordered = subset[np.lexsort((subset, -row[subset]))]
            picked = ordered[eligible[ordered]][:topk]
            result[start + local, :len(picked)] = picked
    return result


def _item_metadata(dataset, item):
    meta = getattr(dataset, "item2allmeta", {}).get(item, {}) or {}
    title = meta.get("title") or getattr(dataset, "item2meta", {}).get(item, "")
    categories = meta.get("categories", meta.get("category", "")) or ""
    if isinstance(categories, list):
        if categories and isinstance(categories[0], list):
            categories = categories[0]
        categories = " / ".join(map(str, categories[:4]))
    return {"title": str(title), "brand": str(meta.get("brand", "") or ""),
            "category": str(categories)}


def image_inventory(dataset):
    directory = Path(dataset.cache_dir) / "raw" / "images"
    paths = []
    for item_id in range(1, dataset.n_items):
        path = next((directory / f"{item_id}{ext}" for ext in (".jpg", ".jpeg", ".png", ".gif")
                     if (directory / f"{item_id}{ext}").is_file()), None)
        paths.append(path)
    return paths


def render_card(index, metadata, paths, neighbors, size=512):
    """Main image, item text, and three collaborative image/title panels.

    Unlike upstream's dropped missing-image items, retain every AllRec item with
    a blank image panel; metadata and collaborative panels remain available.
    """
    canvas = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(canvas)
    # Upstream _load_font ignores its size arguments and uses load_default().
    font = ImageFont.load_default()
    pad = max(1, round(size * 12 / 512))

    def paste_image(item_index, box):
        path = paths[item_index]
        if path is None:
            return
        try:
            with Image.open(path) as source:
                picture = source.convert("RGB")
                scale = min(max(1, box[2] - box[0]) / picture.width,
                            max(1, box[3] - box[1]) / picture.height)
                picture = picture.resize((max(1, int(picture.width * scale)),
                                          max(1, int(picture.height * scale))),
                                         Image.Resampling.BILINEAR)
                canvas.paste(picture, (box[0] + (box[2] - box[0] - picture.width) // 2, box[1]))
        except (OSError, UnidentifiedImageError):
            return  # Missing/corrupt image: keep the panel, never drop the item.

    def draw_text(text, x, y, width, bottom, max_lines):
        # Pillow textlength only accepts a single line. Metadata may contain
        # newlines, CRLF, tabs or Unicode whitespace; let our width-based wrapper
        # determine line breaks instead, without modifying the original metadata.
        text = " ".join(str(text).split())
        # Character wrapping matches the upstream renderer and tolerates Unicode.
        lines, line = [], ""
        for char in text:
            if draw.textlength(line + char, font=font) > width and line:
                lines.append(line)
                line = char
            else:
                line += char
        if line:
            lines.append(line)
        for line in lines[:max_lines]:
            bounds = draw.textbbox((0, 0), line, font=font)
            height = max(1, bounds[3] - bounds[1])
            if y + height > bottom:
                break
            draw.text((x, y), line, font=font, fill=(20, 20, 20))
            y += height + 2
        return y

    image_bottom = int(size * .50)
    paste_image(index, (pad, pad, size - pad, image_bottom - pad))
    text_bottom = image_bottom + int(size * .28)
    y = image_bottom + max(2, pad // 3)
    meta = metadata[index]
    y = draw_text(meta["title"], pad, y, size - 2 * pad, text_bottom, 3)
    if meta["brand"]:
        y = draw_text("Brand: " + meta["brand"], pad, y, size - 2 * pad, text_bottom, 1)
    if meta["category"]:
        y = draw_text("Category: " + meta["category"], pad, y, size - 2 * pad, text_bottom, 2)
    y += max(10, pad // 2)
    selected = [int(i) for i in neighbors if i >= 0]
    cols = len(selected) or 3
    width = max(1, (size - pad * (cols + 1)) // cols)
    available = max(1, size - pad - y)
    height = max(1, min(width, available - max(24, int(available * .35))))
    for j, neighbor in enumerate(selected):
        x = pad + j * (width + pad)
        paste_image(neighbor, (x, y, x + width, y + height))
        draw_text(metadata[neighbor]["title"], x, y + height + 2, width, size - pad, 3)
    # Match the official JPEG card encoding without writing thousands of files.
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=95, subsampling=2)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return encoded.convert("RGB")


def extract_image_features(model, inputs):
    output = model.get_image_features(**inputs)
    if isinstance(output, torch.Tensor):
        result = output
    elif getattr(output, "pooler_output", None) is not None:
        result = output.pooler_output
    else:
        raise TypeError("CARD encoder must expose pooled get_image_features output")
    if result.ndim != 2 or not torch.isfinite(result).all():
        raise ValueError("CARD encoder returned invalid image features")
    return result


def prepare_card_features(tokenizer, collaborative, source_name):
    """Prepare cards using shared raw data, but a separate card-feature cache."""
    config, dataset = tokenizer.config, tokenizer.dataset
    show_progress = getattr(config.get("accelerator"), "is_main_process", True)
    items = list(dataset.id_mapping["id2item"][1:])
    name = feature_name(config, source_name)
    directory = Path(dataset.cache_dir) / "processed" / "CARD" / "features" / name
    if not (directory / "features.npz").is_file() and config["card_download_images"]:
        # Serialize first-time downloads from independent CARD experiments too.
        with cache_lock(Path(dataset.cache_dir) / "processed" / "CARD" / "image_download"):
            tokenizer.download_images_from_dataset(dataset)
    with cache_lock(directory):
        target = directory / "features.npz"
        if target.is_file():
            tokenizer.log(f"[CARD 2/4] Reusing card features from {target}")
            with np.load(target, allow_pickle=False) as data:
                features = data["features"]
                if data["item_ids"].tolist() != list(map(str, items)):
                    raise ValueError(f"CARD feature cache item order mismatch: {target}")
        else:
            from transformers import AutoImageProcessor, AutoModel
            metadata = [_item_metadata(dataset, item) for item in items]
            paths = image_inventory(dataset)
            missing = sum(path is None for path in paths)
            tokenizer.log(f"[CARD] Rendering {len(items)} cards; {missing} missing image panels. "
                          "Using text/neighbors for these items; no item is removed.")
            neighbors = cosine_neighbors(collaborative, [p is not None for p in paths],
                                         config["card_neighbor_count"], config["card_neighbor_candidates"],
                                         config["card_neighbor_block_size"], show_progress=show_progress)
            processor = AutoImageProcessor.from_pretrained(config["image_feature_extractor"])
            model = AutoModel.from_pretrained(config["image_feature_extractor"]).to(config["device"]).eval()
            chunks = []
            batch_size = int(config["card_feature_batch_size"])
            if batch_size < 1:
                raise ValueError("card_feature_batch_size must be positive")
            try:
                with torch.inference_mode(), tqdm(total=len(items), desc="CARD 2/4 Card feature extraction",
                                                   unit="item", disable=not show_progress) as progress:
                    for start in range(0, len(items), batch_size):
                        cards = [render_card(i, metadata, paths, neighbors[i], config["card_image_size"])
                                 for i in range(start, min(start + batch_size, len(items)))]
                        inputs = processor(images=cards, return_tensors="pt")
                        inputs = {name: value.to(config["device"]) for name, value in inputs.items()}
                        chunks.append(extract_image_features(model, inputs).float().cpu().numpy())
                        progress.update(len(cards))
                features = np.concatenate(chunks)
            finally:
                del model, processor
            atomic_numpy(target, features=features, item_ids=np.asarray(items, dtype=str),
                         neighbors=neighbors)
        if features.ndim != 2 or len(features) != len(items) or not np.isfinite(features).all():
            raise ValueError(f"Invalid CARD features at {target}")
    return features.astype(np.float32, copy=False), name
