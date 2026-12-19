# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Checkpoint, tensor, and candidate-record storage for collaborative memory."""

import json
import math
import os
from pathlib import Path
import pickle
import shutil
import tempfile

import torch


class HistoryMemoryCache:
    def __init__(self, dataset_cache_dir, checkpoint, history_length, num_beams):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.history_length = int(history_length)
        self.num_beams = int(num_beams)


        directory = Path(dataset_cache_dir).resolve() / "processed" / "TMGRec" / "history_memory"
        self.stem = f"len{history_length}_beam{num_beams}_top10"
        self.path = directory / f"{self.stem}_embeddings.pt"
        self.results_path = directory / f"{self.stem}_results.json"
        self.checkpoint_cache_path = directory / "model.pth"

    def ivf_index_path(self, nlist, seed):
        """Name an IVF index using parameters that affect clustering."""
        return self.path.parent / (
            f"{self.stem}_ivf_nlist{int(nlist)}_seed{int(seed)}.faiss"
        )

    def _invalidate_results(self):
        # Replacing shared weights invalidates all committed memory variants.
        for path in self.path.parent.glob("len*_beam*_top10_results.json"):
            if path.is_file():
                path.unlink()

    def _invalidate_ivf_indices(self):
        # Index rows must match memory rows; rebuild after weights or memory change.
        for path in self.path.parent.glob(
            "len*_beam*_top10_ivf_nlist*_seed*.faiss"
        ):
            if path.is_file():
                path.unlink()

    def save_checkpoint(self):
        """Snapshot the best weights and invalidate dependent memory commit records."""
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Cannot snapshot missing checkpoint: {self.checkpoint}")
        self.checkpoint_cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.checkpoint_cache_path.parent,
                                             prefix=".tmgrec-", suffix=".tmp", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            shutil.copyfile(self.checkpoint, temporary_path)
            # Invalidate memory before replacing the checkpoint snapshot.
            self._invalidate_results()
            self._invalidate_ivf_indices()
            os.replace(temporary_path, self.checkpoint_cache_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def load(self, metadata):
        # Read the tensor payload and its matching JSON commit record.
        if not all(path.is_file() for path in (self.path, self.results_path, self.checkpoint_cache_path)):
            return None, "split cache or checkpoint snapshot not found"
        try:
            payload = torch.load(self.path, map_location="cpu", weights_only=False)
            with self.results_path.open(encoding="utf-8") as stream:
                results = json.load(stream)
        except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
            return None, f"unreadable cache: {type(error).__name__}"
        if not isinstance(payload, dict) or not isinstance(payload.get("cache_metadata"), dict):
            return None, "missing cache metadata"
        if payload["cache_metadata"] != metadata:
            return None, "model architecture differs"
        history = payload.get("history_repr")
        if not isinstance(history, torch.Tensor) or history.ndim != 2 or not history.size(0):
            return None, "invalid cached history representations"
        n = history.size(0)
        if not isinstance(results, dict):
            return None, "invalid results JSON"
        source_checkpoint = results.get("checkpoint_path")
        if not isinstance(source_checkpoint, str) or not source_checkpoint:
            return None, "missing source checkpoint"


        if self.checkpoint != self.checkpoint_cache_path and source_checkpoint != str(self.checkpoint):
            return None, "source checkpoint differs"
        expected = {
            "checkpoint_path": source_checkpoint,
            "history_length": self.history_length, "num_beams": self.num_beams,
            "num_samples": n, "embeddings_file": self.path.name,
            "checkpoint_file": self.checkpoint_cache_path.name,
        }
        if any(results.get(name) != value for name, value in expected.items()):
            return None, "results JSON does not match embeddings/checkpoint"
        if any(payload.get(name) != expected[name] for name in (
            "checkpoint_path", "history_length", "num_beams",
        )):
            return None, "embedding metadata differs"
        records = results.get("samples")
        if not isinstance(records, list) or len(records) != n:
            return None, "invalid JSON sample count"
        if any(not isinstance(row, dict) or type(row.get("sample_index")) is not int for row in records):
            return None, "invalid JSON sample index"
        records.sort(key=lambda row: row["sample_index"])
        # Require a unique, contiguous sample index for every tensor row.
        for index, row in enumerate(records):
            if (row["sample_index"] != index
                    or type(row.get("target_item_id")) is not int
                    or type(row.get("recent_item_id")) is not int):
                return None, (
                    "missing/duplicate sample index or invalid target/recent item"
                )
            ids = row.get("beam_item_ids")
            if not isinstance(ids, list) or len(ids) != 10 or any(type(item) is not int for item in ids):
                return None, "invalid JSON Beam candidates"
            confidence = row.get("confidence")
            if (isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not math.isfinite(confidence)):
                return None, "invalid JSON history confidence"
        try:
            payload["confidence"] = torch.tensor(
                [row["confidence"] for row in records], dtype=torch.float32
            )
            payload["target_item_ids"] = torch.tensor(
                [row["target_item_id"] for row in records], dtype=torch.long
            )
            payload["recent_item_ids"] = torch.tensor([row["recent_item_id"] for row in records], dtype=torch.long)
            payload["beam_item_ids"] = torch.tensor([row["beam_item_ids"] for row in records], dtype=torch.long)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return None, "invalid JSON item IDs"
        reason = self._validate_payload(payload, metadata)
        if reason:
            return None, reason
        return payload, "matched"

    @staticmethod
    def _validate_payload(payload, metadata):
        history = payload.get("history_repr")
        if not isinstance(history, torch.Tensor) or history.ndim != 2 or not history.size(0):
            return "invalid cached history representations"
        n, d_model = history.size(0), metadata["architecture"]["d_model"]
        shapes = {
            "history_repr": (n, d_model), "retrieval_key": (n, d_model),
            "confidence": (n,),
            "target_item_ids": (n,), "recent_item_ids": (n,),
            "beam_item_ids": (n, 10),
        }
        for name, shape in shapes.items():
            value = payload.get(name)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                return f"invalid cached tensor: {name}"
        return None

    def save(self, payload, metadata):
        reason = self._validate_payload(payload, metadata)
        if reason:
            raise ValueError(reason)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Cannot snapshot missing checkpoint: {self.checkpoint}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            name: payload[name]
            for name in ("history_repr", "retrieval_key")
        }
        data.update(cache_metadata=metadata, checkpoint_path=str(self.checkpoint),
                    history_length=self.history_length, num_beams=self.num_beams)
        header = {
            "checkpoint_path": str(self.checkpoint),
            "checkpoint_file": self.checkpoint_cache_path.name, "embeddings_file": self.path.name,
            "history_length": self.history_length, "num_beams": self.num_beams,
            "num_samples": payload["history_repr"].size(0),
        }
        temporary_paths = []
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".tmgrec-", suffix=".tmp", delete=False) as temporary:
                embedding_temp = Path(temporary.name)
                temporary_paths.append(embedding_temp)
                torch.save(data, temporary)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix=".tmgrec-", suffix=".tmp", delete=False) as temporary:
                results_temp = Path(temporary.name)
                temporary_paths.append(results_temp)
                # Stream records to avoid materializing a second copy of all memories.
                temporary.write(json.dumps(header, ensure_ascii=False, indent=2)[:-2])
                temporary.write(',\n  "samples": [\n')
                for index in range(header["num_samples"]):
                    row = {
                        "sample_index": index,
                        "confidence": float(payload["confidence"][index]),
                        "target_item_id": int(payload["target_item_ids"][index]),
                        "recent_item_id": int(payload["recent_item_ids"][index]),
                        "beam_item_ids": payload["beam_item_ids"][index].tolist(),
                    }
                    if index:
                        temporary.write(',\n')
                    rendered = json.dumps(
                        row,
                        ensure_ascii=False,
                        allow_nan=False,
                        indent=2,
                    )
                    temporary.write('    ' + rendered.replace('\n', '\n    '))
                temporary.write('\n  ]\n}\n')
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_cache_path.parent,
                prefix=".tmgrec-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                checkpoint_temp = Path(temporary.name)
                temporary_paths.append(checkpoint_temp)
            shutil.copyfile(self.checkpoint, checkpoint_temp)
            # Commit JSON last so interrupted writes cannot expose a mixed cache.
            self._invalidate_results()
            self._invalidate_ivf_indices()
            os.replace(checkpoint_temp, self.checkpoint_cache_path)
            os.replace(embedding_temp, self.path)
            os.replace(results_temp, self.results_path)
        finally:
            for temporary_path in temporary_paths:
                temporary_path.unlink(missing_ok=True)
