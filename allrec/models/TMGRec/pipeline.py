# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Single-process training, in-memory retrieval and two-branch evaluation."""

import os
from pathlib import Path
import re
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from allrec.pipeline import Pipeline
from .memory import HistoryMemory
from .memory_cache import HistoryMemoryCache


def _stage_one_args(path):
    """Read the CLI fields of an AllRec <run_id>-<args>-<hash>.pth filename."""
    command, _, digest = path.stem.rpartition("-")
    if not re.fullmatch(r"[0-9a-f]{6}", digest):
        return None
    # Split only at option boundaries, preserving values like 1e-4 and gated-gelu.
    # main.py also accepts space-separated model, dataset and category arguments.
    _, *fields = re.split(r"-(?=[A-Za-z_]\w*=|(?:model|dataset|category)-)", command)
    args = {}
    for field in fields:
        key, value = re.split("[=-]", field, maxsplit=1)
        if key.startswith(("log_", "retrieval_")) or key in {
            "run_id", "ckpt_dir", "swanlab_log_dir", "use_swanlab",
        }:
            continue
        args[key] = value
    if "model" not in args or "checkpoint" in args:
        return None
    # Omitted CLI arguments use main.py defaults, never the other run's category.
    args.setdefault("dataset", "AmazonReviews2014")
    args.setdefault("category", "Toys_and_Games")
    return args


class TMGRec_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category,
                 checkpoint_path=None, config_dict=None):
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("TMGRec history evaluation currently supports single-process/single-GPU only.")
        # Load weights once in run(), after choosing the checkpoint source.
        super().__init__(model_name, dataset_name, category,
                         checkpoint_path=None, config_dict=config_dict)
        self.checkpoint_path = checkpoint_path
        if self.accelerator.num_processes != 1:
            raise ValueError("TMGRec memory pipeline requires one process.")

    def _loader(self, split, dataset=None, shuffle=False):
        if shuffle:
            batch_size = self.config["train_batch_size"]
        elif split == "test" and self.config.get(
            "log_memory_sample_details", False
        ):
            batch_size = 1
        else:
            batch_size = self.config["eval_batch_size"]
        return DataLoader(
            self.tokenized_datasets[split] if dataset is None else dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.tokenizer.collate_fn[split],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )

    def _log_generation_stats(self, label, stats=None):
        owns_stats = stats is None
        stats = self.model.generation_stats if stats is None else stats
        n, total = stats["samples"], stats["beam_candidates"]
        name = {"baseline_test": "Base evaluation", "memory_test": "Memory evaluation", "memory_build": "Training memory"}[label]
        lines = [
            f"{name}: samples={n}, raw beam candidates={total}",
        ]
        if label == "memory_test":
            bucket = f"Samples with a matching recent-item bucket={stats['bucket_hits']}/{n} (fraction={stats['bucket_hits'] / n if n else 0:.2%})"
            lines.extend([
                "Retrieval statistics (averages include samples with no retrieval):",
                f"  {bucket}",
                f"  Local passing/used={stats['bucket_passed_histories']}/{stats['bucket_used_histories']}, local K={self.model.history_memory.bucket_max_samples}, Mean passing/used per sample={stats['bucket_passed_histories'] / n if n else 0:.6f}/{stats['bucket_used_histories'] / n if n else 0:.6f}",
                f"  Global passing/used={stats['global_passed_histories']}/{stats['global_used_histories']}, global K={self.model.history_memory.global_max_samples}, Mean passing/used per sample={stats['global_passed_histories'] / n if n else 0:.6f}/{stats['global_used_histories'] / n if n else 0:.6f}",
                f"  Total used across branches={stats['used_histories']}, Mean used records per sample={stats['used_histories'] / n if n else 0:.6f}, overlapping records={stats['overlap_histories']}"
                f", Mean overlapping records per sample="
                f"{stats['overlap_histories'] / n if n else 0:.6f}"
                " (overlapping records contribute through both branches)",
            ])
        self.log("\n".join(lines))
        if owns_stats:
            self.model.generation_stats = None

    def _test(self, dataloader, label):
        name = "Base (TMGRec-B)" if label == "baseline_test" else "Memory (TMGRec)"
        self.log(f"Starting independent test pass for {name}")
        self.model.reset_generation_stats()
        self.trainer._test_transition_metrics = {}
        self.trainer._collect_test_comparison = True
        try:
            results = self.trainer.evaluate(dataloader, split="test")
        finally:
            self.trainer._collect_test_comparison = False
        if not hasattr(self, "_test_reports"):
            self._test_reports = {}
        self._test_reports[label] = {
            "Overall": {"count": self.model.generation_stats["samples"], "metrics": dict(results)},
            **self.trainer._test_transition_metrics,
        }
        self._log_generation_stats(label)
        return results

    def _dual_test(self, dataloader):
        """Evaluate base and augmented predictions from one shared encoder and beam pass."""
        self.model.reset_generation_stats()
        start = time.time()
        outputs, reports = self.trainer.evaluate_base_and_memory(dataloader)
        elapsed = time.time() - start
        self._test_reports = {
            "baseline_test": reports["Base"],
            "memory_test": reports["Memory"],
        }
        memory_stats = dict(self.model.generation_stats)
        base_stats = dict.fromkeys(memory_stats, 0)
        base_stats["samples"] = memory_stats["samples"]
        base_stats["beam_candidates"] = (
            memory_stats["samples"] * self.trainer.evaluator.maxk
        )
        self._log_generation_stats("baseline_test", base_stats)
        self._log_generation_stats("memory_test", memory_stats)
        self.model.generation_stats = None
        if not self.config.get("log_efficiency", False):
            self.log(f"Shared Base/Memory encoder and beam time: {elapsed:.2f}s")
        return outputs["Base"], outputs["Memory"]

    def _format_test_comparison(self):
        """Format paired metrics and relative improvements using unrounded values."""
        base = self._test_reports["baseline_test"]
        memory = self._test_reports["memory_test"]
        keys = list(base["Overall"]["metrics"])
        headers = [key.replace("ndcg@", "N@").replace("recall@", "R@") for key in keys]
        rows = []
        for group in dict.fromkeys([*base, *memory]):
            base_group, memory_group = base.get(group), memory.get(group)
            display_group = group.removesuffix(" transition")
            for stage, values in (("Base", base_group), ("Memory", memory_group), ("Lift", None)):
                cells = []
                for key in keys:
                    if stage == "Lift":
                        before = base_group["metrics"].get(key) if base_group is not None else None
                        after = memory_group["metrics"].get(key) if memory_group is not None else None
                        cells.append(f"{(after - before) / before * 100:+.2f}%"
                                     if before is not None and before != 0 and after is not None else "N/A")
                    else:
                        value = values["metrics"].get(key) if values is not None else None
                        cells.append(f"{value:.5f}" if value is not None else "N/A")
                count = str(values["count"]) if values is not None else "-"
                rows.append([display_group, stage, count, *cells])
        header = ["Group", "Stage", "Samples", *headers]
        widths = [max(len(row[column]) for row in [header, *rows]) for column in range(len(header))]

        def render(row):
            return " | ".join(cell.ljust(widths[column]) if column < 2 else cell.rjust(widths[column])
                              for column, cell in enumerate(row))

        return "\n".join(["Metric comparison (Base=standard, Memory=augmented; Lift=(Memory/Base-1)*100%)",
                          render(header), *map(render, rows)])

    def _memory_training_dataset(self):
        return self.tokenized_datasets["train"]

    def _memory_from_payload(self, payload):
        # Keep the index in memory and build it from this run's training histories.
        return HistoryMemory(
            payload,
            threshold=float(self.config["retrieval_threshold"]),
            bucket_max_samples=int(
                self.config["retrieval_bucket_max_samples"]
            ),
            global_max_samples=int(
                self.config["retrieval_global_max_samples"]
            ),
            ivf_nlist=int(self.config["retrieval_global_ivf_nlist"]),
            ivf_nprobe=int(self.config["retrieval_global_ivf_nprobe"]),
            ivf_candidates=int(
                self.config["retrieval_global_ivf_candidates"]
            ),
            ivf_seed=int(self.config["retrieval_global_ivf_seed"]),
            global_backend=self.config["retrieval_global_backend"],
            device=next(self.model.parameters()).device,
            ivf_index_path=None,
        )

    @torch.no_grad()
    def _build_memory(self):
        self.model.eval()
        self.model.memory_enabled = False
        # Build support records exclusively from training windows.
        dataset = self._memory_training_dataset()
        loader = self._loader("train", dataset=dataset)
        fields = {name: [] for name in (
            "history_repr", "retrieval_key", "confidence",
            "target_item_ids",
            "recent_item_ids", "beam_item_ids",
        )}
        self.model.reset_generation_stats()
        device = next(self.model.parameters()).device
        for batch in tqdm(loader, desc="TMGRec build training memory"):
            batch = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                     for name, value in batch.items()}
            details = self.model.generate_beam_details(batch, n_return_sequences=10)
            targets = self.model._extract_target_items(batch["labels"], batch["input_ids"].size(0))
            target_repr = self.model.prepare_eval_item_representations()[targets]
            retrieval_key = (details["history_repr"] + target_repr) * 0.5
            confidence = (
                details["history_repr"] * target_repr
            ).sum(dim=-1).clamp_min(0)
            values = (
                details["history_repr"], retrieval_key, confidence,
                targets, details["recent_item_ids"],
                details["item_ids"],
            )
            for name, value in zip(fields, values):
                fields[name].append(value.detach().cpu())
        if not fields["history_repr"]:
            raise ValueError("Cannot build TMGRec memory from an empty training split.")
        payload = {name: torch.cat(values, dim=0) for name, values in fields.items()}
        return self._memory_from_payload(payload)

    def _stage_one_checkpoint(self):
        """Prefer explicit weights, then our snapshot, then a matching TMGRec_B run."""
        if self.checkpoint_path is not None:
            source = Path(self.checkpoint_path).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Cannot load missing checkpoint: {source}")
            return source, "external"
        dedicated = (Path(self.raw_dataset.cache_dir).resolve()
                     / "processed" / "TMGRec" / "history_memory" / "model.pth")
        if dedicated.is_file():
            return dedicated, "tmgrec"

        expected = _stage_one_args(Path(self.trainer.saved_model_ckpt))
        if expected is not None and expected["model"] == "TMGRec":
            expected.update(model="TMGRec_B", dataset=self.config["dataset"],
                            category=self.config["category"])
            directory = Path(self.config["ckpt_dir"]).expanduser() / "TMGRec_B"
            matches = (path for path in directory.glob("*.pth")
                       if path.is_file() and _stage_one_args(path) == expected)
            latest = max(matches, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
            if latest is not None:
                return latest.resolve(), "tmgrec_b"
        return None, None

    def run(self):
        # Memory construction and test evaluation use the test beam width.
        self.model.num_beams = self.model.test_num_beams
        if self.model.num_beams < max(10, self.trainer.evaluator.maxk):
            raise ValueError("TMGRec requires num_beams >= max(10, evaluation topk).")
        if not -1 <= float(self.config["retrieval_threshold"]) <= 1:
            raise ValueError("retrieval_threshold must be between -1 and 1.")
        for name in (
            "retrieval_bucket_max_samples",
            "retrieval_global_max_samples",
        ):
            if int(self.config[name]) < 0:
                raise ValueError(f"{name} must be non-negative.")
        for name in (
            "retrieval_global_ivf_nlist",
            "retrieval_global_ivf_nprobe",
            "retrieval_global_ivf_candidates",
        ):
            if int(self.config[name]) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.config["retrieval_global_backend"] not in {"ivf", "flat"}:
            raise ValueError("retrieval_global_backend must be 'ivf' or 'flat'.")
        if (int(self.config["retrieval_global_ivf_candidates"])
                < int(self.config["retrieval_global_max_samples"])):
            raise ValueError(
                "retrieval_global_ivf_candidates must be no smaller than "
                "retrieval_global_max_samples."
            )
        checkpoint, checkpoint_source = self._stage_one_checkpoint()
        reused_stage_one = checkpoint is not None
        if checkpoint_source == "tmgrec":
            best_epoch, best_val_score = None, None
            self.log(f"Reusing the model snapshot; skipping training: {checkpoint}")
        elif checkpoint_source == "tmgrec_b":
            best_epoch, best_val_score = None, None
            self.log(f"Matched TMGRec_B checkpoint by CLI arguments, skipping training: {checkpoint}")
        elif checkpoint_source == "external":
            best_epoch, best_val_score = None, None
            self.log(f"Using supplied weights; skipping training and rebuilding memory: {checkpoint}")
        else:
            self.log("No model snapshot found; starting model training")
            best_epoch, best_val_score = self.trainer.fit(
                self._loader("train", shuffle=True), self._loader("val"),
            )
            checkpoint = (
                Path(self.raw_dataset.cache_dir).resolve()
                / "processed" / "TMGRec" / "history_memory" / "model.pth"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Training did not produce a model snapshot: {checkpoint}"
                )
        # Restore the trainer-owned model with strict state-dictionary validation.
        self.model = self.accelerator.unwrap_model(self.trainer.model)
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=checkpoint_source == "tmgrec_b",
        )
        if not isinstance(state, dict) or "history_repr" in state:
            raise ValueError("Expected a model state dictionary, not a memory-vector payload.")
        self.model.load_state_dict(state, strict=True)
        del state
        if checkpoint_source in {"external", "tmgrec_b"}:
            # Only an explicit checkpoint may replace an existing snapshot.
            cache = HistoryMemoryCache(
                self.raw_dataset.cache_dir, checkpoint,
                self.tokenizer.max_history_sequence_len, self.model.num_beams,
            )
            cache.save_checkpoint()
        if reused_stage_one:
            self.model = self.accelerator.prepare_model(
                self.model, evaluation_mode=True
            )
        self.trainer.model = self.model
        self.model = self.accelerator.unwrap_model(self.model)
        self.model.eval()
        test_loader = self.accelerator.prepare(self._loader("test"))
        self.model.memory_enabled = False
        separate_tests = self.config.get("log_efficiency", False)
        device = next(self.model.parameters()).device
        cuda_devices = [device] if device.type == "cuda" else []
        # SID collisions use random tie-breaking. Both test passes start from
        # the same RNG state, independent of how many training windows we index.
        if separate_tests:
            with torch.random.fork_rng(devices=cuda_devices):
                baseline_results = self._test(test_loader, "baseline_test")

        with torch.random.fork_rng(devices=cuda_devices, enabled=separate_tests):
            if cuda_devices:
                torch.cuda.synchronize(device)
            memory_start = time.perf_counter()
            self.model.prepare_eval_item_representations()
            self.model.history_memory = self._build_memory()
            if cuda_devices:
                torch.cuda.synchronize(device)
            memory_seconds = time.perf_counter() - memory_start
        self.log(f"Memory Build (s) : {memory_seconds:.4f} (including retrieval index)")
        self._log_generation_stats("memory_build")
        self.model.memory_enabled = True
        index_description = (
            self.model.history_memory.global_index.description
            if self.model.history_memory.global_index is not None
            else "disabled"
        )
        self.log(
            f"Memory evaluation settings:\n"
            "  Retrieval=mean-key inner product (key=(h_i+t_i)/2, without renormalization)\n"
            f"  Shared local/global threshold={self.config['retrieval_threshold']}\n"
            f"  Maximum local records={self.config['retrieval_bucket_max_samples']} records\n"
            f"  Maximum global records={self.config['retrieval_global_max_samples']} (overlap with local records is retained)\n"
            f"  Global index={index_description}\n"
            "  Candidate union=current beam + retrieved targets + retrieved beams\n"
            f"  Entropy temperature={self.config['retrieval_entropy_temperature']} (computed at inference for the query and retrieved histories)\n"
            "  Entropy weight=exp(-cosine softmax entropy on the union), range [1/M,1] for M valid candidates\n"
            "  Final score=E_u * current cosine similarity + "
            "[clip(retrieval score,0,1) * max(history-target cosine,0) * E_i]"
            " * history cosine similarity (augmented reranking enabled)"
        )
        if separate_tests:
            test_results = self._test(test_loader, "memory_test")
        else:
            baseline_results, test_results = self._dual_test(test_loader)

        runtime = self.model.history_memory.runtime_stats
        self.log(
            "Retrieval time: "
            f"local exact={runtime['bucket_seconds']:.4f}s, "
            f"Global index={runtime['global_seconds']:.4f}s, "
            f"batches={runtime['calls']}"
        )

        self.log("\n" + self._format_test_comparison())

        lift = " | ".join(
            f"{key}={(test_results[key] - before) / before * 100:+.2f}%" if before != 0 else f"{key}=N/A"
            for key, before in baseline_results.items()
        )
        summary_lines = [f"Base   Test Results: {baseline_results}",
                         f"Memory Test Results: {test_results}", f"Lift (%): {lift}"]
        for line in summary_lines:
            self.log(line)
        if self.accelerator.is_main_process:
            print("\n".join(summary_lines), flush=True)
        self.trainer.end()
        return {
            "best_epoch": best_epoch, "best_val_score": best_val_score,
            "baseline_test_results": baseline_results, "test_results": test_results,
        }
