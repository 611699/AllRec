"""Dedicated AllRec pipeline for the independent LCRec adapter."""

from __future__ import annotations

import os
import logging
from logging import getLogger
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

from allrec.utils import (
    get_config,
    get_dataset,
    init_device,
    init_seed,
    maybe_log_custom_pipeline,
    sync_run_time,
)

from .cache import LCRecCacheManager
from .eval import evaluate_lcrec
from .hf_utils import checkpoint_suffix, secure_run_file_name
from .trainer import train_lcrec


class LCRec_Pipeline:
    """Qwen item indexing, six-task SFT, and grouped Beam evaluation."""

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        category: str,
        checkpoint_path: str = None,
        config_dict: dict = None,
    ):
        if dataset_name != "AmazonReviews2014":
            raise ValueError(
                f"LCRec 依赖 AmazonReviews2014 的原始评论文件，不支持 {dataset_name}。"
            )
        self.config = get_config(model_name, dataset_name, config_dict)
        self.config.update(
            {"model": model_name, "dataset": dataset_name, "category": category}
        )
        self.checkpoint_path = checkpoint_path
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        handlers = None
        if world_size > 1:
            handlers = [
                DistributedDataParallelKwargs(
                    find_unused_parameters=bool(
                        self.config.get("ddp_find_unused_parameters", False)
                    )
                )
            ]
        self.accelerator = Accelerator(kwargs_handlers=handlers)
        self.config["accelerator"] = self.accelerator
        self.config["device"], self.config["use_ddp"] = init_device()
        init_seed(self.config["rand_seed"], self.config["reproducibility"])
        sync_run_time(self.config)
        self._init_secure_logger()
        self.logger = getLogger()
        maybe_log_custom_pipeline(type(self), self.config)
        self._log_sanitized_config()

        with self.accelerator.main_process_first():
            self.raw_dataset = get_dataset(dataset_name, model_name=model_name)(
                self.config
            )
            self.raw_dataset.split()
            self.logger.info("%s", self.raw_dataset)
            self.cache_bundle = LCRecCacheManager(
                self.config, self.raw_dataset, self.logger
            ).prepare()
        self.accelerator.wait_for_everyone()

    def _log_sanitized_config(self):
        sanitized = {}
        for key, value in self.config.items():
            if key == "accelerator":
                continue
            if "key" in key.lower() and "api" in key.lower():
                sanitized[key] = "***" if value else ""
            else:
                sanitized[key] = value
        self.logger.info("[LCRec] Config (secrets redacted): %s", sanitized)

    def _init_secure_logger(self):
        """Create a log path that never embeds CLI arguments or API secrets."""
        log_dir = (
            Path(self.config["log_dir"])
            / "LCRec"
            / str(self.config["dataset"])
            / str(self.config["category"])
        )
        log_name = secure_run_file_name(self.config, suffix=".log")
        if not self.checkpoint_path:
            secure_run_file_name(self.config, suffix=checkpoint_suffix(self.config))
        if self.accelerator.is_main_process:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / log_name
            handler = logging.FileHandler(log_path)
            handler.setLevel(logging.INFO)
            logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
        else:
            logging.basicConfig(
                level=logging.INFO, handlers=[logging.NullHandler()], force=True
            )

    def run(self):
        training = train_lcrec(
            config=self.config,
            dataset=self.raw_dataset,
            bundle=self.cache_bundle,
            checkpoint_path=self.checkpoint_path,
            logger=self.logger,
        )
        self.accelerator.wait_for_everyone()
        groups = evaluate_lcrec(
            config=self.config,
            model=training.model,
            tokenizer=training.tokenizer,
            dataset=self.raw_dataset,
            bundle=self.cache_bundle,
            checkpoint=training.checkpoint,
            logger=self.logger,
        )
        if self.accelerator.is_main_process:
            self.logger.info(
                "[LCRec] Finished | checkpoint=%s | train=%d | val=%d",
                training.checkpoint,
                training.train_examples,
                training.validation_examples,
            )
        return {
            "checkpoint": training.checkpoint,
            "train_examples": training.train_examples,
            "validation_examples": training.validation_examples,
            "test_results": groups,
        }
