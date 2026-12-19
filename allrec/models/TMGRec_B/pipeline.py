# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 TMGRec contributors.

"""Use supplied checkpoints for test-only evaluation."""

from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline


class TMGRec_B_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category,
                 checkpoint_path=None, config_dict=None):
        checkpoint = None
        if checkpoint_path is not None:
            checkpoint = Path(checkpoint_path).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Cannot load missing checkpoint: {checkpoint}")

        # Keep checkpoint loading local and validate weights before evaluation.
        super().__init__(model_name, dataset_name, category,
                         checkpoint_path=None, config_dict=config_dict)
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=True)
            self.checkpoint_path = str(checkpoint)
            self.log(f"Loaded model checkpoint: {checkpoint}")

    def run(self):
        if self.checkpoint_path is None:
            return super().run()

        # Supplied weights are evaluated without training or validation loaders.
        test_dataloader = DataLoader(
            self.tokenized_datasets["test"],
            batch_size=self.config["eval_batch_size"],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn["test"],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )
        self.log(f"Test dataloader has record num: {len(self.tokenized_datasets['test'])}")
        self.log("Checkpoint supplied; skipping training and validation.")
        self.model.eval()
        self.model, test_dataloader = self.accelerator.prepare(
            self.model, test_dataloader,
        )
        self.trainer.model = self.model

        start = time.time()
        test_results = self.trainer.evaluate(test_dataloader, split="test")
        if not self.config.get("log_efficiency", False):
            self.log(f"Test time consumed: {time.time() - start:.2f} seconds")
        self.log(f"Test Results: {test_results}")
        self.trainer.end()
        return {
            "best_epoch": None,
            "best_val_score": None,
            "test_results": test_results,
        }
