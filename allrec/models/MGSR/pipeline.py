"""MGSR pipeline with checkpoint-safe evaluation on the AllRec scaffold."""

from __future__ import annotations

from datetime import datetime
import time

import torch
from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline as DefaultPipeline
from allrec.utils import Colors


class MGSR_Pipeline(DefaultPipeline):
    """Keep MGSR's prepared trainer model in sync for final evaluation."""

    def _build_dataloader(self, split: str, batch_size: int, shuffle: bool):
        return DataLoader(
            self.tokenized_datasets[split],
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.tokenizer.collate_fn[split],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )

    def run(self):
        if self.checkpoint_path is None:
            train_dataloader = self._build_dataloader(
                "train", self.config["train_batch_size"], shuffle=True
            )
            val_dataloader = self._build_dataloader(
                "val", self.config["eval_batch_size"], shuffle=False
            )
            self.log(f'Train dataloader has record num: {len(self.tokenized_datasets["train"])}')
            self.log(f'Validation dataloader has record num: {len(self.tokenized_datasets["val"])}')
        test_dataloader = self._build_dataloader(
            "test", self.config["eval_batch_size"], shuffle=False
        )
        self.log(f'Test dataloader has record num: {len(self.tokenized_datasets["test"])}')

        if self.checkpoint_path is None:
            best_epoch, best_val_score = self.trainer.fit(
                train_dataloader, val_dataloader
            )
        else:
            best_epoch, best_val_score = None, None
        self.accelerator.wait_for_everyone()

        if self.checkpoint_path is None:
            model = self.accelerator.unwrap_model(self.trainer.model)
            state = torch.load(
                self.trainer.saved_model_ckpt,
                map_location=self.accelerator.device,
                weights_only=False,
            )
            model.load_state_dict(state)
            if self.accelerator.is_main_process:
                self.log(
                    f"Loaded best model checkpoint from "
                    f"{self.trainer.saved_model_ckpt}"
                )

            test_dataloader = self.accelerator.prepare(test_dataloader)
            self.model = self.trainer.model
        else:
            self.model, test_dataloader = self.accelerator.prepare(self.model, test_dataloader)
            self.trainer.model = self.model

        start_time = time.time()
        test_results = self.trainer.evaluate(test_dataloader)
        if not self.config.get("log_efficiency", False):
            self.log(f"Test time consumed: {time.time() - start_time:.2f} seconds")

        if self.accelerator.is_main_process:
            for key in test_results:
                print(
                    f"{Colors.GREEN}{key}: {Colors.MAGENTA}"
                    f"{test_results[key]:.5f}{Colors.RESET}",
                    end="",
                )
                if key == list(test_results.keys())[-1]:
                    print()
            self.log(f"Test Results: {test_results}")
            self.log(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        self.trainer.end()
        return {
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "test_results": test_results,
        }
