from datetime import datetime
import os
import time

from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline as DefaultPipeline
from allrec.utils import Colors, get_config, get_file_name


class OMG_Pipeline(DefaultPipeline):
    """OMG stage-aware pipeline supporting SFT, one-pass SFT+RL, and RL-only."""

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        category: str,
        checkpoint_path: str = None,
        config_dict: dict = None,
    ):
        merged_config_dict = dict(config_dict) if config_dict else {}
        preview_config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_dict=merged_config_dict,
        )
        deprecated_stage_keys = [
            key
            for key in ("rl_enable", "rl_only")
            if key in preview_config
        ]
        if deprecated_stage_keys:
            raise ValueError(
                "OMG no longer supports stage booleans "
                f"{deprecated_stage_keys}; use train_stage=sft, sft_rl, or rl."
            )

        train_stage = str(
            preview_config.get("train_stage", "sft_rl")
        ).strip().lower()
        if train_stage not in {"sft", "sft_rl", "rl"}:
            raise ValueError(
                "OMG train_stage must be one of: sft, sft_rl, rl. "
                f"Got train_stage={preview_config.get('train_stage')}."
            )
        configured_rl_checkpoint = preview_config.get("rl_checkpoint_path")
        if checkpoint_path and train_stage != "rl":
            raise ValueError(
                "OMG --checkpoint is only valid when train_stage='rl'."
            )
        if configured_rl_checkpoint and train_stage != "rl":
            raise ValueError(
                "OMG rl_checkpoint_path is only valid when train_stage='rl'."
            )
        rl_start_checkpoint = None
        if train_stage == "rl":
            rl_start_checkpoint = checkpoint_path or configured_rl_checkpoint
            if not rl_start_checkpoint:
                raise ValueError(
                    "OMG train_stage='rl' requires --checkpoint or "
                    "rl_checkpoint_path."
                )

        preview_config.update(
            {
                "model": model_name,
                "dataset": dataset_name,
                "category": category,
                "train_stage": train_stage,
            }
        )
        self._validate_generated_checkpoint_names(preview_config)

        if rl_start_checkpoint is not None:
            rl_start_checkpoint = self._validate_checkpoint_file(
                rl_start_checkpoint,
                "RL start",
            )

        merged_config_dict["train_stage"] = train_stage
        auto_find_unused = (
            not bool(preview_config.get("use_item_embedding", True))
            and "ddp_find_unused_parameters" not in merged_config_dict
        )
        if auto_find_unused:
            merged_config_dict["ddp_find_unused_parameters"] = True

        super().__init__(
            model_name=model_name,
            dataset_name=dataset_name,
            category=category,
            checkpoint_path=None,
            config_dict=merged_config_dict,
        )
        self.checkpoint_path = checkpoint_path
        self.rl_start_checkpoint_path = rl_start_checkpoint

        if auto_find_unused:
            self.log(
                "[OMG] use_item_embedding=False; "
                "ddp_find_unused_parameters=True was set automatically."
            )

    def _build_dataloader(self, split: str, batch_size: int, shuffle: bool = False):
        return DataLoader(
            self.tokenized_datasets[split],
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.tokenizer.collate_fn[split],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )

    def _prepare_evaluation_dataloader(self, dataloader):
        if getattr(self.trainer, "_policy_model_is_prepared", False):
            return self.accelerator.prepare(dataloader)
        self.trainer.model, dataloader = self.accelerator.prepare(
            self.trainer.model,
            dataloader,
        )
        self.model = self.trainer.model
        self.trainer._policy_model_is_prepared = True
        return dataloader

    @staticmethod
    def _validate_checkpoint_file(checkpoint_path: str, label: str) -> str:
        checkpoint_path = os.path.abspath(
            os.path.expanduser(str(checkpoint_path))
        )
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"OMG {label} checkpoint must be a model file: "
                f"{checkpoint_path}"
            )
        return checkpoint_path

    @classmethod
    def _validate_generated_checkpoint_names(cls, config: dict) -> None:
        checkpoint_dir = os.path.abspath(
            os.path.expanduser(
                os.path.join(
                    str(config["ckpt_dir"]),
                    str(config["model"]),
                )
            )
        )
        name_max = cls._get_filesystem_name_max(checkpoint_dir)
        train_stage = config["train_stage"]
        checkpoint_suffixes = []
        if train_stage in {"sft", "sft_rl"}:
            checkpoint_suffixes.append(("SFT", ".pth"))
        if train_stage in {"sft_rl", "rl"}:
            checkpoint_suffixes.append(("RL", ".rl.pth"))

        for label, suffix in checkpoint_suffixes:
            checkpoint_name = get_file_name(config, suffix=suffix)
            checkpoint_name_bytes = len(os.fsencode(checkpoint_name))
            if checkpoint_name_bytes > name_max:
                raise ValueError(
                    f"OMG {label} checkpoint filename is too long: "
                    f"{checkpoint_name_bytes} bytes, filesystem limit is "
                    f"{name_max} bytes. Shorten command-line arguments or use "
                    "a shorter relative --checkpoint/rl_checkpoint_path."
                )

    @staticmethod
    def _get_filesystem_name_max(target_directory: str) -> int:
        existing_directory = target_directory
        while not os.path.exists(existing_directory):
            parent_directory = os.path.dirname(existing_directory)
            if parent_directory == existing_directory:
                return 255
            existing_directory = parent_directory
        try:
            return int(os.pathconf(existing_directory, "PC_NAME_MAX"))
        except (OSError, ValueError):
            return 255

    def _log_metric_dict(self, title: str, results: dict):
        if not self.accelerator.is_main_process:
            return
        for key in results:
            print(f"{Colors.GREEN}{key}: {Colors.MAGENTA}{results[key]:.5f}{Colors.RESET}", end="")
            if key == list(results.keys())[-1]:
                print()
        self.log(f"{title}: {results}")

    def run(self):
        self.log(
            f"[OMG] Pipeline start: train_stage={self.config['train_stage']}."
        )
        train_dataloader = self._build_dataloader(
            "train",
            batch_size=self.config["train_batch_size"],
            shuffle=True,
        )
        val_dataloader = self._build_dataloader(
            "val",
            batch_size=self.config["eval_batch_size"],
            shuffle=False,
        )
        test_dataloader = self._build_dataloader(
            "test",
            batch_size=self.config["eval_batch_size"],
            shuffle=False,
        )
        self.log(f'Train dataloader has record num: {len(self.tokenized_datasets["train"])}')
        self.log(f'Validation dataloader has record num: {len(self.tokenized_datasets["val"])}')
        self.log(f'Test dataloader has record num: {len(self.tokenized_datasets["test"])}')

        train_stage = self.config["train_stage"]
        run_sft = train_stage in {"sft", "sft_rl"}
        run_rl = train_stage in {"sft_rl", "rl"}

        sft_best_epoch = None
        sft_best_val_score = None
        sft_checkpoint = None
        if run_sft:
            (
                sft_best_epoch,
                sft_best_val_score,
            ) = self.trainer.fit(train_dataloader, val_dataloader)
            self.accelerator.wait_for_everyone()
            if sft_best_epoch <= 0:
                raise RuntimeError("OMG SFT did not select a best checkpoint. Check validation scores.")
            sft_checkpoint = self._validate_checkpoint_file(
                self.trainer.sft_checkpoint_path,
                "SFT best",
            )
            self.trainer.load_checkpoint(sft_checkpoint)
            evaluation_title = "OMG SFT Test Results"
            evaluation_split = "test"
        else:
            self.trainer.load_checkpoint(self.rl_start_checkpoint_path)
            evaluation_title = "OMG RL Start Test Results"
            evaluation_split = "rl_start_test"

        prepared_test_dataloader = self._prepare_evaluation_dataloader(
            test_dataloader
        )
        evaluation_start_time = time.time()
        initial_test_results = self.trainer.evaluate(
            prepared_test_dataloader,
            split=evaluation_split,
        )
        if not self.config.get("log_efficiency", False):
            self.log(
                f"{evaluation_title} time consumed: "
                f"{time.time() - evaluation_start_time:.2f} seconds"
            )
        self._log_metric_dict(evaluation_title, initial_test_results)

        if not run_rl:
            self.trainer.end()
            return {
                "train_stage": train_stage,
                "sft_best_epoch": sft_best_epoch,
                "sft_best_val_score": sft_best_val_score,
                "sft_checkpoint": sft_checkpoint,
                "sft_test_results": initial_test_results,
                "rl_start_checkpoint": None,
                "rl_start_test_results": None,
                "rl_checkpoint": None,
                "rl_test_results": None,
            }

        rl_start_checkpoint = (
            sft_checkpoint
            if train_stage == "sft_rl"
            else self.rl_start_checkpoint_path
        )
        self.log(f"[OMG RL] Start from checkpoint: {rl_start_checkpoint}")
        self.trainer.load_checkpoint(rl_start_checkpoint)
        self.trainer.build_reference_policy()

        with self.accelerator.main_process_first():
            filtered_train_dataset = self.accelerator.unwrap_model(
                self.trainer.model
            ).filter_rl_training_samples(self.tokenized_datasets["train"])

        rl_train_dataloader = DataLoader(
            filtered_train_dataset,
            batch_size=int(
                self.config.get(
                    "rl_train_batch_size",
                    self.config["train_batch_size"],
                )
            ),
            shuffle=True,
            collate_fn=self.tokenizer.collate_fn["train"],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )
        rl_val_dataloader = DataLoader(
            self.tokenized_datasets["val"],
            batch_size=int(
                self.config.get(
                    "rl_eval_batch_size",
                    self.config["eval_batch_size"],
                )
            ),
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn["val"],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )
        rl_best_epoch, rl_best_val_score = self.trainer.fit_rl(
            rl_train_dataloader,
            rl_val_dataloader,
        )

        self.accelerator.wait_for_everyone()
        rl_checkpoint = None
        if rl_best_epoch > 0 and os.path.exists(self.trainer.rl_best_checkpoint_path):
            rl_checkpoint = self.trainer.rl_best_checkpoint_path
            self.trainer.load_checkpoint(
                rl_checkpoint
            )
        else:
            self.log(
                "[OMG RL] RL checkpoint was not saved; "
                "evaluating current policy weights.",
                level="warning",
            )

        rl_test_dataloader = DataLoader(
            self.tokenized_datasets["test"],
            batch_size=int(
                self.config.get(
                    "rl_eval_batch_size",
                    self.config["eval_batch_size"],
                )
            ),
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn["test"],
            num_workers=self.config["data_loader_num_workers"],
            pin_memory=self.config["pin_memory"],
        )
        prepared_rl_test_dataloader = self.accelerator.prepare(rl_test_dataloader)
        evaluation_start_time = time.time()
        rl_test_results = self.trainer.evaluate(prepared_rl_test_dataloader, split="rl_test")
        if not self.config.get("log_efficiency", False):
            self.log(
                "RL test time consumed: "
                f"{time.time() - evaluation_start_time:.2f} seconds"
            )
        self._log_metric_dict("OMG RL Test Results", rl_test_results)

        if self.accelerator.is_main_process:
            completion_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.log(f"时间日期：{completion_time}")
            print(f"时间日期：{completion_time}")

        self.trainer.end()
        return {
            "train_stage": train_stage,
            "sft_best_epoch": sft_best_epoch,
            "sft_best_val_score": sft_best_val_score,
            "sft_checkpoint": sft_checkpoint,
            "sft_test_results": (
                initial_test_results
                if train_stage == "sft_rl"
                else None
            ),
            "rl_start_checkpoint": rl_start_checkpoint,
            "rl_start_test_results": (
                initial_test_results
                if train_stage == "rl"
                else None
            ),
            "rl_best_epoch": rl_best_epoch,
            "rl_best_val_score": rl_best_val_score,
            "rl_checkpoint": rl_checkpoint,
            "rl_test_results": rl_test_results,
        }
