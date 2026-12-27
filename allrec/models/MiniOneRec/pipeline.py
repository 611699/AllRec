# 本文件是 AllRec 识别 MiniOneRec 时调用的专用 pipeline:
# 负责数据切分、SID/prompt cache 准备、SFT、自动评估和可选 RL。
from __future__ import annotations

import os
from datetime import datetime
from logging import getLogger

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, broadcast_object_list

from allrec.models.MiniOneRec.cache import MiniOneRecCacheManager, resolve_semantic_reward_modality
from allrec.models.MiniOneRec.data import validate_compact_scratch_config
from allrec.models.MiniOneRec.eval import evaluate_checkpoint
from allrec.models.MiniOneRec.trainer import (
    MiniOneRecStageRunner,
    _format_colored_metrics_for_console,
    _format_metrics_for_log,
)
from allrec.utils import (
    get_config,
    get_dataset,
    init_device,
    init_logger,
    init_seed,
    log,
    maybe_log_custom_pipeline,
)


class MiniOneRec_Pipeline:
    """
    MiniOneRec-specific pipeline.

    It keeps AllRec's dataset split/window semantics, but uses MiniOneRec's
    SID strings, LLM prompt cache, SFT, optional GRPO RL, and constrained
    decoding evaluation.
    """

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        category: str,
        checkpoint_path: str = None,
        config_dict: dict = None,
    ):
        if dataset_name == "MicroLens":
            raise ValueError(
                "MiniOneRec 暂不支持 MicroLens，标题任务和 RL 奖励所需的额外模态尚未适配。"
            )
        self.config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_dict=config_dict,
        )
        self.config["model"] = model_name
        self.config["dataset"] = dataset_name
        self.config["category"] = category
        train_stage = str(self.config.get("train_stage", "sft_rl")).strip().lower()
        # 超参数说明：train_stage=sft 只做监督微调；sft_rl 先 SFT 后 RL；rl 从外部 checkpoint 接续 RL。
        if train_stage not in {"sft", "sft_rl", "rl"}:
            raise ValueError(
                "MiniOneRec train_stage must be one of: sft, sft_rl, rl. "
                f"Got train_stage={self.config.get('train_stage')}."
            )
        self.config["train_stage"] = train_stage
        validate_compact_scratch_config(self.config)
        self.checkpoint_path = checkpoint_path
        os.environ["ACCELERATE_USE_DEEPSPEED"] = "false"
        os.environ.pop("ACCELERATE_DEEPSPEED_CONFIG_FILE", None)

        world_size = int(os.environ.get("WORLD_SIZE", 1))
        kwargs_handlers = None
        if world_size > 1:
            # 超参数说明：ddp_find_unused_parameters 传给 DDP，用于含冻结参数或条件分支的模型。
            kwargs_handlers = [
                DistributedDataParallelKwargs(
                    find_unused_parameters=bool(self.config.get("ddp_find_unused_parameters", False))
                )
            ]
        self.accelerator = Accelerator(kwargs_handlers=kwargs_handlers)
        self.config["accelerator"] = self.accelerator
        self.config["device"], self.config["use_ddp"] = init_device()
        run_id = (
            datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            if self.accelerator.is_main_process else None
        )
        # run_id 使本次 prompt/hf_run cache 隔离；多进程下需要广播，保证所有 worker 使用同一路径。
        if self.accelerator.num_processes > 1:
            run_id = broadcast_object_list([run_id], from_process=0)[0]
        self.config["minionerec_run_id"] = run_id

        init_seed(self.config["rand_seed"], self.config["reproducibility"])
        init_logger(self.config)
        self.logger = getLogger()
        if dataset_name == "Yelp":
            message = (
                "MiniOneRec 暂不支持 Yelp，包括仅使用 seq_sid 的配置。"
                "Yelp 提供商户名称 name，未适配物品标题 title。"
                "为避免训练时跳过标题任务，当前统一禁用该组合。"
            )
            self.log(message, level="error")
            raise ValueError(message)
        reward_modality = resolve_semantic_reward_modality(self.config)
        if reward_modality in {"image", "multimodal"} and dataset_name in {"AmazonReviews2023", "MovieLens"}:
            message = (
                f"MiniOneRec 的 RL 语义奖励需要图片（实际模态为 {reward_modality}），"
                f"{dataset_name} 未提供图片。请使用 rl_semantic_reward_modality=text 或关闭 semantic 奖励。"
            )
            self.log(message, level="error")
            raise ValueError(message)
        maybe_log_custom_pipeline(type(self), self.config)
        self.log_config(self.config)

        with self.accelerator.main_process_first():
            if self.config.get("use_swanlab") and self.accelerator.is_main_process:
                from swanlab import init as swanlab_init

                swanlab_init(
                    project="AllRec",
                    workspace="A611699",
                    config=self.config,
                )

        with self.accelerator.main_process_first():
            self.raw_dataset = get_dataset(dataset_name, model_name=model_name)(self.config)
            self.log(self.raw_dataset)
            # split_datasets: dict[str, Iterable[dict]]，每条 row 至少包含 user 与 item_seq。
            self.split_datasets = self.raw_dataset.split()

        cache_manager = MiniOneRecCacheManager(
            self.config,
            self.raw_dataset,
            self.split_datasets,
            self.logger,
        )
        if self.accelerator.is_main_process:
            self.cache_bundle = cache_manager.prepare()
        else:
            # 非主进程只等待主进程完成 cache 构建，避免重复写 JSONL/SID 文件。
            cache_manager.wait_until_ready()
            self.cache_bundle = cache_manager.prepare()
        self.accelerator.wait_for_everyone()

        self.runner = MiniOneRecStageRunner(self.config, self.cache_bundle, self.logger)

    def run(self):
        # 方法说明：按 train_stage 调度 SFT、SFT 后评估、可选 RL 和 RL 后评估。
        self.log("[MiniOneRec] Pipeline start.")
        train_stage = self.config["train_stage"]
        if self.checkpoint_path and train_stage != "rl":
            raise ValueError(
                "MiniOneRec --checkpoint is only valid when train_stage='rl'."
            )
        if self.config.get("rl_checkpoint_path") and train_stage != "rl":
            raise ValueError(
                "MiniOneRec rl_checkpoint_path is only valid when train_stage='rl'."
            )

        if train_stage == "rl":
            sft_checkpoint = self._resolve_rl_start_checkpoint()
            self.log(f"[MiniOneRec RL] Skip SFT and start from checkpoint: {sft_checkpoint}")
        else:
            sft_checkpoint = self.runner.run_sft()
        self.accelerator.wait_for_everyone()

        initial_results = None
        if train_stage != "rl":
            initial_results = evaluate_checkpoint(
                self.config,
                self.cache_bundle,
                sft_checkpoint,
                split="test",
                accelerator=self.accelerator,
            )
            if self.accelerator.is_main_process:
                self._print_results("MiniOneRec SFT Test", initial_results)
            self.accelerator.wait_for_everyone()

        rl_results = None
        rl_checkpoint = None
        if train_stage in {"sft_rl", "rl"}:
            rl_start_checkpoint = (
                sft_checkpoint
                if train_stage == "rl"
                else self._validate_checkpoint_directory(sft_checkpoint, "RL start")
            )
            self.log(f"[MiniOneRec RL] Start model checkpoint: {rl_start_checkpoint}")
            rl_checkpoint = self.runner.run_rl(rl_start_checkpoint)
            self.accelerator.wait_for_everyone()
            if train_stage == "rl":
                initial_results = evaluate_checkpoint(
                    self.config,
                    self.cache_bundle,
                    sft_checkpoint,
                    split="test",
                    accelerator=self.accelerator,
                )
                if self.accelerator.is_main_process:
                    self._print_results("MiniOneRec RL Start Test", initial_results)
                self.accelerator.wait_for_everyone()
            rl_results = evaluate_checkpoint(
                self.config,
                self.cache_bundle,
                rl_checkpoint,
                split="test",
                accelerator=self.accelerator,
            )
            if self.accelerator.is_main_process:
                self._print_results("MiniOneRec RL Test", rl_results)
            self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            finish_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            self.log(f"[MiniOneRec] Finished at {finish_time}")
            self.log(f"时间日期：{finish_time}")
            print(f"时间日期：{finish_time}")
            if train_stage == "rl":
                self.log(f"[MiniOneRec] RL start checkpoint: {sft_checkpoint}")
            else:
                self.log(f"[MiniOneRec] SFT checkpoint: {sft_checkpoint}")
            if rl_checkpoint is not None:
                self.log(f"[MiniOneRec] RL checkpoint: {rl_checkpoint}")

        self.accelerator.end_training()
        return {
            "train_stage": train_stage,
            "sft_checkpoint": sft_checkpoint if train_stage != "rl" else None,
            "sft_test_results": initial_results if train_stage != "rl" else None,
            "rl_start_checkpoint": sft_checkpoint if train_stage == "rl" else None,
            "rl_start_test_results": initial_results if train_stage == "rl" else None,
            "rl_checkpoint": rl_checkpoint,
            "rl_test_results": rl_results,
        }

    def _resolve_rl_start_checkpoint(self) -> str:
        # 方法说明：RL-only 运行必须提供 HuggingFace checkpoint 目录作为起点。
        checkpoint = self.checkpoint_path or self.config.get("rl_checkpoint_path")
        if not checkpoint:
            raise ValueError(
                "MiniOneRec train_stage='rl' requires --checkpoint or rl_checkpoint_path."
            )
        return self._validate_checkpoint_directory(checkpoint, "RL start")

    @staticmethod
    def _validate_checkpoint_directory(checkpoint: str, label: str) -> str:
        checkpoint = os.path.abspath(os.path.expanduser(str(checkpoint)))
        if not os.path.isdir(checkpoint):
            raise FileNotFoundError(
                f"MiniOneRec {label} checkpoint must be a HuggingFace directory: {checkpoint}"
            )
        if not os.path.isfile(os.path.join(checkpoint, "config.json")):
            raise FileNotFoundError(
                f"MiniOneRec {label} checkpoint is missing config.json: {checkpoint}"
            )
        return checkpoint

    def _print_results(self, title: str, results):
        self.log(f"[{title}] {_format_metrics_for_log(results)}")
        print(_format_colored_metrics_for_console(results))

    def log(self, message, level="info"):
        return log(message, self.config["accelerator"], self.logger, level=level)

    def log_config(self, config: dict):
        for k, v in sorted(config.items(), key=lambda item: item[0]):
            self.log(f"  {k}: {v} ({type(v).__name__})")
