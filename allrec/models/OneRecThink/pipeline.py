from __future__ import annotations

import os
import warnings
from datetime import datetime, timedelta
from logging import getLogger

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs

try:
    from accelerate.utils import broadcast_object_list as _accelerate_broadcast_object_list
except ImportError:
    _accelerate_broadcast_object_list = None

from allrec.models.OneRecThink.cache import OneRecThinkCacheManager
from allrec.models.OneRecThink.trainer import OneRecThinkStageRunner, _format_metrics_for_log
from allrec.utils import (
    get_config,
    get_dataset,
    init_device,
    init_logger,
    init_seed,
    log,
    maybe_log_custom_pipeline,
)


def _broadcast_main_process_value(accelerator: Accelerator, value):
    # 方法说明：多进程下把主进程生成的 run_id 广播给所有 worker，保证 cache/checkpoint 路径一致。
    object_list = [value]
    if _accelerate_broadcast_object_list is not None:
        try:
            result = _accelerate_broadcast_object_list(object_list, from_process=0)
        except TypeError:
            result = _accelerate_broadcast_object_list(object_list)
        if isinstance(result, list):
            return result[0]
        return object_list[0]
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(object_list, src=0)
    except Exception:
        pass
    return object_list[0]


def _normalize_mixed_precision(config: dict) -> str:
    # 方法说明：把 torch_dtype/mixed_precision 的多种写法归一成 accelerate 接受的 no/bf16/fp16。
    raw = str(config.get("mixed_precision") or "").strip().lower()
    if not raw:
        dtype = str(config.get("torch_dtype", "fp32")).strip().lower()
        if dtype in {"bf16", "bfloat16"}:
            raw = "bf16"
        elif dtype in {"fp16", "float16"}:
            raw = "fp16"
        else:
            raw = "no"
    if raw in {"none", "no", "false", "fp32", "float32"}:
        return "no"
    if raw in {"bf16", "bfloat16"}:
        return "bf16"
    if raw in {"fp16", "float16"}:
        return "fp16"
    raise ValueError("OneRecThink mixed_precision must be one of: no, bf16, fp16.")


def _deepspeed_config(config: dict, mixed_precision: str) -> dict:
    # 方法说明：动态构造 DeepSpeed ZeRO 配置，batch/lr/scheduler 的具体数值由每个 stage trainer 写回。
    # DeepSpeed 主要用于大模型训练省显存/提吞吐；这里最核心的是 ZeRO optimizer：
    # - ZeRO-1: 只切分 optimizer states，显存省得较少，但最稳。
    # - ZeRO-2: 进一步切分 gradients，是本配置默认值，也和官方脚本更接近。
    # - ZeRO-3: 连模型参数也切分，最省显存，但保存/加载和通信开销更复杂。
    zero_stage = int(config.get("deepspeed_zero_stage", 2))
    # 从 config.yaml 读取 deepspeed_zero_stage；如果没写，默认用 2。
    # int(...) 是为了兼容 YAML/命令行里把数字传成字符串的情况。
    if zero_stage not in {1, 2, 3}:
        # DeepSpeed ZeRO 只支持 1/2/3 这三个常用分片级别；
        # 提前报错比等 DeepSpeed 初始化时报一长串内部错误更容易定位。
        raise ValueError("OneRecThink deepspeed_zero_stage must be one of: 1, 2, 3.")
    optimizer_offload = str(config.get("deepspeed_offload_optimizer_device", "none")).lower()
    param_offload = str(config.get("deepspeed_offload_param_device", "none")).lower()
    # offload 表示把一部分训练状态从 GPU 显存搬到别的设备：
    # - optimizer_offload: AdamW 的一阶/二阶动量等 optimizer states 放哪里。
    # - param_offload: 模型参数本身放哪里，通常 ZeRO-3 才更常用。
    # 可选值:
    # - "none": 不搬，全部留在 GPU，速度通常最快。
    # - "cpu": 搬到 CPU 内存，省显存但会慢。
    # - "nvme": 搬到 NVMe 磁盘，最省显存但最慢且依赖磁盘吞吐。
    allowed_offload = {"none", "cpu", "nvme"}
    if optimizer_offload not in allowed_offload or param_offload not in allowed_offload:
        # 这里统一校验 optimizer/param 两个 offload 配置，防止拼写错误
        # 比如写成 "gpu"、"cuda"、"False" 时被 DeepSpeed 后续静默误解或抛难读错误。
        raise ValueError("OneRecThink DeepSpeed offload device must be one of: none, cpu, nvme.")

    # 超参数说明：deepspeed_zero_stage 控制 ZeRO 分片级别；bucket_size 控制通信/规约桶大小；
    # offload_*_device 为 none/cpu/nvme，决定优化器状态或参数是否迁移出 GPU。
    zero_config = {
        "stage": zero_stage,
        "allgather_partitions": True,
        "allgather_bucket_size": float(config.get("deepspeed_allgather_bucket_size", 2e8)),
        "overlap_comm": bool(config.get("deepspeed_overlap_comm", True)),
        "reduce_scatter": True,
        "reduce_bucket_size": float(config.get("deepspeed_reduce_bucket_size", 2e8)),
        "contiguous_gradients": True,
    }
    if optimizer_offload != "none":
        zero_config["offload_optimizer"] = {"device": optimizer_offload}
    if param_offload != "none":
        zero_config["offload_param"] = {"device": param_offload}
    if zero_stage == 3:
        zero_config["stage3_gather_16bit_weights_on_model_save"] = bool(
            config.get("deepspeed_zero3_save_16bit_model", True)
        )

    adam_beta1 = float(config.get("adam_beta1", 0.9))
    adam_beta2 = float(config.get("adam_beta2", 0.999))
    adam_epsilon = float(config.get("adam_epsilon", 1e-8))
    # ds_config 中 train_batch_size/gradient_accumulation_steps/lr 使用 auto 占位，
    # 训练开始后会按 micro_batch、world_size 和目标全局 batch 重新填入。
    ds_config = {
        "bf16": {"enabled": mixed_precision == "bf16"},
        "fp16": {"enabled": mixed_precision == "fp16"},
        "zero_optimization": zero_config,
        "gradient_accumulation_steps": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "train_batch_size": "auto",
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "betas": [adam_beta1, adam_beta2],
                "eps": adam_epsilon,
                "weight_decay": "auto",
                "torch_adam": bool(config.get("deepspeed_use_torch_adam", True)),
            },
        },
        "scheduler": {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto",
            },
        },
    }
    max_grad_norm = config.get("max_grad_norm")
    if max_grad_norm is not None:
        ds_config["gradient_clipping"] = "auto"
    return ds_config


def _build_deepspeed_plugin(config: dict, mixed_precision: str):
    # 方法说明：只有 use_deepspeed=True 且运行环境已安装 deepspeed 时才创建插件。
    if not bool(config.get("use_deepspeed", False)):
        return None
    try:
        import deepspeed  # noqa: F401
        from accelerate.utils import DeepSpeedPlugin
    except ImportError as exc:
        raise ImportError(
            "OneRecThink use_deepspeed=True requires DeepSpeed in the active environment. "
            "Install it in the AllRec conda env, or set use_deepspeed=False."
        ) from exc

    return DeepSpeedPlugin(
        hf_ds_config=_deepspeed_config(config, mixed_precision),
    )


def _has_distributed_launcher_context() -> bool:
    # 方法说明：判断当前进程是不是由 accelerate/torchrun/deepspeed 这类分布式 launcher 拉起的。
    # 分布式启动时，每个进程通常都会带一个 LOCAL_RANK 环境变量：
    # - LOCAL_RANK=0 表示当前机器上的第 0 张卡/第 0 个本地进程；
    # - LOCAL_RANK=1 表示当前机器上的第 1 张卡/第 1 个本地进程；
    # - 没有 LOCAL_RANK 时，os.environ.get 返回默认值 -1，说明大概率是普通 `python xxx.py` 单进程启动。
    # 这里返回 True 才会真正启用 DeepSpeed/DDP 相关逻辑，避免用户普通单卡运行时误进分布式分支。
    return int(os.environ.get("LOCAL_RANK", -1)) >= 0


def _validate_distributed_runtime(accelerator: Accelerator, use_deepspeed: bool) -> None:
    # 方法说明：防止用户用普通 python 启动 DeepSpeed/DDP，导致进程组未初始化。
    requires_process_group = use_deepspeed or int(accelerator.num_processes) > 1
    if requires_process_group and not torch.distributed.is_initialized():
        mode = "DeepSpeed" if use_deepspeed else "multi-GPU"
        raise RuntimeError(
            f"OneRecThink {mode} runtime requires an initialized torch.distributed process group. "
            "Launch with `accelerate launch --use_deepspeed --num_processes=<N> ...` "
            "for DeepSpeed, or `accelerate launch --multi_gpu --num_processes=<N> ...` "
            "for DDP."
        )


class OneRecThink_Pipeline:
    """
    OneRec-Think-specific pipeline.

    It keeps AllRec dataset loading and split semantics, then runs official-style
    HF checkpoint stages: Itemic Alignment -> SID recommendation -> Reasoning
    Activation. Each completed stage can be evaluated on test immediately.
    """

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        category: str,
        checkpoint_path: str = None,
        config_dict: dict = None,
    ):
        if dataset_name not in ("AmazonReviews2014", "AmazonReviews2018"):
            raise ValueError(
                f"OneRecThink 需要商品标题、类别和价格，仅支持 AmazonReviews2014 "
                f"和 AmazonReviews2018，当前为 {dataset_name}。"
            )
        self.config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_dict=config_dict,
        )
        self.config["model"] = model_name
        self.config["dataset"] = dataset_name
        self.config["category"] = category
        train_stage = str(self.config.get("train_stage", "full")).strip().lower()
        # 超参数说明：train_stage=full 依次跑 alignment/rec/RA；sft 只跑 alignment+rec；ra 从已有 checkpoint 接续 RA。
        if train_stage not in {"full", "sft", "ra"}:
            raise ValueError(
                "OneRecThink train_stage must be one of: full, sft, ra. "
                f"Got train_stage={self.config.get('train_stage')}."
            )
        self.config["train_stage"] = train_stage
        self.checkpoint_path = checkpoint_path
        if self.checkpoint_path and train_stage != "ra":
            raise ValueError("OneRecThink --checkpoint is only valid when train_stage='ra'.")
        if self.config.get("ra_checkpoint_path") and train_stage != "ra":
            raise ValueError("OneRecThink ra_checkpoint_path is only valid when train_stage='ra'.")
        requested_deepspeed = bool(self.config.get("use_deepspeed", False))
        distributed_launcher = _has_distributed_launcher_context()
        # use_deepspeed 只有在 accelerate/deepspeed launcher 下才真正启用；普通单卡会安全退回 AdamW。
        use_deepspeed = requested_deepspeed and distributed_launcher
        mixed_precision = _normalize_mixed_precision(self.config)
        deepspeed_plugin = _build_deepspeed_plugin(self.config, mixed_precision) if use_deepspeed else None
        if use_deepspeed:
            os.environ["ACCELERATE_USE_DEEPSPEED"] = "true"
        else:
            os.environ["ACCELERATE_USE_DEEPSPEED"] = "false"
            os.environ.pop("ACCELERATE_DEEPSPEED_CONFIG_FILE", None)

        world_size = int(os.environ.get("WORLD_SIZE", 1))
        # 超参数说明：ddp_timeout_seconds 控制分布式初始化/同步超时，长训练或慢缓存环境可调大。
        ddp_timeout_seconds = int(self.config.get("ddp_timeout_seconds", 8 * 60 * 60))
        kwargs_handlers = None
        if world_size > 1:
            os.environ["NCCL_TIMEOUT"] = str(ddp_timeout_seconds)
            kwargs_handlers = [
                InitProcessGroupKwargs(timeout=timedelta(seconds=ddp_timeout_seconds)),
                DistributedDataParallelKwargs(
                    find_unused_parameters=bool(self.config.get("ddp_find_unused_parameters", False))
                )
            ]
        accelerator_mixed_precision = None if mixed_precision == "no" else mixed_precision
        self.accelerator = Accelerator(
            kwargs_handlers=kwargs_handlers,
            mixed_precision=accelerator_mixed_precision,
            deepspeed_plugin=deepspeed_plugin,
            step_scheduler_with_optimizer=False,
        )
        # Accelerator 是本适配里连接“普通 PyTorch/HF 代码”和“单卡/DDP/DeepSpeed 运行时”的统一入口；
        # 后续 trainer 只通过 accelerator.prepare/backward/gather_for_metrics/save 等 API 处理分布式差异。
        _validate_distributed_runtime(self.accelerator, use_deepspeed)
        self.config["accelerator"] = self.accelerator
        self.config["mixed_precision"] = mixed_precision
        self.config["use_deepspeed_requested"] = requested_deepspeed
        self.config["use_deepspeed"] = use_deepspeed
        self.config["distributed_launcher"] = distributed_launcher
        self.config["device"], self.config["use_ddp"] = init_device()

        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if self.accelerator.is_main_process else None
        # run_id 是本次运行专属目录名；多进程必须共享同一个值，避免每个进程各建一份 prompt cache。
        if self.accelerator.num_processes > 1:
            run_id = _broadcast_main_process_value(self.accelerator, run_id)
            if not run_id:
                raise RuntimeError("OneRecThink failed to broadcast a shared run id across processes.")
        self.config["onerecthink_run_id"] = run_id

        init_seed(self.config["rand_seed"], self.config["reproducibility"])
        init_logger(self.config)
        self.logger = getLogger()
        maybe_log_custom_pipeline(type(self), self.config)
        if requested_deepspeed and not use_deepspeed:
            warning = (
                "[OneRecThink] use_deepspeed=True was requested, but this process was started "
                "without a distributed launcher context. Falling back to standard single-GPU "
                "AdamW. Use `accelerate launch --use_deepspeed --num_processes=1 ...` to keep "
                "DeepSpeed enabled on one GPU."
            )
            warnings.warn(warning, RuntimeWarning, stacklevel=2)
            self.log(warning, level="warning")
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
            # split_datasets: dict[str, Iterable[dict]]，通常包含 train/val/test；
            # 每条 row 至少包含 user 与 item_seq，后续 cache 会转换成 prompt JSONL。
            self.split_datasets = self.raw_dataset.split()

        cache_manager = OneRecThinkCacheManager(
            self.config,
            self.raw_dataset,
            self.split_datasets,
            self.logger,
        )
        if self.accelerator.is_main_process:
            self.cache_bundle = cache_manager.prepare()
        else:
            # 非主进程只等待主进程生成共享 cache，随后复用同一批路径。
            cache_manager.wait_until_ready()
            self.cache_bundle = cache_manager.prepare()
        self.accelerator.wait_for_everyone()
        self.runner = OneRecThinkStageRunner(self.config, self.cache_bundle, self.logger)

    def run(self):
        # 方法说明：按 train_stage 调度三阶段训练和阶段后测试，返回 checkpoint 路径与测试指标。
        self.log("[OneRecThink] Pipeline start.")
        train_stage = self.config["train_stage"]
        checkpoints = {}
        results = {}

        if train_stage == "ra":
            current_checkpoint = self._resolve_ra_start_checkpoint()
            checkpoints["ra_start"] = current_checkpoint
            self.log(f"[OneRecThink RA] Skip SFT and start from checkpoint: {current_checkpoint}")
        else:
            # full/sft 模式先跑两段 SFT：
            # alignment 解决新增 SID token embedding 不稳定的问题；
            # rec 再学习从历史 SID 序列生成目标 SID，这是最基本的生成式推荐能力。
            current_checkpoint = self.runner.run_alignment()
            checkpoints["alignment"] = current_checkpoint
            self.accelerator.wait_for_everyone()
            current_checkpoint = self.runner.run_rec(current_checkpoint)
            checkpoints["rec"] = current_checkpoint
            self.accelerator.wait_for_everyone()
            if bool(self.config.get("eval_after_sft", True)):
                results["sft_direct_test"] = self.runner.evaluate_checkpoint(
                    current_checkpoint,
                    title="OneRecThink SFT Direct Test",
                    mode="direct",
                    data_kind="rec",
                )
                self._cleanup_after_eval()

        if train_stage in {"full", "ra"}:
            # RA 阶段在 rec checkpoint 之上继续训练，让模型学会先输出 <think>...</think> 再输出 SID。
            # direct 评估仍可只生成 SID；cot 评估会先采样 thinking，再用 thinking 约束生成推荐候选。
            current_checkpoint = self.runner.run_ra(current_checkpoint)
            checkpoints["ra"] = current_checkpoint
            self.accelerator.wait_for_everyone()
            if bool(self.config.get("eval_after_ra", True)):
                results["ra_direct_test"] = self.runner.evaluate_checkpoint(
                    current_checkpoint,
                    title="OneRecThink Reasoning Activation Direct Test",
                    mode="direct",
                    data_kind="ra",
                )
                self._cleanup_after_eval()
            if bool(self.config.get("eval_cot_after_ra", True)):
                results["ra_cot_test"] = self.runner.evaluate_checkpoint(
                    current_checkpoint,
                    title="OneRecThink Reasoning Activation Chain-of-Thought Test",
                    mode="cot",
                    data_kind="ra",
                )
                self._cleanup_after_eval()

        if self.accelerator.is_main_process:
            finish_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.log(f"[OneRecThink] Finished at {finish_time}")
            self.log(f"[OneRecThink] Checkpoints: {checkpoints}")
            if results:
                self.log("[OneRecThink] Test results:")
                for name, metric_results in results.items():
                    self.log(f"[OneRecThink][{name}] {_format_metrics_for_log(metric_results)}")
            else:
                self.log("[OneRecThink] Test results: {}")
            self.log(f"时间日期：{finish_time}")
            print(f"时间日期：{finish_time}")

        self.accelerator.end_training()
        return {
            "train_stage": train_stage,
            "checkpoints": checkpoints,
            "test_results": results,
        }

    def _resolve_ra_start_checkpoint(self) -> str:
        # 方法说明：RA-only 运行必须显式提供 HuggingFace checkpoint 目录。
        checkpoint = self.checkpoint_path or self.config.get("ra_checkpoint_path")
        if not checkpoint:
            raise ValueError(
                "OneRecThink train_stage='ra' requires --checkpoint or ra_checkpoint_path."
            )
        return self._validate_checkpoint_directory(checkpoint, "RA start")

    @staticmethod
    def _validate_checkpoint_directory(checkpoint: str, label: str) -> str:
        # 方法说明：检查用户传入的 checkpoint 是否是 HuggingFace save_pretrained 格式的模型目录。
        # 使用场景：train_stage='ra' 时，前两阶段 SFT 已经在别处完成，本函数负责验证 RA 起点 checkpoint。
        #
        # 参数含义：
        # - checkpoint: 命令行 --checkpoint 或 config.yaml 里的 ra_checkpoint_path。
        # - label: 只用于报错信息，例如 "RA start"，方便定位是哪个阶段的 checkpoint 不合法。
        #
        # HuggingFace CausalLM checkpoint 至少需要 config.json；
        # 真实加载时还会依赖 model.safetensors/pytorch_model.bin、tokenizer.json/tokenizer_config.json 等文件。
        # 这里先做最小必要检查，避免后面 AutoModelForCausalLM.from_pretrained 抛出更难读的错误。
        checkpoint = os.path.abspath(os.path.expanduser(str(checkpoint)))
        # expanduser: 支持用户写 ~/xxx。
        # abspath: 转成绝对路径，日志和报错里更清楚，也避免后续工作目录变化导致相对路径失效。
        if not os.path.isdir(checkpoint):
            # checkpoint 必须是目录，不能是单个 .pt/.bin 文件；
            # 因为本实现后面按 HuggingFace 目录加载 model 和 tokenizer。
            raise FileNotFoundError(
                f"OneRecThink {label} checkpoint must be a HuggingFace directory: {checkpoint}"
            )
        if not os.path.isfile(os.path.join(checkpoint, "config.json")):
            # config.json 是 HF 模型结构配置文件，例如模型层数、hidden size、vocab_size 等。
            # 缺少它时 AutoModelForCausalLM 不知道该实例化什么网络结构。
            raise FileNotFoundError(
                f"OneRecThink {label} checkpoint is missing config.json: {checkpoint}"
            )
        # 返回标准化后的绝对路径，调用方后续可以直接传给 AutoTokenizer/AutoModelForCausalLM.from_pretrained。
        return checkpoint

    def _cleanup_after_eval(self) -> None:
        # 方法说明：阶段间评估后释放 Accelerate/CUDA 缓存，降低后续加载 checkpoint 的显存峰值。
        try:
            self.accelerator.free_memory()
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def log(self, message, level="info"):
        return log(message, self.config["accelerator"], self.logger, level=level)

    def log_config(self, config: dict):
        for key, value in sorted(config.items(), key=lambda item: item[0]):
            self.log(f"  {key}: {value} ({type(value).__name__})")
