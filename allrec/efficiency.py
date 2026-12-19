"""训练和推荐评估共用的耗时、显存、参数量与 FLOPs 统计。"""

import logging
import random
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from functools import wraps
from time import perf_counter
from typing import Optional

import numpy as np
import torch


@dataclass
class PhaseStats:
    seconds: float
    peak_mib: Optional[float]
    users: int = 0
    gflops_per_user: Optional[float] = None


class EfficiencyMonitor:
    """每个任务一个实例，Trainer 与 Pipeline 共享。

    用 start("train" / "val" / "test") 和 finish() 标记阶段边界。
    训练整轮计时。评估由 predict() 仅对真实预测计时。
    FLOPs 在独立的随机状态下重放，输出仅用于计数。
    每轮调用 log_epoch，最终测试调用 log_test。各进程参与统计，仅主进程写日志。
    """

    @classmethod
    def from_config(cls, config, model, accelerator=None):
        if not config.get("log_efficiency", False):
            return None
        return cls(model, accelerator or config.get("accelerator"), config.get("model"))

    def __init__(self, model, accelerator, name=None):
        self.accelerator = accelerator
        self.device = accelerator.device if accelerator else next(model.parameters()).device
        self.cuda = self.device.type == "cuda"
        self.model_name = name or type(model).__name__
        self.best_epoch = None
        self.started = None
        self.evaluating = False
        self.stage = ""
        self.stages = {}
        self.refresh_parameters(model)
        try:
            from torch.utils.flop_counter import FlopCounterMode
        except ImportError:
            FlopCounterMode = None
        self.counter = FlopCounterMode

    def refresh_parameters(self, model):
        # 分阶段冻结/解冻时需重新计数。ZeRO 分片参数保留未分片的 ds_numel。
        self.trainable = sum(
            getattr(p, "ds_numel", p.numel()) for p in model.parameters() if p.requires_grad
        ) / 1e6

    def start(self, phase):
        """开始一段训练或评估，不沿用上一阶段的峰值或计数。"""
        if phase == "train":
            self.stages.clear()
        self.phase = phase
        self.seconds = 0.0
        self.peak_bytes = 0
        self.flops = 0
        self.users = 0
        self.flops_available = self.counter is not None
        self.resume()

    def resume(self, *, align=True):
        if self.cuda:
            torch.cuda.synchronize(self.device)
        if align and self.accelerator is not None:
            self.accelerator.wait_for_everyone()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        # 评估仍跟踪整阶段的张量峰值，但取数、传输、汇总和计算指标均不计时。
        self.started = perf_counter() if self.phase == "train" else None

    def begin_prediction(self):
        """等输入就绪后开始计时，保留预测函数内部的 CPU 和 GPU 耗时。"""
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self.started = perf_counter()

    def pause(self):
        """排除额外分析时，同时暂停计时与显存峰值采集。"""
        if self.cuda:
            torch.cuda.synchronize(self.device)
        if self.started is not None:
            self.seconds += perf_counter() - self.started
            self.started = None
        if self.cuda:
            peak = torch.cuda.max_memory_allocated(self.device)
            self.peak_bytes = max(self.peak_bytes, peak)

    def _rng(self):
        return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                torch.cuda.get_rng_state(self.device) if self.cuda else None)

    def _restore_rng(self, state):
        python, numpy, cpu, cuda = state
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, self.device)

    def predict(self, fn, users, *args, replay_guard=None, replay_args=None, **kwargs):
        """保持实际调用的参数和返回值；多次生成同一组用户时仅首次计入人数。"""
        before = self._rng() if self.flops_available and replay_args != () else None
        # 部分受限解码处理器在调用中会累加计数。重放使用调用前的独立副本。
        replay_kwargs = kwargs
        if before is not None and kwargs.get("logits_processor") is not None:
            processors = kwargs["logits_processor"]
            replay_kwargs = dict(kwargs, logits_processor=type(processors)(copy(p) for p in processors))
        self.begin_prediction()
        result = fn(*args, **kwargs)
        self.pause()
        self.users += users
        if before is not None:
            after = self._rng()
            try:
                self._restore_rng(before)
                guard = replay_guard() if replay_guard else nullcontext()
                with guard, torch.no_grad(), self.counter(display=False) as counter:
                    fn(*(args if replay_args is None else replay_args), **replay_kwargs)
                self.flops += counter.get_total_flops()
            except Exception as exc:
                # 预测本身的异常在上方原样传播。仅统计失败时放弃本阶段的 FLOPs。
                self.flops_available = False
                logging.getLogger().warning(
                    "[%s] %s FLOPs unavailable during replay (%s): %s",
                    self.model_name, self.phase, type(exc).__name__, str(exc).splitlines()[:1],
                )
            finally:
                self._restore_rng(after)
            self.resume(align=False)
        return result

    def finish(self):
        """跨卡取最大阶段耗时、最大单卡峰值，按有效用户数加权汇总 FLOPs。"""
        self.pause()
        local = torch.tensor(
            [[self.seconds, self.peak_bytes, self.users, self.flops, int(self.flops_available)]],
            device=self.device, dtype=torch.float64,
        )
        ranks = self.accelerator.gather(local) if self.accelerator else local
        seconds, peak = ranks[:, :2].amax(dim=0).tolist()
        users, flops = ranks[:, 2:4].sum(dim=0).tolist()
        stats = PhaseStats(seconds, peak / 2**20 if self.cuda else None, int(users))
        if users and flops and ranks[:, 4].all().item():
            stats.gflops_per_user = flops / users / 1e9
        self.stages[self.phase] = stats

    def add_validation(self, stats):
        """同轮多次真实验证按总计算量、总耗时和样本数合并，缓存命中不再累计。"""
        prev = self.stages.get("val")
        if prev is None:
            self.stages["val"] = stats
            return
        users = prev.users + stats.users
        flops = None
        if users and prev.gflops_per_user is not None and stats.gflops_per_user is not None:
            flops = (prev.gflops_per_user * prev.users + stats.gflops_per_user * stats.users) / users
        peak = max(prev.peak_mib, stats.peak_mib) if prev.peak_mib is not None else None
        self.stages["val"] = PhaseStats(prev.seconds + stats.seconds, peak, users, flops)

    def log_epoch(self, log, epoch):
        self._log_block(log, epoch, self.stages["train"], self.stages.get("val"))

    def log_test(self, log, best_epoch):
        self._log_block(log, best_epoch, None, self.stages["test"])

    def _log_block(self, log, epoch, train, evaluation):
        """每轮取训练、验证的显存峰值，最终测试仅取测试峰值。"""
        if self.accelerator and not self.accelerator.is_main_process:
            return
        title = f"Efficiency | {self.model_name}"
        if self.stage:
            title += f" | {self.stage}"
        if train is None:
            title += " | Test"
            if epoch is not None:
                title += f" (Best Epoch {epoch})"
        else:
            title += f" | Epoch {epoch}"
            if evaluation is not None:
                title += " | Val"

        peak = max(
            (s.peak_mib for s in (train, evaluation) if s is not None and s.peak_mib is not None),
            default=None,
        )
        users = evaluation.users if evaluation else 0
        flops = evaluation.gflops_per_user if evaluation else None
        rows = [
            ("Train (s)", f"{train.seconds:.4f}" if train else "N/A"),
            ("Infer (s)", f"{evaluation.seconds:.4f}" if evaluation else "N/A"),
            ("GPU (MiB)", f"{peak:.1f}" if peak is not None else "N/A"),
            ("Params (M)", f"{self.trainable:.4f}"),
            ("FLOPs/User (G)", f"{flops:.6f}" if flops is not None else "N/A"),
            ("Latency/User (ms)", f"{evaluation.seconds * 1000 / users:.6f}" if users else "N/A"),
        ]
        rule = "=" * max(48, len(title) + 2)
        lines = [rule, f" {title}", rule]
        lines.extend(f" {key:<17} : {value}" for key, value in rows)
        log("\n" + "\n".join([*lines, rule]))


def get_monitor(trainer):
    """延迟初始化，兼容独立 Trainer、仅测试入口和分阶段替换模型。"""
    if not getattr(trainer, "config", {}).get("log_efficiency", False):
        return None
    monitor = getattr(trainer, "efficiency", None)
    if monitor is None:
        monitor = EfficiencyMonitor.from_config(trainer.config, trainer.model, trainer.accelerator)
        trainer.efficiency = monitor
    else:
        monitor.refresh_parameters(trainer.model)
    stage = getattr(trainer.model, "stage", None)
    if isinstance(stage, str):
        monitor.stage = stage
    return monitor


def measure_evaluation(evaluate):
    """只在最外层汇总，兼容自定义 evaluate 委托给父类的路径。"""
    @wraps(evaluate)
    def wrapped(trainer, dataloader, *args, **kwargs):
        monitor = get_monitor(trainer)
        if monitor is None or monitor.evaluating:
            return evaluate(trainer, dataloader, *args, **kwargs)
        split = args[0] if args else kwargs.get("split", "test")
        phase = "val" if split.endswith("val") else "test"
        monitor.evaluating = True
        try:
            monitor.start(phase)
            result = evaluate(trainer, dataloader, *args, **kwargs)
            monitor.finish()
            if phase == "test":
                if split != "test":
                    monitor.stage = split
                monitor.log_test(trainer.log, monitor.best_epoch)
            return result
        finally:
            monitor.evaluating = False

    return wrapped


def predict_batch(trainer, dataloader, predict, batch, **kwargs):
    """一条评估样本对应一个用户；不修改传给原始预测函数的数据。"""
    monitor = getattr(trainer, "efficiency", None)
    if monitor is None or not monitor.evaluating:
        return predict(batch, **kwargs)
    size = batch["labels"].shape[0]
    valid = size
    remainder = getattr(dataloader, "remainder", 0)
    if getattr(dataloader, "end_of_dataloader", False) and remainder > 0:
        valid = max(0, min(size, remainder - trainer.accelerator.process_index * size))
    # 只裁剪重放输入，正式预测始终使用原 batch。
    replay_args = None
    if not valid:
        replay_args = ()
    elif valid < size:
        replay_args = ({
            key: value[:valid]
            if torch.is_tensor(value) and value.ndim and value.size(0) == size else value
            for key, value in batch.items()
        },)
    return monitor.predict(predict, valid, batch, replay_args=replay_args,
                           replay_guard=getattr(trainer, "efficiency_replay_guard", None),
                           **kwargs)


@contextmanager
def suspend_training(monitor):
    """训练中插入 step 验证时，单独记录验证，训练累计量不清零。"""
    active = monitor is not None and monitor.started is not None
    if active:
        monitor.pause()
    try:
        yield
    finally:
        if active:
            monitor.resume(align=False)


def start_ranking(config, model, split, accelerator=None, stage=""):
    """独立 LLM 评估入口使用真实加载的模型，避免计入占位模型的参数。"""
    monitor = EfficiencyMonitor.from_config(config, model, accelerator)
    if monitor:
        monitor.stage = stage
        monitor.start(split)
    return monitor


def finish_ranking(monitor, parent=None):
    if monitor is None:
        return
    monitor.finish()
    if monitor.phase == "test":
        monitor.log_test(logging.getLogger().info, monitor.best_epoch)
    elif parent is not None and monitor.users:
        parent.add_validation(monitor.stages[monitor.phase])


def generate(monitor, users, fn, *args, **kwargs):
    """同一推荐请求的多个 prompt 或多段生成均计入统计，分母只记一次。"""
    if monitor is None:
        return fn(*args, **kwargs)
    return monitor.predict(fn, users, *args, **kwargs)


def attach_epoch_monitor(trainer, config, stage, log):
    """HF Trainer 在 on_epoch_end 后才执行轮末验证，因此延迟到验证结束输出。"""
    if not config.get("log_efficiency", False):
        return
    from transformers import TrainerCallback

    monitor = EfficiencyMonitor.from_config(config, trainer.model, trainer.accelerator)
    monitor.stage = stage
    trainer.efficiency = monitor

    class EpochMonitor(TrainerCallback):
        pending = None

        def emit(self):
            if self.pending is not None:
                monitor.log_epoch(log, self.pending)
                self.pending = None

        def on_epoch_begin(self, args, state, control, **kwargs):
            self.emit()
            monitor.refresh_parameters(trainer.model)
            monitor.start("train")

        def on_epoch_end(self, args, state, control, **kwargs):
            monitor.finish()
            self.pending = f"{state.epoch:g}"
            if not control.should_evaluate:
                self.emit()

        def on_train_end(self, args, state, control, **kwargs):
            self.emit()

    callback = EpochMonitor()
    trainer.add_callback(callback)
    trainer.efficiency_epoch_callback = callback
