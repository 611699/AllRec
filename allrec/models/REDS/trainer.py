"""REDS 使用公共训练基类，独立处理评估末批次与多卡指标汇总。"""
from collections import OrderedDict

import torch
from tqdm import tqdm

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer


class REDS_Trainer(Trainer):
    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        self.log(
            "REDS: train/eval retrieval uses only each device's current batch; "
            "scores depend on batch size, order and device partition. "
            "Optimization and evaluation settings follow AllRec configuration."
        )

    @measure_evaluation
    @torch.no_grad()
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        sums = OrderedDict(
            (f"{metric}@{k}", 0.0)
            for metric in self.config["metrics"] for k in self.config["topk"]
        )
        sample_count = 0
        for batch in tqdm(dataloader, total=len(dataloader), desc=f"Eval - {split}",
                          disable=not self.accelerator.is_main_process):
            predictions = predict_batch(self, dataloader, model.generate, batch, n_return_sequences=self.evaluator.maxk)
            # 在每一批仍处于 DataLoader 上下文时汇总，正确剔除多卡尾批补齐样本。
            # 仅汇总预测和标签，不把跨卡样本加入检索候选池。
            predictions, labels = self.accelerator.gather_for_metrics(
                (predictions, batch["labels"]))
            values = self.evaluator.calculate_metrics(predictions, labels)
            for key in sums:
                sums[key] += values[key].sum().item()
            sample_count += labels.size(0)
        if sample_count == 0:
            raise ValueError(f"REDS {split} dataloader contains no samples.")
        self.accelerator.wait_for_everyone()
        return OrderedDict((key, value / sample_count) for key, value in sums.items())
