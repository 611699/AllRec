"""CoCoRec 独立两阶段训练、跨卡记忆同步和逐批评估汇总。"""
from collections import OrderedDict
import time

import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler
from swanlab import log as swanlab_log

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.trainer import Trainer


class CoCoRec_Trainer(Trainer):
    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        self.best_category_accuracy = -1.0
        self.category_no_improvement = 0
        self.last_category_accuracy = None
        self.category_patience = int(config["category_patience"])
        if self.category_patience < 1:
            raise ValueError("category_patience must be positive.")
        self.log("CoCoRec: paper-based self-attention + category gating + FIFO memory. "
                 "Only training histories write memory; validation/test are read-only. "
                 "Optimizer, schedule and evaluation follow AllRec configuration.")

    def update_stage(self, category_accuracy):
        model = self.accelerator.unwrap_model(self.model)
        if int(model.training_stage) != 1:
            return
        if category_accuracy > self.best_category_accuracy:
            self.best_category_accuracy = category_accuracy
            self.category_no_improvement = 0
        else:
            self.category_no_improvement += 1
        if self.category_no_improvement >= self.category_patience:
            model.training_stage.fill_(2)
            self.log("CoCoRec enters stage 2: validation category Top-1 accuracy stopped improving; "
                     "item prediction now uses predicted Top-k categories.")

    @torch.no_grad()
    def write_memory(self, outputs):
        # 不用 gather_for_metrics：这里每行是“用户-类别”状态，而不是评估样本。
        # 先补齐各卡不同的类别状态数，再按 rank 顺序 gather，所有卡写入相同队列。
        categories = self.accelerator.pad_across_processes(outputs.memory_categories, dim=0, pad_index=0)
        users = self.accelerator.pad_across_processes(outputs.memory_users, dim=0, pad_index=0)
        values = self.accelerator.pad_across_processes(outputs.memory_values, dim=0, pad_index=0)
        categories, users, values = self.accelerator.gather((categories, users, values))
        self.accelerator.unwrap_model(self.model).update_memory(categories, users, values)

    def fit(self, train_dataloader, val_dataloader):
        if len(train_dataloader) == 0 or len(val_dataloader) == 0:
            raise ValueError("CoCoRec requires nonempty training and validation datasets.")
        if int(self.config["epochs"]) < 1:
            raise ValueError("epochs must be positive.")
        total_steps = len(train_dataloader) * int(self.config["epochs"])
        optimizer = AdamW(self.model.parameters(), lr=self.config["lr"],
                          weight_decay=self.config["weight_decay"])
        scheduler = get_scheduler("cosine", optimizer=optimizer,
                                  num_warmup_steps=int(self.config["warmup_rate"] * total_steps),
                                  num_training_steps=total_steps)
        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, scheduler, train_dataloader, val_dataloader)
        best_epoch, best_score = 0, -1.0
        efficiency = get_monitor(self)
        for epoch in range(int(self.config["epochs"])):
            if efficiency:
                efficiency.start("train")
            start = time.time()
            self.model.train()
            statistics = torch.zeros(2, device=self.accelerator.device)
            for batch in tqdm(train_dataloader, total=len(train_dataloader),
                              desc=f"CoCoRec train {epoch + 1}", disable=not self.accelerator.is_main_process):
                optimizer.zero_grad()
                outputs = self.model(batch)
                self.accelerator.backward(outputs.loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                # 在反向传播后才写入，防止检索图引用的记忆被原地修改。
                if not self.accelerator.optimizer_step_was_skipped:
                    self.write_memory(outputs)
                size = batch["labels"].size(0)
                statistics[0] += outputs.loss.detach() * size
                statistics[1] += size
            statistics = self.accelerator.reduce(statistics, reduction="sum")
            average_loss = (statistics[0] / statistics[1]).item()
            if efficiency:
                efficiency.finish()
            self.log(f"[Epoch {epoch + 1}] Train Loss: {average_loss:.8f}"
                     + ("" if efficiency else f" Train Time: {time.time() - start:.2f}s"))
            if self.config["use_swanlab"] and self.accelerator.is_main_process:
                swanlab_log({"Loss/epoch_loss": average_loss, "lr/epoch": scheduler.get_last_lr()[0]},
                            step=epoch + 1)
            if (epoch + 1) % self.config["eval_interval"] == 0:
                results = self.evaluate(val_dataloader, split="val")
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                # 阶段切换只影响下一轮训练，验证/测试始终使用预测类别。
                self.update_stage(self.last_category_accuracy)
                score = results[self.config["val_metric"]]
                self.log(f"[Epoch {epoch + 1}] Val Results: {results}; "
                         f"category_accuracy: {self.last_category_accuracy:.6f}")
                if self.config["use_swanlab"] and self.accelerator.is_main_process:
                    swanlab_log({**{f"Val_Metric/{k}": v for k, v in results.items()},
                                 "Val_Metric/category_accuracy": self.last_category_accuracy}, step=epoch + 1)
                if score > best_score:
                    best_epoch, best_score = epoch + 1, score
                    if self.accelerator.is_main_process:
                        # state_dict 包含 FIFO 内容、用户身份、类别映射及训练阶段。
                        torch.save(self.accelerator.unwrap_model(self.model).state_dict(), self.saved_model_ckpt)
                        self.log(f"Saved CoCoRec checkpoint to {self.saved_model_ckpt}")
                if self.config["patience"] is not None and epoch + 1 - best_epoch >= self.config["patience"]:
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
        if best_epoch == 0:
            raise ValueError("No validation ran; eval_interval must not exceed epochs.")
        self.accelerator.wait_for_everyone()
        self.log(f"Best epoch: {best_epoch}, Best val score: {best_score}")
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_score

    def _predict_batch(self, batch, model):
        outputs = model(batch, return_loss=False)
        predictions = outputs.log_probs[:, 1:].topk(self.evaluator.maxk, dim=-1).indices + 1
        return predictions, outputs.category_logits.argmax(-1)

    @measure_evaluation
    @torch.no_grad()
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        if self.evaluator.maxk >= model.n_items:
            raise ValueError("Evaluation top-k exceeds the number of real items.")
        sums = OrderedDict((f"{metric}@{k}", 0.0)
                           for metric in self.config["metrics"] for k in self.config["topk"])
        count, category_correct = 0, 0
        for batch in tqdm(dataloader, total=len(dataloader), desc=f"CoCoRec eval {split}",
                          disable=not self.accelerator.is_main_process):
            predictions, category_predictions = predict_batch(self, dataloader, self._predict_batch, batch, model=model)
            # 逐批调用，确保 Accelerate 能剔除多卡最后一批的补齐样本。
            predictions, labels, category_predictions = self.accelerator.gather_for_metrics(
                (predictions, batch["labels"], category_predictions))
            metrics = self.evaluator.calculate_metrics(predictions, labels)
            for key in sums:
                sums[key] += metrics[key].sum().item()
            category_correct += category_predictions.eq(model.item_categories[labels[:, 0]]).sum().item()
            count += labels.size(0)
        if count == 0:
            raise ValueError(f"CoCoRec {split} dataset is empty.")
        self.last_category_accuracy = category_correct / count
        self.accelerator.wait_for_everyone()
        return OrderedDict((key, value / count) for key, value in sums.items())
