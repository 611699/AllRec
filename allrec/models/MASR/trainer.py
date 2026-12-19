"""MASR 专用 epoch 接入；优化器、调度、早停沿用 AllRec 公共 Trainer。"""
from collections import OrderedDict
import time

import numpy as np
import torch
from torch.optim import AdamW
from transformers.optimization import get_scheduler
from tqdm import tqdm
from swanlab import log as swanlab_log

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.trainer import Trainer
from allrec.utils import Colors


class MASR_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        """
        训练入口. 执行完整的训练与验证流程.

        参数:
            train_dataloader:
                训练集 DataLoader. 每个 batch 通常是一个 dict, 包含:
                    {
                        "input_ids": torch.LongTensor, shape=(B, L),
                        "attention_mask": torch.LongTensor, shape=(B, L),
                        "labels": torch.LongTensor, shape=(B, L),
                        "seq_lens": torch.LongTensor, shape=(B,)
                    }

            val_dataloader:
                验证集 DataLoader. 格式与训练集相同, 但评估阶段通常只使用最后一个 label.
        """
        # Accelerator.prepare 之前先根据单卡视角的 dataloader 长度估算总步数.
        total_n_steps = len(train_dataloader) * self.config['epochs']
        warmup_steps = int(self.config['warmup_rate'] * total_n_steps)
        n_epochs = np.ceil(total_n_steps / len(train_dataloader)).astype(int)
        memory_warmup_epochs = int(self.config['memory_warmup_epochs'])
        eval_interval = int(self.config['eval_interval'])
        first_memory_validation = (memory_warmup_epochs // eval_interval + 1) * eval_interval
        if n_epochs < first_memory_validation:
            raise ValueError(
                "MASR needs at least one validation epoch after memory warmup; "
                "increase epochs or shorten memory_warmup_epochs/eval_interval."
            )
        
        self.log(f'Total training steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}')
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        # 初始化学习率调度器.
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )
        
        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, scheduler, train_dataloader, val_dataloader
        )
        print(f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}")
        self.log(f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}")
        best_epoch = 0
        best_val_score = -1   # 验证集最优指标. 初始为 -1, 方便首轮刷新.

        # ===============================
        # 主训练循环.
        # ===============================
        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.start("train")
            # 进入训练模式.
            train_start_time = time.time()
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            unwrapped_model.set_epoch(epoch)
            self.model.train()
            total_loss = torch.tensor(0.0, device = self.accelerator.device)
            # tqdm 显示当前 epoch 内 batch 进度.
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}Training{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]"
            )

            # 遍历当前 epoch 的所有 batch.
            for batch_idx, batch in enumerate(train_progress_bar):
                optimizer.zero_grad()            # 梯度清零.
                outputs = self.model(batch)      # 前向传播.
                loss = outputs.loss              # 取出标量损失.
                self.accelerator.backward(loss)  # 反向传播, 兼容 DDP 与混合精度.

                # 梯度裁剪, 防止梯度爆炸.
                if self.config['max_grad_norm'] is not None:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                optimizer.step()   # 更新参数.
                scheduler.step()   # 更新学习率.
                total_loss += loss.detach()
            # Epoch 结束后先计算本地平均 loss, 再跨进程取均值.
            local_avg_loss = total_loss / len(train_dataloader)
            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()

            # 使用 SwanLab 记录 epoch 级别的训练损失和学习率.
            if self.config['use_swanlab'] and self.accelerator.is_main_process:
                swanlab_log(
                    {
                        "Loss/epoch_loss": avg_loss,
                        "lr/epoch": scheduler.get_last_lr()[0]
                    },
                    step=epoch + 1
                )

            msg = f'[Epoch {epoch + 1}] Train Loss: {avg_loss:.8f}'
            train_end_time = time.time()
            train_time = train_end_time - train_start_time
            if not efficiency:
                msg += f' Train Time: {train_time:.2f}s'
            self.log(msg)

            # ===============================
            # 验证集评估.
            # ===============================
            # 每隔 eval_interval 执行一次验证.
            if (epoch + 1) % self.config['eval_interval'] == 0:
                eval_start_time = time.time()
                all_results = self.evaluate(val_dataloader, split='val')
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                eval_end_time = time.time()
                eval_time = eval_end_time - eval_start_time
                

                # 只在主进程打印与记录日志, 避免多卡重复输出.
                if self.accelerator.is_main_process:
                    for key in all_results:
                        if self.config['use_swanlab']:
                            swanlab_log(
                                {f"Val_Metric/{key}": all_results[key]}, step=epoch + 1
                            )
                        # 最后一个指标后补换行.
                        print(f'{Colors.GREEN}{key}: {Colors.MAGENTA}{all_results[key]:.5f}{Colors.RESET} ', end="")
                        if key == list(all_results.keys())[-1]:
                            print() 
                    self.log(f'[Epoch {epoch + 1}] Val Results: {all_results}' + ("" if efficiency else f', Val Time: {eval_time:.2f}s'))

                # 预热期仍展示验证指标，但不参与最佳 checkpoint 选择或早停。
                if epoch < memory_warmup_epochs:
                    continue
                val_score = all_results[self.config['val_metric']]
                # 如果优于历史最佳结果, 就保存 checkpoint.
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        unwrapped_model = self.accelerator.unwrap_model(
                            self.model)
                        torch.save(unwrapped_model.state_dict(),
                                    self.saved_model_ckpt)
                        self.log(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')
                # 触发 patience 条件时提前停止.
                if self.config['patience'] is not None and epoch + 1 - best_epoch >= self.config['patience']:
                    self.log(f'Early stopping at epoch {epoch + 1}')
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)
        # 训练结束后打印最优结果.
        self.log(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    @measure_evaluation
    @torch.no_grad()
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        totals = OrderedDict()
        sample_count = 0
        progress = tqdm(dataloader, total=len(dataloader), desc=f"Eval - {split}",
                        disable=not self.accelerator.is_main_process)
        for batch in progress:
            preds = predict_batch(self, dataloader, model.generate, batch, n_return_sequences=self.evaluator.maxk)
            preds, labels = self.accelerator.gather_for_metrics((preds, batch["labels"]))
            results = self.evaluator.calculate_metrics(preds, labels)
            sample_count += labels.shape[0]
            for name, values in results.items():
                totals[name] = totals.get(name, 0.0) + values.double().sum().item()
        if sample_count == 0:
            raise ValueError(f"MASR {split} dataloader is empty.")
        self.accelerator.wait_for_everyone()
        return OrderedDict((name, value / sample_count) for name, value in totals.items())
