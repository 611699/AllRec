import time

import torch
from swanlab import log as swanlab_log
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from allrec.efficiency import get_monitor
from allrec.trainer import Trainer
from allrec.utils import Colors


class ETEGRec_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        c = self.config
        n_epochs = c['epochs']
        id_epochs = (n_epochs + c['cycle'] - 1) // c['cycle']

        def setup(module, lr, epochs):
            opt = AdamW(module.parameters(), lr=lr, weight_decay=c['weight_decay'])
            steps = epochs * len(train_dataloader)
            sched = get_scheduler('cosine', optimizer=opt, num_training_steps=steps,
                                  num_warmup_steps=int(steps * c['warmup_rate']))
            return opt, sched

        id_opt, id_sched = setup(self.model.rq, c['lr_id'], id_epochs)
        rec_opt, rec_sched = setup(self.model.rec, c['lr'], n_epochs - id_epochs)
        (self.model, id_opt, rec_opt, id_sched, rec_sched, train_dataloader,
         val_dataloader) = self.accelerator.prepare(
            self.model, id_opt, rec_opt, id_sched, rec_sched, train_dataloader, val_dataloader)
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
            self.model.train()
            raw = self.accelerator.unwrap_model(self.model)
            raw.set_phase(epoch)
            optimizer, scheduler = (id_opt, id_sched) if raw.id_phase else (rec_opt, rec_sched)
            self.log(f"ETEGRec epoch {epoch+1} phase={'RQ-VAE' if raw.id_phase else 'rec'} align={raw.align}")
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
                self.model.zero_grad(set_to_none=True)            # 梯度清零.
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
            if raw.id_phase:
                raw.refresh_codes()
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
