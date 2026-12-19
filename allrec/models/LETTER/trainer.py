# ==============================
# 1. Python 内置标准库
# ==============================
import os
from collections import OrderedDict
from logging import getLogger
import time

# ==============================
# 2. 第三方库 (深度学习与工具类)
# ==============================
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

# HuggingFace 生态
from transformers.optimization import get_scheduler

from swanlab import log as swanlab_log

# ==============================
# 3. 项目自定义模块
# ==============================
from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.evaluator import Evaluator
from allrec.utils import get_file_name, log, Colors


class LETTER_Trainer:
    """
    LETTER 生成式训练器 (LETTER-TIGER 线路).

    在默认 ``allrec.trainer.Trainer`` 的训练 / 验证 / ``generate`` 评估流程基础上增加:

    - **ranking temperature**: 官方 ``modeling_letter`` 通过 ``set_hyper(temperature)`` 控制
      ranking loss 中的 logits 缩放; 若 ``config['letter_ranking_temperature']`` 存在且模型实现
      ``set_hyper``, 则在每个 epoch 训练开始前同步一次.

    配置说明:
        letter_ranking_temperature (float, 可选):
            传给模型 ``set_hyper`` 的温度; 不设则不调用.

    注意:
        LETTER-LC-Rec (LLaMA + LoRA + DeepSpeed) 与本条 Trainer 假设的 T5 + Accelerate
        流程不同; 若需 LC-Rec 应单独实现 Trainer 或由官方脚本外挂.
    """

    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.accelerator = config['accelerator']
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(
            self.config['ckpt_dir'],
            self.config['model'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    def _sync_letter_ranking_hyper(self):
        """同步 ranking 温度到 LETTER 模型；兼容 ``set_hyper`` 定义在外层或内部 ``t5`` 上。"""
        if 'letter_ranking_temperature' not in self.config:
            return
        temperature = float(self.config['letter_ranking_temperature'])
        unwrapped = self.accelerator.unwrap_model(self.model)
        for module in (unwrapped, getattr(unwrapped, 't5', None)):
            setter = getattr(module, 'set_hyper', None)
            if callable(setter):
                setter(temperature)
                return

    def fit(self, train_dataloader, val_dataloader):
        total_n_steps = len(train_dataloader) * self.config['epochs']
        warmup_steps = int(self.config['warmup_rate'] * total_n_steps)
        n_epochs = np.ceil(total_n_steps / len(train_dataloader)).astype(int)

        self.log(f'Total training steps (per device): {total_n_steps}, warmup_steps: {warmup_steps}')
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, scheduler, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, optimizer, scheduler, train_dataloader, val_dataloader
        )
        print(
            f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, "
            f"num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}"
        )
        self.log(
            f"n_epochs: {n_epochs}, rank: {self.accelerator.process_index}, "
            f"num_processes: {self.accelerator.num_processes},len(train_dataloader): {len(train_dataloader)}"
        )
        best_epoch = 0
        best_val_score = -1

        efficiency = get_monitor(self)
        for epoch in range(n_epochs):
            if efficiency:
                efficiency.start("train")
            self._sync_letter_ranking_hyper()

            train_start_time = time.time()
            self.model.train()
            total_loss = torch.tensor(0.0, device=self.accelerator.device)
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"{Colors.CYAN}Training{Colors.RESET} {Colors.YELLOW}[Epoch {epoch + 1:>3}{Colors.RESET}]",
                disable=not self.accelerator.is_main_process,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{postfix}]"
            )

            for batch_idx, batch in enumerate(train_progress_bar):
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)

                if self.config['max_grad_norm'] is not None:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                optimizer.step()
                scheduler.step()
                total_loss += loss.detach()

            local_avg_loss = total_loss / len(train_dataloader)
            avg_loss = self.accelerator.reduce(local_avg_loss, reduction="mean").item()
            if efficiency:
                efficiency.finish()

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
            if not efficiency:
                msg += f' Train Time: {train_end_time - train_start_time:.2f}s'
            self.log(msg)

            if (epoch + 1) % self.config['eval_interval'] == 0:
                eval_start_time = time.time()
                all_results = self.evaluate(val_dataloader, split='val')
                if efficiency:
                    efficiency.log_epoch(self.log, epoch + 1)
                eval_end_time = time.time()
                eval_time = eval_end_time - eval_start_time

                if self.accelerator.is_main_process:
                    for key in all_results:
                        if self.config['use_swanlab']:
                            swanlab_log(
                                {f"Val_Metric/{key}": all_results[key]}, step=epoch + 1
                            )
                        print(f'{Colors.GREEN}{key}: {Colors.MAGENTA}{all_results[key]:.5f}{Colors.RESET} ', end="")
                        if key == list(all_results.keys())[-1]:
                            print()
                    self.log(f'[Epoch {epoch + 1}] Val Results: {all_results}' + ("" if efficiency else f', Val Time: {eval_time:.2f}s'))

                val_score = all_results[self.config['val_metric']]
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        unwrapped_model = self.accelerator.unwrap_model(self.model)
                        torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                        self.log(f'[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}')
                if self.config['patience'] is not None and epoch + 1 - best_epoch >= self.config['patience']:
                    self.log(f'Early stopping at epoch {epoch + 1}')
                    break
            elif efficiency:
                efficiency.log_epoch(self.log, epoch + 1)

        self.log(f'Best epoch: {best_epoch}, Best val score: {best_val_score}')
        if efficiency:
            efficiency.best_epoch = best_epoch
        return best_epoch, best_val_score

    @measure_evaluation
    def evaluate(self, dataloader, split='test'):
        self._sync_letter_ranking_hyper()
        self.model.eval()

        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        all_preds_list = []
        all_labels_list = []
        for batch in val_progress_bar:
            with torch.no_grad():
                preds = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch,
                    n_return_sequences=self.evaluator.maxk
                )
                preds, labels = self.accelerator.gather_for_metrics((preds, batch["labels"]))
                all_preds_list.append(preds)
                all_labels_list.append(labels)
        global_preds = torch.cat(all_preds_list, dim=0)
        global_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list
        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        output_results = OrderedDict()
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                key = f"{metric}@{k}"
                if key in results:
                    output_results[key] = results[key].detach().mean().item()
                else:
                    output_results[key] = 0.0

        self.accelerator.wait_for_everyone()

        return output_results

    def end(self):
        self.accelerator.end_training()

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)
