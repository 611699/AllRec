# ==============================
# 1. Python 内置标准库
# ==============================
import os
import sys
import json
from datetime import datetime
from collections import defaultdict, OrderedDict
from logging import getLogger
from typing import Union
import time
# ==============================
# 2. 第三方库 (深度学习与工具类)
# ==============================
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

# HuggingFace 生态
from accelerate import Accelerator
from transformers.optimization import get_scheduler

# 实验管理与进度显示
from tqdm import tqdm
from swanlab import init as swanlab_init
from swanlab import log as swanlab_log

# ==============================
# 3. 项目自定义模块
# ==============================
from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.dataset import AbstractDataset
from allrec.model import AbstractModel
from allrec.tokenizer import AbstractTokenizer
from allrec.evaluator import Evaluator
from allrec.utils import (get_file_name, log, Colors)


class Trainer:
    """
    通用训练器, 负责模型训练, 验证与评估.

    参数:
        config (dict): 训练配置字典, 包含学习率, 训练轮数, 评估频率等超参数.
        model (AbstractModel): 已实例化的推荐模型.
        tokenizer (AbstractTokenizer): 与模型配套的 tokenizer 实例.

    属性:
        accelerator (Accelerator): 分布式与混合精度训练封装.
        evaluator (Evaluator): 指标评估器, 负责计算 recall, ndcg 等排序指标.
        saved_model_ckpt (str): 当前配置对应的最优模型 checkpoint 保存路径.
    """

    def __init__(self, config: dict, model: AbstractModel, tokenizer: AbstractTokenizer):
        self.config = config
        self.model = model
        self.accelerator: Accelerator = config['accelerator']
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(
            self.config['ckpt_dir'],
            self.config['model'],
            get_file_name(self.config, suffix='.pth')
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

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
    def evaluate(self, dataloader, split='test'):
        """
        在指定 dataloader 上评估模型性能.

        参数:
            dataloader:
                验证或测试 DataLoader. 每个 batch 通常包含:
                    {
                        "input_ids": torch.LongTensor, shape=(B, L),
                        "attention_mask": torch.LongTensor, shape=(B, L),
                        "labels": torch.LongTensor, shape=(B, 1),
                        "seq_lens": torch.LongTensor, shape=(B,)
                    }

            split:
                当前评估数据划分名称, 例如 "val" 或 "test".

        返回:
            OrderedDict:
                key 是指标名, 例如 "ndcg@10".
                value 是该指标在全体样本上的平均分.
        """
        # 切换到评估模式, 关闭 dropout 等训练特有行为.
        self.model.eval()

        # 评估进度条.
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"{Colors.CYAN}Eval{Colors.RESET} - {Colors.YELLOW}{split}{Colors.RESET}",   # e.g. "Eval - test"
            disable=not self.accelerator.is_main_process,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        # 遍历所有评估 batch, 收集预测结果与标签.
        all_preds_list = []
        all_labels_list = []
        for batch in val_progress_bar:
            with torch.no_grad():
                # 评估时直接调用解包后的原始模型, 避免 DDP 包装影响 generate 接口.
                preds = predict_batch(self, dataloader, unwrapped_model.generate,
                    batch, 
                    n_return_sequences=self.evaluator.maxk
                )
                # 迭代结束前逐批汇总，Accelerate 才能按尾批余数去掉补齐样本。
                preds, labels = self.accelerator.gather_for_metrics((preds, batch["labels"]))
                all_preds_list.append(preds)
                all_labels_list.append(labels)
        global_preds = torch.cat(all_preds_list, dim=0)
        global_labels = torch.cat(all_labels_list, dim=0)
        del all_preds_list, all_labels_list
        # results 中每个 value 都是 [N_global] 张量.
        results = self.evaluator.calculate_metrics(global_preds, global_labels)

        # 对所有样本的指标值取平均, 得到最终标量指标.
        output_results = OrderedDict()
        for metric in self.config['metrics']:   # e.g. ["ndcg", "recall"]
            for k in self.config['topk']:       # e.g. [5, 10, 20]
                key = f"{metric}@{k}"          # e.g. "ndcg@10"
                if key in results:
                    output_results[key] = results[key].detach().mean().item()
                else:
                    output_results[key] = 0.0

        self.accelerator.wait_for_everyone()

        return output_results


    def end(self):
        """
        结束训练, 释放 Accelerator 持有的资源.
        """
        self.accelerator.end_training()

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)
