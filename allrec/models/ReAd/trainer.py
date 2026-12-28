"""ReAd 两阶段训练；复用公共优化/早停，独立处理逐批分布式评估。"""
from collections import OrderedDict
from pathlib import Path

import torch
from accelerate.utils import broadcast_object_list
from torch.utils.data import DataLoader
from tqdm import tqdm

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer
from allrec.utils import load_best_checkpoint
from .memory import TrainingMemory


class ReAd_Trainer(Trainer):
    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        # 公共命名包含启动时间，统一各进程的保存路径，避免跨秒启动读取不同文件。
        paths = [self.saved_model_ckpt]
        broadcast_object_list(paths, from_process=0)
        self.checkpoint_root = Path(paths[0]).with_suffix('')
        self.saved_model_ckpt = str(self.checkpoint_root / 'finetune' / 'best.pth')
        self.pretrain_results = None

    def fit(self, train_dataloader, val_dataloader):
        if not len(train_dataloader) or not len(val_dataloader):
            raise ValueError('ReAd requires nonempty training and validation datasets.')
        if not 1 <= int(self.config['eval_interval']) <= int(self.config['epochs']):
            raise ValueError('Require 1 <= eval_interval <= epochs to save a best checkpoint.')
        final_checkpoint = self.saved_model_ckpt
        Path(final_checkpoint).parent.mkdir(parents=True, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model)
        external_pretrain = self.config.get('pre_training_ckpt')
        if external_pretrain:
            model.load_pretrained_backbone(torch.load(external_pretrain, map_location='cpu', weights_only=False))
            self.log(f'ReAd: loaded SASRec backbone from {external_pretrain}')
        else:
            model.set_stage('pretrain')
            self.model = model
            pretrain_dir = self.checkpoint_root / 'pretrain'
            pretrain_dir.mkdir(parents=True, exist_ok=True)
            pretrain_checkpoint = str(pretrain_dir / 'best.pth')
            self.saved_model_ckpt = pretrain_checkpoint
            self.log(f'ReAd stage 1/2: SASRec CE pretraining; candidates={model.negative_sample_mode}.')
            # 两阶段从第 1 轮分别计数，预训练只写本地日志。
            original_config = self.config
            self.config = dict(original_config, use_swanlab=False)
            try:
                self.pretrain_results = super().fit(train_dataloader, val_dataloader)
            finally:
                self.config = original_config
            self.accelerator.wait_for_everyone()
            model = self.accelerator.unwrap_model(self.model)
            model.load_state_dict(load_best_checkpoint(
                pretrain_checkpoint, self.pretrain_results[0], weights_only=False
            ))
            # 两阶段的可训练参数不同，必须重建 DDP 包装、优化器与调度器。
            self.accelerator.free_memory()
        self.saved_model_ckpt = final_checkpoint
        model.set_stage('adapt')
        model.to(self.accelerator.device)
        memory_loader = DataLoader(
            train_dataloader.dataset, batch_size=self.config['eval_batch_size'], shuffle=False,
            num_workers=train_dataloader.num_workers, pin_memory=train_dataloader.pin_memory,
            collate_fn=train_dataloader.collate_fn,
        )
        model.memory = TrainingMemory.build(model, memory_loader)
        self.log(f'ReAd stage 2/2: frozen SASRec, {len(model.memory.targets)} training-only memory '
                 f'entries, learning Wq/Wk/Wv with CE + KL; candidates={model.negative_sample_mode}.')
        self.model = model
        return super().fit(train_dataloader, val_dataloader)

    @measure_evaluation
    @torch.no_grad()
    def evaluate(self, dataloader, split='test'):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        sums = OrderedDict((f'{metric}@{k}', 0.0)
                           for metric in self.config['metrics'] for k in self.config['topk'])
        count = 0
        for batch in tqdm(dataloader, total=len(dataloader), desc=f'ReAd {model.stage} - {split}',
                          disable=not self.accelerator.is_main_process):
            predictions = predict_batch(self, dataloader, model.generate, batch, n_return_sequences=self.evaluator.maxk)
            # 在每批 DataLoader 上下文内汇总，让 Accelerate 剔除尾批补齐样本。
            predictions, labels = self.accelerator.gather_for_metrics((predictions, batch['labels']))
            values = self.evaluator.calculate_metrics(predictions, labels)
            for key in sums:
                sums[key] += values[key].sum().item()
            count += len(labels)
        if not count:
            raise ValueError(f'ReAd {split} dataloader contains no samples.')
        self.accelerator.wait_for_everyone()
        return OrderedDict((key, value / count) for key, value in sums.items())
