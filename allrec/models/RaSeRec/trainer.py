"""复用公共优化与早停逻辑，在本模型内串联预训练、记忆构建和 RAFT。"""
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate.utils import broadcast_object_list

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer
from allrec.utils import load_best_checkpoint
from .memory import TrainingMemory
from .semantic_dataset import SemanticTrainDataset


class RaSeRec_Trainer(Trainer):
    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        # 公共文件名包含启动时间；各进程可能跨秒启动，统一使用主进程保存路径。
        paths = [self.saved_model_ckpt]
        broadcast_object_list(paths, from_process=0)
        self.checkpoint_root = Path(paths[0]).with_suffix('')
        self.saved_model_ckpt = str(self.checkpoint_root / 'finetune' / 'best.pth')

    def fit(self, train_dataloader, val_dataloader):
        if not len(train_dataloader) or not len(val_dataloader):
            raise ValueError('RaSeRec requires nonempty train and validation datasets.')
        if not 1 <= int(self.config['eval_interval']) <= int(self.config['epochs']):
            raise ValueError('RaSeRec requires 1 <= eval_interval <= epochs to save a best checkpoint.')
        final_checkpoint = self.saved_model_ckpt
        Path(final_checkpoint).parent.mkdir(parents=True, exist_ok=True)
        model = self.accelerator.unwrap_model(self.model)
        external_pretrain = self.config.get('pre_training_ckpt')
        self.pretrain_results = None
        if external_pretrain:
            model.load_pretrained_backbone(torch.load(external_pretrain, map_location='cpu', weights_only=False))
            self.log(f'RaSeRec: loaded pretraining backbone from {external_pretrain}')
        else:
            self.log('RaSeRec stage 1/2: collaborative pretraining (official DuoRec us_x).')
            model.set_stage('pretrain')
            self.model = model
            pretrain_dir = self.checkpoint_root / 'pretrain'
            pretrain_dir.mkdir(parents=True, exist_ok=True)
            pretrain_checkpoint = str(pretrain_dir / 'best.pth')
            self.saved_model_ckpt = pretrain_checkpoint
            semantic_train = DataLoader(
                SemanticTrainDataset(train_dataloader.dataset),
                batch_size=train_dataloader.batch_size, shuffle=True,
                num_workers=train_dataloader.num_workers, pin_memory=train_dataloader.pin_memory,
                collate_fn=train_dataloader.collate_fn,
            )
            # 两阶段从第 1 轮分别计数，预训练只写本地日志。
            original_config = self.config
            self.config = dict(original_config, use_swanlab=False)
            try:
                self.pretrain_results = super().fit(semantic_train, val_dataloader)
            finally:
                self.config = original_config
            self.accelerator.wait_for_everyone()
            model = self.accelerator.unwrap_model(self.model)
            model.load_state_dict(load_best_checkpoint(
                pretrain_checkpoint, self.pretrain_results[0], weights_only=False
            ))
            # DDP 的可训练参数集合在阶段间发生变化，必须重新建立包装和优化器。
            self.accelerator.free_memory()
        self.saved_model_ckpt = final_checkpoint
        model.set_stage('raft')
        memory_loader = DataLoader(
            train_dataloader.dataset, batch_size=self.config['eval_batch_size'], shuffle=False,
            num_workers=train_dataloader.num_workers, pin_memory=train_dataloader.pin_memory,
            collate_fn=train_dataloader.collate_fn,
        )
        model.to(self.accelerator.device)
        model.memory = TrainingMemory.build(model, memory_loader)
        self.log(f'RaSeRec stage 2/2: frozen backbone, train-only memory '
                 f'({len(model.memory.seq)} entries; {model.memory.backend}), training RAM.')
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
        for batch in tqdm(dataloader, total=len(dataloader), desc=f'RaSeRec {model.stage} - {split}',
                          disable=not self.accelerator.is_main_process):
            predictions = predict_batch(self, dataloader, model.generate, batch, n_return_sequences=self.evaluator.maxk)
            # 每批仍在 DataLoader 上下文中时汇总，剔除分布式末批补齐的重复样本。
            predictions, labels = self.accelerator.gather_for_metrics((predictions, batch['labels']))
            values = self.evaluator.calculate_metrics(predictions, labels)
            for key in sums:
                sums[key] += values[key].sum().item()
            count += len(labels)
        if not count:
            raise ValueError(f'RaSeRec {split} dataloader contains no samples.')
        self.accelerator.wait_for_everyone()
        return OrderedDict((key, value / count) for key, value in sums.items())
