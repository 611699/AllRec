"""RaSeRec 专用两阶段入口；仅继承公共 Pipeline，不依赖其他模型目录。"""
from datetime import datetime

from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline
from allrec.utils import load_best_checkpoint
from .memory import TrainingMemory


class RaSeRec_Pipeline(Pipeline):
    def _dataloader(self, split, shuffle=False):
        return DataLoader(
            self.tokenized_datasets[split],
            batch_size=self.config['train_batch_size'] if split == 'train' else self.config['eval_batch_size'],
            shuffle=shuffle, collate_fn=self.tokenizer.collate_fn[split],
            num_workers=self.config['data_loader_num_workers'], pin_memory=self.config['pin_memory'],
        )

    def run(self):
        best_epoch, best_val_score = None, None
        if self.checkpoint_path is None:
            best_epoch, best_val_score = self.trainer.fit(self._dataloader('train', True), self._dataloader('val'))
        self.accelerator.wait_for_everyone()
        model = self.accelerator.unwrap_model(self.trainer.model)
        if self.checkpoint_path is None:
            model.load_state_dict(load_best_checkpoint(
                self.trainer.saved_model_ckpt, best_epoch, weights_only=False
            ))
            self.log(f'Loaded best RaSeRec RAM checkpoint from {self.trainer.saved_model_ckpt}')
        if model.stage != 'raft':
            raise ValueError('Use --pre_training_ckpt=PATH for a pretraining checkpoint; --checkpoint expects RAFT weights.')
        # 外部 checkpoint 直接测试；恢复之后强制重建训练记忆，不使用验证/测试标签。
        model.to(self.accelerator.device)
        model.memory = TrainingMemory.build(model, self._dataloader('train'))
        self.model, test_dataloader = self.accelerator.prepare(model, self._dataloader('test'))
        self.trainer.model = self.model
        test_results = self.trainer.evaluate(test_dataloader, split='test')
        self.log(f'Test Results: {test_results}')
        self.log(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.trainer.end()
        return {'best_epoch': best_epoch, 'best_val_score': best_val_score, 'test_results': test_results}
