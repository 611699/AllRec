"""Generic AllRec training; supplied RecGPT checkpoints are evaluation-only."""

from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline


class RecGPT_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category, checkpoint_path=None, config_dict=None):
        config = dict(config_dict or {})
        config['_recgpt_checkpoint_path'] = checkpoint_path
        super().__init__(model_name, dataset_name, category, checkpoint_path, config)

    def run(self):
        if self.checkpoint_path is None:
            return super().run()
        test_loader = DataLoader(
            self.tokenized_datasets['test'], batch_size=self.config['eval_batch_size'],
            shuffle=False, collate_fn=self.tokenizer.collate_fn['test'],
            num_workers=self.config['data_loader_num_workers'], pin_memory=self.config['pin_memory'],
        )
        model, test_loader = self.accelerator.prepare(self.model, test_loader)
        self.model = self.trainer.model = model
        results = self.trainer.evaluate(test_loader, split='test')
        self.log(f'[RecGPT] Checkpoint-only test results: {results}')
        self.trainer.end()
        return {'best_epoch': None, 'best_val_score': None, 'test_results': results}
