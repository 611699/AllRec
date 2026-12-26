"""AllRec entry point for GenPlugin. An explicit checkpoint runs test only."""

from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline
from .retrieval import build_memory


class GenPlugin_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category, checkpoint_path=None, config_dict=None):
        if dataset_name not in (
            "AmazonReviews2014", "AmazonReviews2018", "AmazonReviews2023",
            "MovieLens", "MicroLens",
        ):
            raise ValueError(
                f"GenPlugin 的 BM25 检索需要物品标题，尚未为 {dataset_name} 适配 title 字段。"
            )
        super().__init__(model_name, dataset_name, category, checkpoint_path, config_dict)

    def _loader(self, split):
        train = split == "train"
        return DataLoader(
            self.tokenized_datasets[split],
            batch_size=self.config["train_batch_size" if train else "eval_batch_size"],
            shuffle=train, collate_fn=self.tokenizer.collate_fn[split],
            num_workers=self.config["data_loader_num_workers"], pin_memory=self.config["pin_memory"],
        )

    def run(self):
        best_epoch, best_score = None, None
        if self.checkpoint_path is None:
            best_epoch, best_score = self.trainer.fit(self._loader("train"), self._loader("val"))
        # Both paths have now strictly restored weights. No training-time index survives a load.
        self.model.to(self.accelerator.device).eval()
        if self.model.stage == "rar":
            self.model.memory = build_memory(self.model, test=True)
        self.trainer.model = self.model
        test = self.accelerator.prepare(self._loader("test"))
        results = self.trainer.evaluate(test, split="test")
        self.log(f"Test Results: {results}")
        self.trainer.end()
        return dict(best_epoch=best_epoch, best_val_score=best_score, test_results=results)
