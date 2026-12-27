from allrec.trainer import Trainer


class TADA_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        with self.accelerator.main_process_first():
            train_dataloader.dataset.prepare(self.model.dataset, self.config)
        return super().fit(train_dataloader, val_dataloader)
