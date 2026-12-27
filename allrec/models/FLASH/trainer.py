from allrec.trainer import Trainer


class FLASH_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        # 官方使用固定预热步数，公共 Trainer 按总步数与预热比例的乘积向下取整。
        steps = self.config["flash_warmup_steps"]
        if steps is not None:
            total = len(train_dataloader) * self.config["epochs"]
            self.config = dict(self.config, warmup_rate=(steps + 0.5) / total)
        return super().fit(train_dataloader, val_dataloader)
