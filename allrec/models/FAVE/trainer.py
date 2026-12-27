from pathlib import Path

from allrec.trainer import Trainer
from allrec.utils import load_best_checkpoint


class FAVE_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        final_model = self.model
        root = Path(self.saved_model_ckpt).with_suffix("")
        initial = type(final_model)(self.config, final_model.dataset, final_model.tokenizer)
        initial.set_stage("pretrain")
        # 预训练保留本地日志，SwanLab 只记录第二阶段，避免两个阶段共用相同步数。
        cfg = dict(self.config, epochs=self.config["pretrain_epochs"] or self.config["epochs"],
                   use_swanlab=False)
        pretrainer = Trainer(cfg, initial, final_model.tokenizer)
        path = root / "pretrain" / "best.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        pretrainer.saved_model_ckpt = str(path)
        self.log(f"[Pretrain] epochs={cfg['epochs']}")
        best_epoch, _ = pretrainer.fit(train_dataloader, val_dataloader)
        self.accelerator.wait_for_everyone()
        state = load_best_checkpoint(path, best_epoch, weights_only=True)
        final_model.load_state_dict(state)
        final_model.set_stage("finetune")
        del initial, state, pretrainer
        self.accelerator.free_memory()
        path = root / "finetune" / "best.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.saved_model_ckpt = str(path)
        self.log("[finetune] Starting training")
        return super().fit(train_dataloader, val_dataloader)
