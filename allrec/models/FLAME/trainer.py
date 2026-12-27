from pathlib import Path

from allrec.trainer import Trainer
from allrec.utils import load_best_checkpoint


class FLAME_Trainer(Trainer):
    def fit(self, train_dataloader, val_dataloader):
        final_model = self.model
        root = Path(self.saved_model_ckpt).with_suffix("")
        initial = type(final_model)(self.config, final_model.dataset, final_model.tokenizer)
        initial.stage = "pretrain"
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
        initial.load_state_dict(state)
        final_model.anchor = initial.student.requires_grad_(False)
        final_model.stage = "joint"
        del initial, state, pretrainer
        self.accelerator.free_memory()
        path = root / "joint" / "best.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.saved_model_ckpt = str(path)
        self.log("[joint] Starting training")

        # 冻结网络仅参与训练，独立推理只需学生权重。
        def student_only(module, state, prefix, metadata):
            for key in list(state):
                if key.startswith(prefix + "anchor."):
                    del state[key]

        # Accelerate 在最后一批前设置 end_of_dataloader，下一轮使用新的退火权重。
        start, end = self.config["lambda_0"], self.config["lambda_R"]
        epochs = self.config["epochs"]
        epoch = 1
        final_model.coefficient = start * (end / start) ** (epoch / epochs)

        def anneal(module, inputs, output):
            nonlocal epoch
            if module.training and self.accelerator.gradient_state.end_of_dataloader:
                epoch += 1
                module.coefficient = start * (end / start) ** (epoch / epochs)

        schedule = final_model.register_forward_hook(anneal)
        hook = final_model.register_state_dict_post_hook(student_only)
        try:
            return super().fit(train_dataloader, val_dataloader)
        finally:
            schedule.remove()
            hook.remove()
            final_model.anchor = None
