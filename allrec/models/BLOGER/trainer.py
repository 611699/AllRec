import torch
from accelerate.utils import broadcast
from swanlab import log as swanlab_log

from allrec.trainer import Trainer
from .backbone import combine, outer_gradients
from .rqvae.quantizer import pretrain


class BLOGER_Trainer(Trainer):
    def _initialize(self):
        cfg, acc = self.config, self.accelerator
        model = self.model
        path = model.tokenizer.pretrain_path
        if acc.is_main_process:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                pretrain(model.rq, model.features, cfg, path, self.log)
            self.log(f"[BLOGER] Loading pretrained RQ-VAE from {path}")
            model.rq.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        acc.wait_for_everyone()
        model.to(acc.device)
        # 外层需要 autograd.grad 和二阶导数，训练时显式同步梯度，避免 DDP 重复归约。
        if acc.num_processes > 1:
            with torch.no_grad():
                for p in model.parameters():
                    p.copy_(broadcast(p, from_process=0))

    def _mean(self, grad):
        if grad is None or self.accelerator.num_processes == 1:
            return grad
        return self.accelerator.reduce(grad.contiguous(), reduction="mean")

    def _outer_step(self, batch, optimizer):
        cfg = self.config
        optimizer.zero_grad()
        loss_id, loss_rec, g_id, g_rec = outer_gradients(self.model, batch, cfg)
        for p, g, r in zip(self.model.rq.parameters(), g_id, g_rec):
            p.grad = combine(self._mean(g), self._mean(r), cfg["gamma"], cfg["pcgrad"])
        optimizer.step()
        return loss_id, loss_rec

    def _train_epoch(self, loader, opt_rec, opt_id):
        self.model.train()
        interval = max(1, len(loader) // self.config["freq_out"])
        totals = torch.zeros(3, device=self.accelerator.device)
        count = 0
        for step, batch in enumerate(loader, 1):
            opt_rec.zero_grad()
            loss = self.model(batch).loss
            loss.backward()
            for p in self.model.rec.parameters():
                p.grad = self._mean(p.grad)
            opt_rec.step()
            totals[0] += loss.detach()
            if step % interval == 0:
                id_loss, outer = self._outer_step(batch, opt_id)
                totals[1] += id_loss
                totals[2] += outer
                count += 1
        totals[0] /= len(loader)
        totals[1:] /= count
        return dict(zip(("inner", "quantization", "outer"), self._mean(totals).tolist()))

    @torch.no_grad()
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        model.build_catalog()
        return super().evaluate(dataloader, split)

    def fit(self, train_dataloader, val_dataloader):
        self._initialize()
        cfg, acc = self.config, self.accelerator
        train, val = acc.prepare(train_dataloader, val_dataloader)
        opt_rec = torch.optim.AdamW(self.model.rec.parameters(), lr=cfg["lr"],
                                    weight_decay=cfg["weight_decay"])
        opt_id = torch.optim.AdamW(self.model.rq.parameters(), lr=cfg["lr_id"],
                                   weight_decay=cfg["wd_id"])
        best = -float("inf")
        best_epoch = 0
        for epoch in range(1, cfg["epochs"] + 1):
            train_metrics = self._train_epoch(train, opt_rec, opt_id)
            self.log(f"[BLOGER] epoch={epoch} train={train_metrics}")
            if acc.is_main_process and cfg["use_swanlab"]:
                swanlab_log({f"Train/{k}": v for k, v in train_metrics.items()}, step=epoch)
            if epoch % cfg["eval_interval"] and epoch < cfg["epochs"]:
                continue
            metrics = self.evaluate(val, split="val")
            self.log(f"[BLOGER] epoch={epoch} val={metrics}")
            if acc.is_main_process and cfg["use_swanlab"]:
                swanlab_log({f"Val_Metric/{k}": v for k, v in metrics.items()}, step=epoch)
            score = metrics[cfg["val_metric"]]
            if score > best:
                best, best_epoch = score, epoch
                if acc.is_main_process:
                    torch.save(self.model.state_dict(), self.saved_model_ckpt)
                    self.log(f"[BLOGER] Saved joint checkpoint to {self.saved_model_ckpt}")
            elif cfg["patience"] is not None and epoch - best_epoch >= cfg["patience"]:
                break
        self.log(f"[BLOGER] best_epoch={best_epoch} {cfg['val_metric']}={best}")
        return best_epoch, best
