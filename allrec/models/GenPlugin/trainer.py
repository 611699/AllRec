"""GenPlugin pretraining, collaborative retrieval and RAR fine-tuning."""

from pathlib import Path

from accelerate.utils import broadcast_object_list
import torch
from transformers.optimization import get_scheduler

from allrec.efficiency import get_monitor, measure_evaluation, predict_batch
from allrec.trainer import Trainer
from .retrieval import build_memory


class GenPlugin_Trainer(Trainer):
    def __init__(self, config, model, tokenizer):
        super().__init__(config, model, tokenizer)
        # All ranks must reload the same best weights, even across a timestamp boundary.
        path = Path(self.saved_model_ckpt)
        if len(path.name.encode()) > 230:
            path = path.with_name(f"GenPlugin-{path.stem[-6:]}.pth")
        self.checkpoint_root = Path(broadcast_object_list([str(path)])[0]).with_suffix("")
        self.saved_model_ckpt = str(self.checkpoint_root / "rar" / "best.pth")

    def _fit_stage(self, raw, train_loader, val_loader, stage):
        config = self.config
        acc = self.accelerator
        epochs, lr = config[stage + "_epochs"], config[stage + "_lr"]
        epochs = config["epochs"] if epochs is None else epochs
        lr = config["lr"] if lr is None else lr
        if epochs < 1 or config["eval_interval"] < 1 or lr <= 0:
            raise ValueError(f"Invalid {stage} epochs, eval_interval or learning rate.")
        schedule_epochs, warmup = epochs, config["warmup_rate"]
        if stage == "rar":
            # The reference creates the scheduler before applying the short RAR stop.
            schedule_epochs = max(epochs, config["rar_schedule_epochs"])
            warmup = config["rar_warmup_rate"]
            if not 0 <= warmup <= 1:
                raise ValueError("rar_warmup_rate must be in [0, 1].")
        path = self.checkpoint_root / stage / "best.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        params = [p for p in raw.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=config["weight_decay"])
        self.model, optimizer, train, val = acc.prepare(raw, optimizer, train_loader, val_loader)
        steps = len(train) * schedule_epochs
        scheduler = get_scheduler("cosine", optimizer=optimizer,
                                  num_warmup_steps=int(steps * warmup),
                                  num_training_steps=steps)
        monitor = get_monitor(self)
        if monitor:
            monitor.stage = stage
        best_epoch, best_score = 0, -float("inf")
        self.log(f"[GenPlugin/{stage}] epochs={epochs}, lr={lr}")
        for epoch in range(1, epochs + 1):
            raw.epoch = epoch - 1
            if monitor:
                monitor.start("train")
            self.model.train()
            total = torch.zeros((), device=acc.device)
            for batch in train:
                optimizer.zero_grad(set_to_none=True)
                loss = self.model(batch).loss
                acc.backward(loss)
                if config["max_grad_norm"] is not None:
                    acc.clip_grad_norm_(params, config["max_grad_norm"])
                optimizer.step()
                if not acc.optimizer_step_was_skipped:
                    scheduler.step()
                total += loss.detach().float()
            if monitor:
                monitor.finish()
            avg_loss = acc.reduce(total, reduction="mean").item() / len(train)
            self.log(f"[GenPlugin/{stage} Epoch {epoch}] Train Loss: {avg_loss:.8f}")
            results = {}
            if epoch % config["eval_interval"] == 0 or epoch == epochs:
                results = self.evaluate(val, split="val")
                self.log(f"[GenPlugin/{stage} Epoch {epoch}] Val Results: {results}")
                score = results[config["val_metric"]]
                if score > best_score:
                    best_epoch, best_score = epoch, score
                    if acc.is_main_process:
                        torch.save(raw.state_dict(), path)
                        self.log(f"[GenPlugin/{stage}] Saved best checkpoint to {path}")
            if monitor:
                monitor.log_epoch(self.log, epoch)
            if config["use_swanlab"] and acc.is_main_process:
                from swanlab import log
                metrics = {f"{stage}/val/{key}": value for key, value in results.items()}
                log({f"{stage}/loss": avg_loss, f"{stage}/lr": scheduler.get_last_lr()[0], **metrics})
            if results and config["patience"] is not None and epoch - best_epoch >= config["patience"]:
                break

        acc.wait_for_everyone()
        if best_epoch == 0:
            raise RuntimeError(f"No valid GenPlugin/{stage} checkpoint.")
        if monitor:
            monitor.best_epoch = best_epoch
        self.model = acc.unwrap_model(self.model, keep_fp32_wrapper=False)
        self.model.zero_grad(set_to_none=True)
        acc.free_memory()
        raw.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.log(f"[GenPlugin/{stage}] Best epoch: {best_epoch}, best val score: {best_score}")
        return best_epoch, best_score

    def fit(self, train_dataloader, val_dataloader):
        raw = self.model.to(self.accelerator.device)
        raw.set_stage("pretrain")
        self._fit_stage(raw, train_dataloader, val_dataloader, "pretrain")
        if self.config["cf_checkpoint"]:
            weights = torch.load(self.config["cf_checkpoint"], map_location="cpu", weights_only=True)
            raw.cf.load_state_dict(weights, strict=True)
            self.log(f"[GenPlugin/cf] Loaded {self.config['cf_checkpoint']}")
        else:
            raw.cf.requires_grad_(True)
            self._fit_stage(raw.cf, train_dataloader, val_dataloader, "cf")
        raw.set_stage("rar")
        raw.memory = build_memory(raw)
        return self._fit_stage(raw, train_dataloader, val_dataloader, "rar")

    @torch.no_grad()
    @measure_evaluation
    def evaluate(self, dataloader, split="test"):
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        totals = {}
        count = 0
        for batch in dataloader:
            predictions = predict_batch(self, dataloader, model.generate, batch,
                                        n_return_sequences=self.evaluator.maxk)
            # Gather inside the loop so Accelerate drops only the padded final examples.
            preds, labels = self.accelerator.gather_for_metrics((predictions, batch["labels"]))
            for key, values in self.evaluator.calculate_metrics(preds, labels).items():
                totals[key] = totals.get(key, 0) + values.sum()
            count += len(labels)
        if count == 0:
            raise ValueError(f"Empty GenPlugin {split} split.")
        return {key: value.item() / count for key, value in totals.items()}
