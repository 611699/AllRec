import torch
from torch.nn import functional as F

from allrec.efficiency import measure_evaluation, predict_batch
from allrec.trainer import Trainer


class PLB_Trainer(Trainer):
    """Select the lowest validation loss. Only test uses item-level decoding."""

    @measure_evaluation
    @torch.no_grad()
    def evaluate(self, dataloader, split="test"):
        if split != "val":
            return super().evaluate(dataloader, split)
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        total = 0
        count = 0
        for batch in dataloader:
            logits, labels, groups = predict_batch(self, dataloader, model.teacher_force, batch)
            losses = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
            # Remove padded DDP samples before updating the adversarial weights.
            losses, groups = self.accelerator.gather_for_metrics((losses, groups))
            total = total + model.balance.reduce_prefixes(losses, groups) * len(groups)
            count += len(groups)
        loss = (total / count).item()
        # The shared trainer maximizes a score initialized at -1.
        return {"loss": loss, "inverse_loss": 1.0 / (1.0 + loss)}
