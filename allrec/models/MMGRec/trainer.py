"""MMGRec uses AllRec's public optimization and evaluation protocol."""

from allrec.trainer import Trainer


class MMGRec_Trainer(Trainer):
    """Inherit AdamW, warmup/cosine, clipping, logging and early stopping."""

    def fit(self, train_dataloader, val_dataloader):
        if len(train_dataloader) == 0:
            raise ValueError("MMGRec training dataloader is empty.")
        return super().fit(train_dataloader, val_dataloader)
