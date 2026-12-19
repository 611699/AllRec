from allrec.trainer import Trainer


class MACRec_Trainer(Trainer):
    """
    MACRec uses the standard AllRec optimization/evaluation loop.

    The model-specific pieces live in MACRec_Tokenizer and MACRec:
    - tokenizer builds/caches cross-modal RQ-VAE semantic IDs and expands each
      sequential training window into six MACRec tasks.
    - model.generate performs text/image constrained beam search and score
      ensemble before returning AllRec item ids for the shared evaluator.
    """

    pass
