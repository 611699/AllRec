from allrec.trainer import Trainer


class MQL4GRec_Trainer(Trainer):
    """
    MQL4GRec 沿用 AllRec 通用训练/评测循环；双流 RQVAE、多任务与束搜索打分融合在
    ``MQL4GRec_Tokenizer`` / ``MQL4GRec`` 中实现（与 MACRec 分工一致）。
    """

    pass
