# 本文件只提供 AllRec 动态发现所需的占位模型类:
# MiniOneRec 的真实训练与生成逻辑都在专用 pipeline/trainer 中执行。
from allrec.model import AbstractModel


class MiniOneRec(AbstractModel):
    """
    Placeholder class for AllRec dynamic discovery.

    MiniOneRec uses a dedicated Pipeline and HF/TRL trainers instead of the
    default AbstractModel training path.
    """

    def calculate_loss(self, batch):
        # 方法说明：占位模型不实现默认 AllRec loss；真实 SFT/RL loss 在 MiniOneRec_Pipeline/Trainer 中计算。
        raise NotImplementedError("MiniOneRec is driven by MiniOneRec_Pipeline.")

    def generate(self, batch, n_return_sequences=1):
        # 方法说明：占位模型不实现默认生成；真实 SID 生成在 MiniOneRec 专用评估/GRPO trainer 中执行。
        raise NotImplementedError("MiniOneRec is driven by MiniOneRec_Pipeline.")
