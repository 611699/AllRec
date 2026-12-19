"""CARD 协同预训练使用目录内的 SASRec，训练、恢复和测试沿用公共 Pipeline。"""

from logging import getLogger
import os
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from swanlab import init as swanlab_init

from allrec.pipeline import Pipeline
from allrec.utils import (
    get_dataset, get_local_time, init_device, init_logger, init_seed,
    maybe_log_custom_pipeline,
)
from .model import SASRec_allitem_InfoNCE
from .tokenizer import SASRec_allitem_InfoNCE_Tokenizer
from .trainer import SASRec_allitem_InfoNCE_Trainer


class SASRec_allitem_InfoNCE_Pipeline(Pipeline):
    def __init__(self, config):
        # 公共构造器会按模型名查找其他模型目录，协同阶段直接绑定本地实现。
        self.config = dict(config)
        self.config["run_local_time"] = get_local_time()
        for key in ("log_dir", "ckpt_dir"):
            self.config[key] = str(Path(self.config[key]) / "CARD" / "collaborative")
        self.checkpoint_path = None

        world_size = int(os.environ.get("WORLD_SIZE", 1))
        kwargs_handlers = None
        if world_size > 1:
            kwargs_handlers = [
                DistributedDataParallelKwargs(
                    find_unused_parameters=bool(self.config.get("ddp_find_unused_parameters", False))
                )
            ]

        self.accelerator = Accelerator(kwargs_handlers=kwargs_handlers)
        self.config['accelerator'] = self.accelerator  # 存入 config 方便后续使用
        self.config['device'], self.config['use_ddp'] = init_device()

        init_seed(self.config['rand_seed'], self.config['reproducibility'])
        init_logger(self.config)
        self.logger = getLogger()
        maybe_log_custom_pipeline(type(self), self.config)
        self.log_config(self.config)

        with self.accelerator.main_process_first():
            if self.config['use_swanlab'] and self.accelerator.is_main_process:
                swanlab_init(
                    project = "AllRec",
                    workspace = "A611699",
                    config = self.config,
                )

        with self.accelerator.main_process_first():
            self.raw_dataset = get_dataset(self.config["dataset"])(self.config)
            self.log(self.raw_dataset)  # 打印数据集基本信息
            self.split_datasets = self.raw_dataset.split()

        with self.accelerator.main_process_first():
            self.tokenizer = SASRec_allitem_InfoNCE_Tokenizer(self.config, self.raw_dataset)

        with self.accelerator.main_process_first():
            for k, v in self.split_datasets.items():
                self.log("split datasets type:{}, len:{}".format(k, len(v)))
            self.tokenized_datasets = self.tokenizer.tokenize_datasets(self.split_datasets)

        with self.accelerator.main_process_first():
            self.model = SASRec_allitem_InfoNCE(self.config, self.raw_dataset, self.tokenizer)
            self.log(self.model)
            self.log(self.model.n_parameters)

        self.trainer = SASRec_allitem_InfoNCE_Trainer(self.config, self.model, self.tokenizer)
