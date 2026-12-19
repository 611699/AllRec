# ------------------- 导入标准库 -------------------
from datetime import datetime, timedelta  # 用于获取当前时间
import os                      # 用于文件路径拼接,目录创建,环境变量读取等操作
from logging import getLogger  # 用于获取一个 logger 对象,打印日志(训练过程中的信息,警告,错误等)
from typing import Union       # 用于类型提示,表示某个参数可以是多种类型(例如 str 或 AbstractModel)

# ------------------ 导入第三方库 ------------------
import torch                   # 导入 PyTorch,用于深度学习训练和张量计算
from accelerate import Accelerator  # HuggingFace Accelerate 库,用来简化多 GPU / 分布式训练
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.data import DataLoader  # PyTorch 的 DataLoader,用于批量加载数据集

# ------------------ 导入外部库 ------------------
from swanlab import init as swanlab_init  # 用于训练的实验管理工具

# ------------------ 项目内部模块导入 ------------------
from allrec.dataset import AbstractDataset  # 自定义数据集抽象类
from allrec.model import AbstractModel      # 自定义模型抽象类
from allrec.tokenizer import AbstractTokenizer  # 自定义 tokenizer 抽象类
from allrec.utils import (
    load_best_checkpoint,
    get_config, init_seed, init_logger, init_device,
    get_dataset, get_tokenizer, get_model, get_trainer, log, Colors,
    maybe_log_custom_pipeline,
)  # 工具模块中的各种函数


class CoCoRec_Pipeline:
    """
    CoCoRec 专用训练与评测流水线(与默认 allrec.pipeline.Pipeline 逻辑一致,
    后续可在本文件中单独演进).

    负责按配置依次构建 dataset, tokenizer, model, trainer,
    并串联训练集, 验证集和测试集的 DataLoader 与执行流程.
    """

    def __init__(
        self,
        model_name: str,      # 模型名称(字符串)
        dataset_name: str,    # 数据集名称(字符串)
        category: str,                    # 数据集类别(字符串)
        checkpoint_path: str = None,                # 模型参数 checkpoint 文件路径(可选)
        config_dict: dict = None,                   # 配置字典(可选)
    ):
        # 1. 默认配置 < 数据集 config.yaml < 模型 config.yaml < config_dict
        self.config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_dict=config_dict #命令行传入的额外配置
        )
        self.config['model'] = model_name
        self.config['dataset'] = dataset_name
        self.config['category'] = category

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
        self.checkpoint_path = checkpoint_path

        # 4. 设置随机种子和日志系统(保证实验可复现 & 输出日志)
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
            # 5. 加载数据集
            # get_dataset 返回的是类,这里再用 (self.config) 实例化
            self.raw_dataset = get_dataset(dataset_name, model_name=model_name)(self.config)
            self.log(self.raw_dataset)  # 打印数据集基本信息
            self.split_datasets = self.raw_dataset.split()

        with self.accelerator.main_process_first():
            # 根据 model_name 找到对应的 tokenizer 类,并实例化
            self.tokenizer = get_tokenizer(model_name)(self.config, self.raw_dataset)

        with self.accelerator.main_process_first():
            for k, v in self.split_datasets.items():
                self.log("split datasets type:{}, len:{}".format(k, len(v)))
            self.tokenized_datasets = self.tokenizer.tokenize_datasets(self.split_datasets)

        with self.accelerator.main_process_first():
            # 7. 加载模型
            self.model = get_model(model_name)(self.config, self.raw_dataset, self.tokenizer)
            # 如果传入了 checkpoint_path,就加载模型参数
            if checkpoint_path is not None:
                self.model.load_state_dict(
                    torch.load(checkpoint_path,
                               map_location=self.config['device'], weights_only=True)
                )
                self.log(f'Loaded model checkpoint from {checkpoint_path}')
            self.log(self.model)
            self.log(self.model.n_parameters)

        self.trainer = get_trainer(model_name)(self.config, self.model, self.tokenizer)

    def run(self):
        """
        未指定 checkpoint 时训练并测试；指定时直接测试已加载权重.

        返回:
            dict: 包含 `best_epoch`, `best_val_score` 和 `test_results`.
            直接测试时前两项为 None.
        """
        # ---------------- DataLoader 部分 ----------------
        if self.checkpoint_path is None:
            # 构建训练集 dataloader
            train_dataloader = DataLoader(
                self.tokenized_datasets['train'],                # 已经 tokenize 过的训练数据
                batch_size=self.config['train_batch_size'],      # 训练 batch 大小
                shuffle=True,                                    # 打乱数据
                collate_fn=self.tokenizer.collate_fn['train'],    # 自定义的 batch 拼接函数
                num_workers=self.config['data_loader_num_workers'],
                pin_memory=self.config['pin_memory']
            )
            self.log(f'Train dataloader has record num: {len(self.tokenized_datasets["train"])}')
            # 验证集 dataloader
            val_dataloader = DataLoader(
                self.tokenized_datasets['val'],
                batch_size=self.config['eval_batch_size'],       # 验证 batch 大小
                shuffle=False,                                   # 验证集不需要打乱
                collate_fn=self.tokenizer.collate_fn['val'],
                num_workers=self.config['data_loader_num_workers'],
                pin_memory=self.config['pin_memory']
            )
            self.log(f'Validation dataloader has record num: {len(self.tokenized_datasets["val"])}')
        # 测试集 dataloader
        test_dataloader = DataLoader(
            self.tokenized_datasets['test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test'],
            num_workers=self.config['data_loader_num_workers'],
            pin_memory=self.config['pin_memory']
        )
        self.log(f'Test dataloader has record num: {len(self.tokenized_datasets["test"])}')

        # ---------------- 训练阶段 ----------------
        best_epoch, best_val_score = None, None
        if self.checkpoint_path is None:
            # 从头训练后恢复本轮验证最优权重；外部权重已在初始化时加载，直接测试。
            best_epoch, best_val_score = self.trainer.fit(train_dataloader, val_dataloader)

        # ---------------- 模型恢复阶段 ----------------
        # 等待所有进程(分布式训练时同步)
        self.accelerator.wait_for_everyone()

        # 将模型从 accelerator 封装中"解开"成原始模型(方便后续加载权重)
        self.model = self.accelerator.unwrap_model(self.model)

        # 如果没有外部指定 checkpoint,就加载 trainer 保存的最佳模型参数
        if self.checkpoint_path is None:
            self.model.load_state_dict(load_best_checkpoint(
                self.trainer.saved_model_ckpt, best_epoch, weights_only=True
            ))


        # ---------------- 测试准备阶段 ----------------
        # 用 accelerator 重新包装模型和 test_dataloader
        # (保证分布式推理时数据和模型在正确的设备上)
        self.model, test_dataloader = self.accelerator.prepare(
            self.model, test_dataloader
        )
        self.trainer.model = self.model

        # 主进程打印日志(避免多进程重复打印)
        if self.accelerator.is_main_process and self.checkpoint_path is None:
            self.log(f'Loaded best model checkpoint from {self.trainer.saved_model_ckpt}')

        # ---------------- 测试阶段 ----------------
        # 在测试集上评估模型
        # 计算时间消耗
        import time
        start_time = time.time()
        test_results = self.trainer.evaluate(test_dataloader)
        end_time = time.time()
        time_consumed = end_time - start_time
        if not self.config.get("log_efficiency", False):
            self.log(f'Test time consumed: {time_consumed:.2f} seconds')

        # ---------------- 日志记录 ----------------
        # 只在主进程打印测试指标并写入项目日志.
        if self.accelerator.is_main_process:
            for key in test_results:
                print(f'{Colors.GREEN}{key}: {Colors.MAGENTA}{test_results[key]:.5f}{Colors.RESET}', end="")
                if key == list(test_results.keys())[-1]:
                    print()
            # 终端打印测试结果
            self.log(f'Test Results: {test_results}')
            self.log(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # ---------------- 训练结束 ----------------
        # 调用 trainer 的清理函数(释放资源,关闭日志等)
        self.trainer.end()

        # 返回训练结果(最佳 epoch,最佳验证指标,测试结果)
        return {
            'best_epoch': best_epoch,
            'best_val_score': best_val_score,
            'test_results': test_results,
        }

    def log(self, message, level='info'):
        # 调用项目 utils 模块里的 log 函数,
        # 统一处理日志输出(支持分布式,多进程环境下只在主进程打印日志)

        return log(
            message,                   # 要打印的消息内容
            self.config['accelerator'],  # HuggingFace Accelerator 实例,用于判断当前进程
            self.logger,               # 当前类里的 logger(由 init_logger 设置)
            level=level                # 日志等级(默认为 'info',也可传 'warning', 'error')
        )

    def log_config(self, config: dict):
        # 排序 config 字典的键,按字母顺序
        for k, v in sorted(config.items(), key=lambda item: item[0]):
            self.log(f"  {k}: {v} ({type(v).__name__})")
