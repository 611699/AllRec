import importlib
import importlib.util
import os
import re
import sys
import yaml
import html
import hashlib
import datetime
import requests
import tiktoken
from typing import Union, Optional
import logging
from logging import getLogger

from allrec.model import AbstractModel
from allrec.dataset import AbstractDataset
from accelerate.utils import broadcast_object_list, set_seed


def init_seed(seed, reproducibility):
    r"""
    初始化随机种子,确保 numpy,torch,cuda 等随机数生成可控.

    参数:
        seed (int): 随机种子数
        reproducibility (bool): 是否强制结果可复现
    """

    import random
    import numpy as np
    import torch

    # 1. 设置 Python 内置 random 模块的随机种子
    random.seed(seed)

    # 2. 设置 NumPy 的随机种子
    np.random.seed(seed)

    # 3. 设置 PyTorch CPU 上的随机种子
    torch.manual_seed(seed)

    # 4. 设置单 GPU 上的随机种子
    torch.cuda.manual_seed(seed)

    # 5. 设置多 GPU 上的随机种子(所有 GPU)
    torch.cuda.manual_seed_all(seed)

    # 6. HuggingFace 提供的 set_seed(统一封装了 random/np/torch 的种子设置)
    set_seed(seed)

    # 7. 控制 cuDNN 的确定性与性能之间的权衡
    if reproducibility:
        # 如果要求可复现(完全确定性)
        torch.backends.cudnn.benchmark = False      # 不用自动优化算法
        torch.backends.cudnn.deterministic = True   # 保证相同输入 → 相同结果
    else:
        # 如果不强制可复现(允许更快但可能有微小差异)
        torch.backends.cudnn.benchmark = True       # 自动寻找最优算法(更快)
        torch.backends.cudnn.deterministic = False  # 允许非确定性


def get_local_time():
    """
    获取当前本地时间并格式化为字符串

    返回:
        str: 当前时间,格式为 'Mon-dd-YYYY_HH-MM',
             例如 'Aug-24-2025_10-55'
    """
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M")
    return cur

def get_command_line_args_str():
    return '-'.join(sys.argv[1:]).replace('/', '|').replace('--', '')


def get_file_name(config: dict, suffix: str = ''):
    stable_config = config_for_log(config)
    config_str = "".join([str(value) for _, value in sorted(stable_config.items(), key=lambda item: item[0])])
    md5 = hashlib.md5(config_str.encode(encoding="utf-8")).hexdigest()[:6]
    command_line_args = get_command_line_args_str()
    logfilename = "{}-{}-{}{}".format(
        config["run_id"], command_line_args, md5, suffix
    )
    return logfilename


def sync_run_time(config: dict):
    """各进程用主进程的启动时间生成相同的日志和 checkpoint 文件名。"""
    if config["accelerator"].num_processes > 1:
        config["run_local_time"] = broadcast_object_list(
            [config["run_local_time"]], from_process=0
        )[0]


def init_logger(config: dict):
    sync_run_time(config)
    # 1. 确定日志保存的根目录
    LOGROOT = config['log_dir']
    os.makedirs(LOGROOT, exist_ok=True)  # 如果目录不存在则创建
    model_name = os.path.join(LOGROOT, config["model"])
    os.makedirs(model_name, exist_ok=True)

    # 2. 以数据集名称作为子目录
    dataset_name = os.path.join(model_name, config["dataset"])
    os.makedirs(dataset_name, exist_ok=True)
    
    category_name = os.path.join(dataset_name, config.get('category'))
    os.makedirs(category_name, exist_ok=True)

    # 4. 生成日志文件名
    logfilename = get_file_name(config, suffix='.log')  # 根据 config 自动生成文件名
    if len(logfilename) > 255:
        # 部分文件系统对文件名长度有限制(255 字节)
        # 如果过长,就截断中间部分,只保留前 245 + 后 10 个字符
        logfilename = logfilename[:245] + logfilename[-10:]

    # 5. 日志文件的完整路径: log_dir/model/dataset/category/xxx.log
    logfilepath = os.path.join(
        LOGROOT, config["model"],config["dataset"], config['category'], logfilename)



    # 7. 仅主进程创建文件日志,避免 DDP 下每个 rank 生成一份空日志文件.
    if config['accelerator'].is_main_process:
        fh = logging.FileHandler(logfilepath)  # 输出到文件
        fh.setLevel(logging.INFO)              # 设置日志级别为 INFO
        logging.basicConfig(level=logging.INFO, handlers=[fh], force=True)
    else:
        logging.basicConfig(level=logging.INFO, handlers=[logging.NullHandler()], force=True)

    # 8. 在分布式训练时,只有主进程输出进度条,其他进程关闭进度条
    if not config['accelerator'].is_main_process:
        from datasets.utils.logging import disable_progress_bar
        disable_progress_bar()


def log(message, accelerator, logger, level='info'):
    # 只在主进程输出日志,避免分布式训练时多个进程重复打印
    if accelerator.is_main_process:
        if level == 'info':
            logger.info(message)       # 普通信息日志
        elif level == 'error':
            logger.error(message)      # 错误日志
        elif level == 'warning':
            logger.warning(message)    # 警告日志
        elif level == 'debug':
            logger.debug(message)      # 调试日志
        else:
            # 如果传了一个不支持的日志级别,直接报错
            raise ValueError(f'Invalid log level: {level}')


def get_tokenizer(model_name: str):
    """
    根据模型名加载对应的 Tokenizer 类.

    参数:
        model_name (str): 模型名称(字符串),比如 "TIGER","RPG".

    返回:
        AbstractTokenizer: 该模型对应的 Tokenizer 类(注意:返回的是类,不是实例).
    """
    module = importlib.import_module(f'allrec.models.{model_name}.tokenizer')
    return getattr(module, f'{model_name}_Tokenizer')


def get_model(model_name: Union[str, AbstractModel]) -> AbstractModel:
    """
    根据输入的模型名称或实例,返回对应的模型类.

    参数:
        model_name (Union[str, AbstractModel]): 
            - 如果是字符串:表示模型名称(例如 "TIGER", "RPG")
            - 如果是 AbstractModel 实例:直接返回该实例

    返回:
        AbstractModel: 模型类(不是实例化对象,实例化在 Pipeline 里完成)
    """
    if isinstance(model_name, AbstractModel):
        return model_name

    module = importlib.import_module(f'allrec.models.{model_name}.model')
    return getattr(module, model_name)


def get_dataset(
    dataset_name: Union[str, AbstractDataset],
    model_name: Optional[Union[str, AbstractModel]] = None,
) -> AbstractDataset:
    """
    根据输入返回数据集类(或实例).
    
    参数:
        dataset_name (Union[str, AbstractDataset]): 
            - 如果是字符串 → 表示数据集名称,会去 `allrec.datasets` 模块里找同名类
            - 如果是 AbstractDataset 实例 → 直接返回它
        model_name (Optional[Union[str, AbstractModel]]):
            - 若提供模型名,优先尝试加载 `allrec.models.{model_name}.dataset`
            - 若模型目录下不存在对应 dataset,再回退到 `allrec.datasets.{dataset_name}.dataset`

    返回:
        AbstractDataset: 数据集类或对象
    """

    # 1. 如果 dataset_name 已经是一个 AbstractDataset 对象(实例),直接返回
    if isinstance(dataset_name, AbstractDataset):
        return dataset_name

    if isinstance(model_name, str):
        module_name = f'allrec.models.{model_name}.dataset'
        if importlib.util.find_spec(module_name) is not None:
            module = importlib.import_module(module_name)
            dataset_class = getattr(module, dataset_name, None)
            if dataset_class is not None:
                return dataset_class

    module = importlib.import_module(f'allrec.datasets.{dataset_name}.dataset')
    return getattr(module, dataset_name)


def load_best_checkpoint(path, best_epoch, *, weights_only):
    """仅加载本阶段选出的最佳权重，避免无有效验证时误用旧文件。"""
    import torch

    if best_epoch is None or best_epoch <= 0:
        raise RuntimeError(
            f"No best checkpoint selected for {path}. Check eval_interval and validation scores."
        )
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Best checkpoint for epoch {best_epoch} not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=weights_only)


def get_trainer(model_name: Union[str, AbstractModel]):
    """
    根据模型名返回对应的 Trainer 类.

    参数:
        model_name (Union[str, AbstractModel]): 
            - 如果是字符串:模型名,比如 "TIGER","RPG"
            - 如果是 AbstractModel 实例:返回默认 Trainer

    返回:
        trainer_class: 
            - 如果 `allrec/models/{model_name}/trainer.py` 里定义了 `{model_name}_Trainer`,就返回它
            - 仅当专用模块不存在时返回默认的 `allrec.trainer.Trainer`
    """
    # 1. 导入默认 Trainer(兜底用)
    from allrec.trainer import Trainer

    # 2. 如果传入的是字符串(模型名)
    if isinstance(model_name, str):
        module_name = f'allrec.models.{model_name}.trainer'
        if importlib.util.find_spec(module_name) is None:
            return Trainer
        return getattr(importlib.import_module(module_name), f'{model_name}_Trainer')
    else:
        # 5. 如果传进来的是模型实例(而不是名字),直接返回默认 Trainer
        return Trainer



def maybe_log_custom_pipeline(pipeline_cls: type, config: dict) -> None:
    """
    在 `init_logger` 之后调用: 若当前 Pipeline 类不是默认 `allrec.pipeline.Pipeline`,
    则写一条说明到实验日志(并走与训练一致的 `log`, 仅主进程).
    """
    from allrec.pipeline import Pipeline as DefaultPipeline

    if pipeline_cls is DefaultPipeline:
        return
    accelerator = config.get('accelerator')
    if accelerator is None or not accelerator.is_main_process:
        return
    logger = getLogger()
    log(
        f"使用模型专用 Pipeline: {pipeline_cls.__name__} (模块 {pipeline_cls.__module__})",
        accelerator,
        logger,
        level='info',
    )


def get_pipeline(model_name: Union[str, AbstractModel]):
    """
    根据模型名返回对应的 Pipeline 类.

    参数:
        model_name (Union[str, AbstractModel]): 模型名称或模型实例.

    返回:
        pipeline_class: 若 `allrec/models/{model_name}/pipeline.py` 中存在 `{model_name}_Pipeline`
            则返回该类, 仅当专用模块不存在时返回默认 `allrec.pipeline.Pipeline`.
    """
    from allrec.pipeline import Pipeline
    if isinstance(model_name, str):
        module_name = f'allrec.models.{model_name}.pipeline'
        if importlib.util.find_spec(module_name) is None:
            return Pipeline
        return getattr(importlib.import_module(module_name), f'{model_name}_Pipeline')
    else:
        return Pipeline

def get_total_steps(config, train_dataloader):
    """
    根据配置与训练 DataLoader 计算总训练步数.

    参数:
        config (dict): 训练配置字典.
        train_dataloader (DataLoader): 训练集 DataLoader.

    返回:
        int: 总训练步数.

    """
    if config['steps'] is not None:
        return config['steps']
    else:
        return len(train_dataloader) * config['epochs']


def convert_config_dict(config: dict) -> dict:
    """
    将配置字典中的字符串值转换成合适的 Python 类型.
    
    参数:
        config (dict): 包含配置项的字典(可能有很多字符串值).

    返回:
        dict: 转换后的配置字典,数值/布尔/列表等会自动识别.
    """
    # 遍历 config 中的每一个 key
    for key in config:
        v = config[key]  # 当前值
        if not isinstance(v, str):
            # 如果值不是字符串(已经是 int/float/bool/list 等),就跳过
            continue
        try:
            # 1. 用 eval 尝试把字符串解析成 Python 表达式
            # 例如:
            #   "123"      -> int(123)
            #   "3.14"     -> float(3.14)
            #   "[1,2,3]"  -> list([1,2,3])
            #   "{'a': 1}" -> dict({'a':1})
            new_v = eval(v)

            # 2. eval 可能会生成一些奇怪的对象(比如函数,类)
            # 我们只允许几类常见的安全类型
            if new_v is not None and not isinstance(
                new_v, (str, int, float, bool, list, dict, tuple)
            ):
                # 如果 eval 结果不是这些类型,就保持原始字符串
                new_v = v

        except (NameError, SyntaxError, TypeError):
            # eval 失败时(比如 v = "abc"),进入异常处理
            if isinstance(v, str) and v.lower() in ['true', 'false']:
                # 特殊处理 "true"/"false" 字符串 → 转换成布尔值
                new_v = (v.lower() == 'true')
            else:
                # 否则保持原样
                new_v = v

        # 更新 config 的值
        config[key] = new_v

    return config



def get_config(
    model_name: Union[str, AbstractModel],
    dataset_name: Union[str, AbstractDataset],
    config_dict: Optional[dict]
) -> dict:
    # 默认配置 < 数据集 config.yaml < 模型 config.yaml < config_file < config_dict
    """
    按优先级合并模型与数据集配置.

    配置覆盖顺序:
        `config_dict` > `allrec/models/{model_name}/config.yaml`
        > `allrec/datasets/{dataset_name}/config.yaml` > `allrec/common.yaml`

    参数:
        model_name (Union[str, AbstractModel]): 模型名称.
        dataset_name (Union[str, AbstractDataset]): 数据集名称.
        config_dict (Optional[dict]): 额外覆盖配置, 优先级最高.

    返回:
        dict: 合并并规范化后的最终配置字典.
    """
    final_config = {}  # 存放最终的配置结果

    # 1. 先加载默认配置文件 common.yaml
    current_path = os.path.dirname(os.path.realpath(__file__))  # 当前文件所在目录
    config_file_list = [os.path.join(current_path, 'common.yaml')]

    # 2. 数据集配置文件
    config_file_list.append(
        os.path.join(current_path, f'datasets/{dataset_name}/config.yaml')
    )

    # 3. 模型配置文件
    config_file_list.append(
        os.path.join(current_path, f'models/{model_name}/config.yaml'))

    # 5. 按顺序依次读取 config_file_list 中的配置文件,并合并到 final_config
    for file in config_file_list:
        cur_config = yaml.safe_load(open(file, 'r'))  # 读取 YAML 配置
        if cur_config is not None:
            final_config.update(cur_config)  # 后加载的配置覆盖前面的同名字段

    # 6. 如果用户提供了 config_dict(字典),优先级最高,覆盖所有文件配置
    if config_dict:
        final_config.update(config_dict)

    # 7. 记录运行时间(本地时间戳),方便日志或实验区分
    final_config['run_local_time'] = get_local_time()

    # 8. 把配置字典做一次规范化/转换(比如字符串转布尔,路径标准化等)
    final_config = convert_config_dict(final_config)
    for key in ("modality", "rl_semantic_reward_modality"):
        if isinstance(final_config.get(key), str):
            final_config[key] = final_config[key].strip().lower()

    if final_config.get("split") != "leave_one_out":
        raise ValueError(f"仅支持 split='leave_one_out'，当前值为 {final_config.get('split')!r}。")

    # 在数据集初始化前拦截缺少模型所需特征的组合，避免下载和预处理。
    if model_name == "HSTU" and dataset_name not in ("AmazonReviews2014", "MovieLens"):
        raise ValueError(
            "HSTU 需要交互时间戳及评分辅助信息，仅适配 AmazonReviews2014 和 "
            f"MovieLens（ML-1M），当前数据集为 {dataset_name}。"
        )
    if model_name in ("HM4SR", "MGSR", "DMMD4SR") and dataset_name != "AmazonReviews2014":
        features = "文本和图片" if model_name == "DMMD4SR" else "交互时间戳、文本和图片"
        raise ValueError(
            f"{model_name} 需要{features}，目前仅适配 AmazonReviews2014，"
            f"当前数据集为 {dataset_name}。"
        )
    if model_name == "CoCoRec" and dataset_name == "MicroLens":
        raise ValueError("CoCoRec 需要物品类别，MicroLens 适配器未提供 categories 或 category 字段。")

    if model_name in ("MACRec", "MMGRec", "MMPGR", "MQL4GRec", "MMSR", "SGP4SR"):
        if final_config.get("modality") != "multimodal":
            raise ValueError(
                f"{model_name} 固定使用文本和图片双模态，仅支持 modality='multimodal'，"
                f"当前值为 {final_config.get('modality')!r}。"
            )

    return final_config


def parse_command_line_args(unparsed: list[str]) -> dict:
    """
    解析命令行 `key=value` 形式的附加配置.

    参数:
        unparsed (list[str]): 命令行参数列表, 每一项形如 `--key=value` 或 `-key=value`.

    返回:
        dict: 解析后的键值对字典.

    示例:
        >>> parse_command_line_args(['--name=John', '--age=25', '--is_student=True', '-x=42'])
        {'name': 'John', 'age': 25, 'is_student': True, 'x': 42}
    """
    args = {}  # 用于存放最终解析结果的字典

    # 遍历未解析的命令行参数
    for text_arg in unparsed:
        # 如果参数中没有 '=',说明格式错误
        if '=' not in text_arg:
            raise ValueError(
                f"Invalid command line argument: {text_arg}, "
                "please add '=' to separate key and value."
            )
        # 按 '=' 分割成 key 和 value
        key, value = text_arg.split('=')

        # 判断前缀是 '-' 还是 '--',并去除前缀
        if key.startswith('--'):
            key = key[len('--'):]  # 去除 '--'
        elif key.startswith('-'):
            key = key[len('-'):]  # 去除 '-'
        else:
            raise ValueError(f"Invalid argument format: {text_arg}. Expected '--key=value' or '-key=value'.")

        try:
            # 用 eval 把字符串转换成 Python 对象
            # 例如 '25' -> int 25, 'True' -> bool True, '[1,2]' -> list
            value = eval(value)
        except:
            # 如果 eval 失败(比如 'hello' 不是合法 Python 表达式),
            # 就保持原样(字符串)
            pass

        # 存入字典
        args[key] = value

    return args


def download_file(url: str, path: str) -> None:
    """
    Downloads a file from the given URL and saves it to the specified path.

    参数:
        url (str): The URL of the file to download.
        path (str): The path where the downloaded file will be saved.
    """
    logger = getLogger()
    response = requests.get(url,verify=False)
    if response.status_code == 200:
        with open(path, 'wb') as f:
            f.write(response.content)
        logger.info(f"Downloaded {os.path.basename(path)}")
    else:
        logger.error(f"Failed to download {os.path.basename(path)}")


def list_to_str(l: Union[list, str], remove_blank=False) -> str:
    """
    Converts a list or a string to a string representation.

    参数:
        l (Union[list, str]): The input list or string.

    返回:
        str: The string representation of the input.
    """
    ret = ''
    if isinstance(l, list):
        ret = ', '.join(map(str, l))
    else:
        ret = l
    if remove_blank:
        ret = ret.replace(' ', '')
    return ret


def clean_text(raw_text: str) -> str:
    """
    清洗原始文本:
    - 去掉 HTML 标签
    - 去掉特殊字符
    - 去掉多余空格
    - 转义 HTML 实体

    参数:
        raw_text (str): 原始输入文本(可能包含 HTML,特殊符号)

    返回:
        str: 清洗后的文本
    """
    # 1. 如果传进来是 list,就先转成字符串(例如 ["HD", "Display"] → "HD Display")
    text = list_to_str(raw_text)

    # 2. 处理 HTML 实体转义(例如 "&amp;" → "&")
    text = html.unescape(text)

    # 3. 去掉首尾空格
    text = text.strip()

    # 4. 去掉 HTML 标签(例如 "<b>Best</b>" → "Best")
    text = re.sub(r'<[^>]+>', '', text)

    # 5. 替换换行符和 tab 为普通空格
    text = re.sub(r'[\n\t]', ' ', text)

    # 6. 将多个连续空格压缩为一个
    text = re.sub(r' +', ' ', text)

    # 7. 删除非 ASCII 字符(保留基本英文符号和数字)
    text = re.sub(r'[^\x00-\x7F]', ' ', text)

    return text


# def init_device():
#     import torch
#     """
#     设置训练所用的设备 (CPU 或 GPU),并检测是否启用了分布式训练 (DDP).

#     返回:
#         torch.device: 训练所用的设备 (cuda 或 cpu)
#         bool: 是否启用分布式数据并行 (DDP)
#     """
#     # 检查是否启用了分布式训练 (DDP)
#     use_ddp = False
#     rank = int(os.environ.get("RANK", -1))  # 如果未设置 RANK,则返回 -1
#     world_size = int(os.environ.get("WORLD_SIZE", 1))  # WORLD_SIZE 默认为 1
#     local_rank = int(os.environ.get("LOCAL_RANK", 0))  # LOCAL_RANK 默认为 0

#     if world_size > 1:  # 如果 WORLD_SIZE 大于 1,说明启用了分布式训练
#         use_ddp = True

#     # 判断是否有 GPU 可用
#     if torch.cuda.is_available():
#         device = torch.device('cuda', local_rank)  # 让每个进程绑定到正确的 GPU
#         # 设置当前 GPU
#         torch.cuda.set_device(local_rank)
#     else:
#         device = torch.device('cpu')
#     print(f'Device: {device} Use DDP: {use_ddp}')
#     return device, use_ddp

def init_device():
    """
    设置训练所用的设备 (CPU 或 GPU),并检测是否启用了分布式训练 (DDP).

    返回:
        torch.device: 训练所用的设备 (cuda 或 cpu)
        bool: 是否启用分布式数据并行 (DDP)
    """
    import torch  # 在函数内部导入 torch(避免顶层依赖污染,也可以延迟加载)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_ddp = world_size > 1

    # 如果有可用的 GPU,就优先使用 GPU
    if torch.cuda.is_available():
        if use_ddp:
            torch.cuda.set_device(local_rank)
            return torch.device('cuda', local_rank), use_ddp
        return torch.device('cuda'), use_ddp
    else:
        # 否则 fallback 到 CPU
        return torch.device('cpu'), use_ddp

def config_for_log(config: dict) -> dict:
    config = config.copy()
    config.pop('device', None)
    config.pop('accelerator', None)
    for k, v in config.items():
        if isinstance(v, list):
            config[k] = str(v)
    return config


def num_tokens_from_string(string: str, encoding_name: str) -> int:
    """Returns the number of tokens in a text string."""
    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens


class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
