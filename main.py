import argparse
import torch
import os
import swanlab
from allrec.utils import get_pipeline, parse_command_line_args


def parse_args():
    """
    解析基础命令行参数的函数。
    返回已知参数和未解析的参数（留给下游 parse_command_line_args 处理）。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='TIGER', help='Model name')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014', help='Dataset name')
    parser.add_argument('--category', type=str, default='Toys_and_Games', help='Category name')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path')
    
    # parse_known_args：返回 (已解析参数, 未解析参数)
    # 这样做的好处是允许用户传入更多参数（比如额外的配置），这些会交给后续 parse_command_line_args 处理
    return parser.parse_known_args()


if __name__ == '__main__':
    # 调用 parse_args()，得到 args（已知参数）和 unparsed_args（未识别参数）
    args,unparsed_args = parse_args()
    # 调用自定义工具函数 parse_command_line_args 对未解析的参数做进一步处理，
    # 返回一个配置字典，用于配置 Pipeline 的运行参数
    command_line_configs = parse_command_line_args(unparsed_args)
    # 初始化 Pipeline 对象，传入：
    # - 模型名称
    # - 数据集名称
    # - 数据集类别
    # - checkpoint 路径（可选）
    # - 额外配置字典
    try:
        PipelineCls = get_pipeline(args.model)
        pipeline = PipelineCls(
            model_name=args.model,
            dataset_name=args.dataset,
            category=args.category,
            checkpoint_path=args.checkpoint,
            config_dict=command_line_configs
        )
        # 启动 pipeline 的运行逻辑（具体逻辑由 Pipeline 类定义）
        pipeline.run()
    except KeyboardInterrupt:
        if int(os.environ.get("RANK", 0)) == 0:
            print("\n[!] 用户取消操作，正在清理分布式环境...")
    except Exception as e:
        if int(os.environ.get("RANK", 0)) == 0:
            print(f"\n[!] 发生异常: {e}")
        raise e
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
            print(f"Rank {os.environ.get('RANK', 0)}: Distributed process group destroyed.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if swanlab.get_run() is not None and int(os.environ.get("RANK", 0)) == 0:
            swanlab.finish()
            print("Rank 0: SwanLab experiment finished.")
    
