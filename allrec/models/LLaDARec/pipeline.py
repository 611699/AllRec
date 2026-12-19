import time
from datetime import datetime

from torch.utils.data import DataLoader

from allrec.pipeline import Pipeline as DefaultPipeline
from allrec.utils import Colors, load_best_checkpoint


class LLaDARec_Pipeline(DefaultPipeline):
    """
    LLaDARec 专用 pipeline, 继承默认 `allrec.pipeline.Pipeline`.

    与默认 pipeline 的差异只有两处:
        1. DDP 默认显式设 `find_unused_parameters=False` (在 __init__ 里前置注入).
           背景: 官方 pipeline 是硬编码 True ([LLaDA-Rec/genrec/pipeline.py:43]),
           出于"his_mask + target_mask 两次 forward 共享 LLaDA backbone, 怕部分参数没拿到
           梯度"的防御考虑. 但实测多卡跑下来 PyTorch DDP 会报
           `find_unused_parameters=True ... did not find any unused parameters` 的 warning,
           说明这套配置下所有参数都参与了反向, True 只会带来每 iter 一次 autograd graph
           遍历的纯开销. 因此这里改默认 False, 跟实际行为对齐. 如果以后改 mask 逻辑或
           加新分支真触发了 unused 参数, 用 `--ddp_find_unused_parameters=True` 临时打开即可.
        2. test_dataloader 优先读取 `test_batch_size`, 没设置时回退到 `eval_batch_size`.
           原因: LLaDARec 推理时每条记录会被 repeat_interleave 到 batch * num_beams 路
           并行进 LLaDA forward (官方 num_beams=50). 与 train/val 共用 eval_batch_size
           容易 OOM 或慢得离谱. 官方公式 test_batch_size = train_batch_size // num_beams.

    其余初始化, 训练, 早停, 评估等流程完全沿用父类实现.
    """

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        category: str,
        checkpoint_path: str = None,
        config_dict: dict = None,
    ):
        # LLaDARec 在 DDP 下默认关闭 find_unused_parameters (实测无 unused 参数, True 反而慢).
        # 注入到命令行优先级的 config_dict 里, 比 model config.yaml 优先, 比命令行覆盖低,
        # 用户仍可通过 `--ddp_find_unused_parameters=True` 临时打开.
        merged_config_dict = dict(config_dict) if config_dict else {}
        merged_config_dict.setdefault("ddp_find_unused_parameters", False)
        super().__init__(
            model_name=model_name,
            dataset_name=dataset_name,
            category=category,
            checkpoint_path=checkpoint_path,
            config_dict=merged_config_dict,
        )

    def run(self):
        if self.checkpoint_path is None:
            train_dataloader = DataLoader(
                self.tokenized_datasets['train'],
                batch_size=self.config['train_batch_size'],
                shuffle=True,
                collate_fn=self.tokenizer.collate_fn['train'],
                num_workers=self.config['data_loader_num_workers'],
                pin_memory=self.config['pin_memory'],
            )
            self.log(f'Train dataloader has record num: {len(self.tokenized_datasets["train"])}')

            val_dataloader = DataLoader(
                self.tokenized_datasets['val'],
                batch_size=self.config['eval_batch_size'],
                shuffle=False,
                collate_fn=self.tokenizer.collate_fn['val'],
                num_workers=self.config['data_loader_num_workers'],
                pin_memory=self.config['pin_memory'],
            )
            self.log(f'Validation dataloader has record num: {len(self.tokenized_datasets["val"])}')

        # 唯一与默认 pipeline 不同的地方: test 阶段 beam 展开后 forward batch 会到
        # batch * num_beams, 必须支持单独配 test_batch_size.
        test_batch_size = self.config.get('test_batch_size', self.config['eval_batch_size'])
        self.log(
            f'Test batch size: {test_batch_size} '
            f'(eval_batch_size={self.config["eval_batch_size"]}, num_beams={self.config.get("num_beams")})'
        )
        test_dataloader = DataLoader(
            self.tokenized_datasets['test'],
            batch_size=test_batch_size,
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test'],
            num_workers=self.config['data_loader_num_workers'],
            pin_memory=self.config['pin_memory'],
        )
        self.log(f'Test dataloader has record num: {len(self.tokenized_datasets["test"])}')

        if self.checkpoint_path is None:
            best_epoch, best_val_score = self.trainer.fit(train_dataloader, val_dataloader)
        else:
            best_epoch, best_val_score = None, None

        self.accelerator.wait_for_everyone()
        self.model = self.accelerator.unwrap_model(self.model)
        if self.checkpoint_path is None:
            self.model.load_state_dict(load_best_checkpoint(
                self.trainer.saved_model_ckpt, best_epoch, weights_only=False
            ))

        self.model, test_dataloader = self.accelerator.prepare(self.model, test_dataloader)
        self.trainer.model = self.model

        if self.accelerator.is_main_process and self.checkpoint_path is None:
            self.log(f'Loaded best model checkpoint from {self.trainer.saved_model_ckpt}')

        start_time = time.time()
        test_results = self.trainer.evaluate(test_dataloader)
        time_consumed = time.time() - start_time
        if not self.config.get("log_efficiency", False):
            self.log(f'Test time consumed: {time_consumed:.2f} seconds')

        if self.accelerator.is_main_process:
            for key in test_results:
                print(f'{Colors.GREEN}{key}: {Colors.MAGENTA}{test_results[key]:.5f}{Colors.RESET}', end="")
                if key == list(test_results.keys())[-1]:
                    print()
            self.log(f'Test Results: {test_results}')
            self.log(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"时间日期：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        self.trainer.end()

        return {
            'best_epoch': best_epoch,
            'best_val_score': best_val_score,
            'test_results': test_results,
        }
