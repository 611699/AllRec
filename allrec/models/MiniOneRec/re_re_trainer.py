# 本文件是 MiniOneRec 官方 ReReTrainer/GRPO trainer 的本地适配版:
# 主要改动是接入 AllRec 路径、支持 use_constrained_decoding 开关，并服务于 MiniOneRec_Pipeline。
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import textwrap
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Optional, Sized, Union

import torch
import torch.utils.data
import transformers
from allrec.efficiency import finish_ranking, generate, start_ranking, suspend_training
from allrec.models.MiniOneRec.sid_utils import clean_generated_sid, strip_response_prefix, temporary_model_use_cache
from accelerate.utils import gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.utils import is_peft_available

from trl import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model
from trl import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, pad, selective_log_softmax

from transformers import TemperatureLogitsWarper, LogitsProcessorList

from allrec.models.MiniOneRec.logit_processor import ConstrainedLogitsProcessor
import math

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb


@contextmanager
def _unwrap_model_for_generation(model, accelerator):
    if accelerator is None:
        yield model
        return
    yield accelerator.unwrap_model(model)
# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset N times.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        repeat_count (`int`):
            Number of times to repeat each index.
        seed (`Optional[int]`):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatRandomSampler(["a", "b", "c", "d"], repeat_count=2)
    >>> list(sampler)
    [2, 2, 0, 0, 3, 3, 1, 1]
    ```
    """

    def __init__(self, data_source: Sized, repeat_count: int, seed: Optional[int] = None):
        self.data_source = data_source
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()  # Create a local random generator
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        # 方法说明：每个样本 index 连续重复 G 次，使同一 prompt 的多条 completion 在本地组成一个 reward group。
        indexes = [
            idx
            for idx in torch.randperm(self.num_samples, generator=self.generator).tolist()
            for _ in range(self.repeat_count)
        ]
        return iter(indexes)

    def __len__(self):
        return self.num_samples * self.repeat_count


class MiniOneRecSyncRefModelCallback(TrainerCallback):
    """Local replacement for TRL SyncRefModelCallback to avoid optional mergekit import side effects."""

    def __init__(self, ref_model, accelerator):
        self.ref_model = ref_model
        self.accelerator = accelerator

    @staticmethod
    def _sync_target_model(model, target_model, alpha: float) -> None:
        for target_param, copy_param in zip(target_model.parameters(), model.parameters()):
            target_param.data.mul_(1.0 - alpha).add_(copy_param.data, alpha=alpha)

    @classmethod
    def sync_target_model(cls, model, target_model, alpha: float) -> None:
        cls._sync_target_model(model, target_model, alpha)

    def on_step_end(self, args, state, control, **kwargs):
        # 方法说明：按 ref_model_sync_steps 周期性把当前 policy 参数 EMA 到 reference model。
        if self.ref_model is None or state.global_step % args.ref_model_sync_steps != 0:
            return
        model = kwargs["model"]
        if self.accelerator is not None:
            model = self.accelerator.unwrap_model(model)
        self.sync_target_model(model, self.ref_model, args.ref_model_mixup_alpha)


class ReReTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method adapted to recommendation. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        base_model: str,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,

        #* sample
        add_gt: bool = False,
        dynamic_sampling: bool = False,
        beam_search: bool = False,
        length_penalty: float = 0.0,
        use_constrained_decoding: bool = True,
        generation_use_cache: bool = True,
        #* eval
        eval_rec_metrics: bool = True,
        eval_beam: int = 20,
        eval_topk: Optional[list[int]] = None,

        #*loss
        dapo: bool = False,
        gspo: bool = False,

        #* others
        info_file: str = None,
        # logits_processor: Optional[LogitsProcessor] = None,
        prompt2history: dict[str, str] = None,
        history2target: dict[str, str] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        # 方法说明：初始化 MiniOneRec 的 GRPO 训练器，加载 policy/reference model、reward 函数和约束解码 trie。
        # 本类最重要的约定是“每个 prompt 对应 G 条 completion”：
        # - dataloader sampler 会把同一个 prompt 连续重复 G 次。
        # - reward/advantage 计算会把 rewards.view(-1, G) 作为一个组。
        # - 如果这个顺序被破坏，GRPO 的组内归一化就会把不同 prompt 的 reward 混在一起。
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        self.base_model = base_model
        self.generation_use_cache = bool(generation_use_cache)
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )

            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        if not is_peft_model(model):
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        # Processing class
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(
                self.base_model,
                padding_side="left",
                trust_remote_code=True,
            )
            processing_class.pad_token = processing_class.eos_token


        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        print(f"max_completion_length: {self.max_completion_length}")
        self.num_generations = args.num_generations  # = G in the GRPO paper
        # 超参数说明：max_completion_length 是 completion 最大生成 token 数；num_generations=G 是每个 prompt 的候选数。

        self.beta = args.beta
        # 超参数说明：beta 是 GRPO KL 惩罚权重，越大越约束 policy 靠近 reference model。


        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        if not hasattr(model, "warnings_issued"):
            model.warnings_issued = {}
        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)
        self.log_completions = args.log_completions

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.prompt2history = prompt2history
        self.history2target = history2target
        self.add_gt = add_gt
        self.beam_search = beam_search
        self.use_constrained_decoding = use_constrained_decoding
        self.info_file = info_file
        self.temperature = args.temperature
        self.length_penalty = length_penalty
        # 超参数说明：beam_search 控制训练采样是否使用 beam；temperature 控制采样温度；
        # length_penalty 影响 beam 序列长度偏好；use_constrained_decoding 控制是否限制为合法 SID。
        self.eval_rec_metrics = eval_rec_metrics
        self.eval_beam = eval_beam
        if eval_topk is None:
            eval_topk = [3, 5, 10, 20]
        self.eval_topk = sorted({int(k) for k in eval_topk if int(k) > 0 and int(k) <= self.eval_beam})
        if not self.eval_topk:
            self.eval_topk = [self.eval_beam]
        self.dynamic_sampling = dynamic_sampling
        self.dapo = dapo
        self.gspo = gspo
        # 超参数说明：dynamic_sampling 会多采样再筛选 G 条；dapo/gspo 切换不同 GRPO loss 归一化形式。
        # self.logits_processor = logits_processor

        # Check if the per_device_train/eval_batch_size * num processes can be divided by the number of generations
        num_processes = self.accelerator.num_processes
        if args.per_device_train_batch_size % self.num_generations != 0:
            raise ValueError(
                f"The per-device train batch size ({args.per_device_train_batch_size}) must be evenly divisible "
                f"by num_generations ({self.num_generations}) because MiniOneRec groups completions locally "
                "before Accelerate gathers rewards across processes."
            )
        if self.args.eval_strategy != "no" and args.per_device_eval_batch_size % self.num_generations != 0:
            raise ValueError(
                f"The per-device eval batch size ({args.per_device_eval_batch_size}) must be evenly divisible "
                f"by num_generations ({self.num_generations}) because MiniOneRec groups completions locally "
                "before Accelerate gathers rewards across processes."
            )
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly "
                f"divisible by the number of generations per prompt ({self.num_generations}). Given the current train "
                f"batch size, the valid values for the number of generations are: {possible_values}."
            )
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly "
                    f"divisible by the number of generations per prompt ({self.num_generations}). Given the current "
                    f"eval batch size, the valid values for the number of generations are: {possible_values}."
                )

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size.
        set_seed(args.seed, device_specific=True)

        if self.beam_search:
             #* temperature 默认为 1.0
            print(f"self.temperature: {self.temperature}")
            self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                length_penalty=self.length_penalty,
                num_beams=self.num_generations,
                num_return_sequences=self.num_generations,
                pad_token_id=processing_class.pad_token_id,
                eos_token_id=processing_class.eos_token_id,
                top_k=None,
                top_p=None,
                temperature=self.temperature,
                do_sample=True,
                use_cache=self.generation_use_cache,
                # temperature=self.temperature,
                # do_sample=True, # if self.temperature > 1.0 else False,
            )
        else:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                length_penalty=self.length_penalty,
                do_sample=True,
                temperature=args.temperature,
                pad_token_id=processing_class.pad_token_id,
                eos_token_id=processing_class.eos_token_id,
                use_cache=self.generation_use_cache,
            )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            # print("Sync Begin")
            self.add_callback(MiniOneRecSyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)


        with open(self.info_file, 'r') as f:
            info = f.readlines()
            # Parse new format: semantic_id \t item_title \t item_id
            semantic_ids = [line.split('\t')[0].strip() + "\n" for line in info]

        # with open(self.info_file, 'r') as f:
        #     info = f.readlines()
        #     info = ["\"" + _[:-len(_.split('\t')[-1])].strip() + "\"\n" for _ in info]
        #     info = [f'''### Response:\n{_}''' for _ in info]

        tokenizer = self.processing_class
        self.response_prefix_len = len(self._encode_without_edge_special_tokens(tokenizer, "### Response:\n"))

        self.hash_dict = dict()
        # hash_dict 是 completion trie：key 为已生成 SID token id 前缀，value 为下一步允许 token id 列表。
        # sasrec_dict = dict()
        for semantic_id in semantic_ids:
            ID = self._completion_token_ids(tokenizer, semantic_id)
            # ID: list[int]，合法 SID completion 的 token 序列，末尾通常包含 eos_token_id。
            for i in range(0, len(ID)):
                hash_number = self.get_hash(ID[:i])
                if hash_number not in self.hash_dict:
                    self.hash_dict[hash_number] = set()
                    # sasrec_dict[hash_number] = set()
                self.hash_dict[hash_number].add(ID[i])

        for key in self.hash_dict.keys():
            self.hash_dict[key] = list(self.hash_dict[key])

        self.eval_generation_config = GenerationConfig(max_new_tokens=self.max_completion_length,
                                                            length_penalty=self.length_penalty,
                                                            num_beams=self.eval_beam,
                                                            num_return_sequences=self.eval_beam,
                                                            do_sample=False,
                                                            top_k=None,
                                                            top_p=None,
                                                            pad_token_id=self.processing_class.pad_token_id,
                                                            eos_token_id=self.processing_class.eos_token_id,
                                                            use_cache=self.generation_use_cache,)

    def get_hash(self, x):
            x = [str(_) for _ in x]
            return '-'.join(x)

    @staticmethod
    def _normalize_completion_for_match(value):
            return clean_generated_sid(value)

    def _encode_without_edge_special_tokens(self, tokenizer, text):
            ids = list(tokenizer.encode(text))
            bos_id = tokenizer.bos_token_id
            eos_id = tokenizer.eos_token_id
            while ids and bos_id is not None and ids[0] == bos_id:
                ids = ids[1:]
            while ids and eos_id is not None and ids[-1] == eos_id:
                ids = ids[:-1]
            return ids

    def _completion_token_ids(self, tokenizer, text):
            ids = self._encode_without_edge_special_tokens(tokenizer, text)
            if tokenizer.eos_token_id is not None:
                ids.append(int(tokenizer.eos_token_id))
            return ids

    def prefix_allowed_tokens_fn(self, batch_id, input_ids):
            hash_number = self.get_hash(input_ids)
            # input_ids 是 completion 前缀 token id list；hash_number 与 self.hash_dict 的 key 格式一致。
            if hash_number in self.hash_dict:
                return self.hash_dict[hash_number]
            return []

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    # def _get_train_sampler(self,  *args, **kwargs) -> Sampler:
    #     # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
    #     # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
    #     # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
    #     # preventing discrepancies in group formation.
    #     sampler = super()._get_train_sampler(*args, **kwargs)
    #     return RepeatRandomSampler(self.train_dataset, self.num_generations, seed=self.args.seed)

    def _get_train_sampler(self, train_dataset=None) -> Sampler:
        # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
        # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
        # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
        # preventing discrepancies in group formation.
        if train_dataset is None:
            train_dataset = self.train_dataset
        return RepeatRandomSampler(train_dataset, self.num_generations, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # Returns a sampler that ensures each prompt is repeated across multiple processes. This guarantees that
        # identical prompts are distributed to different GPUs, allowing rewards to be computed and normalized correctly
        # within each prompt group. Using the same seed across processes ensures consistent prompt assignment,
        # preventing discrepancies in group formation.
        return RepeatRandomSampler(eval_dataset, self.num_generations, seed=self.args.seed)

    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        # 方法说明：计算 completion 每个 token 的 log p。
        # input_ids/attention_mask 形状 [B*G, P+C]，返回形状 [B*G, C]。
        # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1).logits
        logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred

        input_ids = input_ids[:, -logits_to_keep:]
        # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
        # See https://github.com/huggingface/trl/issues/2770
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, input_ids)  #  compute logprobs for the input tokens

    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        # 方法说明：把原始 prompt batch 转成 GRPO loss 所需张量，并在这里完成生成、reward 和 advantage 计算。
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        compute_generation_metrics = self.eval_rec_metrics and not self.model.training

        if self.add_gt or compute_generation_metrics or self.dynamic_sampling:
            targets = []
            for x in inputs:
                if "target_completion" in x:
                    targets.append(x["target_completion"])
                elif "completion" in x:
                    targets.append(x["completion"])
                elif "history_key" in x:
                    targets.append(self.history2target[x["history_key"]])
                else:
                    targets.append(self.history2target[self.prompt2history[x["prompt"]]])
            # print(f"targets: {targets}")
        # target_ids = self.processing_class(targets, return_tensors="pt", padding=True, padding_side="left")["input_ids"]
        # target_ids = target_ids.to(device)

        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            if is_conversational(example) else example["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        # prompts_text: list[str]，长度 B*G；padding 后 prompt_inputs["input_ids"] 是 [B*G, P]。
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        # prompt_ids/prompt_mask 形状 [B*G, P]；RepeatRandomSampler 已把每个 prompt 重复 G 次。


        if self.max_prompt_length is not None:
            # 超参数说明：max_prompt_length 非空时从左侧截断 prompt，只保留最后 P 个 token。
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        if self.use_constrained_decoding:
            ccc = ConstrainedLogitsProcessor(
                    # guidance_scale=1.0,
                    # cf_logits=None,
                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                    # cf_dict=sasrec_dict,
                    # unconditional_ids=None,
                    num_beams=self.num_generations if self.beam_search else 1,
                    base_model=self.base_model,
                    eos_token_id=self.processing_class.eos_token_id,
                    prompt_length=prompt_ids.size(1),
                )
            eval_ccc = ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                    num_beams=self.eval_beam,
                    base_model=self.base_model,
                    eos_token_id=self.processing_class.eos_token_id,
                    prompt_length=prompt_ids.size(1),
                )
            self.logits_processor = LogitsProcessorList([TemperatureLogitsWarper(temperature=self.temperature), ccc])
            self.eval_lp_list = LogitsProcessorList([eval_ccc])
            # 训练和评估各有一套 logits processor：
            # - self.logits_processor 用 num_generations/beam_search 的 beam 数。
            # - self.eval_lp_list 用 eval_beam，专门给 eval_rec_metrics 生成 top-k 候选。
        else:
            self.logits_processor = None
            self.eval_lp_list = None

        # Generate completions with regular Transformers generation so constrained SID decoding always applies.
        with _unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model, temporary_model_use_cache(
            unwrapped_model, self.generation_use_cache
        ):
            topk = self.eval_topk
            ndcg = [0.0 for _ in topk]
            hr = [0.0 for _ in topk]

            if compute_generation_metrics:
                # 评估指标只需每组 prompt 取一次，因此先从 [B*G, P] 去重为 [B, P]。
                dedup_prompt = []
                dedup_mask = []
                dedup_target = []
                for i in range(len(prompt_ids)):
                    if i % self.num_generations == 0:
                        dedup_prompt.append(prompt_ids[i])
                        dedup_mask.append(prompt_mask[i])
                        dedup_target.append(targets[i])

                dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                # dedup_prompt_ids/dedup_prompt_mask: [B, P]；
                # dedup_target: list[str]，长度 B，每个元素是目标 SID completion。
                ranking = getattr(self, "ranking_monitor", None)
                with torch.no_grad():
                    eval_generated_ids = generate(
                        ranking, len(dedup_prompt), unwrapped_model.generate,
                        dedup_prompt_ids,
                        attention_mask=dedup_prompt_mask,
                        generation_config=self.eval_generation_config,
                        logits_processor=self.eval_lp_list,
                    )
                    if ranking:
                        ranking.begin_prediction()
                    eval_completion_ids = eval_generated_ids[:, dedup_prompt_ids.size(1):]
                    # eval_completion_ids 形状 [B*eval_beam, C_eval]。

                if self.base_model.lower().find("llama") > -1:
                    eval_completions = self.processing_class.batch_decode(
                        eval_completion_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                else:
                    eval_completions = self.processing_class.batch_decode(
                        eval_completion_ids,
                        skip_special_tokens=True,
                    )
                eval_completions = [strip_response_prefix(_) for _ in eval_completions]
                eval_comp_lis = [
                    eval_completions[i:i + self.eval_beam]
                    for i in range(0, len(eval_completions), self.eval_beam)
                ]
                if ranking:
                    ranking.pause()
                for i, comp_lis in enumerate(eval_comp_lis):
                    target = dedup_target[i]
                    for j in range(len(comp_lis)):
                        if self._normalize_completion_for_match(comp_lis[j]) == self._normalize_completion_for_match(target):
                            for index, k in enumerate(topk):
                                if j < k:
                                    hr[index] += 1
                                    ndcg[index] += 1 / math.log2(j + 2)
                            break
                hr = [elm / len(dedup_target) for elm in hr]
                ndcg = [elm / len(dedup_target) for elm in ndcg]

            if self.beam_search:
                # beam_search=True 时同一 prompt 只输入一次，generate 返回 G 条候选，再恢复成 [B*G, P+C]。
                dedup_prompt = []
                dedup_mask = []
                for i in range(len(prompt_ids)):
                    if i % self.num_generations == 0:
                        dedup_prompt.append(prompt_ids[i])
                        dedup_mask.append(prompt_mask[i])
                dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
                dedup_prompt_mask = torch.stack(dedup_mask).to(device)
                # beam_search 训练路径下，dedup_prompt_ids 是 [B, P]，generate 返回 [B*G, P+C]。
                prompt_completion_ids = unwrapped_model.generate(
                    dedup_prompt_ids,
                    attention_mask=dedup_prompt_mask,
                    generation_config=self.generation_config,
                    logits_processor=self.logits_processor,
                )
            elif self.dynamic_sampling:
                # dynamic_sampling 多生成约 1.5G 条，再按目标命中和频次筛选回 G 条。
                lis1 = []
                lis2 = []
                extended_targets = []
                for i in range(0, len(prompt_ids), self.num_generations):
                    lis1.extend([prompt_ids[i]] * int(1.5 * self.num_generations))
                    lis2.extend([prompt_mask[i]] * int(1.5 * self.num_generations))
                    extended_targets.extend([targets[i]] * int(1.5 * self.num_generations))
                extended_prompt_ids = torch.stack(lis1).to(device)
                extended_prompt_mask = torch.stack(lis2).to(device)
                # extended_prompt_ids: [B*int(1.5G), P]，用于多采样后筛回 G 条，提高候选多样性。
                prompt_completion_ids = unwrapped_model.generate(
                    extended_prompt_ids,
                    attention_mask=extended_prompt_mask,
                    generation_config=self.generation_config,
                    logits_processor=self.logits_processor,
                )
                prompt_length = prompt_ids.size(1)
                extended_completion_ids = prompt_completion_ids[:, prompt_length:]
                if self.base_model.lower().find("llama") > -1:
                    extended_completions_text = self.processing_class.batch_decode(
                        extended_completion_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                else:
                    extended_completions_text = self.processing_class.batch_decode(
                        extended_completion_ids,
                        skip_special_tokens=True,
                    )

                def select_completion(completions, target):
                    from collections import Counter

                    target = self._normalize_completion_for_match(target)
                    normalized_completions = [
                        self._normalize_completion_for_match(completion)
                        for completion in completions
                    ]
                    normalized_completions = [completion for completion in normalized_completions if completion]
                    selected = []
                    completion_times = Counter(normalized_completions)
                    completion_times = dict(
                        sorted(completion_times.items(), key=lambda x: x[1], reverse=True)
                    )
                    if target in completion_times:
                        take = min(completion_times[target], self.num_generations)
                        selected.extend([target] * take)
                        completion_times[target] -= take
                    if len(selected) == self.num_generations:
                        return selected
                    for item, count in completion_times.items():
                        if item == target or count <= 0:
                            continue
                        take = min(count, self.num_generations - len(selected))
                        selected.extend([item] * take)
                        if len(selected) == self.num_generations:
                            return selected
                    fallback = target or (normalized_completions[0] if normalized_completions else "")
                    while len(selected) < self.num_generations:
                        selected.append(fallback)
                    return selected

                selected_completion = []
                for i in range(0, len(extended_completions_text), int(self.num_generations * 1.5)):
                    selected_completion.extend(
                        select_completion(
                            extended_completions_text[i:i + int(self.num_generations * 1.5)],
                            extended_targets[i],
                        )
                    )
                selected_completion_ids = pad(
                    [
                        torch.tensor(
                            self._completion_token_ids(
                                self.processing_class, completion
                            ),
                            dtype=torch.long,
                            device=device,
                        )
                        for completion in selected_completion
                    ],
                    padding_value=self.processing_class.pad_token_id,
                )
                prompt_completion_ids = torch.cat([prompt_ids, selected_completion_ids], dim=1)
            else:
                # 普通采样：直接对 [B*G, P] 中每条重复 prompt 生成一条 completion。
                prompt_completion_ids = unwrapped_model.generate(
                    prompt_ids,
                    attention_mask=prompt_mask,
                    generation_config=self.generation_config,
                    logits_processor=self.logits_processor,
                )

        if self.add_gt:
            # 超参数说明：rl_add_gt=True 时，每组最后一条 completion 强制替换为 ground-truth SID。
            if len(prompts) % self.num_generations != 0:
                raise ValueError(
                    "The number of sampled prompts must be divisible by "
                    "`num_generations` when `rl_add_gt=True`."
                )
            new_prompt_completions = []
            for i in range(len(prompts)):
                if (i + 1) % self.num_generations == 0:
                    target_ids = torch.tensor(
                        self._completion_token_ids(
                            self.processing_class, targets[i]
                        ),
                        dtype=torch.long,
                        device=device,
                    )
                    added_ids = torch.cat([prompt_ids[i], target_ids], dim=0)
                    # added_ids: [P+C_gt]，用真实 target completion 替换该组最后一条生成结果。
                    new_prompt_completions.append(added_ids)
                else:
                    new_prompt_completions.append(prompt_completion_ids[i])
            prompt_completion_ids = pad(new_prompt_completions, padding_value=self.processing_class.pad_token_id)

        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]
        # prompt_ids: [B*G, P]；completion_ids: [B*G, C]。


        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        # eos_idx: LongTensor[B*G]，每条 completion 第一个 EOS 的位置；无 EOS 时取 C。
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        # completion_mask 形状 [B*G, C]，EOS 之后的位置为 0，不参与 KL/loss。
        # completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # print(completions_text)

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        # Decode the generated completions
        if self.base_model.lower().find("llama")>-1:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # completions_text: list[str]，长度 B*G；与 prompts 一一对应，是 reward 函数直接读取的生成结果。
        # print(completions_text)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        div_lis = [len(set(completions_text[i:i+self.num_generations]))/self.num_generations for i in range(0, len(completions_text), self.num_generations)]
        # div_lis: list[float]，长度 B；每个值是同一 prompt 的 G 个 completion 去重比例。
        # cate_diversity = len(set(completions_text))/len(completions_text)
        cate_diversity = sum(div_lis)/len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        # rewards_per_func 形状 [B*G, n_reward_funcs]，每列是一个 reward 函数的打分。
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):  # Module instead of PretrainedModel for compat with compiled models
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                # reward_kwargs: dict[str, list[Any]]，每个 list 长度 B*G；
                # 例如 history_item_ids/target_sid/target_item_id 会传给自定义 reward。
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)
        # rewards 形状 [global_B*G]；随后按每个 prompt 的 G 条候选做组内标准化。

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        # mean/std 的形状都是 [global_B]，每个元素对应一个 prompt group。

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        # advantages 形状 [global_B*G]，再切回当前进程本地 batch。
        # print(f"advantages: {advantages}")

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        # gather 后 rewards/advantages 是跨进程全局 [global_B*G]；
        # process_slice 把属于当前进程的 [B*G] 部分切回来，与本地 completion_ids 对齐。
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]



        # Log the metrics
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):  # Module instead of PretrainedModel for compat with compiled models
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())


        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)

        if compute_generation_metrics:
            for i in range(len(topk)):
                self._metrics[f"ndcg@{topk[i]}"].append(ndcg[i])
            for i in range(len(topk)):
                self._metrics[f"recall@{topk[i]}"].append(hr[i])

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd

            # For logging
            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)

            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})

        return {
            # 返回张量均为本进程本地 batch：prompt_* [B*G, P]，completion_* [B*G, C]，
            # ref_per_token_logps [B*G, C]，advantages/sliced_rewards [B*G]。
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 方法说明：计算 GRPO policy gradient loss，加 reference model KL 惩罚；支持 DAPO/GSPO 变体。
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")


        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        # prompt_ids/prompt_mask: [B*G, P]；completion_ids/completion_mask: [B*G, C]。
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        # input_ids/attention_mask 形状 [B*G, P+C]；只保留 completion C 个位置的 logprob。

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        # per_token_kl/per_token_logps 形状 [B*G, C]，completion_mask 控制有效 token。

        advantages = inputs["advantages"]

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        # exp(logp-logp.detach()) 是 policy ratio 的 stop-gradient 写法；
        # advantages.unsqueeze(1) 从 [B*G] 扩展到 [B*G, 1]，广播到 completion 每个 token。
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)

        if self.dapo:
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()
        elif self.gspo:
            per_token_ratio = per_token_logps - per_token_logps.detach()
            s_score = torch.exp((per_token_ratio*completion_mask).sum(dim=1)/completion_mask.sum(dim=1))
            sequence_kl = (per_token_kl * completion_mask).sum(dim=1)/completion_mask.sum(dim=1)
            loss = -(s_score*advantages - self.beta*sequence_kl).mean()
        else:
            loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        # Log the metrics

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)

        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

        return loss

    def evaluate(self, *args, **kwargs):
        # RL 的奖励采样和验证 loss 不等于推荐推理；仅统计原本就启用的去重 Top-K 分支。
        monitor = getattr(self, "efficiency", None)
        if monitor is None:
            return super().evaluate(*args, **kwargs)
        with suspend_training(monitor):
            self.ranking_monitor = None
            if self.eval_rec_metrics:
                self.ranking_monitor = start_ranking(
                    {"log_efficiency": True}, self.model, "val", self.accelerator
                )
            try:
                results = super().evaluate(*args, **kwargs)
                finish_ranking(self.ranking_monitor, monitor)
            finally:
                self.ranking_monitor = None
        self.efficiency_epoch_callback.emit()
        return results

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs.update(metrics)
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
