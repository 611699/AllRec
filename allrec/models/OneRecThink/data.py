from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


SYSTEM_MESSAGE = (
    "You are a professional recommendation expert who needs to recommend the next possible "
    "purchase for users based on their purchase history. Please predict the most likely next "
    "product that the user will purchase based on the user's historical purchase information."
)
# 这段 system prompt 是大模型 chat 输入的“角色指令”。
# 对 Qwen 这类 chat model 来说，system/user/assistant 不是普通装饰文本，而是模型预训练和指令微调时见过的对话边界格式；
# 保留它可以让推荐任务更像模型熟悉的单轮问答：user 给出历史交互，assistant 输出 next item 的语义编号。

SID_PATTERN = re.compile(
    r"<\|sid_begin\|>(?:<s_[a-z0-9]+_\d+>)+<\|sid_end\|>"
)
# SID 字符串结构：<|sid_begin|><s_a_i><s_b_j><s_c_k><s_d_l><|sid_end|>。
# 这里用正则从模型输出中抽取完整 SID，后续再映射回 AllRec item_id。
#
# 本文件的数据流可以按三个阶段理解：
# 1. alignment 阶段：JSONL 只有 description，模型学习继续写 item 描述文本，目的是让新增 SID token embedding
#    与 item 的文本语义对齐。此阶段没有 target_item_id，也不计算推荐指标。
# 2. rec 阶段：JSONL 包含 description/history_item_ids/target_item_id/target_sid，description 里主要是历史 SID；
#    监督信号是 assistant 侧生成 target_sid。
# 3. RA 阶段：字段与 rec 类似，但 description 里是带标题/价格/类别的富文本历史，assistant 输出为
#    <think>...</think> + target_sid，用于激活推理文本再落到 SID 生成。
#
# 本文件里常见维度符号：
# - B: batch_size，collate 后一个 batch 中的样本数。
# - L/seq_len: 单条训练文本 token 长度，padding 后同一 batch 内变成 max_seq_len。
# - P/prompt_len: 评估时 prompt 部分的 token 长度。
# - C: generate 新增 completion token 长度。
# 训练阶段输出 labels 序列；评估阶段不输出 labels 序列，而是输出标量 target_item_id。


def read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def format_chat(user_content: str, assistant_content: str | None = None) -> str:
    # 方法说明：拼出 Qwen chat template 风格的单轮 system/user/assistant 文本。
    # assistant_content=None 时返回待生成 prompt，否则返回完整 SFT 样本。
    # 大模型训练和推理共用这套模板：
    # - 训练时 assistant_content 非空，完整文本会被 tokenized 后送入 CausalLM，labels mask 决定哪些 token 算 loss。
    # - 推理时 assistant_content=None，文本停在 "<|im_start|>assistant\n"，后面的 token 由 model.generate 自回归生成。
    if assistant_content is None:
        return (
            f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    return (
        f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_content}<|im_end|>\n"
    )


def direct_prompt(description: str) -> str:
    # 方法说明：direct 评估时显式给空 <think>，让模型直接生成目标 SID。
    return format_chat(description, assistant_content=None) + "<think>\n\n</think>\n"


def think_prompt(description: str) -> str:
    # 方法说明：cot 评估第一阶段只给用户历史，让模型先自由生成 thinking。
    return format_chat(description, assistant_content=None)


def sid_prompt_with_thinking(description: str, thinking: str) -> str:
    # 方法说明：cot 评估第二阶段把第一阶段生成的 thinking 回填，再约束生成 SID。
    return format_chat(description, assistant_content=None) + f"<think>\n{thinking}\n</think>\n"


def rec_assistant(target_sid: str) -> str:
    # rec 阶段保留空 <think></think>，使输出格式与 RA/CoT 阶段兼容；
    # 此时模型主要学习“历史 SID 序列 -> 下一个 SID”，不依赖自然语言推理内容。
    return f"<think>\n\n</think>\n{target_sid}"


def _is_missing_text(value: Any) -> bool:
    text = str(value or "").strip()
    return text == "" or text.lower() == "missing"


def ra_assistant(
    target_sid: str,
    categories: str,
    template: str = "category",
    reasoning_enabled: bool = True,
) -> str:
    # 方法说明：RA 阶段的监督输出由 thinking + target_sid 组成；
    # reasoning_enabled=False 或类别缺失时，thinking 为空，相当于 direct 样本。
    if template == "empty" or not reasoning_enabled or _is_missing_text(categories):
        thinking = ""
    else:
        cat = str(categories).strip()
        thinking = f"The user is likely to buy items in {cat} category"
    return f"<think>\n{thinking}\n</think>\n{target_sid}"


def extract_sid(text: str) -> str:
    # 方法说明：从生成文本中抽取 SID；优先完整 SID，失败时退化为拼接所有尖括号 token。
    match = SID_PATTERN.search(str(text))
    if match:
        return match.group(0)
    tokens = re.findall(r"<[^<>]+>", str(text))
    if tokens:
        return "".join(tokens)
    return str(text).replace(" ", "").replace("\n", "").replace("\t", "").strip()


def extract_thinking(text: str) -> str:
    # 方法说明：截取 assistant 输出中的 <think> 内容，遇到 </think>/SID/结束符即停止。
    value = str(text)
    if "<|im_start|>assistant" in value:
        value = value.split("<|im_start|>assistant", 1)[-1]
    if "<think>" in value:
        value = value.split("<think>", 1)[-1]
    for marker in ("</think>", "<|sid_begin|>", "<|im_end|>", "<|endoftext|>"):
        if marker in value:
            value = value.split(marker, 1)[0]
    return value.strip()


class TokenizerAdapter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id
        # bos_id/eos_id 可能为 None；因此 encode 中所有边界 token 处理都需要先判断是否存在。

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        # 返回 list[int]，长度为 tokenized sequence length；先移除 tokenizer 自动加的边界 token，
        # 再按调用方要求补 BOS/EOS，避免样本中重复出现特殊 token。
        ids = list(self.tokenizer.encode(text, add_special_tokens=True))
        while ids and self.bos_id is not None and ids[0] == self.bos_id:
            ids = ids[1:]
        while ids and self.eos_id is not None and ids[-1] == self.eos_id:
            ids = ids[:-1]
        if bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def marker_ids(self, marker: str) -> list[int]:
        # marker_ids 是 loss mask 起点标记的 token id 序列，长度依赖底层 HF tokenizer。
        ids = list(self.tokenizer.encode(marker, add_special_tokens=False))
        return ids


def find_subsequence(values: list[int], pattern: list[int]) -> int:
    # 方法说明：在 token id 序列 values 中寻找 marker token 序列 pattern 的起点。
    # 这里不用字符串查找，是因为 tokenizer 可能把 marker 拆成多个 token，必须在 token 级别对齐 labels mask。
    if not pattern:
        return -1
    limit = len(values) - len(pattern) + 1
    for idx in range(max(0, limit)):
        if values[idx:idx + len(pattern)] == pattern:
            return idx
    return -1


@dataclass
class OneRecThinkRecord:
    # text: 完整训练文本；label_start_marker: 可选的 loss 起始 marker。
    text: str
    label_start_marker: str | None = None


class OneRecThinkAlignmentDataset:
    # 方法说明：Itemic Alignment 阶段数据集。
    # 每条记录只含 description 文本，训练目标是自回归重建整段 item 描述文本。
    # 输入样例结构：{"user": "...", "description": "The user has purchased ..."}
    # 输出给模型的 batch 字段最终为：
    # - input_ids: LongTensor[batch_size, seq_len]
    # - attention_mask: LongTensor[batch_size, seq_len]
    # - labels: LongTensor[batch_size, seq_len]，与 input_ids 相同，因此所有 token 都参与 loss。
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 4096):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = TokenizerAdapter(tokenizer)
        # 超参数说明：max_len/cutoff_len 是输入 token 最大长度，超过后从左侧截断保留最近内容。
        self.max_len = int(max_len)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        text = str(self.records[idx]["description"])
        input_ids = self.tokenizer.encode(text, bos=True, eos=True)
        # input_ids/attention_mask/labels 均为 list[int]，形状为 [seq_len]；
        # alignment 阶段 labels 等于 input_ids，表示整段文本都参与 LM loss。
        # 注意：CausalLM 内部会把 labels 右移一位计算 next-token loss；
        # 因此这里不用手动构造 “输入前 n-1 个 token、预测后 n-1 个 token”。
        input_ids = input_ids[-self.max_len:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": list(input_ids),
        }


class OneRecThinkChatSFTDataset:
    # 方法说明：rec/RA 两个 chat SFT 阶段共用的数据集。
    # 输入 JSONL 记录结构：description、target_sid、target_item_id，RA 额外使用 target_categories/reasoning_enabled。
    # 该数据集的核心难点是 labels mask：
    # - input_ids 永远是完整 chat 文本，包括 system/user/assistant。
    # - labels 与 input_ids 等长，但 marker 之前的位置会被设为 -100。
    # - PyTorch CrossEntropy 会忽略 -100，因此 loss 只在配置指定的 user/assistant 起点之后计算。
    # 这比简单只监督 completion 更灵活：loss_mask_start=user 可以让模型同时学习 user prompt 格式和 assistant 输出。
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        stage: str,
        max_len: int = 4096,
        loss_mask_start: str = "user",
        ra_cot_template: str = "category",
    ):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = TokenizerAdapter(tokenizer)
        self.stage = stage
        # 超参数说明：max_len/cutoff_len 控制单条 chat 样本最大 token 长度。
        self.max_len = int(max_len)
        # 超参数说明：loss_mask_start=user 表示从 user marker 起算 loss；
        # assistant 表示只训练 assistant 侧回复，前缀 labels 置为 -100。
        self.loss_mask_start = str(loss_mask_start or "user").lower()
        # 超参数说明：ra_cot_template 控制 RA thinking 模板；category 使用目标类别构造简短推理，empty 关闭推理文本。
        self.ra_cot_template = str(ra_cot_template or "category").lower()
        if self.loss_mask_start not in {"user", "assistant"}:
            raise ValueError("OneRecThink loss_mask_start must be one of: user, assistant")

    def __len__(self) -> int:
        return len(self.records)

    def _text_and_marker(self, record: dict[str, Any]) -> tuple[str, str]:
        # 方法说明：根据阶段组装完整 chat 文本，并返回 labels 开始参与 loss 的 marker。
        if self.stage == "rec":
            assistant = rec_assistant(record["target_sid"])
        elif self.stage == "ra":
            assistant = ra_assistant(
                record["target_sid"],
                str(record.get("target_categories", "")),
                template=self.ra_cot_template,
                reasoning_enabled=bool(record.get("reasoning_enabled", True)),
            )
        else:
            raise ValueError(f"Unsupported OneRecThink SFT stage: {self.stage}")
        text = format_chat(str(record["description"]), assistant)
        marker = "<|im_start|>user" if self.loss_mask_start == "user" else "<|im_start|>assistant"
        return text, marker

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        record = self.records[idx]
        text, marker = self._text_and_marker(record)
        input_ids = self.tokenizer.encode(text, bos=True, eos=True)
        labels = list(input_ids)
        marker_ids = self.tokenizer.marker_ids(marker)
        marker_pos = find_subsequence(input_ids, marker_ids)
        # marker_pos 是 loss 开始位置，而不是 assistant 生成开始位置。
        # 当 loss_mask_start=user 时，模型会学习 user prompt 的写法和 assistant 输出；
        # 当 loss_mask_start=assistant 时，system/user 只作为条件上下文，不直接贡献 loss。
        if marker_pos < 0:
            # marker 找不到时整条样本 labels 都忽略，避免因为模板/tokenizer 不匹配而对错误位置计算 loss。
            labels = [-100] * len(labels)
        else:
            # labels 与 input_ids 形状同为 [seq_len]；marker 之前置 -100，CrossEntropy 会忽略这些位置。
            for i in range(marker_pos):
                labels[i] = -100

        input_ids = input_ids[-self.max_len:]
        labels = labels[-self.max_len:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


class OneRecThinkEvalDataset:
    # 方法说明：direct/cot 评估数据集。
    # 输出保留 label=item_id 和 target_sid，生成后用 SID->item_id 映射计算推荐指标。
    # 与训练集不同，评估集不返回 labels 序列，而是返回一个标量 label：
    # - label: int，AllRec 内部 target_item_id，用于 Evaluator 计算 recall/ndcg。
    # - target_sid: str，仅用于调试或 cot 重构，不直接参与 metric 计算。
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 4096, mode: str = "direct"):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = TokenizerAdapter(tokenizer)
        # 超参数说明：eval_cutoff_len 控制评估 prompt token 最大长度。
        self.max_len = int(max_len)
        self.mode = mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        description = str(record["description"])
        prompt = direct_prompt(description) if self.mode == "direct" else think_prompt(description)
        input_ids = self.tokenizer.encode(prompt, bos=True, eos=False)
        # input_ids/attention_mask 为 list[int]，形状 [prompt_len]；label 是标量 item_id，target_sid 是字符串。
        input_ids = input_ids[-self.max_len:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "description": description,
            "label": int(record["target_item_id"]),
            "target_sid": str(record["target_sid"]),
        }


def lm_collate(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
    # 方法说明：右侧 padding 到 batch 内最大长度，返回 HF CausalLM 可直接使用的张量 batch。
    # 输出 input_ids/attention_mask/labels 形状均为 [batch_size, max_seq_len]。
    # 这里采用右 padding 是为了训练；评估阶段在 eval.py 中使用左 padding，因为生成模型需要 prompt 右端对齐。
    import torch

    max_len = max(len(feature["input_ids"]) for feature in features)
    input_ids = []
    attention_mask = []
    labels = []
    for feature in features:
        pad_len = max_len - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(feature["attention_mask"] + [0] * pad_len)
        labels.append(feature["labels"] + [-100] * pad_len)
        # padding 位置的 label 必须是 -100，否则模型会被迫学习预测 pad token；
        # 这对生成式推荐尤其有害，因为 SID token 本来就稀疏，pad loss 会稀释真正目标。
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
