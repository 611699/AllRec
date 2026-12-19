# 本文件定义 MiniOneRec 使用的 prompt 格式和 JSONL 数据集:
# SFT/RL 从 MiniOneRec 多任务 JSONL prompt cache 读取样本，eval 保持读取 AllRec 滑窗序列推荐样本。
from __future__ import annotations

import json
import os
import re
from typing import Any

try:
    from torch.utils.data import Dataset
except ImportError:
    class Dataset:
        pass


SID_RECOMMEND_INSTRUCTION = "Can you predict the next possible item that the user may expect?"
ITEM_IDENTIFICATION_INSTRUCTION = "Answer the question about item identification."
FUSION_SEQ_REC_INSTRUCTION = "Can you recommend the next item for the user based on their interaction history?"
COMPACT_SCRATCH_MODE = "compact_and_reshape"
COMPACT_TOKENIZER_FILE = "mini_compact_tokenizer.json"
SID_TOKEN_RE = re.compile(r"<[^<>]+>")
# MiniOneRec SID 字符串由若干 <level_code> token 直接拼接，例如 <a_1><b_32><c_7>。
# 与 OneRecThink 不同，这里没有 sid_begin/sid_end 包裹。
#
# 本文件的两条 tokenizer 路线：
# 1. HF tokenizer 路线：把 SID 原子 token 追加到预训练 LLM tokenizer 中，prompt 可以包含自然语言和 SID。
# 2. compact_and_reshape 路线：只保留 PAD/BOS/EOS/TASK 和 SID token，输入只能是 seq_sid 任务。
# compact 路线的优点是词表小、从零训练更直接；缺点是不能处理 title 等自然语言任务。
#
# 常见维度符号：
# - B: batch_size。
# - L: prompt+completion 的 token 长度。
# - P: prompt token 长度。
# - C: completion token 长度。


def format_sft_instruction(instruction: str) -> str:
    return (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request. \n\n"
        "### Instruction:\n"
        f"{instruction}\n\n"
    )


def build_user_prompt(history_sid_text: str) -> str:
    return (
        "### User Input: \n"
        "Can you predict the next possible item the user may expect, "
        f"given the following chronological interaction history: {history_sid_text}\n\n"
        "### Response:\n"
    )


def _record_instruction(record: dict[str, Any]) -> str:
    instruction = record.get("instruction")
    if instruction:
        return str(instruction)
    task = str(record.get("task") or "")
    if task in {"item_title2sid", "item_sid2title", "title_sid"}:
        return ITEM_IDENTIFICATION_INSTRUCTION
    if task == "fusion_seq_title":
        return FUSION_SEQ_REC_INSTRUCTION
    return SID_RECOMMEND_INSTRUCTION


def format_record_prompt(record: dict[str, Any]) -> str:
    return format_sft_instruction(_record_instruction(record)) + record["prompt"]


def _normalize_task_config(value: Any) -> list[str]:
    # 方法说明：把 YAML 中的任务列表配置统一成 list[str]，支持逗号分隔字符串或列表。
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "[]"}:
            return []
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(part).strip() for part in value if str(part).strip()]
    raise TypeError("MiniOneRec task config must be a list or comma-separated string.")


ALLOWED_RL_REWARD_TYPES = {
    "rule",
    "ranking",
    "ranking_only",
    "semantic",
    "hepo",
    "cf",
    "collaborative",
    "cf_hepo",
    "collaborative_hepo",
    "sasrec",
}


def normalize_rl_reward_types(value: Any) -> list[str]:
    # 方法说明：解析 rl_reward_type，支持单个 reward 或逗号分隔/列表形式的多 reward 组合。
    if value is None:
        return ["rule"]
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "[]"}:
            return ["rule"]
        raw_values = [part.strip() for part in text.replace("，", ",").split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw_values = [str(part).strip() for part in value if str(part).strip()]
    else:
        raise TypeError("MiniOneRec rl_reward_type must be a string, list, or comma-separated string.")

    reward_types = []
    for raw_value in raw_values:
        reward_type = str(raw_value).strip().lower()
        if reward_type not in ALLOWED_RL_REWARD_TYPES:
            raise ValueError(
                "MiniOneRec rl_reward_type must contain only: "
                f"{', '.join(sorted(ALLOWED_RL_REWARD_TYPES))}. Got {raw_value!r}."
            )
        reward_types.append(reward_type)
    return reward_types or ["rule"]


def compact_scratch_enabled(config: dict) -> bool:
    mode = str(config.get("scratch_vocab_mode", "hf")).lower()
    return mode == COMPACT_SCRATCH_MODE


def validate_compact_scratch_config(config: dict) -> bool:
    # 方法说明：校验 compact_and_reshape 模式只用于纯 seq_sid scratch 训练。
    mode = str(config.get("scratch_vocab_mode", "hf")).lower()
    if mode == "hf":
        return False
    if not compact_scratch_enabled(config):
        raise ValueError(
            "MiniOneRec scratch_vocab_mode must be one of: hf, compact_and_reshape. "
            f"Got scratch_vocab_mode={config.get('scratch_vocab_mode')}."
        )
    if not bool(config.get("train_from_scratch", False)):
        raise ValueError(
            "MiniOneRec scratch_vocab_mode='compact_and_reshape' requires train_from_scratch=True, "
            "because compact vocab cannot reuse pretrained LLM token embeddings."
        )
    tasks = _normalize_task_config(config.get("tasks")) or ["seq_sid"]
    if tasks != ["seq_sid"]:
        raise ValueError(
            "MiniOneRec compact_and_reshape scratch vocab only supports tasks=['seq_sid']. "
            f"Got tasks={tasks}. Natural-language tasks such as item_title_sid/fusion_seq_title "
            "need a text vocabulary and are intentionally unsupported in compact mode."
        )
    rl_tasks = _normalize_task_config(config.get("rl_tasks")) or ["seq_sid"]
    if rl_tasks != ["seq_sid"]:
        raise ValueError(
            "MiniOneRec compact_and_reshape scratch vocab only supports rl_tasks=['seq_sid']. "
            f"Got rl_tasks={rl_tasks}. Natural-language RL tasks such as title_sid/seq_title_sid "
            "are intentionally unsupported in compact mode."
        )
    return True


def _sid_level(prefix: str) -> int:
    if len(prefix) == 1 and "a" <= prefix <= "z":
        return ord(prefix) - ord("a")
    if prefix.startswith("z") and prefix[1:].isdigit():
        return int(prefix[1:])
    raise ValueError(f"Invalid MiniOneRec SID token prefix: {prefix}")


def _sid_prefix(level: int) -> str:
    if level < 26:
        return chr(ord("a") + level)
    return f"z{level}"


def _parse_sid_token(token: str) -> tuple[int, int]:
    text = str(token).strip()
    if not (text.startswith("<") and text.endswith(">")):
        raise ValueError(f"Invalid MiniOneRec SID token: {token}")
    body = text[1:-1]
    if "_" not in body:
        raise ValueError(f"Invalid MiniOneRec SID token: {token}")
    prefix, value = body.rsplit("_", 1)
    return _sid_level(prefix), int(value)


class MiniOneRecCompactTokenizer:
    """
    TIGER-style tokenizer for scratch_vocab_mode='compact_and_reshape'.

    Special tokens:
    PAD=0, BOS=1, EOS=2, TASK_SEQ_SID=3.
    Semantic token ids are allocated in disjoint per-codebook blocks.
    """

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    task_seq_sid_token_id = 3
    semantic_token_offset = 4
    pad_token = "<pad>"
    bos_token = "<bos>"
    eos_token = "<eos>"
    task_seq_sid_token = "<task_seq_sid>"
    padding_side = "left"
    ignored_label = -100
    is_fast = False
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        codebook_size: int,
        n_codebook: int,
        level_code_offsets: list[int],
        level_sizes: list[int],
    ):
        self.codebook_size = int(codebook_size)
        self.n_codebook = int(n_codebook)
        # level_code_offsets[level] 是该层 SID 原始 code 的起始值；
        # level_offsets[level] 是该层在紧凑 vocab 中的 token id 起始位置。
        self.level_code_offsets = [int(value) for value in level_code_offsets]
        self.level_sizes = [int(value) for value in level_sizes]
        self.level_offsets = []
        cursor = self.semantic_token_offset
        for size in self.level_sizes:
            self.level_offsets.append(cursor)
            cursor += int(size)
        self.vocab_size = cursor
        # 映射关系示例：若 level_offsets[1]=260 且 level_code_offsets[1]=1，
        # 则 SID token <b_1> -> token_id 260，<b_2> -> token_id 261。
        # 这样不同 codebook level 的相同 code 数值不会共享同一个 token id。

    def __len__(self) -> int:
        return int(self.vocab_size)

    @classmethod
    def from_index(cls, index_path: str, config: dict):
        # 方法说明：扫描 index.json 中所有 SID token，构建每个 codebook level 的紧凑 token id 区间。
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        observed_by_level: dict[int, set[int]] = {}
        for tokens in index.values():
            for token in tokens:
                level, code = _parse_sid_token(str(token))
                observed_by_level.setdefault(level, set()).add(code)
        # observed_by_level: dict[int, set[int]]，key 是 SID 层号，value 是该层出现过的原始 code 集合。
        # 主 n_codebook 层分配完整 codebook_size 区间，碰撞追加层只按实际观测 code 范围压缩分配。
        if not observed_by_level:
            raise ValueError("MiniOneRec compact tokenizer cannot be built from an empty SID index.")

        n_codebook = int(config.get("n_codebook", 3))
        codebook_size = int(config.get("codebook_size", 256))
        # 超参数说明：n_codebook 是主 SID 层数，codebook_size 是每层码本大小；
        # 碰撞去重追加的额外层使用实际观测范围单独分配 vocab 区间。
        sid_method = str(config.get("sid_method", "rqvae")).lower()
        if sid_method == "rqkmeans_plus":
            base_code_offset = int(config.get("rqkmeans_plus_code_offset", 1))
        else:
            base_code_offset = int(config.get("rqvae_code_offset", 0))

        max_level = max(observed_by_level)
        level_code_offsets = []
        level_sizes = []
        for level in range(max_level + 1):
            observed = observed_by_level.get(level, set())
            if level < n_codebook:
                code_offset = base_code_offset
                size = codebook_size
            else:
                code_offset = min(observed) if observed else 0
                size = max(observed) - code_offset + 1 if observed else 1
            for code in observed:
                normalized = int(code) - int(code_offset)
                if normalized < 0 or normalized >= size:
                    raise ValueError(
                        f"MiniOneRec compact tokenizer cannot map SID token level={level}, code={code}. "
                        f"Expected code in [{code_offset}, {code_offset + size - 1}]."
                    )
            level_code_offsets.append(code_offset)
            level_sizes.append(size)
        return cls(
            codebook_size=codebook_size,
            n_codebook=n_codebook,
            level_code_offsets=level_code_offsets,
            level_sizes=level_sizes,
        )

    @classmethod
    def from_pretrained(cls, directory: str):
        path = os.path.join(directory, COMPACT_TOKENIZER_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"MiniOneRec compact tokenizer file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            codebook_size=int(payload["codebook_size"]),
            n_codebook=int(payload["n_codebook"]),
            level_code_offsets=list(payload["level_code_offsets"]),
            level_sizes=list(payload["level_sizes"]),
        )

    def save_pretrained(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, COMPACT_TOKENIZER_FILE), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": COMPACT_SCRATCH_MODE,
                    "pad_token_id": self.pad_token_id,
                    "bos_token_id": self.bos_token_id,
                    "eos_token_id": self.eos_token_id,
                    "task_seq_sid_token_id": self.task_seq_sid_token_id,
                    "semantic_token_offset": self.semantic_token_offset,
                    "codebook_size": self.codebook_size,
                    "n_codebook": self.n_codebook,
                    "level_code_offsets": self.level_code_offsets,
                    "level_sizes": self.level_sizes,
                    "vocab_size": self.vocab_size,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    def sid_token_to_id(self, token: str) -> int:
        # 方法说明：把 SID 文本 token 映射到紧凑 vocab id，返回标量 int。
        level, code = _parse_sid_token(token)
        if level >= len(self.level_offsets):
            raise ValueError(f"SID token {token} uses unseen codebook level {level}.")
        normalized = int(code) - int(self.level_code_offsets[level])
        if normalized < 0 or normalized >= int(self.level_sizes[level]):
            raise ValueError(
                f"SID token {token} is outside compact vocab range for level {level}: "
                f"offset={self.level_code_offsets[level]}, size={self.level_sizes[level]}."
            )
        return int(self.level_offsets[level] + normalized)

    def id_to_sid_token(self, token_id: int) -> str:
        # 方法说明：紧凑 vocab id 反查 SID token；普通特殊 token 返回空字符串。
        token_id = int(token_id)
        for level, start in enumerate(self.level_offsets):
            end = start + self.level_sizes[level]
            if start <= token_id < end:
                code = self.level_code_offsets[level] + token_id - start
                return f"<{_sid_prefix(level)}_{code}>"
        return ""

    def sid_to_ids(self, sid: str) -> list[int]:
        # 返回 list[int]，长度等于 SID token 个数，通常为 n_codebook，碰撞时可能多 1 层。
        return [self.sid_token_to_id(token) for token in SID_TOKEN_RE.findall(str(sid))]

    def prompt_ids(self, record: dict[str, Any]) -> list[int]:
        # 方法说明：compact seq_sid prompt = BOS + TASK_SEQ_SID + 历史 SID token 序列。
        task = str(record.get("task") or "seq_sid")
        if task != "seq_sid":
            raise ValueError(
                f"MiniOneRec compact_and_reshape only supports seq_sid records, got task={task}."
            )
        ids = [self.bos_token_id, self.task_seq_sid_token_id]
        for sid in record.get("history_item_sids", []):
            ids.extend(self.sid_to_ids(str(sid)))
        return ids

    def completion_ids(self, record: dict[str, Any], add_eos: bool = True) -> list[int]:
        # 方法说明：监督输出为 target_sid 的紧凑 id 序列，训练时默认追加 EOS。
        ids = self.sid_to_ids(str(record["target_sid"]))
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = self.sid_to_ids(text)
        if bos:
            ids = [self.bos_token_id] + ids
        if eos:
            ids = ids + [self.eos_token_id]
        return ids

    def prompt_text_to_ids(self, text: str) -> list[int]:
        return [self.bos_token_id, self.task_seq_sid_token_id] + self.sid_to_ids(text)

    def __call__(
        self,
        texts,
        return_tensors: str | None = None,
        padding: bool | str = False,
        padding_side: str | None = None,
        add_special_tokens: bool = False,
        **_kwargs,
    ) -> dict[str, Any]:
        # 方法说明：提供 HF tokenizer 兼容接口；padding 后 input_ids/attention_mask 形状为 [batch_size, max_len]。
        import torch

        if isinstance(texts, str):
            texts = [texts]
        encoded = []
        for text in texts:
            text = str(text)
            if "###" in text or "chronological interaction history" in text:
                ids = self.prompt_text_to_ids(text)
            else:
                ids = self.sid_to_ids(text)
                if add_special_tokens:
                    ids = ids + [self.eos_token_id]
            encoded.append(ids)

        attention_mask = [[1] * len(ids) for ids in encoded]
        if padding:
            side = padding_side or self.padding_side
            max_len = max(len(ids) for ids in encoded)
            padded_ids = []
            padded_mask = []
            for ids, mask in zip(encoded, attention_mask):
                pad_len = max_len - len(ids)
                if side == "left":
                    padded_ids.append([self.pad_token_id] * pad_len + ids)
                    padded_mask.append([0] * pad_len + mask)
                else:
                    padded_ids.append(ids + [self.pad_token_id] * pad_len)
                    padded_mask.append(mask + [0] * pad_len)
            encoded = padded_ids
            attention_mask = padded_mask

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(encoded, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        return {"input_ids": encoded, "attention_mask": attention_mask}

    def decode(self, ids, skip_special_tokens: bool = True, **_kwargs) -> str:
        out = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in {
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
                self.task_seq_sid_token_id,
            }:
                if skip_special_tokens:
                    continue
                if token_id == self.pad_token_id:
                    out.append(self.pad_token)
                elif token_id == self.bos_token_id:
                    out.append(self.bos_token)
                elif token_id == self.eos_token_id:
                    out.append(self.eos_token)
                else:
                    out.append(self.task_seq_sid_token)
                continue
            token = self.id_to_sid_token(token_id)
            if token:
                out.append(token)
        return "".join(out)

    def batch_decode(self, sequences, skip_special_tokens: bool = True, **kwargs) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]


class MiniOneRecCompactSFTJsonlDataset(Dataset):
    # 方法说明：compact 模式 SFT 数据集，只支持 seq_sid；不依赖自然语言 HF 词表。
    def __init__(self, jsonl_path: str, tokenizer: MiniOneRecCompactTokenizer, max_len: int = 2048):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = tokenizer
        # 超参数说明：cutoff_len/max_len 是训练样本 token 最大长度，超过后保留右侧最近历史和 target。
        self.max_len = int(max_len)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        record = self.records[idx]
        prompt_ids = self.tokenizer.prompt_ids(record)
        completion_ids = self.tokenizer.completion_ids(record, add_eos=True)
        # prompt_ids: list[int] = [BOS, TASK_SEQ_SID] + flatten(history_item_sids)。
        # completion_ids: list[int] = target_sid_ids + [EOS]。
        input_ids = prompt_ids + completion_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + completion_ids
        # input_ids/attention_mask/labels 均为 list[int]，形状 [seq_len]；prompt 部分 labels=-100 不计 loss。
        return {
            "input_ids": input_ids[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }


class MiniOneRecCompactEvalDataset(Dataset):
    # 方法说明：compact 模式评估数据集，只返回 prompt 和目标 item/SID，生成后再映射回 item_id。
    def __init__(self, jsonl_path: str, tokenizer: MiniOneRecCompactTokenizer, max_len: int = 2560):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = tokenizer
        self.max_len = int(max_len)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        input_ids = self.tokenizer.prompt_ids(record)[-self.max_len:]
        # input_ids/attention_mask 为 list[int]，形状 [prompt_len]；label 是标量 target_item_id。
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "label": int(record["target_item_id"]),
            "target_sid": record["target_sid"],
        }


def compact_lm_collate(features: list[dict[str, list[int]]], pad_token_id: int = 0) -> dict[str, Any]:
    # 方法说明：compact 模式左 padding；输出 input_ids/attention_mask/labels 形状 [batch_size, max_seq_len]。
    import torch

    max_len = max(len(feature["input_ids"]) for feature in features)
    input_ids = []
    attention_mask = []
    labels = []
    for feature in features:
        pad_len = max_len - len(feature["input_ids"])
        input_ids.append([pad_token_id] * pad_len + feature["input_ids"])
        attention_mask.append([0] * pad_len + feature["attention_mask"])
        labels.append([-100] * pad_len + feature["labels"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class TokenizerAdapter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        # 返回 list[int]；先清理 HF tokenizer 自动边界 token，再按调用方要求补 BOS/EOS。
        ids = self.tokenizer.encode(text)
        while ids and self.bos_id is not None and ids[0] == self.bos_id:
            ids = ids[1:]
        while ids and self.eos_id is not None and ids[-1] == self.eos_id:
            ids = ids[:-1]
        if bos and self.bos_id is not None:
            ids = [self.bos_id] + ids
        if eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids


def read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class MiniOneRecSFTJsonlDataset(Dataset):
    # 方法说明：HF tokenizer 模式的 SFT 数据集，支持 seq_sid/item_title_sid/fusion_seq_title 多任务 JSONL。
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 2048):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = TokenizerAdapter(tokenizer)
        # 超参数说明：cutoff_len/max_len 控制 prompt+completion 的最大 token 长度。
        self.max_len = int(max_len)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        record = self.records[idx]
        prompt = format_record_prompt(record)
        completion = record["completion"]

        prompt_ids = self.tokenizer.encode(prompt, bos=True, eos=False)
        completion_ids = self.tokenizer.encode(completion, bos=False, eos=True)
        # prompt_ids/completion_ids 均为 HF tokenizer 的 token id 列表；
        # prompt_ids 可能包含 instruction、自然语言 title、历史 SID 等混合 token。
        input_ids = prompt_ids + completion_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
        # input_ids/attention_mask/labels 均为 list[int]，形状 [seq_len]；labels 仅监督 completion 部分。

        return {
            "input_ids": input_ids[-self.max_len:],
            "attention_mask": attention_mask[-self.max_len:],
            "labels": labels[-self.max_len:],
        }


class MiniOneRecRLDataset(Dataset):
    # 方法说明：RL/GRPO 数据集，返回 prompt、target 和 reward 函数需要的历史 item 信息。
    def __init__(self, jsonl_path: str):
        self.records = read_jsonl(jsonl_path)
        self.prompt2history: dict[str, str] = {}
        self.history2target: dict[str, str] = {}
        # 设计取舍：RL 沿用 SFT/评估的完整 instruction prompt，以减少阶段间分布偏移；
        # 开源 MiniOneRec 的 RL prompt 不含此前缀，严格复现时需单独切换。
        for record in self.records:
            self.prompt2history[format_record_prompt(record)] = record["history_key"]
            self.history2target[record["history_key"]] = record["completion"]
        # prompt2history/history2target 是 reward 函数的反查索引：
        # ReReTrainer 只直接拿到 prompt/completion 文本时，也能通过 prompt -> history_key -> target completion 找回监督目标。

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        return {
            # history_item_ids: list[int]，用于 collaborative/semantic reward；target_item_id 是标量 int。
            # prompt/target_completion 是字符串；task 用于区分 seq_sid/title_sid/seq_title_sid 等 RL 任务来源。
            "prompt": format_record_prompt(record),
            "completion": record["completion"],
            "task": str(record.get("task", "")),
            "history_item_ids": [int(item_id) for item_id in record.get("history_item_ids", [])],
            "history_key": record["history_key"],
            "target_completion": record["completion"],
            "target_sid": record.get("target_sid", ""),
            "target_item_id": int(record.get("target_item_id", 0)),
        }


class MiniOneRecEvalDataset(Dataset):
    # 方法说明：HF tokenizer 模式评估数据集，输入为完整 instruction prompt，目标为 target_item_id/target_sid。
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 2560):
        self.records = read_jsonl(jsonl_path)
        self.tokenizer = TokenizerAdapter(tokenizer)
        self.max_len = int(max_len)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        input_ids = self.tokenizer.encode(format_record_prompt(record), bos=True, eos=False)
        input_ids = input_ids[-self.max_len:]
        # input_ids/attention_mask 为 list[int]，形状 [prompt_len]；生成 completion 后解析成 SID。
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "label": int(record["target_item_id"]),
            "target_sid": record["target_sid"],
        }
