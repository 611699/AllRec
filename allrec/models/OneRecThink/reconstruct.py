from __future__ import annotations

import json
import os
from typing import Any

from tqdm import tqdm

from allrec.models.OneRecThink.data import (
    extract_sid,
    extract_thinking,
    read_jsonl,
    sid_prompt_with_thinking,
    think_prompt,
    write_jsonl,
)
from allrec.models.OneRecThink.eval import (
    _build_or_load_sid_trie,
    _prefix_allowed_fn,
    _thinking_eos_token_ids,
    temporary_model_use_cache,
)


def _resolve_generation_dtype(config: dict):
    # 方法说明：RA 重构阶段加载模型的 dtype；无 CUDA 时退回 float32。
    import torch

    raw = str(config.get("torch_dtype", "fp16")).lower()
    if raw == "auto":
        return "auto"
    if raw in {"bf16", "bfloat16"} and torch.cuda.is_available():
        return torch.bfloat16
    if raw in {"fp16", "float16"} and torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _tokenize_prompts(tokenizer, prompts: list[str], device, max_len: int) -> dict[str, Any]:
    # 方法说明：批量 tokenizer prompt，返回张量 dict；input_ids/attention_mask 形状 [batch_size, max_prompt_len]。
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
    )
    return {key: value.to(device) for key, value in encoded.items()}


def _chunks(values: list[dict], batch_size: int):
    # 方法说明：按 ra_reconstruct_batch_size 分块处理 JSONL 记录，避免一次性生成占满显存。
    for start in range(0, len(values), batch_size):
        yield start, values[start:start + batch_size]


def reconstruct_reasoning_activation_data(
    config: dict,
    bundle,
    checkpoint_dir: str,
    source_jsonl: str,
    output_jsonl: str,
    logger,
) -> dict[str, float]:
    # 方法说明：用当前 RA checkpoint 重新生成 thinking 和候选 SID；
    # 若目标 SID 出现在候选集合中，则保留该样本的 reasoning_enabled=True，否则训练时使用空 thinking。
    # 直观理解：RA 的 thinking 不是越多越好，只有“能把目标 item 带进候选集合”的 reasoning 才继续作为监督信号。
    # reconstruction 就是在每轮 RA 后用当前模型自检：采样若干 thinking，再约束生成 SID；
    # 如果真实 target_sid 没被生成出来，下一轮训练该样本会退化为空 thinking，避免模型学习误导性的推理文本。
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    records = read_jsonl(source_jsonl)
    if not records:
        raise ValueError(f"OneRecThink reasoning reconstruction source is empty: {source_jsonl}")

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_dir,
        trust_remote_code=bool(config.get("trust_remote_code", True)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        torch_dtype=_resolve_generation_dtype(config),
        trust_remote_code=bool(config.get("trust_remote_code", True)),
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "eos_token_id", None) is None:
        model.config.eos_token_id = tokenizer.eos_token_id
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    with open(bundle.item_id_to_sid_path, "r", encoding="utf-8") as f:
        item_id_to_sid = {str(k): str(v) for k, v in json.load(f).items()}
    trie = None
    if bool(config.get("use_constrained_decoding", True)):
        trie = _build_or_load_sid_trie(
            bundle.item_id_to_sid_path,
            item_id_to_sid,
            tokenizer,
            os.path.join(bundle.sid_dir, "prefix_cache"),
            logger=logger,
        )

    batch_size = max(1, int(config.get("ra_reconstruct_batch_size", 1)))
    n_think = max(1, int(config.get("ra_reconstruct_num_thinking_samples", 2)))
    beams_per = max(1, int(config.get("ra_reconstruct_num_beams_per_sample", 5)))
    # 超参数说明：batch_size 控制一次处理多少条 RA 样本；n_think 是每条样本采样 thinking 数；
    # beams_per 是每个 thinking 约束生成 SID 的 beam 数，总候选数约为 n_think*beams_per。
    generation_use_cache = bool(config.get("generation_use_cache", True))
    cutoff_len = int(config.get("eval_cutoff_len", 4096))
    device = _model_device(model)
    reconstructed = []
    hit_count = 0
    generated_count = 0

    if logger is not None:
        logger.info(
            f"[OneRecThink] Reasoning reconstruction start: source={source_jsonl}, "
            f"checkpoint={checkpoint_dir}, records={len(records)}, n_think={n_think}, beams_per={beams_per}"
        )

    progress = tqdm(total=len(records), desc="OneRecThink Reasoning Reconstruction")
    for _start, raw_batch in _chunks(records, batch_size):
        progress.update(len(raw_batch))
        think_prompts = [think_prompt(str(record["description"])) for record in raw_batch]
        think_inputs = _tokenize_prompts(tokenizer, think_prompts, device, cutoff_len)
        # think_inputs["input_ids"]: [batch_size, prompt_len]；think_output.sequences 会展开为 [batch_size*n_think, seq_len]。
        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            think_output = model.generate(
                input_ids=think_inputs["input_ids"],
                attention_mask=think_inputs.get("attention_mask"),
                max_new_tokens=int(config.get("ra_reconstruct_think_max_new_tokens", 100)),
                # ra_reconstruct_think_temperature/top_p 控制重构 thinking 的采样多样性。
                num_beams=1,
                num_return_sequences=n_think,
                do_sample=True,
                temperature=float(config.get("ra_reconstruct_think_temperature", 0.8)),
                top_p=float(config.get("ra_reconstruct_think_top_p", 0.95)),
                return_dict_in_generate=True,
                output_scores=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_thinking_eos_token_ids(tokenizer),
                use_cache=generation_use_cache,
            )
        think_texts = tokenizer.batch_decode(think_output.sequences, skip_special_tokens=False)

        sid_prompts = []
        sample_map = []
        for row_idx, record in enumerate(raw_batch):
            for think_idx in range(n_think):
                text_idx = row_idx * n_think + think_idx
                thinking = extract_thinking(think_texts[text_idx])
                sid_prompts.append(sid_prompt_with_thinking(str(record["description"]), thinking))
                sample_map.append(row_idx)
        # sample_map 保存 “第几条 sid_prompt 来自 batch 中哪条原始样本”。
        # 因为每个样本会展开成 n_think 条 prompt，后面每条 prompt 又展开 beams_per 条 SID，
        # 必须靠 sample_map 把候选 SID 聚合回原始训练样本。

        sid_inputs = _tokenize_prompts(tokenizer, sid_prompts, device, cutoff_len)
        prompt_length = int(sid_inputs["input_ids"].shape[1])
        # sid_inputs["input_ids"]: [batch_size*n_think, prompt_length]；
        # sid_output.sequences 之后按 prompt_length 切出 completion SID。
        generate_kwargs = {
            "input_ids": sid_inputs["input_ids"],
            "attention_mask": sid_inputs.get("attention_mask"),
            "max_new_tokens": int(config.get("ra_reconstruct_sid_max_new_tokens", 8)),
            # ra_reconstruct_sid_max_new_tokens 控制 SID 生成长度上限，beams_per 控制每个 thinking 的候选条数。
            "num_beams": beams_per,
            "num_return_sequences": beams_per,
            "return_dict_in_generate": True,
            "output_scores": True,
            "early_stopping": True,
            "do_sample": False,
            "length_penalty": float(config.get("eval_length_penalty", 0.0)),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": generation_use_cache,
        }
        if trie is not None:
            generate_kwargs["prefix_allowed_tokens_fn"] = _prefix_allowed_fn(trie, tokenizer, prompt_length)
        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            sid_output = model.generate(**generate_kwargs)
        completions = sid_output.sequences[:, prompt_length:]
        sid_texts = tokenizer.batch_decode(completions, skip_special_tokens=False)

        candidate_sids = [set() for _ in raw_batch]
        # candidate_sids[row_idx] 是该原始样本所有 thinking/beam 解码出的 SID 集合。
        for prompt_idx, row_idx in enumerate(sample_map):
            start_idx = prompt_idx * beams_per
            end_idx = start_idx + beams_per
            for text in sid_texts[start_idx:end_idx]:
                sid = extract_sid(text)
                if sid:
                    candidate_sids[row_idx].add(sid)

        for row_idx, record in enumerate(raw_batch):
            target_sid = str(record["target_sid"])
            hit = target_sid in candidate_sids[row_idx]
            new_record = dict(record)
            new_record["reasoning_enabled"] = bool(hit)
            # reasoning_enabled 会被 data.ra_assistant 读取：
            # True 时使用类别模板生成 thinking；False 时 thinking 置空，只保留 target SID 监督。
            new_record["reconstruction_hit"] = bool(hit)
            new_record["reconstruction_candidate_count"] = len(candidate_sids[row_idx])
            if hit:
                hit_count += 1
            generated_count += 1
            reconstructed.append(new_record)

    progress.close()
    write_jsonl(output_jsonl, reconstructed)
    retain_rate = hit_count / generated_count if generated_count else 0.0
    empty_count = generated_count - hit_count
    if logger is not None:
        logger.info(
            f"[OneRecThink] Reasoning reconstruction saved: {output_jsonl}; "
            f"retained_thinking={hit_count}/{generated_count} ({retain_rate:.2%}), "
            f"empty_thinking={empty_count}/{generated_count} ({(1.0 - retain_rate) if generated_count else 0.0:.2%})"
        )

    try:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return {
        "records": float(generated_count),
        "hit_count": float(hit_count),
        "hit_rate": float(retain_rate),
        "retained_thinking_count": float(hit_count),
        "retained_thinking_rate": float(retain_rate),
        "empty_thinking_count": float(empty_count),
        "empty_thinking_rate": float((empty_count / generated_count) if generated_count else 0.0),
    }
