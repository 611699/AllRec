from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from collections import OrderedDict
from logging import getLogger
from typing import Any

from tqdm import tqdm

from allrec.efficiency import finish_ranking, generate, start_ranking
from allrec.models.OneRecThink.data import (
    OneRecThinkEvalDataset,
    extract_sid,
    extract_thinking,
    sid_prompt_with_thinking,
)


def _model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _resolve_eval_dtype(config: dict):
    # 方法说明：评估加载 checkpoint 时使用的 torch dtype；CPU 环境自动退回 float32。
    import torch

    raw = str(config.get("torch_dtype", "fp16")).lower()
    if raw == "auto":
        return "auto"
    if raw in {"bf16", "bfloat16"}:
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if raw in {"fp16", "float16"}:
        return torch.float16 if torch.cuda.is_available() else torch.float32
    return torch.float32


def _encode_no_edge_special(tokenizer, text: str) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    return ids


def _thinking_eos_token_ids(tokenizer):
    # 方法说明：thinking 阶段遇到 tokenizer EOS 或 <|sid_begin|> 就提前停止，防止把 SID 混入 thinking 文本。
    # 这里的停止条件只用于第一段“生成思考文本”：
    # 如果模型已经开始输出 <|sid_begin|>，说明它从自然语言 reasoning 切到最终答案了，继续采样会污染 thinking。
    eos_ids = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    raw_ids = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|sid_begin|>"))
    for raw_token_id in raw_ids:
        if raw_token_id is None:
            continue
        token_ids = raw_token_id if isinstance(raw_token_id, (list, tuple, set)) else [raw_token_id]
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id < 0 or token_id == unk_id or token_id in eos_ids:
                continue
            eos_ids.append(token_id)
    if not eos_ids:
        return None
    return eos_ids[0] if len(eos_ids) == 1 else eos_ids


def _hash_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _get_hash(values) -> str:
    return "-".join(str(x) for x in values)


def _build_sid_trie(item_id_to_sid: dict[str, str], tokenizer) -> dict[str, list[int]]:
    # 方法说明：把所有合法 SID 编成前缀 trie；key 是已生成 token 前缀，value 是下一步允许 token id。
    # 例如某个 SID 编码为 [10, 20, 30, eos]，则 trie 会包含：
    # "" -> [10]、"10" -> [20]、"10-20" -> [30]、"10-20-30" -> [eos]。
    # generate 每一步会根据当前 completion 前缀查表，从而禁止生成不在 item 集合中的 SID。
    trie: dict[str, set[int]] = {}
    eos_id = tokenizer.eos_token_id
    for sid in item_id_to_sid.values():
        ids = _encode_no_edge_special(tokenizer, sid)
        if eos_id is not None:
            ids.append(int(eos_id))
        # ids 是一个合法 item SID 的 token id 序列；把 eos 也纳入 trie，
        # 是为了让 beam search 在完整 SID 后能合法结束，而不是继续生成额外 token。
        for idx, token_id in enumerate(ids):
            prefix = _get_hash(ids[:idx])
            trie.setdefault(prefix, set()).add(int(token_id))
    return {key: sorted(value) for key, value in trie.items()}


def _build_or_load_sid_trie(
    item_id_to_sid_path: str,
    item_id_to_sid: dict[str, str],
    tokenizer,
    cache_dir: str,
    logger=None,
) -> dict[str, list[int]]:
    # 方法说明：按 item_id_to_sid 文件 hash 与 tokenizer 信息缓存约束解码 trie。
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.md5(
        json.dumps(
            {
                "schema": "onerecthink_sid_trie_v1",
                "item_id_to_sid": _hash_file(item_id_to_sid_path),
                "tokenizer_len": len(tokenizer),
                "tokenizer_class": type(tokenizer).__name__,
                "sid_begin_id": tokenizer.convert_tokens_to_ids("<|sid_begin|>"),
                "sid_end_id": tokenizer.convert_tokens_to_ids("<|sid_end|>"),
                "eos_token_id": tokenizer.eos_token_id,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"sid_trie_{cache_key}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                trie = {str(k): [int(x) for x in v] for k, v in json.load(f).items()}
            if logger is not None:
                logger.info(f"[OneRecThink] Loaded prefix cache: {cache_path}, prefixes={len(trie)}")
            return trie
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            if logger is not None:
                logger.warning(f"[OneRecThink] Rebuilding invalid prefix cache: {cache_path}")

    trie = _build_sid_trie(item_id_to_sid, tokenizer)
    temp_path = f"{cache_path}.tmp.{os.getpid()}"
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(trie, f, indent=2, ensure_ascii=False)
        os.replace(temp_path, cache_path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    if logger is not None:
        logger.info(f"[OneRecThink] Built prefix cache: {cache_path}, prefixes={len(trie)}")
    return trie


def _load_sid_trie_for_generation(config: dict, bundle, item_id_to_sid: dict[str, str], tokenizer, accelerator=None):
    # 超参数说明：use_constrained_decoding=True 时，生成阶段只能走合法 SID 前缀，非法分支会被禁止。
    if not bool(config.get("use_constrained_decoding", True)):
        return None
    cache_dir = os.path.join(bundle.sid_dir, "prefix_cache")
    logger = getLogger() if accelerator is None or accelerator.is_main_process else None
    if accelerator is None:
        return _build_or_load_sid_trie(bundle.item_id_to_sid_path, item_id_to_sid, tokenizer, cache_dir, logger=logger)
    with accelerator.main_process_first():
        return _build_or_load_sid_trie(bundle.item_id_to_sid_path, item_id_to_sid, tokenizer, cache_dir, logger=logger)


@contextmanager
def temporary_model_use_cache(model, use_cache: bool):
    model_config = getattr(model, "config", None)
    if model_config is None or not hasattr(model_config, "use_cache"):
        yield
        return
    original_use_cache = model_config.use_cache
    model_config.use_cache = bool(use_cache)
    try:
        yield
    finally:
        model_config.use_cache = original_use_cache


def build_eval_dataloader(
    config: dict,
    bundle,
    tokenizer,
    split: str = "test",
    mode: str = "direct",
    data_kind: str = "rec",
):
    # 方法说明：根据 data_kind 选择 rec/RA 的 val/test JSONL，并返回 list-collate 的 dataloader。
    from torch.utils.data import DataLoader

    if data_kind == "ra":
        jsonl_path = bundle.ra_test_jsonl if split == "test" else bundle.ra_val_jsonl
    elif data_kind == "rec":
        jsonl_path = bundle.rec_test_jsonl if split == "test" else bundle.rec_val_jsonl
    else:
        raise ValueError("OneRecThink eval data_kind must be one of: rec, ra")
    dataset = OneRecThinkEvalDataset(
        jsonl_path,
        tokenizer,
        max_len=int(config.get("eval_cutoff_len", 4096)),
        mode=mode,
    )
    if len(dataset) == 0:
        raise ValueError(f"OneRecThink {split} eval cache is empty: {jsonl_path}")
    return DataLoader(
        dataset,
        # 超参数说明：eval_batch_size 是一次送入 generate 的 prompt 数。
        batch_size=int(config.get("eval_batch_size", 8)),
        shuffle=False,
        collate_fn=lambda x: x,
        num_workers=int(config.get("data_loader_num_workers", 0)),
        pin_memory=bool(config.get("pin_memory", True)),
    )


def _pad_eval_batch(batch: list[dict[str, Any]], tokenizer, device):
    # 方法说明：评测使用左 padding，保证不同长度 prompt 的最后一个非 pad token 对齐到序列右端。
    # 输出 input_ids/attention_mask 形状 [batch_size, prompt_length]，labels 形状 [batch_size, 1]。
    import torch

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    attention_mask = []
    labels = []
    descriptions = []
    targets = []
    # descriptions/targets 保持 Python list[str]，因为它们不是模型输入张量；
    # cot 评估会用 descriptions 重新拼接 sid_prompt，用 targets 辅助日志/检查。
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append([tokenizer.pad_token_id] * pad_len + item["input_ids"])
        attention_mask.append([0] * pad_len + item["attention_mask"])
        labels.append([int(item["label"])])
        # labels 每个元素包一层 list，最终形成 [B, 1]，符合 AllRec Evaluator 的标签形状要求。
        descriptions.append(str(item["description"]))
        targets.append(str(item["target_sid"]))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "prompt_length": max_len,
        "descriptions": descriptions,
        "target_sids": targets,
    }


def _prefix_allowed_fn(trie: dict[str, list[int]], tokenizer, prompt_length: int):
    # 方法说明：HuggingFace generate 调用的约束函数，只根据 prompt 之后的 completion 前缀查 trie。
    # prefix_allowed_tokens_fn 会在 beam search 每一步被调用；返回值就是“下一步允许的 token id 集合”。
    # 因为 prompt 本身不属于 SID，所以必须从 sentence[prompt_length:] 截出已经生成的 completion 前缀。
    eos_id = tokenizer.eos_token_id

    def allowed(_batch_id, sentence):
        prefix = _get_hash(int(x) for x in sentence[prompt_length:].tolist())
        # sentence 是当前 beam 的完整 token 序列；sentence[prompt_length:] 才是已经生成的 SID completion。
        values = trie.get(prefix)
        if values:
            return values
        return [int(eos_id)] if eos_id is not None else []

    return allowed


def _decode_ranked_item_ids(
    texts: list[str],
    scores: list[float],
    sid_to_item_id: dict[str, int],
    k: int,
) -> tuple[list[int], list[int]]:
    # 方法说明：把 beam 文本解析成 item_id，并按序列分数降序去重得到 top-k 推荐。
    # 返回两个列表：
    # - out: 长度固定为 k，非法/不足位置用 0 补齐，传给 Evaluator。
    # - full_item_ids: 长度等于 beam 数，用于统计 invalid_count/invalid_rate。
    pairs = []
    full_item_ids = []
    for text, score in zip(texts, scores):
        sid = extract_sid(text)
        item_id = int(sid_to_item_id.get(sid, 0))
        # item_id=0 表示生成结果不是任何合法 SID；Evaluator 不会把它当成真实 item 命中。
        full_item_ids.append(item_id)
        pairs.append((item_id, float(score)))
    pairs.sort(key=lambda x: x[1], reverse=True)
    # pairs 排序后仍可能包含重复 item_id，因为不同 beam 可能生成同一个 SID；
    # out 会去重，full_item_ids 不去重，用于统计 beam 层面的非法生成。
    out = []
    seen = set()
    for item_id, _score in pairs:
        if item_id in seen:
            continue
        seen.add(item_id)
        out.append(item_id)
        if len(out) >= k:
            break
    while len(out) < k:
        out.append(0)
    return out, full_item_ids


def evaluate_direct(
    config: dict,
    bundle,
    model,
    tokenizer,
    split: str = "test",
    accelerator=None,
    dataloader=None,
    data_kind: str = "rec",
    parent=None,
) -> OrderedDict:
    # 方法说明：direct 评估一次性生成 SID beam，映射为 item_id 后计算 AllRec 推荐指标。
    # 关键张量流：
    # 1. raw_batch 是 list[dict]，长度 eval_batch_size。
    # 2. _pad_eval_batch 后 input_ids 为 [B, P]，P 是 batch 内最大 prompt 长度。
    # 3. generate 使用 num_return_sequences=num_beams，输出 sequences 为 [B*num_beams, P+C]。
    # 4. 去掉前 P 个 prompt token 后得到 completions [B*num_beams, C]。
    # 5. 每连续 num_beams 条属于同一个样本，解码成 SID 后按 beam score 排序、去重，形成 preds [B, maxk]。
    import torch
    from allrec.evaluator import Evaluator

    with open(bundle.item_id_to_sid_path, "r", encoding="utf-8") as f:
        item_id_to_sid = {str(k): str(v) for k, v in json.load(f).items()}
    with open(bundle.sid_to_item_id_path, "r", encoding="utf-8") as f:
        sid_to_item_id = {str(k): int(v) for k, v in json.load(f).items()}
    # item_id_to_sid: dict[str, str]，用于构建约束 trie；
    # sid_to_item_id: dict[str, int]，用于把生成文本中的 SID 反查为推荐 item_id。

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if dataloader is None:
        dataloader = build_eval_dataloader(config, bundle, tokenizer, split=split, mode="direct", data_kind=data_kind)

    model = accelerator.unwrap_model(model) if accelerator is not None else model
    model.eval()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None:
        model.config.eos_token_id = tokenizer.eos_token_id

    trie = _load_sid_trie_for_generation(config, bundle, item_id_to_sid, tokenizer, accelerator=accelerator)
    evaluator = Evaluator(config, tokenizer)
    k = evaluator.maxk
    num_beams = max(k, int(config.get("eval_num_beams", k)))
    # 超参数说明：eval_num_beams 至少覆盖 evaluator.maxk；eval_max_new_tokens 控制生成 SID 的最大 token 数。
    generation_use_cache = bool(config.get("generation_use_cache", True))
    preds_all = []
    full_preds_all = []
    labels_all = []
    # preds_all: list[LongTensor[B, maxk]]；full_preds_all: list[LongTensor[B, num_beams]]；
    # labels_all: list[LongTensor[B, 1]]。循环结束后在 dim=0 拼成全量评估张量。
    device = _model_device(model)

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"OneRecThink Direct Eval {split}",
        disable=accelerator is not None and not accelerator.is_main_process,
    )
    efficiency = start_ranking(config, model, split, accelerator, "Direct")
    for raw_batch in progress:
        batch = _pad_eval_batch(raw_batch, tokenizer, device)
        generate_kwargs = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "max_new_tokens": int(config.get("eval_max_new_tokens", 32)),
            "num_beams": num_beams,
            "num_return_sequences": num_beams,
            "return_dict_in_generate": True,
            "output_scores": True,
            "early_stopping": True,
            "do_sample": False,
            "length_penalty": float(config.get("eval_length_penalty", 0.0)),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": generation_use_cache,
        }
        # generate_kwargs 中 output_scores=True 是为了拿 sequences_scores；
        # 后续同一个样本的多个 beam 会按这个分数重新排序，而不是按 generate 返回顺序盲取前 k。
        # do_sample=False + num_beams 表示确定性 beam search；这和推荐评估更匹配，
        # 因为同一个 checkpoint、同一批样本应得到可复现的 top-k 候选。
        if trie is not None:
            generate_kwargs["prefix_allowed_tokens_fn"] = _prefix_allowed_fn(
                trie,
                tokenizer,
                int(batch["prompt_length"]),
            )
        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            output = generate(efficiency, len(raw_batch), model.generate, **generate_kwargs)
        if efficiency:
            efficiency.begin_prediction()
        completions = output.sequences[:, int(batch["prompt_length"]):]
        # completions 形状 [batch_size*num_beams, generated_len]；
        # texts/scores 按每个样本连续 num_beams 条排列。
        texts = tokenizer.batch_decode(completions, skip_special_tokens=False)
        scores = output.sequences_scores.detach().float().cpu().tolist() if output.sequences_scores is not None else [0.0] * len(texts)
        batch_preds = []
        batch_full_preds = []
        # batch_preds 每行是去重后的 top-k item_id；batch_full_preds 保留所有 beam 的 item_id，包含 0 表示非法 SID。
        for row_idx in range(len(raw_batch)):
            start = row_idx * num_beams
            end = start + num_beams
            # 对第 row_idx 个样本，它的 beam 切片是 texts[start:end] / scores[start:end]。
            item_ids, full_item_ids = _decode_ranked_item_ids(texts[start:end], scores[start:end], sid_to_item_id, k)
            batch_preds.append(item_ids)
            batch_full_preds.append(full_item_ids)
        preds = torch.tensor(batch_preds, dtype=torch.long, device=device)
        full_preds = torch.tensor(batch_full_preds, dtype=torch.long, device=device)
        if efficiency:
            efficiency.pause()
        labels = batch["labels"]
        if accelerator is not None:
            preds, labels, full_preds = accelerator.gather_for_metrics((preds, labels, full_preds))
        preds_all.append(preds)
        full_preds_all.append(full_preds)
        labels_all.append(labels)

    preds = torch.cat(preds_all, dim=0)
    # preds: [num_examples, maxk]，full_preds: [num_examples, num_beams]，labels: [num_examples, 1]。
    full_preds = torch.cat(full_preds_all, dim=0)
    labels = torch.cat(labels_all, dim=0)

    results = evaluator.calculate_metrics(preds, labels)
    output = OrderedDict()
    for metric in config["metrics"]:
        for topk in config["topk"]:
            key = f"{metric}@{topk}"
            output[key] = results[key].detach().mean().item() if key in results else 0.0
    invalid_count = int((full_preds == 0).sum().item())
    generated_count = int(full_preds.numel())
    # invalid_rate 反映约束解码和 tokenizer/SID 映射是否一致；约束开启时通常应接近 0。
    output["invalid_count"] = float(invalid_count)
    output["invalid_rate"] = float(invalid_count / generated_count) if generated_count else 0.0
    if accelerator is not None:
        accelerator.wait_for_everyone()
    finish_ranking(efficiency, parent)
    return output


def evaluate_cot(
    config: dict,
    bundle,
    model,
    tokenizer,
    split: str = "test",
    accelerator=None,
    dataloader=None,
    data_kind: str = "ra",
    parent=None,
) -> OrderedDict:
    # 方法说明：cot 评估分两步：先采样 thinking，再把 thinking 拼回 prompt 约束生成 SID。
    # cot 的展开/聚合关系：
    # - 第一阶段每个样本采样 n_think 条 thinking，输出序列数量是 B*n_think。
    # - 第二阶段每条 thinking 再做 beams_per 个 SID beam，输出数量是 B*n_think*beams_per。
    # - sample_map 记录每个 sid_prompt 来自原 batch 的哪一行，最后把同一原始样本的所有 SID 候选聚合排序。
    # 这样做的目的不是只评估一条 reasoning，而是让多个 reasoning 路径共同贡献候选 SID 排名。
    import torch
    from allrec.evaluator import Evaluator

    with open(bundle.item_id_to_sid_path, "r", encoding="utf-8") as f:
        item_id_to_sid = {str(k): str(v) for k, v in json.load(f).items()}
    with open(bundle.sid_to_item_id_path, "r", encoding="utf-8") as f:
        sid_to_item_id = {str(k): int(v) for k, v in json.load(f).items()}
    # item_id_to_sid/sid_to_item_id 与 direct 评估相同；cot 只是多了 thinking 采样和候选聚合。

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if dataloader is None:
        dataloader = build_eval_dataloader(config, bundle, tokenizer, split=split, mode="think", data_kind=data_kind)
    model = accelerator.unwrap_model(model) if accelerator is not None else model
    model.eval()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None:
        model.config.eos_token_id = tokenizer.eos_token_id

    trie = _load_sid_trie_for_generation(config, bundle, item_id_to_sid, tokenizer, accelerator=accelerator)
    evaluator = Evaluator(config, tokenizer)
    k = evaluator.maxk
    n_think = int(config.get("cot_num_thinking_samples", 4))
    beams_per = int(config.get("cot_num_beams_per_sample", 4))
    # 超参数说明：cot_num_thinking_samples 是每个样本采样 thinking 数；
    # cot_num_beams_per_sample 是每个 thinking 再展开的 SID beam 数。
    generation_use_cache = bool(config.get("generation_use_cache", True))
    device = _model_device(model)
    preds_all = []
    full_preds_all = []
    labels_all = []
    # 每个元素仍按原始 eval batch 维度保存，即 [B, maxk] / [B, n_think*beams_per] / [B, 1]。

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"OneRecThink Chain-of-Thought Eval {split}",
        disable=accelerator is not None and not accelerator.is_main_process,
    )
    efficiency = start_ranking(config, model, split, accelerator, "CoT")
    for raw_batch in progress:
        batch = _pad_eval_batch(raw_batch, tokenizer, device)
        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            think_output = generate(
                efficiency, len(raw_batch), model.generate,
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=int(config.get("cot_think_max_new_tokens", 128)),
                # cot_think_temperature/top_p 控制 thinking 采样多样性，SID 阶段仍使用确定性 beam search。
                num_beams=1,
                num_return_sequences=n_think,
                do_sample=True,
                temperature=float(config.get("cot_think_temperature", 0.8)),
                top_p=float(config.get("cot_think_top_p", 0.95)),
                return_dict_in_generate=True,
                output_scores=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=_thinking_eos_token_ids(tokenizer),
                use_cache=generation_use_cache,
            )
        if efficiency:
            efficiency.begin_prediction()
        think_texts = tokenizer.batch_decode(think_output.sequences, skip_special_tokens=False)
        # think_texts 是完整序列解码文本，包含原 prompt；extract_thinking 会只截取 <think> 内部生成部分。
        # 第一阶段不直接计算推荐指标，因为 thinking 不是 item；
        # 它只作为第二阶段 SID 生成的额外上下文，相当于为同一个用户历史采样多条推理路径。
        sid_prompts = []
        sample_map = []
        # sid_prompts: list[str]，长度 B*n_think；sample_map[prompt_idx] 记录这个 prompt 对应 raw_batch 的行号。
        for row_idx, description in enumerate(batch["descriptions"]):
            for j in range(n_think):
                text_idx = row_idx * n_think + j
                thinking = extract_thinking(think_texts[text_idx])
                # thinking 是单条采样路径的中间推理文本；它可能为空，也可能包含自然语言类别偏好。
                sid_prompts.append(sid_prompt_with_thinking(description, thinking))
                sample_map.append(row_idx)

        enc = tokenizer(
            sid_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(config.get("eval_cutoff_len", 4096)),
            add_special_tokens=True,
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        prompt_length = int(enc["input_ids"].shape[1])
        # enc["input_ids"]: [batch_size*n_think, prompt_length]；prompt_length 用于切分新生成的 SID token。
        generate_kwargs = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc.get("attention_mask"),
            "max_new_tokens": int(config.get("cot_sid_max_new_tokens", 32)),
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
        # 第二阶段重新回到约束 beam search：即使 thinking 是采样得到的，
        # 最终 SID 仍被限制在 item_id_to_sid 中，避免自然语言输出或不存在的 SID 进入推荐列表。
        if trie is not None:
            generate_kwargs["prefix_allowed_tokens_fn"] = _prefix_allowed_fn(trie, tokenizer, prompt_length)
        if efficiency:
            efficiency.pause()
        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            sid_output = generate(efficiency, 0, model.generate, **generate_kwargs)
        if efficiency:
            efficiency.begin_prediction()
        completions = sid_output.sequences[:, prompt_length:]
        # texts/scores 形状对应 [batch_size*n_think*beams_per]，再通过 sample_map 聚合回原始样本。
        texts = tokenizer.batch_decode(completions, skip_special_tokens=False)
        scores = sid_output.sequences_scores.detach().float().cpu().tolist() if sid_output.sequences_scores is not None else [0.0] * len(texts)

        grouped_texts = [[] for _ in range(len(raw_batch))]
        grouped_scores = [[] for _ in range(len(raw_batch))]
        # grouped_texts[row_idx] 聚合同一个样本的 n_think*beams_per 个 SID 文本候选。
        for prompt_idx, row_idx in enumerate(sample_map):
            start = prompt_idx * beams_per
            end = start + beams_per
            # prompt_idx 对应一条 sid_prompt；它产生 beams_per 条 SID beam，全部归入原始 row_idx 样本。
            grouped_texts[row_idx].extend(texts[start:end])
            grouped_scores[row_idx].extend(scores[start:end])

        batch_preds = []
        batch_full_preds = []
        for row_idx in range(len(raw_batch)):
            item_ids, full_item_ids = _decode_ranked_item_ids(grouped_texts[row_idx], grouped_scores[row_idx], sid_to_item_id, k)
            batch_preds.append(item_ids)
            batch_full_preds.append(full_item_ids)
        preds = torch.tensor(batch_preds, dtype=torch.long, device=device)
        full_preds = torch.tensor(batch_full_preds, dtype=torch.long, device=device)
        if efficiency:
            efficiency.pause()
        labels = batch["labels"]
        if accelerator is not None:
            preds, labels, full_preds = accelerator.gather_for_metrics((preds, labels, full_preds))
        preds_all.append(preds)
        full_preds_all.append(full_preds)
        labels_all.append(labels)

    preds = torch.cat(preds_all, dim=0)
    # preds/full_preds/labels 与 direct 评估保持同样结构，方便复用 Evaluator。
    full_preds = torch.cat(full_preds_all, dim=0)
    labels = torch.cat(labels_all, dim=0)

    results = evaluator.calculate_metrics(preds, labels)
    output = OrderedDict()
    for metric in config["metrics"]:
        for topk in config["topk"]:
            key = f"{metric}@{topk}"
            output[key] = results[key].detach().mean().item() if key in results else 0.0
    invalid_count = int((full_preds == 0).sum().item())
    generated_count = int(full_preds.numel())
    # cot 的 invalid_rate 按所有 thinking/beam 候选统计，不是按最终 top-k 统计。
    output["invalid_count"] = float(invalid_count)
    output["invalid_rate"] = float(invalid_count / generated_count) if generated_count else 0.0
    if accelerator is not None:
        accelerator.wait_for_everyone()
    finish_ranking(efficiency, parent)
    return output


def evaluate_checkpoint(
    config: dict,
    bundle,
    checkpoint_dir: str,
    split: str = "test",
    mode: str = "direct",
    accelerator=None,
    data_kind: str = "rec",
) -> OrderedDict:
    # 方法说明：从 HuggingFace checkpoint 目录加载模型/tokenizer，并按 direct 或 cot 模式评估。
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=bool(config.get("trust_remote_code", True)))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = _resolve_eval_dtype(config)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        torch_dtype=dtype,
        trust_remote_code=bool(config.get("trust_remote_code", True)),
    )
    if accelerator is not None:
        dataloader = build_eval_dataloader(
            config,
            bundle,
            tokenizer,
            split=split,
            mode="direct" if mode == "direct" else "think",
            data_kind=data_kind,
        )
        model, dataloader = accelerator.prepare(model, dataloader)
        if mode == "direct":
            return evaluate_direct(
                config,
                bundle,
                model,
                tokenizer,
                split=split,
                accelerator=accelerator,
                dataloader=dataloader,
                data_kind=data_kind,
            )
        return evaluate_cot(
            config,
            bundle,
            model,
            tokenizer,
            split=split,
            accelerator=accelerator,
            dataloader=dataloader,
            data_kind=data_kind,
        )

    if torch.cuda.is_available():
        model = model.to("cuda")
    if mode == "direct":
        return evaluate_direct(config, bundle, model, tokenizer, split=split, accelerator=None, data_kind=data_kind)
    return evaluate_cot(config, bundle, model, tokenizer, split=split, accelerator=None, data_kind=data_kind)
