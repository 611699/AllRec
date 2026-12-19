# 本文件负责 MiniOneRec 的自动测试评估:
# HF 模型生成 SID 后映射回 AllRec item_id，再复用 AllRec Evaluator 计算 recall/ndcg。
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict

from tqdm import tqdm

from allrec.efficiency import finish_ranking, generate, start_ranking
from allrec.models.MiniOneRec.data import (
    MiniOneRecCompactEvalDataset,
    MiniOneRecCompactTokenizer,
    MiniOneRecEvalDataset,
    compact_scratch_enabled,
)
from allrec.models.MiniOneRec.sid_utils import clean_generated_sid, temporary_model_use_cache


def _hash_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _get_hash(values) -> str:
    return "-".join(str(x) for x in values)


def _encode_without_edge_special_tokens(tokenizer, text: str) -> list[int]:
    ids = list(tokenizer.encode(text))
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    while ids and bos_id is not None and ids[0] == bos_id:
        ids = ids[1:]
    while ids and eos_id is not None and ids[-1] == eos_id:
        ids = ids[:-1]
    return ids


def _completion_token_ids(tokenizer, text: str) -> list[int]:
    ids = _encode_without_edge_special_tokens(tokenizer, text)
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    return ids


def _response_prefix_len(tokenizer) -> int:
    return len(_encode_without_edge_special_tokens(tokenizer, "### Response:\n"))


def _build_or_load_completion_trie(info_file: str, tokenizer, cache_dir: str) -> dict[str, list[int]]:
    # 方法说明：从 info.txt 中所有合法 SID 构造 completion trie，限制下一 token 只能延续合法 SID。
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = hashlib.md5(
        json.dumps(
            {
                "schema": "completion_trie_v2",
                "info": _hash_file(info_file),
                "tokenizer_len": len(tokenizer),
                "tokenizer_class": type(tokenizer).__name__,
                "level_offsets": getattr(tokenizer, "level_offsets", None),
                "level_code_offsets": getattr(tokenizer, "level_code_offsets", None),
                "response_prefix_len": _response_prefix_len(tokenizer),
                "eos_token_id": tokenizer.eos_token_id,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    cache_path = os.path.join(cache_dir, f"completion_trie_{cache_key}.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return {k: [int(x) for x in v] for k, v in json.load(f).items()}

    with open(info_file, "r", encoding="utf-8") as f:
        semantic_ids = [line.split("\t")[0].strip() + "\n" for line in f if line.strip()]
    # semantic_ids: list[str]，每个元素是一个合法 completion 文本，末尾加换行以匹配训练 completion 格式。

    cache: dict[str, set[int]] = {}
    for semantic_id in semantic_ids:
        ids = _completion_token_ids(tokenizer, semantic_id)
        # ids: list[int]，是该 SID completion 的 token 序列，末尾通常包含 eos_token_id。
        for i in range(0, len(ids)):
            key = _get_hash(ids[:i])
            cache.setdefault(key, set()).add(int(ids[i]))
    serializable = {k: sorted(v) for k, v in cache.items()}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    return serializable


def _decode_to_item_id(text: str, sid_to_item_id: dict[str, int]) -> int:
    value = clean_generated_sid(text)
    if value in sid_to_item_id:
        return int(sid_to_item_id[value])
    return 0


def _model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def build_eval_dataloader(config: dict, bundle, tokenizer, split: str = "test"):
    # 方法说明：根据 scratch_vocab_mode 选择 compact/HF 评估数据集。
    from torch.utils.data import DataLoader

    jsonl_path = bundle.test_jsonl if split == "test" else bundle.val_jsonl
    dataset_cls = MiniOneRecCompactEvalDataset if compact_scratch_enabled(config) else MiniOneRecEvalDataset
    dataset = dataset_cls(jsonl_path, tokenizer, max_len=int(config.get("eval_cutoff_len", 2560)))
    if len(dataset) == 0:
        raise ValueError(f"MiniOneRec {split} prompt cache is empty; cannot evaluate.")
    return DataLoader(
        dataset,
        # 超参数说明：eval_batch_size 是一次 generate 的 prompt 数。
        batch_size=int(config.get("eval_batch_size", 8)),
        shuffle=False,
        collate_fn=lambda x: x,
        num_workers=int(config.get("data_loader_num_workers", 0)),
        pin_memory=bool(config.get("pin_memory", True)),
    )


def evaluate_model(
    config: dict,
    bundle,
    model,
    tokenizer,
    split: str = "test",
    accelerator=None,
    base_model_for_prefix: str | None = None,
    dataloader=None,
    parent=None,
) -> OrderedDict:
    # 方法说明：生成 beam SID，映射为 item_id，再用 AllRec Evaluator 计算 recall/ndcg。
    try:
        import torch
        from transformers import GenerationConfig, LogitsProcessorList
        from allrec.evaluator import Evaluator
        from allrec.models.MiniOneRec.logit_processor import ConstrainedLogitsProcessor
    except ImportError as exc:
        raise ImportError("MiniOneRec evaluation requires torch and transformers.") from exc

    with open(bundle.sid_to_item_id_path, "r", encoding="utf-8") as f:
        sid_to_item_id = {k: int(v) for k, v in json.load(f).items()}

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if dataloader is None:
        dataloader = build_eval_dataloader(config, bundle, tokenizer, split=split)

    model = accelerator.unwrap_model(model) if accelerator is not None else model
    model.eval()
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.eos_token_id is None:
        model.config.eos_token_id = tokenizer.eos_token_id

    use_constraints = bool(config.get("use_constrained_decoding", True))
    # 超参数说明：use_constrained_decoding=True 时启用 prefix trie，保证生成结果落在已知 SID 空间内。
    completion_trie = None
    if use_constraints:
        if accelerator is None:
            completion_trie = _build_or_load_completion_trie(
                bundle.info_path,
                tokenizer,
                os.path.join(bundle.cache_root, "prefix_cache"),
            )
        else:
            with accelerator.main_process_first():
                completion_trie = _build_or_load_completion_trie(
                    bundle.info_path,
                    tokenizer,
                    os.path.join(bundle.cache_root, "prefix_cache"),
                )

    evaluator = Evaluator(config, tokenizer)
    preds_all = []
    full_preds_all = []
    labels_all = []
    # preds_all: list[LongTensor[B, maxk]]，用于正式指标；
    # full_preds_all: list[LongTensor[B, num_beams]]，保留所有 beam 以统计 invalid_rate；
    # labels_all: list[LongTensor[B, 1]]，每行是 target_item_id。
    progress = tqdm(
        dataloader,
        desc=f"MiniOneRec Eval {split}",
        total=len(dataloader),
        disable=accelerator is not None and not accelerator.is_main_process,
    )
    device = _model_device(model)
    efficiency = start_ranking(config, model, split, accelerator)
    for batch in progress:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        # input_ids/attention_mask/labels 先以 Python list 形式收集，随后转为 GPU LongTensor。
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append([tokenizer.pad_token_id] * pad_len + item["input_ids"])
            attention_mask.append([0] * pad_len + item["attention_mask"])
            labels.append([int(item["label"])])
        input_ids_t = torch.tensor(input_ids, device=device)
        attention_mask_t = torch.tensor(attention_mask, device=device)
        # input_ids_t/attention_mask_t 形状 [batch_size, prompt_len]；labels 形状 [batch_size, 1]。

        num_beams = max(evaluator.maxk, int(config.get("eval_num_beams", evaluator.maxk)))
        generation_use_cache = bool(config.get("generation_use_cache", True))
        # 超参数说明：eval_num_beams 至少覆盖最大 topk；eval_max_new_tokens 控制 SID completion 最大长度。
        generation_config = GenerationConfig(
            num_beams=num_beams,
            num_return_sequences=num_beams,
            max_new_tokens=int(config.get("eval_max_new_tokens", 128)),
            length_penalty=float(config.get("eval_length_penalty", 0.0)),
            do_sample=False,
            top_k=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=generation_use_cache,
        )

        logits_processor = None
        if use_constraints and completion_trie is not None:
            def allowed(_batch_id, ids):
                return completion_trie.get(_get_hash(ids), [])
            # ids 是当前 beam 的 completion token id 前缀；返回空列表时 ConstrainedLogitsProcessor 会强制 EOS。

            logits_processor = LogitsProcessorList([
                ConstrainedLogitsProcessor(
                    prefix_allowed_tokens_fn=allowed,
                    num_beams=num_beams,
                    base_model=base_model_for_prefix or "",
                    eos_token_id=tokenizer.eos_token_id,
                    prompt_length=max_len,
                )
            ])

        with torch.no_grad(), temporary_model_use_cache(model, generation_use_cache):
            generated = generate(
                efficiency, len(batch), model.generate,
                input_ids_t,
                attention_mask=attention_mask_t,
                generation_config=generation_config,
                logits_processor=logits_processor,
            )
        if efficiency:
            efficiency.begin_prediction()
        completions = generated[:, max_len:]
        # completions 形状 [batch_size*num_beams, generated_len]；
        # item_ids reshape 后为 [batch_size, num_beams]，前 evaluator.maxk 列用于指标。
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        item_ids = [_decode_to_item_id(text, sid_to_item_id) for text in texts]
        # item_ids 是长度 B*num_beams 的扁平列表；非法或未命中的 SID 会被记为 0。
        item_ids = torch.tensor(item_ids, dtype=torch.long, device=device).view(len(batch), num_beams)
        if efficiency:
            efficiency.pause()
        labels = torch.tensor(labels, dtype=torch.long, device=device)
        if accelerator is not None:
            item_ids, labels = accelerator.gather_for_metrics((item_ids, labels))
        full_preds_all.append(item_ids)
        preds_all.append(item_ids[:, :evaluator.maxk])
        labels_all.append(labels)

    preds = torch.cat(preds_all, dim=0)
    full_preds = torch.cat(full_preds_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    results = evaluator.calculate_metrics(preds, labels)

    output = OrderedDict()
    for metric in config["metrics"]:
        for k in config["topk"]:
            key = f"{metric}@{k}"
            output[key] = results[key].detach().mean().item() if key in results else 0.0
    invalid_count = int((full_preds == 0).sum().item())
    generated_count = int(full_preds.numel())
    output["invalid_count"] = float(invalid_count)
    output["invalid_rate"] = float(invalid_count / generated_count) if generated_count else 0.0
    if accelerator is not None:
        accelerator.wait_for_everyone()
    finish_ranking(efficiency, parent)
    return output


def evaluate_checkpoint(config: dict, bundle, checkpoint_dir: str, split: str = "test", accelerator=None) -> OrderedDict:
    # 方法说明：从 HuggingFace checkpoint 加载模型；compact 模式额外加载本地紧凑 tokenizer 文件。
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("MiniOneRec evaluation requires torch and transformers.") from exc

    if compact_scratch_enabled(config):
        tokenizer = MiniOneRecCompactTokenizer.from_pretrained(checkpoint_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    if accelerator is None:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        dataloader = None
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        dataloader = build_eval_dataloader(config, bundle, tokenizer, split=split)
        model, dataloader = accelerator.prepare(model, dataloader)
    return evaluate_model(
        config,
        bundle,
        model,
        tokenizer,
        split=split,
        accelerator=accelerator,
        base_model_for_prefix=checkpoint_dir,
        dataloader=dataloader,
    )
