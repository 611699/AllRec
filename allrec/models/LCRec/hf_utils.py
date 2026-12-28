"""Hugging Face source resolution kept local to the LCRec adapter."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from allrec.utils import config_for_log, validate_experiment_name


def secure_run_file_name(config: dict, suffix: str = "") -> str:
    """Mirror AllRec naming while excluding API credentials from names/hashes."""
    stable_config = config_for_log(config)
    stable_config = {
        key: value
        for key, value in stable_config.items()
        if not ("api" in key.lower() and "key" in key.lower())
    }
    config_text = "".join(
        str(value) for _, value in sorted(stable_config.items(), key=lambda item: item[0])
    )
    digest = hashlib.md5(config_text.encode("utf-8")).hexdigest()[:6]
    safe_arguments = []
    skip_next = False
    for argument in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        normalized = argument.lstrip("-")
        if normalized == "deepseek_api_key":
            skip_next = True
            continue
        if normalized.startswith("deepseek_api_key="):
            continue
        safe_arguments.append(argument)
    command_line = "-".join(safe_arguments).replace("/", "|").replace("--", "")
    return validate_experiment_name(f"{config['run_id']}-{command_line}-{digest}{suffix}")


def checkpoint_suffix(config: dict) -> str:
    return f"-sid{int(config['n_codebook'])}_k{int(config['codebook_size'])}"


def resolve_hf_source(source: str, config: dict) -> str:
    """Resolve Qwen from the configured endpoint, independent of shell mirrors."""
    source_path = Path(source)
    if source_path.exists():
        return str(source_path)
    endpoint = str(config.get("huggingface_endpoint") or "").strip() or None
    return snapshot_download(
        repo_id=source,
        endpoint=endpoint,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.model",
            "*.txt",
            "*.tiktoken",
            "tokenizer*",
            "merges.txt",
            "vocab.json",
        ],
    )
