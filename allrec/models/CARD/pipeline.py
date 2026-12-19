"""CARD-only cold-start preparation before initializing recommendation DDP.

All launcher ranks take the same filesystem lock, then inspect real artifacts.
Only the first cache miss runs single-process children; no marker/fingerprint or
long-running distributed collective is needed. The shared Pipeline stays intact.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

from allrec.pipeline import Pipeline
from allrec.utils import get_config
from .cache_paths import (card_collaborative_config, card_collaborative_path,
                          collaborative_name, feature_name, quantizer_directory)
from .features import cache_lock


def single_process_environment():
    """Do not let a preprocessing child join the launcher's process group."""
    env = os.environ.copy()
    for key in list(env):
        if key in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                   "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"} \
                or key.startswith(("ACCELERATE_", "TORCHELASTIC_", "OMPI_", "PMI_", "PMIX_", "MV2_")):
            env.pop(key)
    # Preparation always uses the first visible GPU, regardless of which rank
    # acquires the file lock. Parent processes have not initialized CUDA/DDP yet.
    if env.get("CUDA_VISIBLE_DEVICES"):
        env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0]
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_preparation(module, config, **extra):
    ignored = {"model", "device", "accelerator", "use_ddp", "run_local_time"}
    arguments = {key: value for key, value in config.items() if key not in ignored}
    arguments.update(extra)
    command = [sys.executable, "-m", module]
    # argparse consumes these as raw strings, unlike the additional --key=value
    # options which the preparation entry points explicitly JSON-decode.
    for key, value in arguments.items():
        raw = str(value) if key in {"dataset", "category", "output"} else json.dumps(value, ensure_ascii=False)
        command.append(f"--{key}={raw}")
    def terminated(signum, frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, terminated)
    process = None
    try:
        process = subprocess.Popen(command, env=single_process_environment(), start_new_session=True)
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    finally:
        try:
            if process is not None and process.poll() is None:
                # Include any DataLoader workers; do not orphan GPU training
                # when Ctrl-C / the distributed launcher terminates this parent.
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


def prepare_dependencies(config):
    if config["dataset"] != "AmazonReviews2014":
        raise ValueError("CARD currently supports AllRec AmazonReviews2014 only")
    # Mirrors AmazonReviews2014.__init__; no raw data/cache contents are loaded
    # in launcher parents, and no Accelerator has been instantiated yet.
    dataset = SimpleNamespace(cache_dir=Path(config["cache_dir"]) / config["dataset"] / config["category"])
    base = dataset.cache_dir / "processed" / "CARD"
    source = card_collaborative_path(dataset, config)
    if config.get("card_collaborative_path") and not source.is_file():
        raise FileNotFoundError(f"Explicit card_collaborative_path does not exist: {source}")
    feature_directory = base / "features" / feature_name(config, collaborative_name(dataset, source))
    sid_directory = quantizer_directory(feature_directory, config)
    primary = int(os.environ.get("RANK", "0")) == 0
    if primary:
        print("[CARD] Checking stages 1–3; concurrent ranks wait before DDP initialization.", flush=True)
    with cache_lock(base / "preparation"):
        if not source.is_file():
            print("[CARD 1/4] Training SASRec_allitem_InfoNCE and exporting collaborative features", flush=True)
            run_preparation("allrec.models.CARD.prepare_collaborative", card_collaborative_config(config))
            if not source.is_file():
                raise RuntimeError(f"SASRec preparation did not produce {source}")
        elif primary:
            print(f"[CARD 1/4] Reusing collaborative features: {source}", flush=True)
        feature_ready = (feature_directory / "features.npz").is_file()
        sid_ready = (sid_directory / "codes.npz").is_file()
        if not (feature_ready and sid_ready):
            if feature_ready:
                print("[CARD 2/4] Reusing card features; feature extraction skipped", flush=True)
            print("[CARD 2–3/4] Preparing missing card features / NU-RQ-VAE semantic IDs", flush=True)
            run_preparation("allrec.models.CARD.prepare_tokenizer", config,
                            card_collaborative_path=str(source))
            if not (feature_directory / "features.npz").is_file() or not (sid_directory / "codes.npz").is_file():
                raise RuntimeError("CARD preparation finished without the requested features / semantic IDs")
        elif primary:
            print("[CARD 2/4] Reusing card features; feature extraction skipped", flush=True)
            print("[CARD 3/4] Reusing semantic IDs; quantizer training skipped", flush=True)
    # Shared Pipeline/Tokenizer subsequently validates artifact contents and item
    # order; malformed existing artifacts fail explicitly rather than retraining.


class CARD_Pipeline(Pipeline):
    def __init__(self, model_name, dataset_name, category, checkpoint_path=None, config_dict=None):
        config = get_config(model_name, dataset_name, config_dict)
        config.update(model=model_name, dataset=dataset_name, category=category)
        prepare_dependencies(config)
        super().__init__(model_name, dataset_name, category, checkpoint_path, config_dict)

    def run(self):
        message = ("[CARD 4/4] Testing supplied recommendation checkpoint"
                   if self.checkpoint_path is not None
                   else "[CARD 4/4] Recommendation training / validation / test")
        self.log(message)
        if self.accelerator.is_main_process:
            print(message, flush=True)
        return super().run()
