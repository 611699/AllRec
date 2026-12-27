"""Train CARD-local SASRec_allitem_InfoNCE and export features to parameter directories.

Run with ``python -m allrec.models.CARD.prepare_collaborative --category=Toys_and_Games``.
This deliberately does not import an arbitrary existing collaborative JSON: its
source must be the best-checkpoint export produced by this training invocation.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml
from .cache_paths import collaborative_path, default_collaborative_config


SOURCE_MODEL = "SASRec_allitem_InfoNCE"
AMAZON_DATASETS = {"AmazonReviews2014"}


def parse_overrides(arguments):
    """Parse AllRec-style --key=value overrides without evaluating Python code."""
    overrides = {}
    for argument in arguments:
        if not argument.startswith("--") or "=" not in argument:
            raise ValueError(f"Expected --key=value, got {argument!r}.")
        name, raw = argument[2:].split("=", 1)
        if not name or name in {"model", "accelerator", "device", "use_ddp"}:
            raise ValueError(f"Unsupported collaborative preparation override: {name!r}.")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = None if raw.strip() == "None" else yaml.safe_load(raw)
        overrides[name] = value
    return overrides


def export_collaborative(dataset, config, checkpoint_path, path=None):
    """Publish this run's best item table without using a shared JSON file."""
    import torch

    accelerator = config.get("accelerator")
    if accelerator is not None and not accelerator.is_main_process:
        return None
    if config.get("model") != SOURCE_MODEL:
        raise ValueError("CARD requires its SASRec_allitem_InfoNCE checkpoint.")
    if not os.path.isfile(checkpoint_path):
        raise ValueError("The source best checkpoint is missing.")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    embeddings = state["item_embs.weight"].detach().float().numpy()
    del state
    ids = [str(item) for item in dataset.id_mapping["id2item"]]
    if not ids or ids[0] != "[PAD]" or len(set(ids)) != len(ids):
        raise ValueError("Expected a unique AllRec item mapping with [PAD] at index zero.")
    if any(dataset.item2id[item] != index for index, item in enumerate(ids)):
        raise ValueError("item2id and id2item do not agree.")
    if embeddings.shape != (len(ids), int(config["n_embd"])):
        raise ValueError("SASRec embeddings do not match the PAD-inclusive AllRec mapping.")
    if not np.isfinite(embeddings).all():
        raise ValueError("SASRec embeddings contain non-finite values.")
    target = Path(path) if path is not None else collaborative_path(dataset, config)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".sasrec-", suffix=".npz", delete=False) as handle:
            temporary_path = handle.name
            np.savez_compressed(handle, embeddings=embeddings[1:],
                                item_ids=np.asarray(ids[1:], dtype=np.str_),
                                source_model=np.asarray(SOURCE_MODEL))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            os.unlink(temporary_path)
    return target


def _run_and_export(pipeline, output=None):
    """Keep DDP alive until all ranks know whether main-process publication worked."""
    try:
        results = pipeline.run()
        publication_error = None
        status = [None]
        if pipeline.accelerator.is_main_process:
            try:
                if results["best_epoch"] < 1:
                    raise RuntimeError("SASRec training did not produce a best checkpoint.")
                destination = export_collaborative(
                    pipeline.raw_dataset, pipeline.config, pipeline.trainer.saved_model_ckpt, output
                )
                print(f"CARD collaborative features saved to {destination}")
            except Exception as error:
                publication_error = error
                status[0] = f"{type(error).__name__}: {error}"
        import torch.distributed as distributed
        if distributed.is_available() and distributed.is_initialized():
            distributed.broadcast_object_list(status, src=0)
        if status[0] is not None:
            if publication_error is not None:
                raise publication_error
            raise RuntimeError(f"CARD collaborative publication failed on rank zero: {status[0]}")
        pipeline.accelerator.wait_for_everyone()
        return results
    finally:
        # Includes training/export failures. main() additionally guards cleanup of
        # a remaining process group if the inherited cleanup itself raises.
        pipeline.trainer.finish_card_export()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="AmazonReviews2014", choices=sorted(AMAZON_DATASETS))
    parser.add_argument("--category", default="Toys_and_Games")
    parser.add_argument("--output", default=None, help="Optional NPZ path; by default use CARD/collaborative/<SASRec parameters>/embeddings.npz.")
    args, additional = parser.parse_known_args(argv)
    from allrec.utils import expand_root_dirs

    config = default_collaborative_config(args.dataset)
    config.update(parse_overrides(additional))
    expand_root_dirs(config)
    config.update(model=SOURCE_MODEL, dataset=args.dataset, category=args.category)
    if int(config["epochs"]) < 1 or not 1 <= int(config["eval_interval"]) <= int(config["epochs"]):
        raise ValueError("Need at least one training epoch and a validation within the training run.")

    from .sasrec.pipeline import SASRec_allitem_InfoNCE_Pipeline

    pipeline = SASRec_allitem_InfoNCE_Pipeline(config)
    try:
        _run_and_export(pipeline, args.output)
    finally:
        import torch
        import swanlab
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if swanlab.get_run() is not None and pipeline.accelerator.is_main_process:
            swanlab.finish()


if __name__ == "__main__":
    main()
