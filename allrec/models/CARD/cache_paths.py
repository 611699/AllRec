"""Readable parameter-based CARD paths. No content digests or opaque cache IDs."""
from pathlib import Path
from urllib.parse import quote

import yaml


def path_value(value):
    if value is None:
        return "none"
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (tuple, list)):
        return "-".join(path_value(element) for element in value) or "none"
    # Reversible escaping preserves model names/paths without conflating '/' and '-'.
    return quote(str(value), safe="._-+@")


def _group(config, fields):
    return "_".join(f"{label}{path_value(config[key])}" for label, key in fields)


def default_collaborative_config(dataset_name="AmazonReviews2014"):
    """SASRec architecture defaults plus public AllRec training defaults.

    This is the standalone preparation baseline. The automatic CARD workflow
    layers shared runtime settings and its private source lr/mode on top.
    """
    root = Path(__file__).resolve().parents[2]
    with (Path(__file__).resolve().parent / "sasrec" / "config.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for path in (root / "common.yaml", root / "datasets" / dataset_name / "config.yaml"):
        with path.open() as handle:
            config.update(yaml.safe_load(handle) or {})
    # Match the framework's numeric normalization, including YAML values 1e-6.
    from allrec.utils import convert_config_dict
    return convert_config_dict(config)


def collaborative_parameters(config):
    values = default_collaborative_config(config.get("dataset", "AmazonReviews2014"))
    values.update(config)
    groups = [
        [("seed", "rand_seed"), ("split-", "split"), ("mode-", "tokenizer_datasets_mode"), ("len", "max_item_seq_len")],
        [("dim", "n_embd"), ("heads", "n_head"), ("inner", "n_inner"), ("temp", "temperature")],
        [("resdrop", "resid_pdrop"), ("embdrop", "embd_pdrop"), ("attndrop", "attn_pdrop"), ("eps", "layer_norm_epsilon"), ("init", "initializer_range")],
        [("lr", "lr"), ("wd", "weight_decay"), ("bs", "train_batch_size"), ("epochs", "epochs"), ("warm", "warmup_rate"), ("clip", "max_grad_norm")],
        [("eval", "eval_interval"), ("pat", "patience"), ("metric-", "val_metric"), ("repro", "reproducibility")],
    ]
    return Path("SASRec_allitem_InfoNCE", *(_group(values, fields) for fields in groups))


def card_collaborative_config(config):
    """SASRec defaults + shared public settings + CARD's explicit source settings."""
    dataset_name = config.get("dataset", "AmazonReviews2014")
    values = default_collaborative_config(dataset_name)
    root = Path(__file__).resolve().parents[2]
    for path in (root / "common.yaml", root / "datasets" / dataset_name / "config.yaml"):
        with path.open() as handle:
            public_keys = yaml.safe_load(handle) or {}
        values.update({key: config[key] for key in public_keys if key in config})
    if "log_transition_group_metrics" in config:
        values["log_transition_group_metrics"] = config["log_transition_group_metrics"]
    values.update(model="SASRec_allitem_InfoNCE", dataset=dataset_name,
                  lr=config.get("card_collaborative_lr", 0.003),
                  tokenizer_datasets_mode=config.get("card_collaborative_tokenizer_datasets_mode", "compression"))
    return values


def card_collaborative_path(dataset, config):
    explicit = config.get("card_collaborative_path")
    return Path(explicit) if explicit else collaborative_path(dataset, card_collaborative_config(config))


def collaborative_path(dataset, config=None):
    config = default_collaborative_config() if config is None else config
    return Path(dataset.cache_dir) / "processed" / "CARD" / "collaborative" / collaborative_parameters(config) / "embeddings.npz"


def collaborative_name(dataset, path):
    """Keep the source's visible parameter directories in downstream paths."""
    path = Path(path).resolve()
    base = (Path(dataset.cache_dir) / "processed" / "CARD" / "collaborative").resolve()
    try:
        return path.relative_to(base).with_suffix("")
    except ValueError:
        return Path("external", *(path_value(part) for part in path.parts[1:]))


def feature_name(config, source_name):
    return Path(source_name) / ("encoder-" + path_value(config["image_feature_extractor"])) / _group(config, [
        ("size", "card_image_size"), ("neighbors", "card_neighbor_count"),
        ("candidates", "card_neighbor_candidates"), ("encodebs", "card_feature_batch_size"),
    ])


def quantizer_directory(feature_directory, config):
    groups = [
        [("type-", "card_nvq_nonlinearity"), ("books", "card_codebook_sizes"), ("dim", "card_rq_dim")],
        [("mlp", "card_rq_layers"), ("drop", "card_rq_dropout"), ("bn", "card_rq_batch_norm"), ("loss-", "card_rq_loss_type")],
        [("beta", "card_rq_beta"), ("quant", "card_rq_quant_loss_weight"), ("nvq", "card_nvq_loss_weight")],
        [("kmeans", "card_rq_kmeans_init"), ("iter", "card_rq_kmeans_iters"), ("sk", "card_rq_sk_epsilons"), ("skiter", "card_rq_sk_iters")],
        [("seed", "rand_seed"), ("lr", "card_rq_lr"), ("wd", "card_rq_weight_decay"), ("bs", "card_rq_batch_size"), ("epochs", "card_rq_epochs")],
        [("warm", "card_rq_warmup_epochs"), ("eval", "card_rq_eval_interval"), ("exportbs", "card_rq_export_batch_size"), ("collision", "card_rq_collision_rounds")],
    ]
    return Path(feature_directory) / "NU_RQ_VAE" / Path(*(_group(config, fields) for fields in groups))
