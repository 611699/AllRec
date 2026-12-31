<p align="center">
  <img src="./allrec-logo.png" alt="AllRec" width="280">
</p>

<p align="center"><strong>From Classical Sequential Recommendation to Generative Recommendation</strong></p>

<table width="100%">
  <tr>
    <td colspan="4" align="center">
      <h1>Sequential and Generative Recommendation Framework</h1>
      <p><img src="./models.svg" alt="62" align="middle"> classic models implemented &nbsp;│&nbsp; <img src="./datasets.svg" alt="6" align="middle"> popular datasets supported &nbsp;│&nbsp; <strong>Unified experiment pipeline</strong></p>
    </td>
  </tr>
  <tr>
    <td align="center" width="25%">
      <h3>🧩 Modular design</h3>
      <p>Shared components, independent model implementations</p>
    </td>
    <td align="center" width="25%">
      <h3>⚡ Reproducibility</h3>
      <p>Baseline comparisons and ablations</p>
    </td>
    <td align="center" width="25%">
      <h3>🎯 Internship prep</h3>
      <p>From papers to hands-on projects</p>
    </td>
    <td align="center" width="25%">
      <h3>🤖 AI agents</h3>
      <p>Add models through a shared interface</p>
    </td>
  </tr>
  <tr>
    <td colspan="4" align="center"><strong>Spend less time rebuilding and more time experimenting.</strong></td>
  </tr>
</table>

<p align="center">If you find our work helpful, please give AllRec a <a href="https://github.com/611699/AllRec">⭐ Star</a> on GitHub!</p>

<p align="center">
  <a href="#one-click-conda-environment-setup">Environment</a> &nbsp; · &nbsp;
  <a href="#train-and-evaluate-models">Train &amp; Evaluate</a> &nbsp; · &nbsp;
  <strong>English</strong> · <a href="README.md">中文</a>
</p>

## One-Click Conda Environment Setup

```bash
conda env create -f env.yml
conda activate AllRec
python -m pip check
```

If an old `AllRec` environment already exists and you want a clean reinstall:

```bash
conda env remove -n AllRec
conda env create -f env.yml
conda activate AllRec
python -m pip check
```

## Train and Evaluate Models

Both examples use the `Toys_and_Games` category from `AmazonReviews2014`.

### SASRec_plus (1 GPU)

```bash
# model options: SASRec_plus, TIGER, RPG, TMGRec, HSTU, FLASH, ReSOT, BLOGER, PRISM, FAVE, TADA, FLAME, PLB, RKRec
# dataset options: AmazonReviews2014, AmazonReviews2018, AmazonReviews2023, MicroLens, MovieLens, Yelp
# category examples: Toys_and_Games, Beauty, Sports_and_Outdoors, MicroLens-50k, MicroLens-100k, MicroLens-1M, ML-1M, Yelp

CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes=1 \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=SASRec_plus \
  --dataset=AmazonReviews2014 \
  --category=Toys_and_Games
```

To run [BLOGER](https://github.com/Ten-Mao/BLOGER), replace `--model=SASRec_plus` with `--model=BLOGER` above. AllRec uses the TIGER variant, pretrains the RQ-VAE on shared text embeddings on the first run, and selects the joint checkpoint by item-level validation NDCG@10.

- `--model=PLB` runs the T5 variant of [PLB](https://github.com/yuyq18/PLB). It prefixes text-based SIDs with group tokens based on training frequency, updates prefix weights during validation, and saves the checkpoint with the lowest validation loss.
- `--model=RKRec` runs [RKRec](https://github.com/TBI805/RKRec) using only item IDs. It learns short- and long-term preferences with a rational kernel mixer and contrastive losses. By default, it selects the checkpoint with the highest validation NDCG@10.
- `--model=PRISM` runs [PRISM](https://github.com/DengzhaoFang/PRISM). The first run encodes item attributes and category tags separately, trains LightGCN, generates three-level semantic IDs, resolves collisions with Sinkhorn, and trains the MoE recommender. Later runs reuse cached features and IDs.

### TIGER (1 GPU with SwanLab enabled)

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes=1 \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=TIGER \
  --dataset=AmazonReviews2014 \
  --category=Toys_and_Games \
  --n_codebook=3 \
  --codebook_size=256 \
  --lr=0.0003 \
  --epochs=150 \
  --use_swanlab=True
```

## Directory layout and cache conventions

| Purpose | Default path | Root option |
|---|---|---|
| Training logs | `log/<model>/<dataset>/<category>/<experiment>.log` | `--log_dir` |
| Single-stage checkpoints | `ckpt/<model>/<experiment>.pth` | `--ckpt_dir` |
| Multi-stage checkpoints | `ckpt/<model>/<experiment>/<stage>/` | `--ckpt_dir` |
| Data cache | `cache/<dataset>/<category>/[variant]/processed/` | `--cache_dir` |

`<experiment>` identifies a run. Multi-stage models store weights in stage directories such as `pretrain/`, `finetune/`, `sft/`, and `rl/` under the same experiment.

FAVE, FLAME, S3Rec, AdaRetrieval, ReAd and RaSeRec automatically start the second stage after pretraining. Local logs cover both stages. When enabled, SwanLab tracks training and validation metrics for the second stage only.

### Datasets and caches

Runs on the same dataset and category share source files. Datasets with multiple filtering or preprocessing options use a `[variant]` directory. Otherwise, `processed/` sits directly under the category.

```text
cache/<dataset>/<category>/
├── raw/                         # Source data
└── [variant]/                   # Optional preprocessing variant
    └── processed/
        ├── tokenized_datasets/  # Shared samples with matching formats
        └── <model>/             # Model-specific data
```

- **Shared caches** under `processed/` include item mappings, text and image embeddings, and semantic IDs with matching encoding rules. Models can share sequence samples only when windowing, padding, and label definitions agree.
- **Model-specific caches** under `processed/<model>/` include custom samples, quantizers, and indexes.
- **Configuration isolation** uses filenames or subdirectories to distinguish key settings such as feature extractors, codebook counts and sizes, and collision tokens. Switching configurations preserves previous caches for reuse after validation.

### Model and dataset constraints

- AmazonReviews2023, MovieLens, and Yelp lack images. MACRec, MMGRec, MMPGR, MQL4GRec, MMSR, ReSOT, and SGP4SR require both text and images and accept only `modality=multimodal`.
- PRISM supports only AmazonReviews2014. Beauty, Toys_and_Games, Sports_and_Outdoors, and CDs_and_Vinyl use their upstream loss weights automatically. For other categories, specify `--prism_weight_profile=beauty` or `--prism_weight_profile=sports`.
- CARD, S3Rec, and LCRec support only AmazonReviews2014. OneRecThink supports AmazonReviews2014 and AmazonReviews2018. GenPlugin requires usable titles and excludes Yelp.
- HSTU supports AmazonReviews2014 and MovieLens (ML-1M). HM4SR, MGSR, and DMMD4SR support only AmazonReviews2014.
- CoCoRec requires item categories and excludes MicroLens. MiniOneRec excludes MicroLens and Yelp, including Yelp runs with only `seq_sid` enabled.

## License

AllRec's original code is licensed under the [Apache License 2.0](LICENSE).
Third-party material remains subject to its own terms, which may restrict commercial use.
See [NOTICE](NOTICE) for attribution and upstream licenses.
