<p align="center">
  <img src="./allrec-logo.png" alt="AllRec" width="280">
</p>

<p align="center"><strong>From Classical Sequential Recommendation to Generative Recommendation</strong></p>

<table width="100%">
  <tr>
    <td colspan="4" align="center">
      <h1>Sequential and Generative Recommendation Framework</h1>
      <p><img src="./models.svg" alt="53" align="middle"> classic models implemented &nbsp;│&nbsp; <img src="./datasets.svg" alt="6" align="middle"> popular datasets supported &nbsp;│&nbsp; <strong>Unified experiment pipeline</strong></p>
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
# model options: SASRec_plus, TIGER, RPG, TMGRec, HSTU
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

## Datasets and caches

Use `--cache_dir` to change the default root. Braces show alternative directory names. Each run uses one variant.

```text
cache/
├── AmazonReviews2014/<category>/processed/
├── AmazonReviews2018/<category>/{core5,user_min5,full}/processed/
├── AmazonReviews2023/<category>/{core5,full}/processed/
├── MicroLens/MicroLens-100k/pair_csv_min5/processed/
├── MovieLens/ML-1M/min_rating_5/processed/
└── Yelp/Yelp/processed/
```

- Variants share source files in the category’s `raw/` directory. Images renamed by item ID live in `raw/images/` beside the corresponding `processed/` directory.
- For AmazonReviews2018, `--filter_option` values `user_and_item_with_5core`, `only_user_with_5core`, and `not_filter` map to `core5`, `user_min5`, and `full`, respectively. AmazonReviews2023 uses `--5_core_filter` to select `core5` or `full`.
- MicroLens separates caches by `--pair` and `--min_user_interactions`. ID-only models need just the interactions file. MovieLens separates caches by `--min_rating`.

Shared text and image embeddings live in `processed/`. To generate `processed/SASRec_plus_item_collaborative_embs.json`, run `SASRec_plus` with `--save_item_collaborative_embs=True` and the same dataset, category, and filters. Rebuild dependent semantic IDs and quantizer weights after replacing embeddings of the same shape.

Model-specific caches live under `processed/<model>/`. RPG and RPG_lowGPU share OPQ semantic IDs in `processed/RPG/`. BERT4Rec separates cached samples by masking settings, window settings, and seed. Old paths are not migrated automatically.

### Model and dataset constraints

- AmazonReviews2023, MovieLens, and Yelp lack images. MACRec, MMGRec, MQL4GRec, MMSR, and SGP4SR require both text and images. MMPGR also requires both, even for single-modality semantic IDs.
- S3Rec and LCRec support only AmazonReviews2014. OneRecThink supports AmazonReviews2014 and AmazonReviews2018. GenPlugin requires usable titles and excludes Yelp.
- MiniOneRec does not support MicroLens. Its title tasks and RL rewards may require additional text or image resources.

## License

AllRec's original code is licensed under the [Apache License 2.0](LICENSE).
Third-party material remains subject to its own terms, which may restrict commercial use.
See [NOTICE](NOTICE) for attribution and upstream licenses.
