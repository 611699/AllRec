<p align="center">
  <img src="./allrec-logo.png" alt="AllRec" width="280">
</p>

<p align="center"><strong>From Classical Sequential Recommendation to Generative Recommendation</strong></p>

<table width="100%">
  <tr>
    <td colspan="4" align="center">
      <h1>Sequential and Generative Recommendation Framework</h1>
      <p><img src="./models.svg" alt="50" align="middle"> classic models implemented &nbsp;│&nbsp; <img src="./datasets.svg" alt="5" align="middle"> popular datasets supported &nbsp;│&nbsp; <strong>Unified experiment pipeline</strong></p>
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
# dataset options: AmazonReviews2014, AmazonReviews2018, AmazonReviews2023, MicroLens, Yelp
# category examples: Toys_and_Games, Beauty, Sports_and_Outdoors, MicroLens-50k, MicroLens-100k, MicroLens-1M, Yelp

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

## License

AllRec's original code is licensed under the [Apache License 2.0](LICENSE).
Third-party material remains subject to its own terms, which may restrict commercial use.
See [NOTICE](NOTICE) for attribution and upstream licenses.
