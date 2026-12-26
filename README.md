<p align="center">
  <img src="./allrec-logo.png" alt="AllRec" width="280">
</p>

<p align="center"><strong>从经典序列推荐到生成式推荐</strong></p>

<table width="100%">
  <tr>
    <td colspan="4" align="center">
      <h1>序列推荐与生成式推荐实验框架</h1>
      <p><img src="./models.svg" alt="53" align="middle"> 个经典模型实现 &nbsp;│&nbsp; <img src="./datasets.svg" alt="6" align="middle"> 套常见数据集适配 &nbsp;│&nbsp; <strong>统一实验流水线</strong></p>
    </td>
  </tr>
  <tr>
    <td align="center" width="25%">
      <h3>🧩 模块化设计</h3>
      <p>公共组件共享，模型独立实现</p>
    </td>
    <td align="center" width="25%">
      <h3>⚡ 科研复现</h3>
      <p>基线对比与消融实验</p>
    </td>
    <td align="center" width="25%">
      <h3>🎯 搜广推实习</h3>
      <p>从模型复现到项目实战</p>
    </td>
    <td align="center" width="25%">
      <h3>🤖 AI Agent</h3>
      <p>按统一规范接入新模型</p>
    </td>
  </tr>
  <tr>
    <td colspan="4" align="center"><strong>少一点重复造轮子，多一点创新与实践。</strong></td>
  </tr>
</table>

<p align="center">如果我们的工作对你有帮助，欢迎给 AllRec 点个 <a href="https://github.com/611699/AllRec">⭐ Star</a>！</p>

<p align="center">
  <a href="#一键安装-conda-环境">环境配置</a> &nbsp; · &nbsp;
  <a href="#训练与评估模型">训练与评估</a> &nbsp; · &nbsp;
  <a href="README_EN.md">English</a> · <strong>中文</strong>
</p>

## 一键安装 Conda 环境

```bash
conda env create -f env.yml
conda activate AllRec
python -m pip check
```

如果本机已经存在旧的 `AllRec` 环境，并且希望干净重装：

```bash
conda env remove -n AllRec
conda env create -f env.yml
conda activate AllRec
python -m pip check
```

## 训练与评估模型

两个示例均使用 `AmazonReviews2014` 的 `Toys_and_Games` 类目。

### SASRec_plus（单卡）

```bash
# 可选模型：SASRec_plus, TIGER, RPG, TMGRec, HSTU
# 可选数据集：AmazonReviews2014, AmazonReviews2018, AmazonReviews2023, MicroLens, MovieLens, Yelp
# 类目示例：Toys_and_Games, Beauty, Sports_and_Outdoors, MicroLens-50k, MicroLens-100k, MicroLens-1M, ML-1M, Yelp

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

### TIGER（单卡，启用 SwanLab）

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

## 数据集与缓存

默认缓存根目录为 `cache/`，可通过 `--cache_dir` 修改。下例中花括号表示可选目录，每次运行只使用其中一个。

```text
cache/
├── AmazonReviews2014/<category>/processed/
├── AmazonReviews2018/<category>/{core5,user_min5,full}/processed/
├── AmazonReviews2023/<category>/{core5,full}/processed/
├── MicroLens/MicroLens-100k/pair_csv_min5/processed/
├── MovieLens/ML-1M/min_rating_5/processed/
└── Yelp/Yelp/processed/
```

- 同一类目下的原始文件共享 `raw/`。按物品 ID 重命名的图片放在对应 `processed/` 同级的 `raw/images/`。
- AmazonReviews2018 的 `--filter_option` 取值 `user_and_item_with_5core`、`only_user_with_5core`、`not_filter` 分别对应 `core5`、`user_min5`、`full`。AmazonReviews2023 由 `--5_core_filter` 选择 `core5` 或 `full`。
- MicroLens 按 `--pair` 和 `--min_user_interactions` 隔离缓存。纯 ID 模型只需交互文件。MovieLens 按 `--min_rating` 隔离缓存。

公共文本和图片向量保存在 `processed/`。需要协同向量时，先用相同的数据集、类目和过滤参数运行 `SASRec_plus`，加上 `--save_item_collaborative_embs=True`，生成 `processed/SASRec_plus_item_collaborative_embs.json`。替换同维度向量后，请重建依赖它的语义 ID 和量化权重。

模型专用缓存位于 `processed/<model>/`。RPG 和 RPG_lowGPU 共用 `processed/RPG/` 下的 OPQ 语义 ID。BERT4Rec 按掩码参数、窗口和随机种子隔离样本缓存。旧路径不会自动迁移。

### 模型与数据集限制

- AmazonReviews2023、MovieLens 和 Yelp 不提供图片。MACRec、MMGRec、MMPGR、MQL4GRec、MMSR、SGP4SR 固定使用文本和图片，仅支持 `modality=multimodal`。
- S3Rec 和 LCRec 仅支持 AmazonReviews2014。OneRecThink 支持 AmazonReviews2014 和 AmazonReviews2018。GenPlugin 需要有效标题，暂不支持 Yelp。
- MiniOneRec 暂不支持 MicroLens，标题任务和 RL 奖励所需的额外模态尚未适配。

## 开源许可

AllRec 原创代码采用 [Apache License 2.0](LICENSE)。第三方材料沿用各自的许可，部分仅限非商业用途。署名及许可范围见 [NOTICE](NOTICE)。
