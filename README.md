<p align="center">
  <img src="./allrec-logo.png" alt="AllRec" width="280">
</p>

<p align="center"><strong>从经典序列推荐到生成式推荐</strong></p>

<table width="100%">
  <tr>
    <td colspan="4" align="center">
      <h1>序列推荐与生成式推荐实验框架</h1>
      <p><img src="./models.svg" alt="62" align="middle"> 个经典模型实现 &nbsp;│&nbsp; <img src="./datasets.svg" alt="6" align="middle"> 套常见数据集适配 &nbsp;│&nbsp; <strong>统一实验流水线</strong></p>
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
# 可选模型：SASRec_plus, TIGER, RPG, TMGRec, HSTU, FLASH, ReSOT, BLOGER, PRISM, FAVE, TADA, FLAME, PLB, RKRec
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

将上例中的 `--model=SASRec_plus` 改为 `--model=BLOGER` 即可运行 [BLOGER](https://github.com/Ten-Mao/BLOGER) 的 TIGER 版本。首次运行时使用公共文本向量预训练 RQ-VAE，随后按验证集物品级 NDCG@10 选择最佳联合检查点。

- `--model=PLB` 运行 [PLB](https://github.com/yuyq18/PLB) 的 T5 版本。模型按训练集频次为文本 SID 添加分组标记，验证时更新前缀权重，保留验证损失最低的检查点。
- `--model=RKRec` 运行 [RKRec](https://github.com/TBI805/RKRec)。模型仅使用物品 ID，通过有理核混合器和对比损失学习长短期偏好，默认按验证集 NDCG@10 选优。
- `--model=PRISM` 运行 [PRISM](https://github.com/DengzhaoFang/PRISM)。首次运行会分别编码商品正文和类别，训练 LightGCN，生成三层语义 ID 并用 Sinkhorn 消解冲突，再训练 MoE 融合推荐器。后续运行自动复用预处理缓存。详见 [PRISM 使用说明](USAGE.md#prism)。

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

## 目录与缓存规范

| 用途 | 默认路径 | 根目录参数 |
|---|---|---|
| 训练日志 | `log/<model>/<dataset>/<category>/<experiment>.log` | `--log_dir` |
| 单阶段检查点 | `ckpt/<model>/<experiment>.pth` | `--ckpt_dir` |
| 多阶段检查点 | `ckpt/<model>/<experiment>/<stage>/` | `--ckpt_dir` |
| 数据缓存 | `cache/<dataset>/<category>/[variant]/processed/` | `--cache_dir` |

`<experiment>` 表示一次实验的名称。多阶段模型在同一实验目录下按阶段保存权重，常见阶段有 `pretrain/`、`finetune/`、`sft/` 和 `rl/`。

FAVE、FLAME、S3Rec、AdaRetrieval、ReAd 和 RaSeRec 在预训练后自动进入第二阶段。本地日志保留两个阶段的记录，启用 SwanLab 后仅上传第二阶段的训练和验证指标。

### 数据集与缓存

同一数据集和类目共享原始文件。需要区分过滤条件或预处理方案时，增加一层 `[variant]` 目录，否则 `processed/` 直接位于类目目录下。

```text
cache/<dataset>/<category>/
├── raw/                         # 原始数据
└── [variant]/                   # 可选的预处理方案
    └── processed/
        ├── tokenized_datasets/  # 样本格式一致时共享
        └── <model>/             # 模型专用数据
```

- **公共缓存**放在 `processed/` 下，包括物品映射、文本和图片向量，以及编码规则一致的语义 ID。序列样本只有在窗口、填充方式和标签定义一致时才能共享。
- **模型专用缓存**放在 `processed/<model>/` 下，包括专用样本、量化器和索引等。
- **配置隔离**通过文件名或子目录区分关键参数，例如特征提取器、码本数量和大小、消歧 Token。切换配置时保留原缓存，切回后可复用校验通过的结果。

### 模型与数据集限制

- AmazonReviews2023、MovieLens 和 Yelp 不提供图片。MACRec、MMGRec、MMPGR、MQL4GRec、MMSR、ReSOT、SGP4SR 固定使用文本和图片，仅支持 `modality=multimodal`。
- PRISM 仅支持 AmazonReviews2014。Beauty、Toys_and_Games、Sports_and_Outdoors、CDs_and_Vinyl 自动匹配官方损失权重。其他类目需指定 `--prism_weight_profile=beauty` 或 `--prism_weight_profile=sports`。
- CARD、S3Rec 和 LCRec 仅支持 AmazonReviews2014。OneRecThink 支持 AmazonReviews2014 和 AmazonReviews2018。GenPlugin 需要有效标题，暂不支持 Yelp。
- HSTU 支持 AmazonReviews2014 和 MovieLens（ML-1M）。HM4SR、MGSR、DMMD4SR 仅支持 AmazonReviews2014。
- CoCoRec 需要物品类别，暂不支持 MicroLens。MiniOneRec 暂不支持 MicroLens 和 Yelp，即使只启用 `seq_sid` 也不支持 Yelp。

## 开源许可

AllRec 原创代码采用 [Apache License 2.0](LICENSE)。第三方材料沿用各自的许可，部分仅限非商业用途。署名及许可范围见 [NOTICE](NOTICE)。
