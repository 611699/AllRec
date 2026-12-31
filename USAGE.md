# AllRec 使用指南

[项目结构](#项目结构) · [运行已有模型](#运行已有模型) · [新模型适配流程](#新模型适配流程)

## 项目结构

AllRec 的公共代码放在 `allrec/` 顶层。数据集和模型各自使用独立目录，下面以 [AmazonReviews2014](allrec/datasets/AmazonReviews2014) 和 [SASRec_plus](allrec/models/SASRec_plus) 为例。

```text
AllRec/
├── main.py             # 解析命令行参数，启动对应模型的 Pipeline
├── env.yml             # 创建 Conda 环境所需的依赖
├── nvi.sh              # 查看 GPU 显存占用和运行进程
├── allrec/
│   ├── common.yaml     # 训练参数、评估指标、日志开关和默认路径
│   ├── utils.py        # 合并配置，加载组件，初始化设备和日志
│   ├── dataset.py      # 定义用户与物品 ID 映射，切分训练、验证和测试集
│   ├── tokenizer.py    # 将交互序列转成输入和标签，管理共享样本缓存
│   ├── model.py        # 定义模型基类、损失计算和推荐生成接口
│   ├── trainer.py      # 更新模型参数，执行验证、早停和最佳权重保存
│   ├── evaluator.py    # 对比推荐列表与目标物品，计算 Recall@K 和 NDCG@K
│   ├── efficiency.py   # 统计训练和推理耗时、峰值显存、参数量和 FLOPs
│   ├── pipeline.py     # 组装数据、模型和训练器，串联训练与测试
│   ├── datasets/       # 每个数据集一个目录，名称对应 --dataset
│   │   └── AmazonReviews2014/
│   │       ├── config.yaml   # 数据集配置，如切分方式
│   │       ├── download.py   # 下载评论记录和商品元数据
│   │       └── dataset.py    # 按时间整理用户交互，生成 ID 映射
│   └── models/         # 每个模型一个目录，名称对应 --model
│       ├── item_frequency_analysis.py   # 按目标物品频次分组评估
│       ├── sequence_length_analysis.py  # 按用户历史长度分组评估
│       └── SASRec_plus/
│           ├── config.yaml   # 模型超参数与分组评估开关
│           ├── model.py      # 模型结构、损失和推荐逻辑
│           ├── tokenizer.py  # 将用户交互序列转换为模型输入
│           ├── trainer.py    # 模型专用的训练和评估逻辑
│           ├── pipeline.py   # 安排训练、权重加载和测试
│           └── transition_metric_levels.py  # 控制物品转移分组指标
├── cache/              # 按数据集存放原始数据和预处理结果
├── ckpt/               # 按模型存放验证集上表现最好的权重
└── log/                # 按模型、数据集和类目存放运行日志
```

## 运行已有模型

在项目根目录执行以下命令。首次运行会下载并处理数据，训练结束后自动加载验证集上表现最好的权重进行测试。

```bash
conda env create -f env.yml
conda activate AllRec

python main.py --model=SASRec_plus \
  --dataset=AmazonReviews2014 \
  --category=Toys_and_Games
```

- **切换模型或数据集**　修改 `--model`、`--dataset` 和 `--category`。省略时使用 [main.py](main.py) 中的默认值。
- **只做测试**　在原命令后追加 `--checkpoint=ckpt/SASRec_plus/实际文件名.pth`。

### PRISM

[PRISM](allrec/models/PRISM) 仅支持 AmazonReviews2014。在项目根目录运行一条命令即可完成预处理、训练和评估。

```bash
python main.py --model=PRISM \
  --dataset=AmazonReviews2014 \
  --category=Beauty
```

首次运行使用 `sentence-transformers/sentence-t5-base` 分别编码商品正文与类别标签。LightGCN 的交互图和商品流行度仅由训练集构建，验证集 Recall@20 用于选择协同向量。量化器生成三层语义 ID，每层默认 256 个码字，使用 Sinkhorn 处理冲突。推荐器沿用 TIGER 的滑窗、T5 配置和物品级评估。

| Amazon2014 类目 | 量化损失权重 |
| --- | --- |
| `Beauty`、`Toys_and_Games` | 自动选择 `beauty` |
| `Sports_and_Outdoors`、`CDs_and_Vinyl` | 自动选择 `sports` |
| 其他类目 | 在命令中追加 `--prism_weight_profile=beauty` 或 `--prism_weight_profile=sports` |

特征、协同向量和语义 ID 缓存在当前类目的 `processed/PRISM/` 下。复测检查点时请保留对应缓存，并沿用原类目、随机种子和预训练配置。若原始交互或元数据发生变化，即使商品 ID 顺序相同，也应使用新的缓存目录。

## 新模型适配流程

**一个模型一个目录，模型专属改动都放在该目录内。** 公共配置和默认流程可以直接复用，无需修改 `main.py` 或手动注册模型。

### 1. 创建模型目录

在 `allrec/models/` 下完整复制一个相近的基线目录，将副本命名为新模型名。只修改副本，保留原模型。新模型、消融实验和扩展版本都遵循这一规则。

使用默认 Pipeline 接入模型时，需要以下三个文件。这里以 `allrec/models/SASRec_plus/` 为例。

| 文件 | 存放内容 | 命名示例 |
| --- | --- | --- |
| [model.py](allrec/models/SASRec_plus/model.py) | 模型结构、损失和推荐逻辑 | `SASRec_plus` |
| [tokenizer.py](allrec/models/SASRec_plus/tokenizer.py) | 模型输入、标签和样本处理逻辑 | `SASRec_plus_Tokenizer` |
| [config.yaml](allrec/models/SASRec_plus/config.yaml) | 模型专属参数和必要的配置覆盖 | — |

**模型目录名必须与 `--model` 完全一致**，包括大小写。默认 Pipeline 按模型名加载同名模型类和 `<模型名>_Tokenizer`。完全自定义 Pipeline 的模型可按实际流程组织组件。例如 [LCRec](allrec/models/LCRec) 通过 `cache.py` 准备数据，无需独立的 `tokenizer.py`。

复制后同步更新类名和导入路径。可以继承公共基类，不能跨模型目录引用专属代码。

### 2. 配置模型参数

**公共参数默认沿用 [allrec/common.yaml](allrec/common.yaml)。** 模型目录的 `config.yaml` 只写模型专属参数，以及该模型确实需要覆盖的公共参数。临时实验用命令行覆盖，避免影响其他模型。

模型、数据集和类目由启动命令指定。其他配置出现同名参数时，优先使用下表中排名靠前的值。

| 优先级 | 配置来源 | 适用范围 |
| --- | --- | --- |
| 1（最高） | 命令行 `--参数名=值` | 本次运行 |
| 2 | `allrec/models/<模型名>/config.yaml` | 当前模型 |
| 3 | `allrec/datasets/<数据集名>/config.yaml` | 当前数据集 |
| 4（默认） | `allrec/common.yaml` | 全项目公共设置 |

`--cache_dir`、`--log_dir` 和 `--ckpt_dir` 支持以 `~/` 开头的路径。相对路径以运行命令时的工作目录为基准。

### 3. 按需添加专用组件

在**模型目录内**按需添加或修改对应文件。Trainer 和 Pipeline 可以单独定制，类名分别为 `<模型名>_Trainer` 和 `<模型名>_Pipeline`。框架会自动加载。

| 需要定制的内容 | 模型目录内的文件 | 类名示例 |
| --- | --- | --- |
| 训练或评估方式 | [trainer.py](allrec/models/SASRec_plus/trainer.py) | `SASRec_plus_Trainer` |
| 训练、加载权重和测试的执行顺序 | [pipeline.py](allrec/models/SASRec_plus/pipeline.py) | `SASRec_plus_Pipeline` |
| 仅该模型使用的数据预处理或切分 | `dataset.py` | 与 `--dataset` 同名，如 `AmazonReviews2014` |

仅当专用模块不存在时，框架才使用公共 [Trainer](allrec/trainer.py) 或 [Pipeline](allrec/pipeline.py)。如果模型没有 `dataset.py`，或其中没有与 `--dataset` 同名的类，框架会加载对应的公共数据集实现。已有模块导入失败时，框架会直接报错。即使使用专用 Dataset，也要保留[数据集目录中的配置文件](allrec/datasets/AmazonReviews2014/config.yaml)。

### 4. 统一存放模型专用缓存

数据处理规则相同时复用共享缓存。若模型改变了样本字段、填充方式或标签规则，在模型自己的分词器或缓存管理器中单独管理样本缓存，统一存放在 **`<dataset.cache_dir>/processed/<模型名>/`** 下。

`SASRec_plus` 当前使用共享样本缓存。若以后需要独立缓存，目录按下图组织。

```text
cache/AmazonReviews2014/Toys_and_Games/
└── processed/
    ├── tokenized_datasets/     # 多个模型共享
    └── SASRec_plus/            # 仅该模型使用，按需创建
        └── tokenized_datasets/
            └── slide_window_len20/
                ├── train/
                ├── val/
                └── test/
```

缓存名只包含影响内容的关键参数，默认不使用指纹。预处理规则改变时，使用新的缓存目录，避免覆盖或误用已有缓存。

### 5. 运行新模型

将[运行示例](#运行已有模型)中的 `--model=SASRec_plus` 改为新模型的目录名即可。默认在 `log/<模型名>/<数据集>/<类目>/` 查看配置和结果，在 `ckpt/<模型名>/` 查找模型权重。
