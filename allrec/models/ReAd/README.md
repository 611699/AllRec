# ReAd / AllRec

独立适配 **Retrieve-then-Adapt: Test-Time Retrieval-Augmentation for Sequential Recommendation**。
按用户确认采用论文公式及 SASRec 骨干，记忆只包含训练集。
训练候选范围由 `negative_sample_mode` 控制，默认 `in_batch`；`full` 恢复全物品候选。

来源：[官方仓库](https://github.com/xingt-tang/ReAd)，核对版本
`e88d78fb5f42a1c6d310c527d93cff26ab5a6637`，重点为
`ttararec.py`、`ttararec_utils.py`、`sasrec.py` 和 `layers.py`。
先完整复制本地 `SASRec_allitem_InfoNCE` 目录，再在本目录内替换适配。
模型、编码层、Tokenizer、训练器、Pipeline 和记忆均不依赖其他模型目录。

## 运行

在项目根目录执行：

```bash
python main.py --model ReAd --dataset AmazonReviews2014 --category Beauty
```

自动执行两个阶段，分别使用 AllRec 当前的 `epochs` / `patience` 等训练设置：

1. 按 `negative_sample_mode` 选择候选训练 SASRec；验证选择最优骨干。
2. 恢复最优骨干，冻结全部骨干参数并禁用其 Dropout。
3. 从完整训练前缀建立协同记忆，学习 `Wq/Wk/Wv`，验证选择最优 ReAd。
4. 恢复最优 ReAd，重新建立训练记忆，以概率融合完成测试，不执行测试时更新。

在 `ckpt/ReAd/<experiment>/` 下，骨干最优权重保存在 `pretrain/best.pth`，最终 ReAd 权重保存在 `finetune/best.pth`。
用本适配产生的骨干权重跳过第一阶段：

```bash
python main.py --model ReAd --dataset AmazonReviews2014 --category Beauty --pre_training_ckpt=PATH
```

直接评估最终 ReAd 权重：

```bash
python main.py --model ReAd --dataset AmazonReviews2014 --category Beauty --checkpoint PATH
```

恢复时必须使用相同的数据、ID 映射、最大历史长度和结构配置。
不直接兼容本地 `SASRec_allitem_InfoNCE` 或原 SASRec 的不同架构权重。

## 负样本候选范围

`negative_sample_mode: in_batch` 为默认值。对本卡当前批次的 B 个样本，取其全部
目标物品构成 B 列候选；第 i 个样本以第 i 列为正例，其余 B-1 列参与分母。
保留重复目标，不去重、不屏蔽相同物品，不跨卡收集候选。B=1 时推荐 CE 为 0。

该开关同时控制 SASRec 推荐 CE、ReAd 均值表示的推荐 CE，以及检索物品的效用 CE。
批内效用分母随批次重新计算，不预计算或复用全物品分母。
`negative_sample_mode: full` 恢复原先的全部真实物品候选（排除 PAD）：

```bash
python main.py --model ReAd --dataset AmazonReviews2014 --category Beauty --negative_sample_mode=full
```

两种模式的推理与验证始终对全物品计算概率、截断熵及最终融合。训练数据展开、
记忆来源、检索过滤、网络结构及其余超参数不变。

## 论文口径与源码差异

| 环节 | 本适配（候选范围另由开关控制） | 官方源码 |
| --- | --- | --- |
| 增强表示，式 (7) | 三个无偏置投影矩阵，缩放 `sqrt(d)` | MultiheadAttention + FFN |
| 推荐损失，式 (9) | `CE((h + e_aug) / 2)` | 熵加权 logits 的 CE |
| 效用参考，式 (11) | `softmax(-CE(e_k, target))` | 额外除以 `0.01` |
| 对齐损失，式 (12) | `KL(attention || reference)` | `KL(reference || attention)` |
| 截断熵，式 (17) | 全域 Softmax 后截取 Top-rho，保留概率质量 | 对 Top logits 单独 Softmax |
| 最终融合，式 (15) | 概率加权 | logits 加权 |
| 测试记忆 | 仅训练前缀 | 训练 + 验证 |

骨干使用官方 ReAd 所带 RecBole SASRec 编码层，默认 64 维、2 层、2 头。
骨干训练使用 CE，候选范围由开关控制；官方仓库的 SASRec 训练函数实际使用逐位置负采样 BCE。
前缀展开使每个历史前缀对应一个下一物品目标；PAD 不属于真实物品集合，不进入任何分类分母。
优化器、学习率、调度器、批大小、最大历史长度、数据划分及评估指标沿用 AllRec。
因此这是已说明差异的论文方法适配，不代表直接复现官方实验数值。

## 数据、检索与缓存

- 右补齐；每个样本 `labels` 为 `[1]`，批次为 `[B, 1]`；编码取 `seq_lens - 1`。
- 只从训练集逐前缀建立 `(sequence representation, target item)` 记忆。
- 保留源码的同用户过滤：只能检索其他用户，或同用户更早的前缀。
  使用未截断的 `prefix_positions` 判断先后，避免长序列截断后长度相等导致误过滤。
- 对归一化序列表示使用 FAISS `IndexFlatIP` 精确余弦 Top-K；过滤后不足时扩大搜索。
  允许重复目标物品，因为它们来自不同历史记忆。少于 K 条时使用掩码；完全没有邻居时退回骨干。
- 每张卡使用同一个完整训练记忆。逐批 `gather_for_metrics`，正确剔除多卡尾批补齐样本。
- 窗口缓存参照 REDS：
  `<dataset.cache_dir>/processed/ReAd/tokenized_datasets/slide_window_len<L>/<split>/`。
  不使用指纹；若更换数据、ID 映射或划分，需手动清理对应的 ReAd 窗口缓存。
- 记忆向量和 FAISS 索引只保存在运行内存中，不落盘、不复用旧权重缓存。
  每次恢复骨干后重建；仅 full 模式分块预计算效用分母，in_batch 在批内计算。
- 需要安装 `faiss`。
