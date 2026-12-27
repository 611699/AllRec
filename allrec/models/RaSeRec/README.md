# RaSeRec in AllRec

根据作者的 [RaSeRec 官方代码](https://github.com/HITsz-TMG/RaSeRec/tree/44d2d2a4f52ddd97a5bd4153dab6ee0e89d5ceca) 适配，源码版本为 `44d2d2a4f52ddd97a5bd4153dab6ee0e89d5ceca`。
先完整复制本地 `SASRec_allitem_InfoNCE` 目录，再在副本内替换实现；所有模型专属代码均在本目录中，只继承公共基类。公共脚手架、原模型及已有未提交内容未修改。

## 训练与预测

一次普通运行自动完成以下过程：

1. 使用官方两层 SASRec 骨干和 DuoRec `us_x` 目标预训练：推荐 CE 加 `lmd_sem * InfoNCE`；推荐 CE 的候选范围由 `negative_sample_mode` 控制，默认保持全物品。正例从训练集中具有相同下一物品的其他前缀随机采样；没有其他同目标前缀时使用自身，并保留独立 Dropout。InfoNCE 使用本卡批内负例、内积相似度和 `tau`，按官方 `2B` 个锚点的均值计算，不跨卡扩充负例。
2. 恢复预训练阶段的验证最优骨干，冻结全部骨干参数和 Dropout，并使用**完整训练集**的“前缀表示—下一物品嵌入”构建记忆库。每张卡拥有完整、相同的支持库。
3. 仅训练 RAM。保留官方两个通道，每个通道采用 `CrossAttention -> FFN -> CrossAttention`；一个通道以检索序列为键、目标物品为值，另一个通道交换键和值。两通道使用相同检索结果。
4. 以 `alpha * h + (1-alpha) * (beta * channel1 + (1-beta) * channel2)` 生成增强表示，推荐 CE 使用与预训练阶段相同的负样本模式。测试前恢复 RAFT 阶段验证最优权重，并重新构建训练记忆库。

在 `ckpt/RaSeRec/<experiment>/` 下，预训练最优权重保存在 `pretrain/best.pth`，RAFT 最优权重保存在 `finetune/best.pth`。checkpoint 内保存阶段标记，加载后自动恢复冻结状态；不保存记忆向量或 Faiss 索引。

## 推荐损失的候选范围

通过 `negative_sample_mode` 在两个阶段统一切换推荐 CE 的候选集合：

- `full`（默认）：保留原始全物品 CE，包括 PAD 列，目标标签仍为物品 ID。
- `in_batch`：参照 REDS，仅使用本卡当前批次每个样本的目标物品，每个样本占一列，得到 `[B, B]` 得分矩阵，正类为对应行的对角列。重复目标物品不去重、不屏蔽，同物品的其他列仍参与负类竞争；不跨卡收集候选，也不加入额外随机负例、历史物品或检索记忆目标。单样本批次的推荐 CE 为零。

此开关只影响推荐 CE；预训练额外的检索 InfoNCE、训练记忆库和预测流程不变。两种模式均使用未归一化的表示内积，不添加推荐温度，使用平均 CE。预测始终对完整真实物品集排序、排除 PAD。开关不新增参数或改变 checkpoint 的键，也不影响分词缓存。

## 与官方实现的适配边界

- 按用户确认，记忆库只使用训练集；验证和测试只提供查询。官方部分评估路径把验证集加入记忆，本实现不采用该行为。
- 保留官方按用户与有效历史长度过滤的规则：不同用户可检索，同一用户只允许更短前缀。当前前缀及同用户后续前缀均被排除。长度沿用截断后的 `seq_lens`，因此达到最大长度的同用户前缀也会被排除。
- 保留余弦相似度 Faiss IVF 检索，默认 `nlist=128`、`nprobe=1`；先取 `4 * top_k` 个候选，再过滤、保留最多 K 条。不足 K 条时通过掩码补齐，不将 Faiss 返回的 `-1` 当作有效索引；没有有效邻居时回退骨干表示。训练支持库少于 nlist 时改用精确内积检索，避免 IVF 聚类失败。
- 保留官方 `low_popular=100` 的长度判断，历史长度超过阈值时使用骨干表示。
- `full` 模式保留 CE 分母中的 PAD 列；两种模式预测均对完整真实物品集合打分并排除 PAD。使用 AllRec 原有 Recall/NDCG 评价，不额外改变历史物品过滤协议。
- AllRec 使用右补齐，取 `seq_lens - 1` 的状态。修复官方 RAM 的无条件 `squeeze()` 在单样本批次丢失 batch 维的问题。
- 删除副本中官方未参与 forward 的交叉注意力 LayerNorm 和检索位置嵌入，不引入无梯度的 DDP 参数；有效计算结构保持一致。
- 原官方预训练流程与论文的简化公式存在差异，本实现使用官方启动脚本的 `us_x` 分支。没有额外加入未生效的 `lmd` 配置。
- 两阶段各自使用 AllRec 的 `epochs`、`patience`、优化器、学习率调度、批大小、历史长度、划分及指标默认值。结构及 RAM 参数按官方代码设置，未声称复现论文实验配置或指标。
- 验证/测试逐批跨卡汇总预测及标签，剔除分布式尾批重复样本。checkpoint 路径采用主进程路径，避免进程启动时间不同造成文件名不一致。

## 专用缓存

参照 REDS，将分词缓存放在：

```text
<dataset.cache_dir>/processed/RaSeRec/tokenized_datasets/slide_window_lenL/{train,val,test}/
```

缓存名只包含影响窗口语义的历史长度，不添加文件指纹，不与公共缓存或 REDS 共用。每条样本的标签为 `[1]`，额外保存用户 ID 供检索过滤使用。语义正例索引只在内存中构建，占用 O(N) 空间。

记忆库依赖当前骨干权重，因此每次恢复权重后从训练集重新计算，不落盘复用。若替换原始数据、数据划分或 ID 映射，需移除本模型对应的分词缓存后重新生成。

## 运行

在项目根目录执行：

```bash
python main.py --model RaSeRec --dataset AmazonReviews2014 --category Beauty
```

批内候选模式（两个阶段共用）：

```bash
python main.py --model RaSeRec --dataset AmazonReviews2014 --category Beauty --negative_sample_mode=in_batch
```

改为 `--negative_sample_mode=full` 可显式选择原全物品损失。

复用兼容的预训练骨干，仅执行第二阶段：

```bash
python main.py --model RaSeRec --dataset AmazonReviews2014 --category Beauty --pre_training_ckpt=/absolute/path/pretrain/best.pth
```

直接测试本适配生成的 RAFT 权重：

```bash
python main.py --model RaSeRec --dataset AmazonReviews2014 --category Beauty --checkpoint=/absolute/path/finetune/best.pth
```

`--checkpoint` 不启动训练；训练集仅用于重建记忆。预训练权重通过 `--pre_training_ckpt` 传入，不能用 `--checkpoint` 替代。骨干加载支持原始参数字典和包含 `state_dict` 的字典，必须保证物品 ID 映射、物品数、历史长度及结构配置兼容；没有转换外部数据集的 ID 映射。
