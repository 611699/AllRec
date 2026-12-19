# CoCoRec — AllRec 独立适配

对应 SIGIR 2021 论文 **Category-aware Collaborative Sequential Recommendation**。
论文：<https://doi.org/10.1145/3404835.3462832>。
官方参考仓库：<https://github.com/RenqinCai/CoCoRec>，核对提交
`be1432e9c7f2eb992b8548a583da11fac062c02b`。

官方公开的是 `RNN_version`，其主模型使用 GRU，未包含论文所述的协同记忆模块；
[Issue #9](https://github.com/RenqinCai/CoCoRec/issues/9) 也提出了编码器差异问题。
本目录按用户确认实现**完整论文方法的 AllRec 重实现**，不是官方 GRU 代码的等价移植，
也不宣称已经复现论文指标。目录最初完整复制本地 REDS，再独立替换模型、分词器和训练器；
没有跨模型目录导入或继承，也没有修改公共代码和原 REDS。

## 模型与训练

- **类别内编码器**：在完整已知历史中，保留每类最近 `category_history_len` 次行为。
  所有类别共享一个自注意力编码器；类别之间不共享历史内容。
- **上下文编码器**：从最近 `max_item_seq_len` 次行为分别编码物品和类别。
  三个编码器参数独立，按 `[T,...,1]` 使用反向相对位置，取最后一个有效位置。
  只编码已经观察到的前缀，因此采用双向自注意力，PAD 不参与注意力。
- **类别门控**：预测下一类别，选择 `category_topk` 类；未观察过的类别内偏好置零。
  每类分支拼接近期表示、自身类别偏好和邻居偏好，再投影为物品查询。
  每个分支先做物品 softmax，再按原类别概率混合（论文 Eq.3）；Top-k 权重不重新归一化。
  实现使用 `logsumexp` 和负对数似然，避免再对已经混合的概率重复 softmax。
- **协同记忆**：每类维护容量为 `memory_size` 的 FIFO，内积选择最多 `n_neighbors` 个邻居，
  在选中邻居内归一化相似度并加权求和。按论文随机初始化记忆槽，逐步用训练状态替换。
  同一用户同一类别只保留最近一次写入，并刷新 FIFO 位置；检索排除目标用户本人。
- **两阶段训练**：第一阶段物品分支使用真实下一类别；验证集类别 Top-1 准确率连续
  `category_patience` 次不提升后，第二阶段使用预测 Top-k 类别。验证和测试始终使用预测类别。
- **联合目标**：`item_loss_weight * item_loss + (1-item_loss_weight) * category_loss`。
  负物品按原始训练交互流行度无放回采样，排除 PAD、正物品及训练未出现的物品。
  小物品集合自动缩小负例数；`negative_sample_size=0` 可使用全部真实物品。
  评估始终对全部真实物品排序。

默认结构采用论文 BeerAdvocate 的维度、层数、头数、Dropout、记忆容量、邻居数和负例数。
论文未给出的 FFN 宽度采用隐藏维度的四倍，融合网络采用两层 ReLU FFN。
优化器使用 AllRec 的 AdamW 和余弦调度；学习率、轮数、批大小、最大近期历史长度、
数据切分和推荐评估指标均沿用 AllRec，不直接套用 Taobao/BeerAdvocate 的实验配置。

## 数据与缓存

数据集需要提供 `item2allmeta` 中的 `categories` 或 `category` 字段。
多路径元数据选择第一条有效路径；完整路径作为单一类别标识，避免不同父类别下同名叶子混淆。
缺失元数据的物品归入 UNK，PAD 独立；如果所有物品都没有类别则直接报错。
对 Amazon 单个大类，使用元数据内的细分类别路径，而不是把整个数据集视为一个类别。

与 REDS 相同，训练展开为每个前缀一个 `[B,1]` 目标，使用右补齐。
类别内子序列从完整前缀提取，不受近期窗口长度限制；批内只补齐实际出现的类别轴。
缓存位置：

```text
<dataset.cache_dir>/processed/CoCoRec/
  category_mapping.json
  tokenized_datasets/slide_window_len<L>_cat<T>/{train,val,test}/
```

不添加指纹，不读写 REDS 或公共 tokenized 缓存。类别/物品映射不一致时拒绝复用。
如果手动更换原始交互、数据划分或类别规则，应删除对应 `processed/CoCoRec` 后重建。
模型权重和运行中的记忆不作为预处理缓存。

## 记忆、评估与多卡

记忆只接收训练样本的**输入历史**，不写入目标物品、验证序列或测试序列。
训练器在反向传播和优化步骤后写入，每一步按 rank 顺序同步所有设备的类别状态。
FIFO 的“最近”指训练处理顺序，沿用 AllRec 的训练 shuffle；不额外改变数据划分或排序协议。
记忆内容、槽位用户 ID、类别映射、训练阶段都作为 buffer 随 `state_dict` 保存和恢复。
因此最佳 checkpoint 和外部 checkpoint 评估直接读取该权重对应的训练记忆。
两条加载路径统一在写入参数前校验类别映射与当前分词器一致，否则拒绝加载。
检索内积、Top-f 权重归一化及邻居加权显式禁用 autocast，以 FP32 计算后再转回查询类型。
评估逐批 `gather_for_metrics`，正确剔除分布式尾批补齐样本；评估期间不修改任何模型状态。

## 使用

从 AllRec 根目录运行：

```bash
python main.py --model CoCoRec --dataset AmazonReviews2014 --category Toys_and_Games
```
