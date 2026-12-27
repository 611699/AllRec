# AdaRetrieval

论文：**Ada-Retrieval: An Adaptive Multi-Round Retrieval Paradigm for Sequential Recommendations**, AAAI 2024。
官方仓库：[ll0ruc/Ada-Retrieval](https://github.com/ll0ruc/Ada-Retrieval)，参考版本 `3b6b5a99f4c1f586511538bccfd4b02bbb6c0360`。

本目录先完整复制 AllRec 的 `SASRec_allitem_InfoNCE` 目录，再独立适配。模型、Tokenizer、Trainer、Pipeline 均独立路由，不导入其他具体模型的组件。两种评估分组 mixin 来自公共分析模块；转移日志开关工具已复制到本目录。

## 实现与官方来源

| 内容 | 官方代码 | 本目录 |
| --- | --- | --- |
| SASRec、因果 Transformer | `src/model/sequential/sasrec.py`、`src/model/modules.py` | `model.py`、`modules.py` |
| FFT 滤波器，包含频域乘法后的 Linear | `src/model/fmlprec_modules.py:LowFilterLayer` | `modules.py:LowFilterLayer` |
| 物品适配器、GRU + 两层 ReLU MLP 用户适配器 | `src/model/base/reco_abc.py` | `model.py` |
| 每轮排除此前候选、按轮次拼接 | `src/model/base/recommender.py`、`src/facility/evaluation/evaluator_abc.py` | `model.py` |
| 采样 BCE、轮次损失权重 `lambda**0, lambda**1, ...` | `src/model/base/reco_abc.py`、`src/model/base/recommender.py` | `model.py` |
| 均匀、有放回负采样，排除正例和用户历史 | `src/data/addnegsamples.py` | `tokenizer.py`，只用训练切分历史 |

第一轮没有上下文，直接运行 SASRec；以后各轮先对**每轮检索物品块分别滤波**，再拼接此前全部物品上下文。用户适配器用此前所有轮次的用户向量，不截断其梯度。候选 ID 的离散 Top-k 选择不反传梯度，后续物品嵌入查找仍可训练。物品打分保留官方点积与可训练物品偏置，损失使用数值稳定的 `BCEWithLogits`；正负样本在各轮共享。

## 运行

在 AllRec 项目根目录中：

```bash
python main.py --model AdaRetrieval --dataset AmazonReviews2014 --category Beauty
```

一次调用自动完成：单轮 SASRec 预训练 → 恢复第一阶段最佳权重 → 多轮联合微调 → 恢复第二阶段最佳权重并测试。每阶段最多训练 `epochs` 轮；第一阶段可通过 `--ada_pretrain_epochs=50` 单独指定。沿用 AllRec 的 AdamW、学习率调度、早停和评估频率。第一阶段与第二阶段独立选择最佳模型，第二阶段重新创建优化器和调度器。

每个阶段结束时清空梯度和优化器状态，并仅注销本阶段的优化器引用，避免下一阶段保留旧 Adam 状态。权重恢复统一先加载到 CPU，再复制到当前进程的模型，避免多卡恢复时把权重集中加载到 GPU 0。

同次运行的权重保存在 `ckpt/AdaRetrieval/<experiment>/` 下的 `pretrain/best.pth` 和 `finetune/best.pth`。已有本适配版本的第一阶段模型时，可跳过预训练：

```bash
python main.py --model AdaRetrieval --dataset AmazonReviews2014 --category Beauty \
  --ada_pretrained_checkpoint=/absolute/path/to/pretrain/best.pth
```

只恢复同配置的 SASRec 骨干及物品偏置，适配器重新初始化。不直接兼容上游 UniRec 格式或原 AllRec InfoNCE 模型的 checkpoint。

使用 `--checkpoint /absolute/path/to/finetune/best.pth` 时只测试该权重，不再训练；checkpoint 同时保存单轮/多轮阶段标记。

## 配置和评估边界

- 按用户选择，默认总检索预算为 **10**，共 **5** 轮、每轮 **2** 个物品。返回结果按轮次拼接，同一轮按分数排序、跨轮去重；`generate(k)` 截取固定排序前缀。不能改成各轮分数取最大值后重排。
- `reco_batch_size = ceil(reco_total_size / reco_batch_cnt)`。物品数必须足够覆盖所有轮次的候选；`max(topk)` 不能超过 `reco_total_size`。更改预算会改变 FFT 参数形状和检索上下文，需要重新训练。
- 官方 Beauty 示例为 100 个总候选、5 轮。这里使用用户确认的 10 个预算，与 AllRec 的 Top-5/10 配合；Top-5 覆盖前三轮的前缀，Top-10 覆盖全部五轮。
- 使用官方示例 SASRec 配置：64 维、2 层、4 头、512 维 FFN、swish、dropout 0.1777，100 个负例。学习率、批次、历史长度、训练轮数、随机种子、数据划分及指标沿用 AllRec，未擅自切换为论文实验设置。
- 保留 AllRec 的右侧补零，在 `seq_lens - 1` 处取用户向量；不照搬上游左侧补零后的 `hidden[:, -1, :]`。
- 仅支持现有 `slide_window` 模式，每个窗口一个目标。若使用 `compression` 会明确报错，以避免把窗口后部物品通过多轮上下文泄漏给前部目标。
- 评估候选仍包含用户历史物品，与现有 AllRec SASRec 保持一致。官方评估屏蔽历史物品，其完整论文协议与本适配不同。`generate` 不读取评估标签来恢复目标分数。
- 负采样排除该用户在**训练切分**中的全部交互及当前正例，不读取验证或测试历史。只剩少量可用物品时从剩余集合采样，不沿用上游重试失败后填充 PAD 的行为；没有负例时明确报错。
- 含用户编号的窗口缓存保存在 `processed/AdaRetrieval/tokenized_datasets/slide_window_len{L}/`，不覆盖公共窗口缓存。导出的物品向量保存在 `processed/AdaRetrieval/item_collaborative_embs.json`。
- 第一阶段不使用适配器参数，默认开启 DDP `find_unused_parameters`。评估按 batch 汇总并处理最后一批余数。
- FFT 显式使用 float32，兼容混合精度。配置的谱参数仍为 float32；未进行大规模混合精度训练验证。
