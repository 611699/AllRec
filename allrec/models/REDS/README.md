# REDS in AllRec

本目录根据论文《Learning Popularity-Aware User Representations for Sequential Recommendation via Retrieval-Augmentation》及作者的 [官方代码](https://github.com/JaneHubb/REDS) 适配。
官方源码版本：`eacbc942eee1b3223cd49ba6bcef1994292bc996`。先完整复制本地 `SASRec_allitem_InfoNCE` 目录，再在副本中独立实现；只继承项目公共基类，不依赖其他模型目录。

## 模型与训练目标

保留两套 item/position/frequency embedding、两分支共享 Transformer，以及独立的用户交叉注意力模块。
训练使用目标物品 C 嵌入检索本卡批内 Top-k 基础用户表示，排除当前样本自身；评估只使用用户表示作查询，不读取评估标签。

交叉注意力的训练阶段将相同查询的注意力复制为 K+1 行，并独立应用 Dropout，分别接受“Top-k 邻居标签、当前用户标签”的监督。
保留官方三项平均交叉熵直接相加：
`loss = CE(UI, own_label) + CE(IC, own_label) + CE(UC_views, neighbor_and_own_labels)`。
通过 `negative_sample_mode` 切换三项训练损失的候选集合：

- `in_batch`（默认）：本卡当前批次每个样本的目标物品占一列，得到 B 列候选；不去重，不屏蔽相同物品。UI/IC 每行对应列为正，其余列均为负；UC 的正列依次是检索邻居的样本索引及自身索引。
- `full`：恢复原始全物品 CE，包含 PAD 列。

批内模式的同物品重复列仍作为负样本，这是按用户指定保留的训练定义；B=1 时没有负样本，三项 CE 均为零。
批内模式不跨卡收集候选，也不添加历史物品或额外随机负样本。
两种模式使用相同的均值归约与三项相加方式，不引入温度缩放或表示归一化。
预测始终对完整真实物品集打分，排除 PAD，最终评分保持
`UI @ E_I.T + (IC + UC) @ E_C.T`。

## 适配边界

- 频率只统计数据划分后的训练交互，每个事件一次；不统计窗口展开导致的重复历史。原官方入口在划分前统计频率，这里按论文训练集定义修正。
- 按论文将不同频率值一一映射到紧凑索引，不分箱、不量化；频率和映射作为模型 buffer 随权重保存。
- AllRec 使用右补齐，以 `seq_lens - 1` 提取有效末状态；有效 token 的绝对位置编号与官方左补齐保持一致。
- 训练每条前缀对应一个下一物品，标签形状为 `[B, 1]`。缓存统一放在模型专属目录 `processed/REDS/tokenized_datasets/slide_window_lenL/`，不复用公共标签格式不同的缓存，不使用文件指纹。
- 邻居数为 `min(n_retrieval, batch_size - 1)`；单样本无邻居，交叉注意力只使用自身。保留重复用户前缀作为候选，与官方按样本排除对角线一致。
- 预测仍在本卡当前评估批次检索，受批次大小、顺序、多卡划分及分布式尾批补齐影响；不建立固定训练支持库。每批指标跨卡汇总，并剔除评估末批重复样本。
- 注意力/FFN 沿用官方计算。副本不保留官方层内未参与 forward 的 LayerNorm 参数，以免 DDP 出现未使用参数；参与计算的参数不变。
- 使用公共 Trainer 的 AllRec 优化器、学习率调度、早停与完整真实物品排序协议；保留 AllRec 的学习率、轮数、批大小、历史长度和指标默认值。模型结构参数采用官方默认值。本实现不等同于官方论文实验配置，未宣称复现论文指标。
- 仅支持论文使用的 CE。官方未完整实现的 BPR 分支不纳入适配。此模型不生成 SID，也不导出共享 item collaborative embedding 文件。

## 运行

从项目根目录运行：

```bash
python main.py --model REDS --dataset AmazonReviews2014 --category Beauty
```

其他数据类别可通过现有 `--category` 参数选择。
默认使用批内模式；加 `--negative_sample_mode=full` 可切换回全物品模式。
查看有效配置时，须同时考虑 `allrec/common.yaml`、数据集配置、当前模型配置及命令行覆盖。

REDS 不进行后训练：传入 `--checkpoint=/实际路径/模型.pth` 时直接测试该权重，
不调用训练，也不恢复其他 checkpoint；返回的 `best_epoch` 和 `best_val_score` 均为 `None`。
不传 `--checkpoint` 时正常训练，测试前恢复本轮验证最优权重。
