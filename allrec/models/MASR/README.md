# MASR：AllRec 中的论文公式实现

论文：[Memory Bank Augmented Long-tail Sequential Recommendation, CIKM 2022](https://doi.org/10.1145/3511808.3557391)。
作者公开代码：[yidanhu33/MASR](https://github.com/yidanhu33/MASR)，核对版本 `1bfd17675c4875df15efa985b1be279ae84b6e75`。

本目录从 AllRec `BERT4Rec` 完整复制后独立修改，只依赖公共基类，不导入其他模型目录的专属实现。按用户选择，以提供的论文全文中的公式 (1)--(13) 为依据重写；官方代码用于核对来源和实现差异，不作为逐行复现目标。

## 实现与公式

| 公式 | 实现 |
| --- | --- |
| (1) | `memory.py`：头部训练特征进入全局 FIFO；按标签平均 L2 归一化特征得到中心；淘汰后同步扣除旧特征。 |
| 簇式记忆 | 每个长尾物品保留最近 `tail_memory_per_item` 条训练特征，互不挤占容量。 |
| (2) | `model.py::_retrieve`：对查询及记忆计算余弦相似度，选择 Top-K。 |
| (3)--(5) | `_copy_distribution`：每条检索特征或标签嵌入分别经过独立线性预测层及 softmax，然后加权求和。标签嵌入与编码器的 item embedding 共享。 |
| (6) | 独立的 `fixed_projection` 直接将编码器状态映射为全物品概率。 |
| (7)--(11) | 先融合骨干与头部概率，再融合长尾概率；头部上下文按式 (9) 加权求和。 |
| (12) | `_ranmcl`：长尾查询的同标签正记忆使用负余弦项；共享抽取的负记忆使用 `max(cos - margin, 0)`。记忆特征不反传梯度。 |
| (13) | 对最终融合概率直接取 log，再计算真实标签的 NLL；不对概率再次做 softmax。 |

用户已确认两处数学修正：式 (8)、(11) 的标量 softmax 改为 sigmoid，以避免门控恒为 1；式 (4)、(9) 使用经 softmax 归一化的 Top-K 余弦权重，以保证概率非负且和为 1。其余预测顺序和复制形式按论文实现。

CE 按式 (13) 对全局 batch 的全部有效预测位置求和，RanMCL 按式 (12) 对全局有效长尾预测位置取平均，二者相加。多卡汇总损失分子和有效长尾标签总数，并补偿 DDP 的梯度平均；每个 rank 报告同一个全局损失。负记忆从全局 batch 所有长尾标签以外的合法记忆条目中共享抽取，由主进程抽样后广播，不足 100 条时取全部；没有合法正/负记忆的对应项为零。式 (12) 的正项本来就是负余弦，因此总损失可能为负，不额外添加官方代码中的常数正项。

## 数据与训练约定

- 保留现有 AllRec BERT4Rec 的维度、层数、初始化和数据构造参数；训练采用滑窗、离线随机 Cloze 与 force-last，验证/测试采用 force-last。这里没有改成 next-item SASRec。
- 学习率、优化器、调度、训练轮数、早停耐心值和全物品评估继承 AllRec；最佳模型选择和早停从记忆启用后的验证开始；不复用论文的采样评估，也不声称与论文结果可直接比较。
- 根据原始训练交互的累计频次划分头部：降序取最小物品集合覆盖至少 80% 的训练交互；同频按内部 item ID 排序。其余真实物品属于长尾，PAD/MASK 不进入任何记忆。验证/测试标签不参与统计和入库。
- 按用户要求，前 9 轮积累训练记忆，只用骨干预测；第 10 轮起启用记忆融合和 RanMCL。`MASR_Trainer` 显式传入当前 epoch，不把 batch 步数误当 epoch。
- 当前 batch 完成预测及 RanMCL 后再将其特征入库。验证/测试只查询；记忆不足 K 时缩小 K，通道记忆为空时退回已有预测。
- 多卡先补齐不同 rank 的有效预测条数，再汇总训练特征，所有 rank 按同一顺序更新记忆；评估逐 batch 使用 `gather_for_metrics` 去除补齐样本。预热期允许复制层/门控暂时无梯度。
- 记忆特征、标签、中心统计、队列位置和 epoch 都是持久 buffer，随 checkpoint 保存和恢复。恢复某个 epoch 的权重时，同时恢复该时点记忆；不混入训练最后一轮的记忆。
- tokenizer 使用独立 `processed/MASR/tokenized_datasets/` 缓存，文件名只包含决定 tokenized 样本的配置，不使用自定义指纹。

`retrieval_topk_head=8`、`retrieval_topk_tail=8` 是论文搜索范围内的初始设置，尚未调优。`head_copy=feature`、`tail_copy=label` 可分别改为 `feature` 或 `label`。

预热期的验证只展示指标，不保存最佳 checkpoint、不触发早停。记忆启用后的首个验证结果开启模型选择；因此最终恢复的最佳模型也会启用记忆。`epochs` 和 `eval_interval` 必须允许至少一次记忆启用后的验证，否则训练前报错。早停耐心值保持原设置。

## 使用

在项目根目录运行：

```bash
python main.py --model MASR --dataset AmazonReviews2014 --category Toys_and_Games
```

也可沿用项目现有的 Accelerate 启动方式。推荐从头训练；其他模型的 checkpoint 与本模型的独立输出层和记忆 buffer 不兼容。
