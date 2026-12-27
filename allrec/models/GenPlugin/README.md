# GenPlugin

本目录基于 [GenPlugin 论文](https://arxiv.org/abs/2507.03568) 和 [作者实现 ee5d073](https://github.com/KDEGroup/GenPlugin/tree/ee5d073873bd961ca36146eb2dd3fa9ebbc230d8/GENPLUGIN) 的 TIGER 分支适配。参考了 `LETTER-TIGER/modeling.py`、`LETTER-TIGER/fusion.py`、`sparse.py` 和 `LETTER-TIGER-RAR/modeling.py`。本地从 AllRec TIGER 目录复制后独立实现，协同模型代码位于 `collaborative.py`。

## 运行

在 AllRec 根目录运行。默认依次执行双视图预训练、训练协同检索器、RAR 微调以及测试。

```bash
python main.py --model=GenPlugin --category=Toys_and_Games
```

- 已有相同数据集、物品顺序、窗口长度和网络配置的 `SASRec_plus` 权重时，用 `--cf_checkpoint=/path/to/model.pth` 跳过协同训练。原协同模型的权重不含原始物品表，外部权重只能严格检查参数名和形状。
- `--checkpoint=/path/to/rar/best.pth` 仅加载 GenPlugin 权重并测试。`rar/best.pth` 包含最佳 RAR 解码器及两个编码器、协同检索器和 SID 映射。使用 `pretrain/best.pth` 可单独评估第一阶段，`cf/best.pth` 仅供协同检索器使用。
- 三个阶段分别按 AllRec 验证指标选模。预训练和协同训练的轮数、各阶段的基础学习率默认继承公共配置，可用 `pretrain_epochs`、`cf_epochs` 和对应阶段的 `*_lr` 覆盖。T5 结构和 Beam 20 取自作者的 TIGER 代码。
- 所有数据集的 RAR 微调统一默认 6 轮，可用 `--rar_epochs` 覆盖。按照作者代码，余弦调度单独按 `rar_schedule_epochs=200` 计算，前 1% 步数预热。若显式微调轮数更长，调度周期随之延长。
- BM25 依赖 NLTK，其他环境可运行 `python -m pip install nltk`。每个标题作为一行分词，无需额外下载分句数据。

## 适配口径

1. **输入与 SID**　沿用 AllRec 留一划分、右侧补零和单目标滑窗。语言视图使用公共 Sentence-T5 物品向量，替换作者的 LLaMA2 向量。优先读取 TIGER 文本 SID 缓存，缺失时仅在训练出现的物品上拟合两层残差 KMeans，编码全库后按物品顺序追加碰撞位。默认三位，每位 256 个码字。重复 SID、越界及恢复时的物品表或 SID 不匹配会报错。
2. **双视图预训练**　独立编码器共享 T5 解码器与输出层。两路生成损失加上权重 0.5 的双向 KL 及权重 0.1 的双向物品对比损失。物品对齐沿用作者的批内最长序列、先掩码再去最后一列的处理，按实际 SID 位数合并。前 10 轮后，以 0.5 的批概率启用 SSG，首位保留真实码，其余位置以 0.4 的概率换为文本预测的 Top-5 加权嵌入。权重沿用作者代码对原始分数求和归一的做法。
3. **用户检索**　训练、验证、测试分别建库。训练库对每位用户只收录最后一个训练滑窗的输入，查询覆盖所有训练前缀。验证库使用各自的验证输入。测试库使用各自的测试输入，可包含已发生的验证交互。三个库都排除当前预测目标，检索时仍排除用户本人。
   - 标题转小写、去 ASCII 标点后用 NLTK 的 `word_tokenize` 分词。BM25 按作者 `sparse.py` 的切片分别保留至多 17、18、19 件物品作为训练、验证、测试文档。训练查询使用滑窗前缀，验证和测试使用对应文档查询。
   - SASRec_plus 和 SID 编码器均使用该阶段完整的可见历史窗口。BM25 和协同检索各取 50 人，交集按 BM25 顺序优先，其余按 SID 用户均值向量的余弦相似度重排，最多保留 30 人。候选不足时屏蔽空位。
4. **RAR 与推理**　冻结两个编码器、共享词嵌入、语言投影和协同模型，只训练解码器块和末层归一化。微调时编码器保留训练态 Dropout，离线建库、验证和测试时关闭。检索到的用户均值向量拼在当前 SID 历史之前，供交叉注意力读取。推理只走 SID 路径，在合法物品前缀树上做 Beam Search，计入结束符分数后返回物品 ID，按 AllRec 计算 Recall 和 NDCG。
5. **效率统计**　检索表示和邻居索引在恢复最佳权重后按需重建，仅保留在内存中。公共开关 `log_efficiency` 控制六项统计。推理时间包含查表和生成，离线建库、数据加载和指标计算均不计入。关闭统计后不会为了 FLOPs 重放推理。
