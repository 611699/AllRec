# CARD in AllRec

适配论文：**CARD: Non-Uniform Quantization of Visual Semantic Unit for Generative Recommendation**。

- 论文：https://arxiv.org/abs/2604.26427
- 官方代码：https://github.com/HAI-UESTC/CARD
- 核对版本：`b8ce0976af253a2056b11acc05617abcd9b1f0f9`

仅支持 AllRec 的 `AmazonReviews2014`。全部新增代码位于本目录，不修改公共脚手架。

## 运行

在项目根目录、`AllRec` 环境中执行：

```bash
conda activate AllRec

# 单条命令：缺协同特征则训练 SASRec → 缺卡片/SID 则准备 → 训练 CARD。
CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" accelerate launch \
  --num_processes="${NUM_PROCESSES}" \
  --num_machines=1 \
  --mixed_precision=no \
  --dynamo_backend=no \
  main.py \
  --model=CARD \
  --dataset=AmazonReviews2014 \
  --category=Toys_and_Games \
  --tokenizer_datasets_mode=compression \
  --lr=0.003 \
  --log_dir="logs"
```

也可直接使用 `python main.py --model=CARD ...` 单卡运行。

CARD 专用 Pipeline 在推荐训练的 Accelerator/DDP 初始化之前完成预处理。所有 rank 使用同一参数目录和文件锁，只有一个进程启动预处理子进程；预处理用第一张可见 GPU，完成后才进入多卡推荐训练，避免长时间预处理触发分布式通信超时。多节点运行需要共享同一缓存目录。

阶段 1（SASRec）、阶段 2（协同邻居检索/卡片特征提取）、阶段 3（量化器 epoch/batch、SID 编码/冲突处理）、阶段 4（CARD）均有进度条；命中已有结果时提示复用/跳过。子进程失败时停止，不进入后续训练。

协同阶段使用本目录的 `sasrec/` 代码和 `sasrec/config.yaml`，默认 `n_inner=1024`。自动准备时使用 `card_collaborative_lr=0.003`、`card_collaborative_tokenizer_datasets_mode=compression`，其余公共参数与本次 CARD 运行共享。改变 CARD 的 `lr` 不会改变协同学习率。主进程直接从本次最佳检查点导出 NPZ，不读写公共的 `SASRec_plus_item_collaborative_embs.json`。

协同预训练和 CARD 推荐训练共用 `log_efficiency` 开关，默认开启。协同预训练的日志和检查点分别存放在 `log_dir` 和 `ckpt_dir` 下的 `CARD/collaborative/` 子目录。命中协同缓存时跳过该阶段。推荐训练的统计不含卡片制作和量化器预训练。传入 `--log_efficiency=False` 可同时关闭两阶段的效率统计和 FLOPs 重放。

协同阶段保留了已见和未见转移分组，默认关闭。显式设置 `--log_transition_group_metrics=True` 才会扫描训练转移并输出分组指标。该开关独立于效率统计，复用同一次推荐预测。

也可以手动分阶段运行。

```bash
python -m allrec.models.CARD.prepare_collaborative --category=Toys_and_Games --tokenizer_datasets_mode=compression --lr=0.003 --log_dir=logs
python -m allrec.models.CARD.prepare_tokenizer --category=Toys_and_Games --tokenizer_datasets_mode=compression --log_dir=logs
```

这几个入口均支持 `--key=value` 参数；如修改 `cache_dir`、数据类别、种子、CARD 特征或量化参数，预处理与推荐训练必须使用相应的一致配置。

## 复用边界

- 数据集、ID 映射、划分、原始图片下载、序列窗口、推荐训练器和评估器复用 AllRec。
- 公共训练参数、特征提取器、评估参数直接继承 `allrec/common.yaml` 和数据集配置。本模型配置只定义 `card_*` 专用参数，不覆盖公共参数。协同准备入口也会保留公共默认值，除非显式传入覆盖值。
- 协同特征固定来自真实 `SASRec_allitem_InfoNCE` 最佳 checkpoint，去掉 PAD 行后对齐 AllRec 物品。NPZ 只保存物品向量、物品顺序和模型名；训练超参数直接写进目录名，不额外生成摘要或指纹。
- CARD 的视觉语义单元保留“物品图片 + 文本 + 协同邻居图片/文本”的卡片流程。复用系统的 `image_feature_extractor`，但**不复用单图或独立文本向量缓存**：卡片编码与这些向量不是同一种特征。
- 当前公共图像编码器是 SigLIP `google/siglip-so400m-patch14-384`，官方脚本使用 SigLIP2。若需核对原始编码器，可显式覆盖 `--image_feature_extractor=google/siglip2-so400m-patch16-512`；本适配不会私自覆盖系统默认值。

## 方法与专用参数

默认 512×512 卡片，3 个协同邻居。邻居按官方代码使用余弦相似度，先取 50 个候选再过滤缺图项；分块检索，不保存完整物品相似度矩阵。

NU-RQ-VAE 默认 4 个 256 大小码本、32 维量化空间、`[512,256,128]` MLP，独立预训练默认 3000 epoch、batch 1024、AdamW lr 0.001。这些是 `card_rq_*` 私有参数，与公共推荐训练的 `epochs` / `train_batch_size` / `lr` 无关。量化器按官方流程使用全部物品内容特征，不使用验证/测试交互作为监督。按编码碰撞率选择最佳量化器，再用最后一层 Sinkhorn 尝试缓解碰撞，不额外增加 SID 位数。

```bash
# 默认：CARD_K
python main.py --model=CARD --category=Toys_and_Games --card_nvq_nonlinearity=kumaraswamy

# 官方 logistic 分支；首次使用会构建独立量化缓存
python main.py --model=CARD --category=Toys_and_Games --card_nvq_nonlinearity=logistic
```

推荐模型复用官方从头初始化的 T5 结构和逐 SID token 交叉熵。默认采用官方脚本的**无约束 beam search**。无效 SID 不替换为任意物品，而是以 PAD=0 表示无效候选；相同物品不会重复计分。可选 `--card_constrained_generation=True` 启用合法 SID 前缀约束，这不是默认官方解码设置。

AllRec 的 `slide_window` 和 `compression` 均支持；后者展开每个有效目标对应的历史前缀，不让 encoder 看到目标之后的历史。

## 上游问题及明确差异

1. 官方仓库导入路径不一致，且缺少被导入的 `vq.py`。本地补齐标准欧氏 VQ、straight-through、codebook/commitment 损失，并使用与官方迭代等价的 log-space Sinkhorn 防止数值下溢；不能声称与未发布的 VQ 文件逐行一致。
2. 官方 logistic 逆变换重新从输入 `y` 计算范围，因此并非严格逆映射，且受 batch 组成影响。本适配保留该官方行为。默认 Kumaraswamy 分支不存在这一范围重计算问题。
3. 官方卡片脚本会跳过缺图片的物品。为保留 AllRec 完整目录和统一评估集合，本适配保留该物品，以空白图片区域继续渲染文本和邻居，不删除物品或更改划分，也不随机生成图片。不可将这说成原文的完整缺图实验设置。
4. 官方评估直接比较 SID；本框架评估必须返回物品 ID。残余 SID 冲突按物品 ID 顺序确定性展开并去重，记录碰撞率，不随机映射或把同 SID 的任意物品都算命中。
5. 特征/SID 缓存只按可读参数目录复用，不扫描数据内容生成缓存标识。加载时仍检查物品顺序、形状及合法数值。预处理随机状态被保存/恢复，特征缓存冷热不会改变量化初始化及后续推荐模型初始化。

## 缓存命名

全部放在该 Amazon 类别的 `processed/CARD/` 内。主要参数直接体现在多层目录中，避免一个文件名过长：

- 协同特征：`collaborative/SASRec_allitem_InfoNCE/seed2026_split-leave_one_out_mode-compression_len20/dim128_heads4_inner1024_temp0.03/.../lr0.003_wd0.01_bs256_epochs150_warm0.2_clip1.0/.../embeddings.npz`。
- 卡片特征：`features/<上述协同参数>/encoder-google%2Fsiglip-so400m-patch14-384/size512_neighbors3_candidates50_encodebs32/features.npz`。
- SID：在对应卡片目录下继续使用 `NU_RQ_VAE/type-kumaraswamy_books256-256-256-256_dim32/.../seed2026_lr0.001_wd0.0001_bs1024_epochs3000/.../codes.npz`，同目录保存 `quantizer.pt`。

示例中的省略部分也是明文参数：MLP、dropout、BatchNorm、损失权重、KMeans/Sinkhorn 设置、warmup、评估间隔、导出 batch size 和碰撞处理轮数。`%2F` 仅用于把模型名里的 `/` 转成合法路径组件，不是哈希。

CARD 按上述协同参数寻找 SASRec 特征，缺失时自动训练并导出。如果已有其他自定义 SASRec 导出，可通过 `--card_collaborative_path=完整NPZ路径` 显式指定；显式路径不存在时会报错，不向拼错的外部路径自动写入。

同参数、同物品顺序会直接复用已有缓存。原始文本、图片或协同向量被替换后，需要手动重建对应的整个卡片目录（其下包含依赖它的 SID），不再自动追踪文件内容变化。旧版缓存不自动迁移，也不自动删除。


代码适配与小样本验证不等于已复现论文中的完整数据集指标；仍需按以上命令完成真实训练与评估。
