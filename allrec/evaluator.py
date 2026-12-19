import torch


class Evaluator:
    def __init__(self, config, tokenizer):
        """
        推荐系统评估器.

        参数:
            config: 评估配置, 例如 {"metrics": ["recall", "ndcg"], "topk": [5, 10]}.
            tokenizer: 提供 token 语义和数据处理上下文的 tokenizer.
        """
        self.config = config
        self.tokenizer = tokenizer

        # 指标名字到实现函数的映射.
        self.metric2func = {
            'recall': self.recall_at_k,
            'ndcg': self.ndcg_at_k
        }

        # 最大 top-k, 用于统一控制 generate 的返回长度.
        self.maxk = max(config['topk'])


    def calculate_pos_index(self, preds, labels):
            """
            逐样本比较预测结果与真实标签, 生成命中布尔矩阵.

            参数:
                preds: torch.LongTensor, [B, K]. 每行是一个样本的 top-k 推荐 item id.
                labels: torch.LongTensor, [B, 1]. 每行是一个样本的真实目标 item id.

            返回:
                torch.BoolTensor, [B, K]. True 表示该排名位置命中真实标签.
            """
            # 保持计算留在当前设备上, 兼容单卡和 DDP.
            preds = preds.detach()
            labels = labels.detach()

            # 评估阶段 labels 约定为 [B, 1], 便于与 [B, K] 广播比较.
            if labels.dim() !=2:
                raise ValueError(f"labels must be a 1D or 2D tensor, but got {labels.shape}")

            # 利用广播完成逐行比较.
            pos_index = (preds == labels)
            
            return pos_index

    def recall_at_k(self, pos_index, k):
        # pos_index: [B, Kmax]. 每行最多命中 1 个位置.
        # 返回: [B]. 每个样本在前 k 内是否命中的计数.
        return pos_index[:, :k].sum(dim=1).float()

    def ndcg_at_k(self, pos_index, k):
        # pos_index: [B, Kmax]. 返回: [B].
        # 1. 构造排名序列 [1, 2, ..., Kmax].
        ranks = torch.arange(1, pos_index.shape[-1] + 1).to(pos_index.device)

        # 2. 计算 DCG 权重. 排名越靠前, 权重越大.
        dcg = 1.0 / torch.log2(ranks + 1)

        # 3. 仅保留命中位置的 DCG 权重.
        dcg = torch.where(pos_index, dcg, 0)

        # 4. 截取前 k 项并求和, 得到每个样本的 NDCG 分数.
        return dcg[:, :k].sum(dim=1).float()



    def calculate_metrics(self, preds, labels):
        """
        统一计算配置中要求的所有 top-k 指标.

        参数:
            preds: torch.LongTensor, [B, Kmax]. top-k 预测结果.
            labels: torch.LongTensor, [B, 1]. 真实目标 item id.

        返回:
            dict: 例如 {"recall@5": tensor([...] ), "ndcg@10": tensor([...])}.
        """

        results = {}
        pos_index = self.calculate_pos_index(preds, labels)

        # 遍历配置中的指标与 k 值, 逐项计算.
        for metric in self.config['metrics']:
            for k in self.config['topk']:
                results[f"{metric}@{k}"] = self.metric2func[metric](
                    pos_index, k)


        return results
