"""仅训练集协同记忆；精确余弦 Top-K，无磁盘权重缓存或指纹。"""
import numpy as np
import torch
from torch.nn import functional as F


class TrainingMemory:
    def __init__(self, keys, targets, users, positions, log_normalizers, topk):
        import faiss

        if not len(keys):
            raise ValueError('ReAd training memory must contain at least one prefix.')
        self.targets = targets.long().cpu()
        self.users = users.long().cpu().numpy()
        self.positions = positions.long().cpu().numpy()
        self.log_normalizers = None if log_normalizers is None else log_normalizers.float().cpu()
        self.topk = int(topk)
        normalized = F.normalize(keys.detach().float().cpu(), dim=-1).numpy().copy()
        self.index = faiss.IndexFlatIP(normalized.shape[1])
        self.index.add(normalized)

    @classmethod
    @torch.no_grad()
    def build(cls, model, dataloader):
        if model.stage != 'adapt':
            raise ValueError('Freeze the restored SASRec backbone before building ReAd memory.')
        was_training = model.training
        model.eval()
        device = model.backbone.item_embedding.weight.device
        keys, targets, users, positions = [], [], [], []
        try:
            # 必须传入未经 Accelerator 分片的完整训练 DataLoader，各卡构建同一支持库。
            for batch in dataloader:
                keys.append(model.encode(batch['input_ids'].to(device), batch['seq_lens'].to(device)).float().cpu())
                targets.append(batch['labels'].reshape(-1).cpu())
                users.append(batch['user_ids'].cpu())
                positions.append(batch['prefix_positions'].cpu())
            if not keys:
                raise ValueError('ReAd training memory contains no prefixes.')
            target_ids = torch.cat(targets)
            log_z = None
            if model.negative_sample_mode == 'full':
                # full 模式的 log Z(e_k) 只依赖冻结物品表，每次建库分块计算一次。
                # in_batch 模式在当前批次内计算分母，不执行全物品预计算。
                embeddings = model.backbone.item_embedding.weight.detach().float()
                log_z = torch.zeros(len(embeddings), dtype=torch.float32)
                unique = target_ids.unique()
                chunk_size = int(model.config['eval_batch_size'])
                for ids in unique.split(chunk_size):
                    scores = embeddings[ids.to(device)] @ embeddings[1:].T
                    log_z[ids] = scores.logsumexp(-1).cpu()
            return cls(torch.cat(keys), target_ids, torch.cat(users), torch.cat(positions),
                       log_z, model.topk)
        finally:
            model.train(was_training)

    def retrieve(self, hidden, users, positions):
        batch_size = len(hidden)
        indices = np.zeros((batch_size, self.topk), dtype=np.int64)
        valid = np.zeros((batch_size, self.topk), dtype=np.bool_)
        queries = F.normalize(hidden.detach().float(), dim=-1).cpu().numpy().copy()
        query_users = users.detach().cpu().numpy()
        query_positions = positions.detach().cpu().numpy()
        # 先查 8K；过滤后不足 K 时扩大搜索，得到允许集合中真正的余弦 Top-K。
        depth = min(8 * self.topk, len(self.targets))
        pending = np.arange(batch_size)
        while len(pending):
            _, candidates = self.index.search(queries[pending], depth)
            retry = []
            for row, found in zip(pending, candidates):
                found = found[found >= 0]
                allowed = ((self.users[found] != query_users[row]) |
                           (self.positions[found] < query_positions[row]))
                selected = found[allowed][:self.topk]
                indices[row, :len(selected)] = selected
                valid[row, :len(selected)] = True
                if len(selected) < self.topk and depth < len(self.targets):
                    retry.append(row)
            pending = np.asarray(retry, dtype=np.int64)
            depth = min(2 * depth, len(self.targets))
        ids = self.targets[torch.from_numpy(indices)]
        log_z = None if self.log_normalizers is None else self.log_normalizers[ids].to(hidden.device)
        return (ids.to(hidden.device), torch.from_numpy(valid).to(hidden.device),
                log_z)
