"""训练集记忆库：官方余弦 IVF 检索及用户/长度过滤，无权重缓存文件。"""
import numpy as np
import torch
from torch.nn import functional as F


class TrainingMemory:
    def __init__(self, config, seq, target, users, lengths):
        self.config = config
        self.seq = seq.float().cpu().contiguous()
        self.target = target.float().cpu().contiguous()
        self.users = users.long().cpu().numpy()
        self.lengths = lengths.long().cpu().numpy()
        self.topk = int(config['top_k'])
        self.index = None
        nlist, nprobe = int(config['nlist']), int(config['nprobe'])
        if nlist < 1 or nprobe < 1 or nprobe > nlist:
            raise ValueError('Require 1 <= nprobe <= nlist.')
        if len(self.seq):
            try:
                import faiss
            except ImportError as exc:
                raise ImportError('RaSeRec requires faiss for memory retrieval.') from exc
            keys = F.normalize(self.seq, dim=-1).numpy().copy()
            # IVF 至少需要 nlist 个样本；小型合成集采用精确检索，避免聚类失败。
            if len(keys) < nlist:
                self.index = faiss.IndexFlatIP(keys.shape[1])
                self.backend = 'flat_small_bank'
            else:
                quantizer = faiss.IndexFlatL2(keys.shape[1])
                self.index = faiss.IndexIVFFlat(quantizer, keys.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
                self.index.cp.seed = int(config['rand_seed'])
                self.index.train(keys)
                self.index.nprobe = nprobe
                self.backend = 'ivf'
            self.index.add(keys)
        else:
            self.backend = 'empty'

    @classmethod
    @torch.no_grad()
    def build(cls, model, dataloader):
        was_training = model.training
        model.eval()
        device = model.item_embedding.weight.device
        seq, targets, users, lengths = [], [], [], []
        try:
            # 原始、未分片的训练 DataLoader：每张卡构建相同的完整支持库。
            for batch in dataloader:
                ids = batch['input_ids'].to(device)
                lens = batch['seq_lens'].to(device)
                seq.append(model.encode(ids, lens).float().cpu())
                labels = batch['labels'].reshape(-1).to(device)
                targets.append(model.item_embedding(labels).float().cpu())
                users.append(batch['user_ids'].cpu())
                lengths.append(batch['seq_lens'].cpu())
        finally:
            model.train(was_training)
        if not seq:
            raise ValueError('RaSeRec training memory contains no prefixes.')
        return cls(model.config, torch.cat(seq), torch.cat(targets), torch.cat(users), torch.cat(lengths))

    def retrieve(self, hidden, users, lengths):
        batch_size = len(hidden)
        indices = np.zeros((batch_size, self.topk), dtype=np.int64)
        valid = np.zeros((batch_size, self.topk), dtype=np.bool_)
        if self.index is not None:
            keys = F.normalize(hidden.detach().float(), dim=-1).cpu().numpy().copy()
            # 保持官方 4K 候选深度；过滤 -1 并为不足 K 的结果补掩码，不读取尾部误索引。
            _, candidates = self.index.search(keys, min(4 * self.topk, len(self.seq)))
            query_users = users.detach().cpu().numpy()
            query_lengths = lengths.detach().cpu().numpy()
            for row, found in enumerate(candidates):
                found = found[found >= 0]
                allowed = (self.users[found] != query_users[row]) | (self.lengths[found] < query_lengths[row])
                chosen = found[allowed][:self.topk]
                indices[row, :len(chosen)] = chosen
                valid[row, :len(chosen)] = True
        if not len(self.seq):
            shape = (batch_size, self.topk, hidden.shape[-1])
            seq, target = hidden.new_zeros(shape), hidden.new_zeros(shape)
        else:
            seq = self.seq[indices].to(device=hidden.device, dtype=hidden.dtype)
            target = self.target[indices].to(device=hidden.device, dtype=hidden.dtype)
        return seq, target, torch.as_tensor(valid, device=hidden.device)
