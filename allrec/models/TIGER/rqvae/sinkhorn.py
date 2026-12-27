"""仅在 RQ-VAE 选优后对重复 SID 做组内最优传输。"""
from collections import defaultdict

import torch


def _assign(residual, weights, epsilon, iterations):
    distances = torch.cdist(residual, weights).square()
    middle = (distances.max() + distances.min()) / 2
    amplitude = distances.max() - middle + 1e-5
    distances = (distances - middle) / amplitude
    plan = -distances / epsilon
    # 对数域交替归一化，物品和码字两侧分别使用均匀边际。
    for _ in range(iterations):
        plan -= plan.logsumexp(dim=1, keepdim=True)
        plan -= plan.logsumexp(dim=0, keepdim=True)
    return plan.argmax(dim=1)


@torch.no_grad()
def redistribute(model, features, codes, config, log):
    epsilon = config["rqvae_sk_epsilon"]
    iterations = config["rqvae_sk_iters"]
    rounds = config["rqvae_sk_max_rounds"]
    if epsilon <= 0 or iterations <= 0 or rounds <= 0:
        raise ValueError("Sinkhorn 的 epsilon、迭代次数和最大轮数必须为正数。")

    model.eval()
    weights = model.books[-1].weight
    original_last = codes[:, -1].copy()
    for step in range(rounds):
        groups = defaultdict(list)
        for row, code in enumerate(codes):
            groups[tuple(code)].append(row)
        if step == 0:
            before = len(codes) - len(groups)
            log(f"[RQ-VAE] Sinkhorn 前全库碰撞率 {before / len(codes):.6%} ({before}/{len(codes)})")
        conflicts = [rows for rows in groups.values() if len(rows) > 1]
        if not conflicts:
            break
        changed = False
        for rows in conflicts:
            residual = model.encoder(features[rows].to(weights.device))
            for level, book in enumerate(model.books[:-1]):
                residual -= book.weight[int(codes[rows[0], level])]
            assigned = _assign(residual, weights, epsilon, iterations).cpu().numpy()
            changed |= bool((codes[rows, -1] != assigned).any())
            codes[rows, -1] = assigned
        if not changed:
            break
    remaining = len(codes) - len(set(map(tuple, codes)))
    log(f"[RQ-VAE] Sinkhorn 候选全库碰撞率 {remaining / len(codes):.6%} ({remaining}/{len(codes)})")
    # 全库物品数固定，比较重复数量即可判断碰撞率是否严格下降。
    if remaining < before:
        log("[RQ-VAE] 碰撞率下降，采用 Sinkhorn 重分配后的 SID。")
    else:
        codes[:, -1] = original_last
        log("[RQ-VAE] 碰撞率未下降，保留原始 SID。")
