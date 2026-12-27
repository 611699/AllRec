"""ReSOT 的三种传输计划均不参与反向传播。"""
import torch


@torch.no_grad()
def balanced_centers(x, size, steps):
    centers = x[torch.randperm(len(x), device=x.device)[:size]]
    for _ in range(steps):
        log_plan = -torch.cdist(x, centers).square() / 0.1
        # 每次归一化的均匀边际常数会在下次归一化或计算均值时消去。
        for _ in range(50):
            log_plan -= log_plan.logsumexp(1, keepdim=True)
            log_plan -= log_plan.logsumexp(0, keepdim=True)
        centers = log_plan.exp().T @ x
    return centers


@torch.no_grad()
def unbalanced(cost, cfg):
    rows, cols = cost.shape
    plan = torch.full_like(cost, 1 / (rows * cols))
    for _ in range(cfg["uot_iters"]):
        row = (plan.sum(1, keepdim=True).clamp_min(1e-12) * rows).log()
        col = (plan.sum(0, keepdim=True).clamp_min(1e-12) * cols).log()
        grad = cost + cfg["uot_tau_row"] * row + cfg["uot_tau_col"] * col
        plan *= (-cfg["uot_eta"] * grad).exp()
        plan /= plan.sum().clamp_min(1e-12)
    return plan / plan.sum(1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def _badmm(source, target, cross, cfg):
    alpha, penalty = cfg["fgw_alpha"], cfg["badmm_kl_penalty"]
    right = torch.full_like(cross, 1 / cross.numel())
    dual = torch.zeros_like(cross)
    for _ in range(cfg["badmm_iters"]):
        cost = (1 - alpha) * (source @ right @ target) + alpha * cross + dual
        left = right * (-cost / penalty).exp()
        left = left / left.sum(1, keepdim=True).clamp_min(1e-12) / len(source)
        cost = (1 - alpha) * (source @ left @ target) + alpha * cross - dual
        right = left * (-cost / penalty).exp()
        right = right / right.sum(0, keepdim=True).clamp_min(1e-12) / len(target)
        dual += penalty * (left - right)
    plan = (left + right) / 2
    return plan / plan.sum().clamp_min(1e-12), right


def fused_loss(x, reconstruction, cfg):
    source = torch.cdist(x, x).square() * 0.05
    target = torch.cdist(reconstruction, reconstruction).square() * 0.05
    cross = torch.cdist(x, reconstruction).square() * 0.05
    plan, right = _badmm(source, target, cross, cfg)
    alpha = cfg["fgw_alpha"]
    return (plan * ((1 - alpha) * (source @ right @ target) + alpha * cross)).sum()
