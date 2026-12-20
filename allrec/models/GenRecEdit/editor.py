"""Position-specific decoder edits adapted from Starrylay/GenRecEdit Table 1."""
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def histories(sequences, cold, features, c):
    """Sample training prefixes around text neighbours, never real cold histories."""
    rng = np.random.default_rng(c['rand_seed'])
    index = defaultdict(list)
    for seq in sequences:
        for pos, item in enumerate(seq):
            index[item].append((seq, pos))
    warm = sorted(index)
    text = F.normalize(torch.as_tensor(features, dtype=torch.float32), dim=1)
    neighbors = text[torch.tensor(warm) - 1]
    result = []
    for item in sorted(cold):
        if not text[item - 1].any():
            continue
        sims = neighbors @ text[item - 1]
        similar = sims.topk(min(len(warm), c['edit_neighbors'])).indices.tolist()
        rng.shuffle(similar)
        candidates = {}
        for i in similar:
            other = warm[i]
            for seq, pos in index[other]:
                prefix = seq[:pos]
                for _ in range(2):
                    prefix.insert(int(rng.integers(len(prefix) + 1)), other)
                for _ in range(min(2, len(prefix) // 4)):
                    prefix.pop(int(rng.integers(len(prefix))))
                prefix.insert(int(rng.integers(max(1, len(prefix) // 2))), item)
                candidates[tuple(prefix)] = prefix
        rows = list(candidates.values())
        rng.shuffle(rows)
        rows.sort(key=len, reverse=True)
        result.extend((row, item) for row in rows[:c['edit_histories']])
    return result


def projection(model, layer):
    return model.t5.decoder.block[layer].layer[2].DenseReluDense.wo


@contextmanager
def intercept(module, fn):
    handle = module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def apply_edits(model):
    # The full prefix is recomputed at each step. Only its last token is edited.
    handles = []
    try:
        for layer, update in getattr(model, 'edits', {}).items():
            def edit(mod, inputs, output, layer=layer, update=update):
                pos = output.size(1) - 1
                if model.config['edit_layers'][pos] == layer:
                    output = output.clone()
                    output[:, -1] += F.linear(inputs[0][:, -1], update.to(output))
                return output
            handles.append(projection(model, layer).register_forward_hook(edit))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def context(model, rows, position, module):
    table = model.item_id2tokens
    limit = model.config['max_item_seq_len']
    inputs = pad_sequence([torch.tensor(seq[-limit:]) for seq, _ in rows],
                          batch_first=True).to(table.device)
    target = table[[item for _, item in rows]]
    prefix = F.pad(target[:, :position], (1, 0), value=model.tokenizer.bos_token)
    mask = inputs.ne(0).repeat_interleave(table.size(1), 1)
    encoded = model.t5.encoder(input_ids=table[inputs].flatten(1), attention_mask=mask)
    args = dict(encoder_outputs=encoded, attention_mask=mask, decoder_input_ids=prefix,
                use_cache=False)
    values = []

    def capture(mod, x, out):
        values.extend((x[0][:, -1].clone(), out[:, -1].clone()))

    with intercept(module, capture):
        model.t5(**args)
    return args, target[:, position], *values


@torch.enable_grad()
def optimize(model, module, args, labels, initial):
    c = model.config
    delta = torch.zeros_like(initial, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=c['edit_lr'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c['edit_steps'], eta_min=0.01)
    active = torch.ones_like(labels, dtype=torch.bool)
    final = torch.zeros_like(initial)

    def replace(mod, inputs, out):
        out = out.clone()
        out[:, -1] = initial + delta
        return out

    with intercept(module, replace):
        for step in range(c['edit_steps']):
            logits = model.t5(**args).logits[:, -1]
            losses = F.cross_entropy(logits, labels, reduction='none')
            losses = losses + c['edit_decay'] * delta.norm(dim=1) / (initial.norm(dim=1) + 1e-8)
            opt.zero_grad()
            delta.grad, = torch.autograd.grad(losses[active].sum(), delta)
            opt.step()
            sched.step()
            with torch.no_grad():
                delta.mul_((c['edit_max_norm'] / delta.norm(dim=1).clamp_min(1e-12)).clamp_max(1)[:, None])
                if step > 0 and (step % 10 == 0 or step > c['edit_steps'] - 10):
                    hit = active & logits.argmax(1).eq(labels)
                    final[hit] = delta[hit]
                    active &= ~hit
                    if not active.any():
                        break
    return final, ~active


def solve(model, cov_rows, requests, accelerator, log):
    c = model.config
    size = c['edit_batch_size']
    updates = {}
    total_cov, total_requests = len(cov_rows), len(requests)
    shard = slice(accelerator.process_index, None, accelerator.num_processes)
    cov_rows, requests = cov_rows[shard], requests[shard]
    for pos, layer in enumerate(c['edit_layers']):
        module = projection(model, layer)
        moment = module.weight.new_zeros((module.in_features, module.in_features), dtype=torch.float64)
        for i in range(0, len(cov_rows), size):
            _, _, keys, _ = context(model, cov_rows[i:i+size], pos, module)
            keys = keys.double()
            moment.addmm_(keys.T, keys)
        moment *= c['edit_lambda'] / total_cov
        rhs = torch.zeros_like(module.weight, dtype=torch.float64)
        count = 0
        for i in range(0, len(requests), size):
            args, labels, keys, initial = context(model, requests[i:i+size], pos, module)
            delta, valid = optimize(model, module, args, labels, initial)
            keys = keys[valid].double()
            count += len(keys)
            moment.addmm_(keys.T, keys)
            rhs.addmm_(delta[valid].double().T, keys)
        moment, rhs, count = accelerator.reduce(
            (moment, rhs, moment.new_tensor(count)), reduction='sum')
        count = int(count.item())
        log(f'GenRecEdit position={pos} layer={layer} converged={count}/{total_requests}')
        if not count:
            raise RuntimeError(f'No edit requests converged at SID position {pos}')
        # Singular moments are possible on small training sets.
        if total_cov + count >= module.in_features:
            solution, info = torch.linalg.solve_ex(moment, rhs.T)
            if info.item() or not solution.isfinite().all():
                solution = torch.linalg.pinv(moment, hermitian=True) @ rhs.T
        else:
            solution = torch.linalg.pinv(moment, hermitian=True) @ rhs.T
        updates[layer] = updates.get(layer, 0) + solution.T.float()
    return updates


def prepare_edits(model, accelerator, log):
    from pathlib import Path

    c = model.config
    dataset = model.dataset
    sequences = [[dataset.item2id[item] for item in seq]
                 for seq in dataset.split_data['train']['item_seq']]
    warm = torch.zeros(dataset.n_items, dtype=torch.bool)
    warm[list({item for seq in sequences for item in seq})] = True
    cold = ((~warm[1:]).nonzero().flatten() + 1).tolist()
    device = model.item_id2tokens.device
    if not c['apply_edit'] or not cold:
        model.edits = {}
        return warm.to(device)
    if (len(c['edit_layers']) != c['n_codebook'] or
            any(not 0 <= i < c['num_decoder_layers'] for i in c['edit_layers'])):
        raise ValueError('GenRecEdit needs one valid decoder layer per SID digit')
    if hasattr(model, 'edits') and model.edits:
        return warm.to(device)
    if (min(c['edit_neighbors'], c['edit_histories'], c['edit_batch_size'],
            c['edit_cov_rows']) < 1 or c['edit_steps'] < 2 or c['edit_lambda'] <= 0):
        raise ValueError('Invalid GenRecEdit sampling or optimization settings')
    with accelerator.main_process_first():
        features = model.tokenizer._encode_text_embs(dataset, str(Path(dataset.cache_dir) / 'processed'))
    if len(features) != dataset.n_items - 1 or not np.isfinite(features).all():
        raise ValueError('Expected text features for all non-padding items')
    requests = histories(sequences, cold, features, c)
    valid = [seq for seq in sequences if len(seq) >= 2]
    if len(valid) > c['edit_cov_rows']:
        rng = np.random.default_rng(c['rand_seed'])
        valid = [valid[i] for i in rng.choice(len(valid), c['edit_cov_rows'], replace=False)]
    cov = [(seq[:-1], seq[-1]) for seq in valid]
    if not requests or not cov:
        raise ValueError('GenRecEdit requires training histories and nonzero cold item features')
    log(f'GenRecEdit cold items={len(cold)}, requests={len(requests)}, covariance rows={len(cov)}')
    model.edits = solve(model, cov, requests, accelerator, log)
    return warm.to(device)
