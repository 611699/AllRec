"""Run with python -m allrec.models.ETEGRec.pretrain --dataset=... --category=..."""
import argparse

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from allrec.utils import get_config, get_dataset, parse_command_line_args
from .tokenizer import ETEGRec_Tokenizer
from .rqvae import RQVAE


@torch.no_grad()
def collision_rate(model, loader):
    model.eval()
    ids = torch.cat([model(x.to(next(model.parameters()).device))[2].argmin(-1)
                     for x in loader])
    return 1 - len(ids.unique(dim=0)) / len(ids)


def pretrain(c, tokenizer):
    model = RQVAE(c, tokenizer.cf.size(1)).to(c['device'])
    loader = DataLoader(tokenizer.cf, batch_size=c['pretrain_batch_size'], shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['pretrain_lr'],
                                  weight_decay=c['pretrain_weight_decay'])
    epochs = c['pretrain_epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer, c['pretrain_warmup_epochs'] * len(loader), epochs * len(loader))
    path = tokenizer.rq_path
    path.parent.mkdir(parents=True, exist_ok=True)
    best = float('inf')
    for epoch in range(epochs):
        model.train()
        for step, features in enumerate(loader):
            x = features.to(c['device'])
            if epoch == step == 0:
                model.initialize(x, c)
            optimizer.zero_grad()
            recon, vq, _ = model(x)
            loss = F.mse_loss(recon, x) + vq
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
        if (epoch + 1) % c['pretrain_eval_interval'] == 0 or epoch + 1 == epochs:
            rate = collision_rate(model, loader)
            if rate < best:
                best = rate
                torch.save(dict(state_dict=model.state_dict(), n_items=len(tokenizer.cf),
                                input_dim=tokenizer.cf.size(1),
                                collision_rate=rate, epoch=epoch+1), path)
            print(f'Epoch {epoch+1} collision={rate:.6f} best={best:.6f} path={path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--category', required=True)
    args, extra = parser.parse_known_args()
    c = get_config('ETEGRec', args.dataset, parse_command_line_args(extra))
    accelerator = Accelerator()
    if accelerator.num_processes != 1:
        raise ValueError('Run standalone RQ-VAE pretraining in a single process')
    c.update(vars(args), accelerator=accelerator, device=accelerator.device, model='ETEGRec')
    set_seed(c['rand_seed'])
    dataset = get_dataset(args.dataset, model_name='ETEGRec')(c)
    pretrain(c, ETEGRec_Tokenizer(c, dataset))


if __name__ == '__main__':
    main()
