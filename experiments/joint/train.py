"""Train a joint model (experiments/joint/model.py) on the 5 h Zelda mix, or on Push-T (dataset: pusht, experiments/joint/pusht.py),
from scratch, in one run.

Frames and shift tables sit on the GPU, so a step is a gather + the model; no dataloader (as experiments/small_action/train.py).
One optimiser, one group of weights per part, each with the learning rate and schedule it had when trained alone:
    flow transformer   1e-3, cosine with 5% warm-up down to 1%      (the staged dynamics)
    action encoder     1e-4, linear down to 10%                     (the staged action model)
    tokenizer          2e-4, cosine with 5% warm-up down to 1%      (the staged tokenizer); over tokenizer_steps if set, then flat
The flow transformer keeps an averaged copy of its weights (EMA), which sampling uses.

Every ckpt_interval steps: a checkpoint, then a sheet of sampled next frames and their PSNR on a few held-out dev windows.
Relaunching the same command continues the run from its last checkpoint.

    python experiments/joint/train.py --config configs/experiments/joint/base.yaml,configs/experiments/joint/pixel.yaml
    python -m torch.distributed.run --nproc_per_node=8 experiments/joint/train.py --config ...      # one run on 8 GPUs
"""

import argparse
import contextlib
import copy
import json
import os
import time

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from evaluation.windows import load_window_batch, to_model_range
from experiments.joint import pusht
from experiments.joint.data import sample_windows, starts_with_past
from experiments.joint.model import JointModel
from experiments.joint.predictor import EMA_FILE, align, eval_parts, model_kwargs, predict_next
from experiments.small_action.eval import TEST_H5, psnr_of_mse, subset_windows
from experiments.small_action.model import WHOLE
from experiments.small_action.train import batch_pools, drawable_starts, window_jitter
from utils.optimizer_utils import _split_decay_params
from utils.scheduler_utils import cosine_with_warmup

BETAS = {'flow': (0.9, 0.999), 'action': (0.9, 0.99), 'tokenizer': (0.9, 0.999)}  # each part's betas when trained alone


def parts_of(model):
    # -> {name: module} of the parts that hold weights (the pixel side has no tokenizer weights)
    parts = {'flow': model.flow, 'action': model.action_encoder}
    if not model.in_pixels:
        parts['tokenizer'] = model.tokenizer
    return parts


def optimiser_and_schedule(model, cfg):
    # -> (AdamW with one or two groups per part, its scheduler, {part: its weights} for the gradient clip)
    cosine = lambda step: cosine_with_warmup(step, warmup_steps=int(0.05 * cfg.n_updates), total_steps=cfg.n_updates, min_lr=0.01)  # noqa: E731
    linear = lambda step: max(cfg.action_lr_floor, 1 - step / cfg.n_updates)  # noqa: E731
    # the tokenizer may run its whole cosine in its first tokenizer_steps and then stay at 1%, so the flow transformer's target settles
    tok_steps = cfg.get('tokenizer_steps') or cfg.n_updates
    tok_cosine = lambda step: cosine_with_warmup(min(step, tok_steps), warmup_steps=int(0.05 * tok_steps), total_steps=tok_steps, min_lr=0.01)  # noqa: E731
    lr = {'flow': cfg.flow_lr, 'action': cfg.action_lr, 'tokenizer': cfg.tokenizer_lr}
    groups, schedules, weights = [], [], {}
    for name, part in parts_of(model).items():
        weights[name] = list(part.parameters())
        if name == 'action':  # the action model trained without weight decay
            split = [(weights[name], 0.0)]
        else:  # the dynamics and the tokenizer decay their weight matrices by 0.01, not their biases and norms
            decay, no_decay = _split_decay_params(part)
            split = [(decay, 0.01), (no_decay, 0.0)]
        # flow_beta2: the flow transformer's Adam beta2 (0.95 forgets old gradient sizes faster, so a sudden spike gets a smaller step)
        betas = (BETAS['flow'][0], cfg.get('flow_beta2', BETAS['flow'][1])) if name == 'flow' else BETAS[name]
        for params, weight_decay in split:
            groups.append({'params': params, 'lr': lr[name], 'betas': betas, 'weight_decay': weight_decay})
            schedules.append({'action': linear, 'tokenizer': tok_cosine}.get(name, cosine))
    opt = torch.optim.AdamW(groups)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedules), weights


@torch.no_grad()
def heldout_check(model, flow_ema, device, path, n_windows, num_steps, batch=32):
    # samples the next frame of evenly spaced held-out dev windows with the averaged flow weights -> {heldout_psnr, heldout_copy_psnr},
    # and saves a sheet of the first 8: frame t | frame t moved by its shift | sample | next frame | |sample - next frame| x 3
    tokenizer, action_model, _ = eval_parts(model)
    parts = (tokenizer, action_model, flow_ema)
    windows = subset_windows('dev')
    picks = windows[:: max(1, len(windows) // n_windows)][:n_windows]
    model.eval()
    psnr, copy_psnr, rows = [], [], []
    with h5py.File(TEST_H5, 'r') as f:
        for i in range(0, len(picks), batch):
            x = to_model_range(load_window_batch(f['frames'], picks[i:i + batch], 3, 4), device)  # [b, 4, 3, H, W]
            sample, x_t, x_next = predict_next(parts, x, num_steps), x[:, -2], x[:, -1]
            psnr.append(psnr_of_mse((sample - x_next).pow(2).mean((1, 2, 3))))
            copy_psnr.append(psnr_of_mse((x_t - x_next).pow(2).mean((1, 2, 3))))
            if i == 0:
                error = ((sample - x_next).abs() * 3 - 1).clamp(-1, 1)
                rows = [torch.cat(c, 2) for c in zip(x_t[:8], align(x)[:8, -2], sample[:8], x_next[:8], error[:8])]  # [3, H, 5W] each
    model.train()
    Image.fromarray(((torch.cat(rows, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()).save(path)
    return {'heldout_psnr': torch.cat(psnr).mean().item(), 'heldout_copy_psnr': torch.cat(copy_psnr).mean().item()}


PROBE_LEVELS = (0.02, 0.05, 0.1, 0.3, 0.7)  # noise levels of the live-weight probe


@torch.no_grad()
def live_probe(model, probe, seed=0):
    # the flow loss of the live (not averaged) weights on a fixed batch at fixed noise levels and fixed noise -> {probe_s<level>: loss}.
    # The averaged weights the held-out check uses can hide a live model that is going wrong (it did before each crash)
    out = {}
    with torch.random.fork_rng(devices=[probe[0].device] if probe[0].is_cuda else []):
        for level in PROBE_LEVELS:
            torch.manual_seed(seed)
            out[f'probe_s{level}'] = model(*probe, noise_level=level)['flow'].item()
    return out


def zelda_data(cfg, device, first):
    # -> frames uint8 [N, H, W, C] and shifts [N, 3, 2] on the device, the drawable rows t, the batch pools, the pair gaps [N]
    with h5py.File(cfg.train_h5, 'r') as f:
        frames = torch.from_numpy(f['frames'][:cfg.get('frame_limit') or None]).to(device)  # uint8 [N, H, W, C]
    table = np.load(cfg.train_shifts)
    assert 'pair_gap' in table.files and tuple(table['gaps']) == (3, 4, 5), 'the 5 h shift table of experiments/small_action/five_hours.py'
    shifts = torch.from_numpy(np.nan_to_num(table['shifts'].astype(np.float32))).to(device)  # [N, 3, 2]
    pair_gaps = torch.from_numpy(table['pair_gap'].astype(np.int64)).to(device)  # [N] stored rows between the frames of a pair
    starts, _, limit, n_kept = drawable_starts(cfg, table)
    starts = starts[starts < len(frames) - 8]  # only matters under frame_limit (smoke runs)
    starts = starts_with_past(starts, cfg.train_h5, len(table['shifts']), table['pair_gap'], cfg.start_index)
    assert not np.isnan(table['shifts'][starts][:, [0, 2]]).any(), f'{cfg.train_shifts} lacks the shifts of some contrastive positives'
    pools = batch_pools(cfg, starts, table['shifts'])
    if first:
        print(f'{len(frames)} frames; {n_kept} pairs kept (MSE after the shift <= {limit:.5f}), {len(np.unique(starts))} with their past frames', flush=True)
        print('batch: ' + ', '.join(f'{share:.2f} from {len(pool)} {name} draws' for name, pool, share in pools), flush=True)
    return frames, starts, pools, pair_gaps, shifts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='yaml, or comma-separated yamls merged left to right')
    p.add_argument('overrides', nargs='*')
    a = p.parse_args()
    cfg = OmegaConf.merge(*[OmegaConf.load(c) for c in a.config.split(',')], OmegaConf.from_dotlist([o for o in a.overrides if o != '--']))
    # several GPUs: one process per GPU, each drawing batch_size / G windows of its own; the gradients are averaged, so a step is the same
    # batch_size-window step as on one GPU. Process 0 logs, saves and samples
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = cfg.device
    if world > 1:
        torch.distributed.init_process_group('nccl' if cfg.device.startswith('cuda') else 'gloo')
        if cfg.device.startswith('cuda'):
            device = f"cuda:{os.environ['LOCAL_RANK']}"
        assert cfg.batch_size % world == 0, (cfg.batch_size, world)
    first = rank == 0
    batch_size = cfg.batch_size // world
    seed_at = lambda step: cfg.seed + step + 7919 * rank  # noqa: E731  each process draws its own windows
    torch.manual_seed(cfg.seed)  # the same initial weights in every process
    gen = torch.Generator().manual_seed(seed_at(0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = f'results/{cfg.run_name}/joint'
    ckpt_dir, viz_dir = f'{run_dir}/checkpoints', f'{run_dir}/visualizations'
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)

    # ---- data. Push-T: pairs of consecutive rows inside an episode, drawn uniformly, no shift (experiments/joint/pusht.py)
    on_pusht = cfg.get('dataset', 'zelda') == 'pusht'
    if on_pusht:
        frames = pusht.load_frames(cfg.train_h5, device, cfg.get('frame_limit') or 0)  # uint8 [N, H, W, C]
        if cfg.contrastive_weight > 0:  # InfoNCE: positive = the action of t -> t+2, so t+2 must be in the same episode too
            starts = pusht.pair_starts(cfg.train_h5, len(frames), ahead=2)  # [M]
            draw = lambda g, size: pusht.sample_pairs_near(frames, starts, g, device, size)  # noqa: E731
        else:
            starts = pusht.pair_starts(cfg.train_h5, len(frames))  # [M] rows t with t+1 in the same episode
            draw = lambda g, size: (*pusht.sample_pairs(frames, starts, g, device, size), None, None)  # noqa: E731  no contrastive pair
        if first:
            print(f'{len(frames)} frames; {len(starts)} pairs inside episodes', flush=True)
    else:  # Zelda: the action model's pairs, kept when their two earlier frames exist
        frames, starts, pools, pair_gaps, shifts = zelda_data(cfg, device, first)
        draw = lambda g, size: sample_windows(frames, shifts, starts, pools, cfg, g, device, size, pair_gaps)  # noqa: E731

    # ---- model, optimiser, averaged flow weights
    model = JointModel(**model_kwargs(cfg)).to(device)
    count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
    if first:
        print('params: ' + ', '.join(f'{name} {count(part):.2f}M' for name, part in parts_of(model).items()), flush=True)
    opt, sched, weights = optimiser_and_schedule(model, cfg)
    clip = {'flow': cfg.flow_clip, 'action': cfg.action_clip, 'tokenizer': cfg.tokenizer_clip}
    flow_ema = copy.deepcopy(model.flow).eval().requires_grad_(False)

    step0 = 0
    done = [int(d.rsplit('_', 1)[1]) for d in os.listdir(ckpt_dir) if os.path.exists(f'{ckpt_dir}/{d}/state.pt')]
    if done:  # relaunching the same command continues the run
        ck = f'{ckpt_dir}/step_{max(done)}'
        model.load_state_dict(torch.load(f'{ck}/model_state_dict.pt', map_location=device, weights_only=True))
        flow_ema.load_state_dict(torch.load(f'{ck}/{EMA_FILE}', map_location=device, weights_only=True))
        state = torch.load(f'{ck}/state.pt', map_location='cpu', weights_only=False)
        config_lrs = list(sched.base_lrs)
        opt.load_state_dict(state['opt']), sched.load_state_dict(state['sched'])
        # this config's learning rates, not the saved ones (the same unless the config changed: a restart with a new rate)
        sched.base_lrs = config_lrs
        for group, base_lr, factor in zip(opt.param_groups, config_lrs, sched.lr_lambdas):
            group['initial_lr'], group['lr'] = base_lr, base_lr * factor(sched.last_epoch)
        step0 = state['step'] + 1
        gen.manual_seed(seed_at(step0))
        if first:
            print(f'resumed at step {step0}', flush=True)
    elif cfg.get('init_from'):  # a new run that starts from another run's weights, averaged flow weights and Adam moments
        ck = cfg.init_from
        model.load_state_dict(torch.load(f'{ck}/model_state_dict.pt', map_location=device, weights_only=True))
        flow_ema.load_state_dict(torch.load(f'{ck}/{EMA_FILE}', map_location=device, weights_only=True))
        opt.load_state_dict(torch.load(f'{ck}/state.pt', map_location='cpu', weights_only=False)['opt'])
        for group, base_lr, factor in zip(opt.param_groups, sched.base_lrs, sched.lr_lambdas):  # this run's learning rates, not the loaded ones
            group['initial_lr'], group['lr'] = base_lr, base_lr * factor(0)
        if first:
            print(f'starts from {ck}', flush=True)
    if cfg.compile:  # the heavy stacks, compiled in place so their weights keep their names; the averaged flow copy is left as it is
        # Dynamo's graph splitting for DistributedDataParallel fails on these shapes (torch 2.8: "'int' object has no attribute 'meta'",
        # as in scripts/dynamics/train_dynamics.py); off, each stack compiles as one graph and the gradients are still averaged
        torch._dynamo.config.optimize_ddp = False
        stacks = [model.flow, model.action_encoder] + ([] if model.in_pixels else [model.tokenizer.encoder, model.tokenizer.decoder])
        for stack in stacks:
            stack.compile(mode='default', dynamic=True)
    torch.manual_seed(cfg.seed + 1 + rank + step0)  # from here each process draws its own noise (flow noise levels, tokenizer sampling)
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(os.environ['LOCAL_RANK'])] if device.startswith('cuda') else None) if world > 1 else model

    amp = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if cfg.amp and device.startswith('cuda') else contextlib.nullcontext
    wb = None
    if cfg.use_wandb and first:
        import wandb
        wb = wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=OmegaConf.to_container(cfg), resume='allow', id=cfg.run_name)
    log = open(f'{run_dir}/log.jsonl', 'a') if first else None
    # what the next-frame eval reads from a checkpoint: which loader to use, and whether there is a tokenizer to score
    saved_config = {**OmegaConf.to_container(cfg), 'model_type': 'joint', 'pixel_space': model.in_pixels}

    tick = time.time()
    window_gen = torch.Generator().manual_seed(seed_at(step0) + 10 ** 6)  # its own stream, as the action model's trainer
    # probe_interval: every so many steps, the live-weight probe (0 = off); its batch is drawn once, the same on every relaunch
    probe = None
    if first and cfg.get('probe_interval'):
        probe_gen = torch.Generator().manual_seed(cfg.seed + 123)
        probe = draw(probe_gen, 32)  # whole frames, no window cut
    grad_max = {}  # the largest gradient norm of each part since the last log line (a spike between two lines still shows)
    # stop_after_min: a job with a time limit (the 2 h test queue) saves a checkpoint and stops after so many minutes; the next job resumes
    deadline = time.time() + 60 * cfg.stop_after_min if cfg.get('stop_after_min') else None
    stop = False  # also when a relaunch finds the run finished and the loop never runs
    model.train()
    for step in range(step0, cfg.n_updates + 1):
        opt.zero_grad(set_to_none=True)
        window, onto, x_near, s_near = draw(gen, batch_size)
        jitter = window_jitter(onto[:, -1], s_near, cfg.window_fraction, window_gen) if cfg.window_fraction else None  # None: nothing cut
        with amp():
            out = net(window, onto, x_near, s_near, window=jitter)
        out['loss'].backward()
        grad_norm = {name: torch.nn.utils.clip_grad_norm_(params, clip[name]).item() for name, params in weights.items()}
        grad_max = {name: max(g, grad_max.get(name, 0.0)) for name, g in grad_norm.items()}
        opt.step()
        sched.step()
        if first:  # every process holds the same weights after a step; one averaged copy is enough
            for averaged, current in zip(flow_ema.parameters(), model.flow.parameters()):
                averaged.lerp_(current.detach(), 1 - cfg.ema_decay)
        stop = False
        if deadline is not None and step % cfg.log_interval == 0 and 0 < step < cfg.n_updates:  # process 0's clock decides for all
            flag = torch.tensor([float(time.time() > deadline)], device=device)
            if world > 1:
                torch.distributed.broadcast(flag, 0)
            stop = flag.item() > 0

        if first and step % cfg.log_interval == 0:
            rec = {'step': step, **{k: out[k].item() for k in ('loss', 'flow', 'clean', 'recon', 'nce')},
                   'a_std': out['a'].float().std(0).mean().item(),  # spread of the action numbers over the batch: near 0 = the action collapsed
                   **{f'grad_{name}': g for name, g in grad_norm.items()},
                   **({f'grad_max_{name}': g for name, g in grad_max.items()} if probe is not None else {}),
                   'lr_flow': opt.param_groups[0]['lr'], 'it_s': cfg.log_interval / max(time.time() - tick, 1e-6) if step > step0 else 0.0}
            if jitter is not None:
                rec['window_share'] = (jitter[:, 0] != WHOLE).float().mean().item()
            if probe is not None and step % cfg.probe_interval == 0:
                model.eval()
                with amp():
                    rec.update(live_probe(model, probe))
                model.train()
            grad_max = {}
            if device.startswith('cuda'):
                rec['mem_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
            tick = time.time()
            print(' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
            log.write(json.dumps(rec) + '\n')
            log.flush()
            if wb:
                wb.log(rec, step=step)

        # early_ckpt_until: up to this step, a checkpoint and the held-out check every early_ckpt_interval steps (a new dataset's first steps)
        early = step <= cfg.get('early_ckpt_until', 0) and step % cfg.get('early_ckpt_interval', cfg.ckpt_interval) == 0
        if first and step > 0 and (step % cfg.ckpt_interval == 0 or early or step == cfg.n_updates or stop):
            ck = f'{ckpt_dir}/step_{step}'
            os.makedirs(ck, exist_ok=True)
            torch.save(model.state_dict(), f'{ck}/model_state_dict.pt')
            torch.save(flow_ema.state_dict(), f'{ck}/{EMA_FILE}')
            torch.save({'config': saved_config, 'step': step, 'opt': opt.state_dict(), 'sched': sched.state_dict()}, f'{ck}/state.pt.saving')
            os.replace(f'{ck}/state.pt.saving', f'{ck}/state.pt')  # state.pt appears only once complete: a job killed mid-save resumes from the checkpoint before
        if first and step > 0 and (step % cfg.ckpt_interval == 0 or early or step == cfg.n_updates):  # not on a time stop
            check = pusht.heldout_check if on_pusht else heldout_check
            rec = {'step': step, **check(model, flow_ema, device, f'{viz_dir}/samples_step_{step}.png', cfg.heldout_windows, cfg.sample_steps)}
            print('HELDOUT ' + json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n')
            log.flush()
            if wb:
                wb.log({k: v for k, v in rec.items() if k != 'step'}, step=step)
            tick = time.time()
        if stop:
            break
    if first:
        print(f'STOPPED at step {step} (time limit), relaunch to continue' if stop else 'DONE', flush=True)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
