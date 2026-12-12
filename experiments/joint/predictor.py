"""A joint checkpoint as the three objects the next-frame eval drives (scripts/eval/eval_next_frame.py; utils/inference_utils.py
load_models): a tokenizer, an action model and a flow model.

    tokens  = tokenizer.encode(window)       every past frame moved by its measured shift onto the next frame, then tokenized
    actions = action_model.encode(window)    the action of the last pair, zeros on the past transitions
    sample  = flow.forward_inference(past tokens, 1, 32 Euler steps, conditioning=actions)
    frame   = tokenizer.decode(sample)

The window must be the model's own: 3 past frames + the true next frame (the eval's --decode context --action-mode lam).
"""

import os

import torch
import torch.nn as nn

from experiments.joint.model import JointModel
from experiments.small_action.shift import best_shift, shift_frames

EMA_FILE = 'ema_flow_state_dict.pt'
MODEL_KEYS = ('side', 'action_dim', 'latent_dim', 'tokenizer_blocks', 'flow_blocks', 'embed_dim', 'num_heads', 'hidden_dim',
              'kl_weight', 'fm_shift', 'focal_gamma', 'error_weight', 'contrastive_weight', 'temperature')


def model_kwargs(cfg):
    newer = {'clean_weight': 1.0, 'cut_action_gradient': False, 'clean_trains_decoder': True, 'focal_cap': None, 'consistent_target': False,
             'hide_border': True}  # keys older checkpoints do not have, with the values they trained with
    return {**{k: cfg[k] for k in MODEL_KEYS}, **{k: cfg.get(k, default) for k, default in newer.items()}}


def shifts_onto_next(frames):
    # frames: [B, T, 3, H, W] in [-1, 1] -> the measured shift of each past frame onto the last frame [B, T-1, 2]: the one-step
    # shifts between neighbours, summed along the way (as experiments/joint/data.py does from the shift tables)
    unit = (frames.float() + 1) / 2
    steps = torch.stack([best_shift(unit[:, k], unit[:, k + 1]) for k in range(frames.shape[1] - 1)], 1)  # [B, T-1, 2]
    return steps.flip(1).cumsum(1).flip(1)


def align(frames):
    # frames: [B, T, 3, H, W] in [-1, 1] -> the same with every past frame moved onto the last one
    onto = shifts_onto_next(frames)
    past = [shift_frames(frames[:, k].float(), onto[:, k]) for k in range(frames.shape[1] - 1)]
    return torch.stack([*past, frames[:, -1].float()], 1)


class AlignedTokenizer(nn.Module):
    continuous = True  # no codes: the flow model's samples are decoded as they are

    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def encode(self, frames):
        return self.model.tokens(align(frames))  # [B, T, P, L]

    @torch.no_grad()
    def decode(self, tokens):
        return self.model.frames_of(tokens)  # [B, T, 3, H, W]


class NoCodes:
    # the eval records a discrete action code per window; these actions are 8 real numbers, so every window gets code 0
    codebook_size = 1

    def get_indices_from_latents(self, actions, dim=-1):
        return torch.zeros(actions.shape[:-1], dtype=torch.long, device=actions.device)


class LastPairActions(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model, self.quantizer = model, NoCodes()

    @torch.no_grad()
    def encode(self, frames):
        a = self.model.window_action(align(frames))  # [B, A]
        return self.model.conditioning(a, frames.shape[1])  # [B, T-1, A]


def eval_parts(model):
    # -> (tokenizer, action model, flow model) around one joint model; model.flow should hold the weights to sample with
    return AlignedTokenizer(model), LastPairActions(model), model.flow


def load_joint(checkpoint, device):
    # checkpoint: results/<run>/joint/checkpoints/step_N -> eval_parts of its model, the flow transformer on its EMA weights
    cfg = torch.load(f'{checkpoint}/state.pt', map_location='cpu', weights_only=False)['config']
    model = JointModel(**model_kwargs(cfg))
    model.load_state_dict(torch.load(f'{checkpoint}/model_state_dict.pt', map_location='cpu', weights_only=True))
    if os.path.exists(f'{checkpoint}/{EMA_FILE}'):
        model.flow.load_state_dict(torch.load(f'{checkpoint}/{EMA_FILE}', map_location='cpu', weights_only=True))
    return eval_parts(model.to(device).eval())


@torch.no_grad()
def predict_next(parts, frames, num_steps):
    # parts: eval_parts; frames: [B, T, 3, H, W] in [-1, 1], 3 past + the true next frame -> a sample of the next frame [B, 3, H, W]
    tokenizer, action_model, flow = parts
    tokens = tokenizer.encode(frames)
    sample = flow.forward_inference(tokens[:, :-1], 1, num_steps, conditioning=action_model.encode(frames))
    return tokenizer.decode(sample)[:, -1].clamp(-1, 1)
