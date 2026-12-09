"""Joint training on Zelda: the action encoder, the next-frame predictor and (in latent space) the tokenizer learn in one run.

Three layouts, picked by `side`:
    latent_pixel_actions   tokenizer + action encoder on pixels  + flow transformer on latents       (velocity prediction)
    pixel                  no tokenizer, action encoder on pixels + flow transformer on 4x4 pixel patches (clean-frame prediction)
    latent_latent_actions  tokenizer + action encoder on latents + flow transformer on latents       (velocity prediction)

One training window is 3 past frames + the next frame. Every past frame is first moved by its measured camera shift onto the next
frame (experiments/small_action/shift.py), then, for half of the windows, the same 96 px window is cut in all four frames.

    z        = tokenizer latents of the four frames            (pixel side: their 4x4 pixel patches)
    a        = ActionEncoder(frame t, next frame)              (8 numbers; pixels, or the two latent grids)
    v^       = FlowTransformer(3 past z clean, next z noised, a)
    z^       = noised next z + noise level * v^                (one-step guess of the clean next z)
    x^       = TokenizerDecoder(z^)                            (pixel side: the patches put back)

    loss = flow loss(v^, v) + clean_weight * clean-frame loss(x^, next frame) + reconstruction(tokenizer) + 1e-4 * contrastive(a)

Gradient rule: a loss never moves its own target or the predictor's context, but it flows back through the action. So the flow
transformer reads z detached; on the latent-action side the action encoder reads z with gradient, which is the only path from the
prediction losses into the tokenizer's encoder.

Sizes in plain numbers: frames 128 px, 32 x 32 tokens per frame, 16 numbers per latent token (48 per pixel token), 8 action numbers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.small_action.model import ERROR_FLOOR, HIDDEN_MARGIN, WINDOW, ActionEncoder, window_canvas, window_corner
from experiments.small_action.shift import known_pixels, shift_frames
from models.como import _init, info_nce
from models.flow_dynamics import FlowDynamicsModel
from models.pixel_patches import PixelPatches
from models.video_tokenizer import VideoTokenizer

SIDES = ('latent_pixel_actions', 'pixel', 'latent_latent_actions')
FRAME, PATCH = 128, 4
GRID = FRAME // PATCH  # 32 tokens per side


class LatentActionEncoder(ActionEncoder):
    """The pixel ActionEncoder's transformer, queries and heads, reading the tokenizer's latents of the two frames instead of conv
    features: (latents of frame t, latents of the next frame) [B, 1024, L] x 2 -> a [B, A]."""

    def __init__(self, action_dim, latent_dim, dim=256):
        super().__init__(action_dim, dim=dim)
        self.stem = None  # no conv stem: the tokenizer's encoder plays its part
        self.proj = nn.Linear(3 * latent_dim, dim)
        _init(self.proj)

    def tokens(self, z_t, z_next):
        # -> [B, Q + 1024, E]: queries first, position embedding added
        z_t, z_next = hide_margin_tokens(z_t), hide_margin_tokens(z_next)
        tokens = self.proj(torch.cat([z_t, z_next, z_next - z_t], -1))  # [B, 1024, E]
        queries = self.queries.expand(tokens.shape[0], -1, -1)  # [B, Q, E]
        return torch.cat([queries, tokens], 1) + self.pos


def hide_margin_tokens(z, margin=HIDDEN_MARGIN // PATCH):
    # z: [B, 1024, L] -> the same with the tokens of the outer 12 px set to 0, as hide_margin does on pixels. Weaker than on pixels:
    # the tokenizer's attention can carry the width of the revealed strip into the inner tokens
    grid = z.view(z.shape[0], GRID, GRID, -1)
    mask = torch.zeros(1, GRID, GRID, 1, device=z.device, dtype=z.dtype)
    mask[:, margin:-margin, margin:-margin] = 1
    return (grid * mask).flatten(1, 2)


def scored_and_strip(s, corner):
    # s: the last pair's shift [B, 2]; corner: its window's corner [B, 2] (-1 = whole) or None ->
    #   scored [B, 1, H, W] float: the pixels the prediction losses count. Whole window: every pixel. Cut window: the 96 px window
    #   strip  [B, 1, H, W] bool: the scored pixels the shift reveals (not in frame t). None on a cut window: its jitter keeps it clear
    strip = ~known_pixels(s).unsqueeze(1)  # [B, 1, H, W]
    scored = torch.ones_like(strip, dtype=torch.float)
    if corner is None:
        return scored, strip
    margin = (FRAME - WINDOW) // 2
    centre = torch.zeros_like(scored[:1])
    centre[..., margin:margin + WINDOW, margin:margin + WINDOW] = 1
    cut = (corner[:, 0] >= 0)[:, None, None, None]  # [B, 1, 1, 1]
    return torch.where(cut, centre, scored), strip & ~cut


def clean_frame_weights(aligned_t, target, scored, strip, strength=1.0):
    # the action model's error weights (small_action/model.py pixel_weights), with the strip kept at weight 1:
    #   e    = |frame t moved by the shift - next frame|, mean over colours           [B, 1, H, W], no gradient
    #   mean = mean of e over the scored pixels outside the strip                     [B, 1, 1, 1]
    #   w    = 1 + strength * e / mean outside the strip;  1 on the strip (1 + e / mean capped at 1);  0 outside the scored pixels
    rest = scored * (~strip).float()
    error = (aligned_t - target).abs().mean(1, keepdim=True).detach()
    mean = (error * rest).sum((2, 3), keepdim=True) / rest.sum((2, 3), keepdim=True).clamp(min=1)
    weight = 1 + strength * error / mean.clamp(min=ERROR_FLOOR)
    return scored * torch.where(strip, torch.ones_like(weight), weight)


def weighted_mse(pred, target, weight):
    # pred, target: [B, 3, H, W]; weight: [B, 1, H, W] -> sum_p w_p |pred_p - target_p|^2 / (3 sum_p w_p)
    return ((pred.float() - target).pow(2) * weight).sum() / (weight.sum() * 3).clamp(min=1)


def any_pixel_in_token(mask):
    # mask: [B, 1, H, W] bool -> [B, P] bool, the tokens holding at least one such pixel
    return F.max_pool2d(mask.float(), PATCH).flatten(1) > 0


def all_pixels_in_token(mask):
    # mask: [B, 1, H, W] float 0/1 -> [B, P] float, the tokens made of such pixels only
    return (F.avg_pool2d(mask, PATCH).flatten(1) == 1).float()


class JointModel(nn.Module):
    def __init__(self, side, action_dim=8, latent_dim=16, tokenizer_blocks=8, flow_blocks=12, embed_dim=256, num_heads=8, hidden_dim=512,
                 kl_weight=1e-6, fm_shift=3.0, focal_gamma=1.0, error_weight=1.0, contrastive_weight=1e-4, temperature=0.1,
                 clean_weight=1.0, cut_action_gradient=False, clean_trains_decoder=True, focal_cap=None,
                 consistent_target=False, hide_border=True):
        super().__init__()
        assert side in SIDES, side
        self.side, self.action_dim = side, action_dim
        self.in_pixels = side == 'pixel'
        self.actions_from_latents = side == 'latent_latent_actions'
        self.error_weight, self.contrastive_weight, self.temperature = error_weight, contrastive_weight, temperature
        self.cut_action_gradient = cut_action_gradient  # latent actions: the action encoder reads the latents detached
        self.clean_trains_decoder = clean_trains_decoder  # False: the clean-frame loss goes through the decoder without updating it
        self.clean_weight = clean_weight  # 0: no clean-frame loss, so no prediction loss reaches the tokenizer's decoder

        if self.in_pixels:
            self.tokenizer = PixelPatches(PATCH)  # no weights: a frame <-> its 4x4 pixel patches, 48 numbers per token
            token_dim = self.tokenizer.latent_dim
        else:
            self.tokenizer = VideoTokenizer((FRAME, FRAME), PATCH, embed_dim, num_heads, hidden_dim, tokenizer_blocks, latent_dim,
                                            per_frame=False, bottleneck='kl', kl_weight=kl_weight)
            token_dim = latent_dim
        # hide_border (pixel actions): grey the outer 12 px of both frames before the action encoder reads them (False on Push-T)
        self.action_encoder = (LatentActionEncoder(action_dim, latent_dim) if self.actions_from_latents else
                               ActionEncoder(action_dim, hide_border=hide_border))
        # latents: velocity prediction with a velocity loss. Pixels: clean-frame prediction, the loss still on the velocity
        self.flow = FlowDynamicsModel((FRAME, FRAME), PATCH, embed_dim, num_heads, hidden_dim, flow_blocks, latent_dim=token_dim,
                                      conditioning_dim=action_dim, fm_pred='x' if self.in_pixels else 'v', fm_shift=fm_shift,
                                      round_latents=False, token_loss='focal', focal_gamma=focal_gamma, focal_cap=focal_cap,
                                      consistent_target=consistent_target)

    # ------------------------------------------------------------------ the pieces, shared by training and sampling
    def tokens(self, frames):
        # frames: [B, T, 3, H, W] in [-1, 1], already aligned -> the flow transformer's tokens [B, T, P, L], without tokenizer noise
        return self.tokenizer.encode(frames)

    def frames_of(self, tokens, train_decoder=True):
        # tokens: [B, T, P, L] -> frames [B, T, 3, H, W]. train_decoder False: the same frames, computed with the decoder's weights
        # detached, so a loss on them still reaches the tokens but does not update the decoder
        if train_decoder:
            return self.tokenizer.decode(tokens)
        weights = {name: w.detach() for name, w in self.tokenizer.decoder.named_parameters()}
        return torch.func.functional_call(self.tokenizer.decoder, weights, (tokens * self.tokenizer.latent_scale,))

    def query_outputs(self, frame_t, frame_next):
        # a pair as pixels [B, 3, H, W] x 2 -> the action encoder's query outputs [B, Q, E]. Used by the contrastive branches, whose
        # pairs have no window of past frames: on the latent-action side they are tokenized as a two-frame clip, while the action
        # itself is read from the last two frames of the four-frame window (the tokenizer attends over time, so the latents differ a little)
        if not self.actions_from_latents:
            return self.action_encoder.query_outputs(frame_t, frame_next)
        z = self.tokens(torch.stack([frame_t, frame_next], 1))  # [B, 2, P, L]: the pair as a two-frame clip
        return self.action_encoder.query_outputs(z[:, 0], z[:, 1])

    def window_action(self, aligned):
        # aligned: [B, T, 3, H, W] a whole aligned window -> a [B, A] of its last pair, as training computes it (sampling)
        if not self.actions_from_latents:
            return self.action_encoder(aligned[:, -2], aligned[:, -1])
        z = self.tokens(aligned)  # [B, T, P, L]
        return self.action_encoder(z[:, -2], z[:, -1])

    def conditioning(self, a, n_frames):
        # a: [B, A] -> the flow transformer's actions [B, T-1, A]: a drives the next frame, the past frames get no action (zeros)
        none = torch.zeros(a.shape[0], n_frames - 2, a.shape[1], device=a.device, dtype=a.dtype)
        return torch.cat([none, a[:, None]], 1)

    # ------------------------------------------------------------------ training
    def contrastive_loss(self, a, x_t, x_next, x_near, s, s_near, window):
        # InfoNCE on a, as the action model: positive = a(t, a frame next to the next one), negative = the reversed a(next, t). The two
        # extra branches run without gradient up to the query outputs and only train the merge and action heads
        cut = (lambda x, shift: window_canvas(x, window_corner(shift, window))) if window is not None else (lambda x, shift: x)
        with torch.no_grad():
            q_pos = self.query_outputs(cut(shift_frames(x_t, s_near), s_near), cut(x_near, s_near))
            q_neg = self.query_outputs(cut(shift_frames(x_next, -s), -s), cut(x_t, -s))
        return info_nce(a, self.action_encoder.merge(q_pos), self.action_encoder.merge(q_neg), self.temperature)

    def forward(self, frames, shifts, x_near, s_near, window=None, noise_level=None):
        # frames: [B, T, 3, H, W] in [-1, 1], 3 past frames then the next frame, as stored (not aligned)
        # shifts: [B, T-1, 2] the measured shift (dy, dx) of each past frame onto the next frame
        # x_near: [B, 3, H, W] a stored frame just before or after the next frame, s_near [B, 2] its shift from frame t (contrastive positive)
        # window: None, or the jitter of each sample's 96 px window [B, 2] long (small_action/train.py window_jitter; WHOLE = not cut)
        # noise_level: None = the flow draws a noise level per sample; a number = that level for all (the live-weight probe)
        T = frames.shape[1]
        x_t, x_next, s = frames[:, -2], frames[:, -1], shifts[:, -1]
        corner = window_corner(s, window) if window is not None else None
        cut = (lambda x: window_canvas(x, corner)) if corner is not None else (lambda x: x)

        # 1. align: each past frame moved by its own shift onto the next frame, then the same window cut in all four
        past = [cut(shift_frames(frames[:, k], shifts[:, k])) for k in range(T - 1)]
        aligned = torch.stack([*past, cut(x_next)], 1)  # [B, T, 3, H, W]
        aligned_t, target = aligned[:, -2], aligned[:, -1]
        scored, strip = scored_and_strip(s, corner)  # [B, 1, H, W] x 2

        # 2. tokens of the four frames; in latent space the tokenizer is trained to reconstruct them
        if self.in_pixels:
            z = self.tokenizer.encode(aligned)  # [B, T, P, 48]
            recon = torch.zeros((), device=frames.device)
        else:
            encoded = self.tokenizer.encoder(aligned)  # [B, T, P, 2 L]: mean and log variance
            recon, _ = self.tokenizer.reconstruct(aligned, encoded)  # smooth-L1 + kl_weight * KL, over whole frames (a cut window's grey border too)
            mean = self.tokenizer._bottleneck(encoded)[1]  # [B, T, P, L] the latents without their sampling noise
            z = mean / self.tokenizer.latent_scale  # unit RMS, what tokenizer.encode returns

        # 3. the action, from the last pair. On latents its gradient reaches the tokenizer's encoder (unless cut); on pixels nothing does
        if self.actions_from_latents:
            z_read = z.detach() if self.cut_action_gradient else z
            a = self.action_encoder(z_read[:, -2], z_read[:, -1])  # [B, A]
        else:
            a = self.action_encoder(aligned_t, target)  # [B, A]

        # 4. flow matching on the next frame's tokens. z enters detached: the flow losses never move their target or context
        _, (z_guess, _, _), flow = self.flow(z.detach(), conditioning=self.conditioning(a, T),
                                             loss_mask=all_pixels_in_token(scored), strip_mask=any_pixel_in_token(strip),
                                             noise_level=noise_level)

        # 5. the one-step guess of the clean next frame, in pixels, against the next frame. (Pixel side: the guess is the transformer's
        #    own clean-frame output, except under noise level 0.05, the flow model's t_eps, where it is pulled towards the noised frame.)
        if self.clean_weight > 0:
            context = z[:, :-1].detach()  # [B, T-1, P, L]
            guess = self.frames_of(torch.cat([context, z_guess[:, None].to(context.dtype)], 1),
                                   train_decoder=self.in_pixels or self.clean_trains_decoder)[:, -1]  # [B, 3, H, W]
            clean = weighted_mse(guess, target, clean_frame_weights(aligned_t, target, scored, strip, self.error_weight))
        else:
            clean = torch.zeros((), device=frames.device)

        # the contrastive branches run only when the loss counts (at weight 0 they would only feed the log; x_near may then be None)
        nce = self.contrastive_loss(a, x_t, x_next, x_near, s, s_near, window) if self.contrastive_weight > 0 else torch.zeros((), device=frames.device)
        return {'loss': flow + self.clean_weight * clean + recon + self.contrastive_weight * nce,
                'flow': flow, 'clean': clean, 'recon': recon, 'nce': nce, 'a': a}
