"""Checks of the joint model's new logic, on random tensors, CPU, a few seconds:  python experiments/joint/check.py

  1. summed one-step shifts move a frame as the direct shift does (whole-pixel scrolls)
  2. the gradient rule: which losses reach which part, per side
  3. the strip stays in both prediction losses at weight 1 at most; a cut window is scored inside the window only
  4. a training step and a sampled frame have the right shapes on the three sides
  5. Push-T: a pair window with zero shifts is left as it is, the flow loss alone reaches both parts, InfoNCE is skipped,
     and hide_border=False lets the action encoder see the border
"""

import torch

from experiments.joint.model import SIDES, JointModel, all_pixels_in_token, any_pixel_in_token, clean_frame_weights, scored_and_strip
from experiments.joint.predictor import align, eval_parts, predict_next, shifts_onto_next
from experiments.small_action.model import WHOLE, window_corner

SMALL = dict(tokenizer_blocks=1, flow_blocks=1, embed_dim=48, num_heads=4, hidden_dim=64)


def scrolling_window(step=(0, 5), n=4, batch=2):
    # a window filmed by a camera that scrolls `step` px per frame over one random scene -> [batch, n, 3, 128, 128] in [-1, 1]
    scene = torch.rand(batch, 3, 256, 256) * 2 - 1
    crops = [scene[:, :, 64 - k * step[0]:192 - k * step[0], 64 - k * step[1]:192 - k * step[1]] for k in range(n)]
    return torch.stack(crops, 1)


def batch(window_cut=False):
    frames = scrolling_window()
    onto = shifts_onto_next(frames)
    x_near, s_near = frames[:, -1], onto[:, -1]
    jitter = torch.zeros(len(frames), 2, dtype=torch.long) if window_cut else None
    return frames, onto, x_near, s_near, jitter


def check_summed_shifts():
    frames = scrolling_window(step=(0, 5))
    onto = shifts_onto_next(frames)
    assert torch.equal(onto[0], torch.tensor([[0., 15.], [0., 10.], [0., 5.]])), onto[0]
    aligned = align(frames)
    for k in range(3):  # outside the band its shift reveals, a moved past frame is the next frame
        known = slice(int(onto[0, k, 1]), 128)
        assert torch.allclose(aligned[:, k, :, :, known], frames[:, -1, :, :, known], atol=1e-5), k
    print('1. summed shifts: ok')


def reaches(loss, module):
    grads = torch.autograd.grad(loss, list(module.parameters()), retain_graph=True, allow_unused=True)
    return any(g is not None and g.abs().sum() > 0 for g in grads)


def check_gradient_rule():
    for side in SIDES:
        torch.manual_seed(0)
        model = JointModel(side, **SMALL)
        torch.nn.init.normal_(model.flow.output_mlp.weight, std=0.02)  # the zero-init head would hide every gradient into the action
        out = model(*batch())
        expected = {  # loss -> (flow transformer, action encoder, tokenizer decoder, tokenizer encoder)
            'flow': (True, True, False, side == 'latent_latent_actions'),
            'clean': (True, True, side != 'pixel', side == 'latent_latent_actions'),
            'nce': (False, True, False, side == 'latent_latent_actions'),
        }
        if side != 'pixel':
            expected['recon'] = (False, False, True, True)
        for name, want in expected.items():
            parts = [model.flow, model.action_encoder]
            parts += [model.tokenizer.decoder, model.tokenizer.encoder] if side != 'pixel' else []
            got = tuple(reaches(out[name], part) for part in parts)
            assert got == want[:len(parts)], (side, name, got, want)
    print('2. gradient rule: ok')


def check_masks_and_weights():
    s = torch.tensor([[0., 5.], [0., 5.]])
    jitter = torch.tensor([[WHOLE, WHOLE], [0, 0]])
    scored, strip = scored_and_strip(s, window_corner(s, jitter))
    assert scored[0].all() and strip[0, 0, :, :5].all() and not strip[0, 0, :, 5:].any()  # whole: all scored, strip = 5 columns
    assert scored[1].sum() == 96 * 96 and not strip[1].any()  # cut: the 96 px window, no strip in it
    assert any_pixel_in_token(strip)[0].view(32, 32)[:, :2].all() and any_pixel_in_token(strip)[0].sum() == 64  # 5 px -> 2 token columns
    assert all_pixels_in_token(scored)[1].sum() == 24 * 24
    a, b = torch.rand(2, 3, 128, 128), torch.rand(2, 3, 128, 128)
    w = clean_frame_weights(a, b, scored, strip)
    assert (w[0, 0, :, :5] == 1).all() and (w[0, 0, :, 5:] >= 1).all() and w[1, 0, :16].sum() == 0
    print('3. strip and window: ok')


def check_shapes():
    for side in SIDES:
        model = JointModel(side, **SMALL)
        out = model(*batch(window_cut=True))
        assert out['loss'].ndim == 0 and torch.isfinite(out['loss']) and out['a'].shape == (2, 8), side
        sample = predict_next(eval_parts(model.eval()), scrolling_window(), num_steps=2)
        assert sample.shape == (2, 3, 128, 128), side
    print('4. shapes: ok')


def check_pusht():
    from experiments.joint.pusht import predict_pair
    from experiments.small_action.shift import shift_frames
    pair = torch.rand(2, 2, 3, 128, 128) * 2 - 1
    assert torch.allclose(shift_frames(pair[:, 0], torch.zeros(2, 2)), pair[:, 0], atol=1e-5)  # a zero shift moves nothing
    torch.manual_seed(0)
    model = JointModel('pixel', action_dim=4, contrastive_weight=0.0, clean_weight=0.0, consistent_target=True, hide_border=False, **SMALL)
    torch.nn.init.normal_(model.flow.output_mlp.weight, std=0.02)
    out = model(pair, torch.zeros(2, 1, 2), None, None)  # no contrastive pair
    assert out['a'].shape == (2, 4) and out['nce'] == 0 and out['clean'] == 0 and torch.equal(out['loss'], out['flow'])
    assert reaches(out['loss'], model.flow) and reaches(out['loss'], model.action_encoder)
    border = pair.clone()
    border[:, 1, :, :4] = -border[:, 1, :, :4]  # a change in the outer 12 px only
    for hide, changes in ((False, True), (True, False)):
        model.action_encoder.hide_border = hide
        a, b = model.window_action(pair), model.window_action(border)
        assert (not torch.allclose(a, b)) == changes, hide
    assert predict_pair(model.eval(), model.flow, pair, num_steps=2).shape == (2, 3, 128, 128)
    print('5. Push-T pairs: ok')


if __name__ == '__main__':
    check_summed_shifts()
    check_gradient_rule()
    check_masks_and_weights()
    check_shapes()
    check_pusht()
