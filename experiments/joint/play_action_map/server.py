"""Play Zelda with the joint pixel world model trained on the flow loss only, one frame per input, with a 2-D map of its actions.

    PYTHONPATH="$PWD" ./.venv/bin/python experiments/joint/play_action_map/server.py \\
        --checkpoint results/joint_pixel_flow_only_three_fixes/joint/checkpoints/step_200000        ->  http://127.0.0.1:8793

actions.json and map.json hold this checkpoint's own key actions and action PCA (build_map.py); another checkpoint needs its own.
A step takes a key's label or any 8-number vector (a point clicked on the map: PCA mean + two coordinates along the shown axes).

One step:
    context = the last 3 frames [3, 3, 128, 128] in [-1, 1] (a held-out start scene, then the model's own frames)
    a       = the mean 8-number action of the pressed control (actions.json: this model's real actions per judged label)
    tokens  = 4x4 pixel patches of the context        (camera shift assumed 0: past frames are not moved)
    sample  = flow.forward_inference(tokens, 1, num_steps, conditioning=[0, 0, a])
    frame   = the patches put back, clamped to [-1, 1]; it joins the context, the oldest frame leaves

Standard library HTTP server only; one model, one lock, many sessions (one per browser tab).
"""

import argparse
import base64
import io
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import h5py
import numpy as np
import torch
from PIL import Image

from evaluation.windows import load_window_batch, to_model_range
from experiments.joint.predictor import align, load_joint
from experiments.small_action.eval import TEST_H5, subset_windows

HERE = os.path.dirname(os.path.abspath(__file__))
GAP = 4  # stored rows between the frames of a training window (load_window_batch(..., 3, 4) in train.py heldout_check)
CONTEXT = 3
STEP_CHOICES = (2, 4, 8, 16, 32)


def to_png(frame, scale=1):
    # frame: [3, H, W] in [-1, 1] -> PNG bytes
    img = Image.fromarray(((frame.float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def b64png(frame):
    return 'data:image/png;base64,' + base64.b64encode(to_png(frame)).decode()


class World:
    def __init__(self, checkpoint, device, n_scenes):
        self.device = torch.device(device)
        tokenizer, _, flow = load_joint(checkpoint, self.device)
        self.model = tokenizer.model  # JointModel, flow on its EMA weights
        self.flow = flow
        self.step_count = int(torch.load(f'{checkpoint}/state.pt', map_location='cpu', weights_only=False).get('step', 0))
        self.lock = threading.RLock()  # re-entrant: requests hold it around all GPU work (MPS breaks on concurrent threads)
        actions = json.load(open(f'{HERE}/actions.json'))
        self.ranges = actions.pop('_range')
        self.actions = actions
        self.scenes = self.load_scenes(n_scenes)
        self.sessions = {}

    def load_scenes(self, n):
        # evenly spaced held-out dev windows -> [{id, block, start, frames [3, 3, H, W] aligned onto the last one}]
        windows = subset_windows('dev')
        picks = windows[:: max(1, len(windows) // (2 * n))]
        with h5py.File(TEST_H5, 'r') as f:
            x = to_model_range(load_window_batch(f['frames'], picks, CONTEXT - 1, GAP), self.device)  # [2n, 3, 3, H, W]
        lit = (x.mean((2, 3, 4)) > -0.6).all(1).cpu()  # skip black / fading screens
        keep = torch.nonzero(lit).flatten()
        keep = keep[torch.linspace(0, len(keep) - 1, min(n, len(keep))).round().long()]
        picks, x = [picks[k] for k in keep.tolist()], x[keep.to(x.device)]
        x = align(x)  # the two older frames moved onto the third by their measured shifts, as in training
        return [{'id': i, 'block': int(b), 'start': int(s), 'frames': x[i]} for i, (b, s) in enumerate(picks)]

    def action_vector(self, label=None, vector=None):
        if vector is not None:
            assert len(vector) == 8
            return torch.tensor([float(v) for v in vector], device=self.device)
        entry = self.actions[label or 'STANDING']
        # the camera is held still here, so a key uses its mean over still-camera examples when it has enough of them
        return torch.tensor(entry.get('mean_still', entry['mean']), device=self.device)

    @torch.no_grad()
    def step(self, session, a, num_steps, seed=None):
        context = session['context']  # [3, 3, H, W]
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed) + session['t'])
        with self.lock:
            t0 = time.perf_counter()
            tokens = self.model.tokens(context[None])  # [1, 3, P, 48]
            cond = self.model.conditioning(a[None], CONTEXT + 1)  # [1, 3, 8]: zeros, zeros, a
            sample = self.flow.forward_inference(tokens, 1, num_steps, conditioning=cond, generator=gen)
            frame = self.model.frames_of(sample)[0, -1].clamp(-1, 1)  # [3, H, W]
            if self.device.type == 'mps':
                torch.mps.synchronize()
            ms = (time.perf_counter() - t0) * 1000
        session['context'] = torch.cat([context[1:], frame[None]], 0)
        session['t'] += 1
        return frame, ms

    def new_session(self, scene_id):
        sid = uuid.uuid4().hex[:12]
        self.sessions[sid] = {'scene': scene_id, 'context': self.scenes[scene_id]['frames'].clone(), 't': 0}
        if len(self.sessions) > 64:  # drop the oldest
            self.sessions.pop(next(iter(self.sessions)))
        return sid


def make_handler(holder, default_steps):
    class Handler(BaseHTTPRequestHandler):
        @property
        def world(self):
            return holder['world']

        def log_message(self, *args):
            pass

        def send(self, code, body, ctype='application/json'):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path in ('/', '/index.html'):
                return self.send(200, open(f'{HERE}/index.html', 'rb').read(), 'text/html; charset=utf-8')
            if path == '/api/map':
                return self.send(200, open(f'{HERE}/map.json', 'rb').read())
            if path == '/api/info':
                return self.send(200, {'actions': self.world.actions, 'ranges': self.world.ranges, 'steps': STEP_CHOICES,
                                       'default_steps': default_steps, 'device': self.world.device.type, 'checkpoint_step': self.world.step_count,
                                       'scenes': [{'id': s['id'], 'block': s['block'], 'start': s['start']} for s in self.world.scenes]})
            if path.startswith('/api/thumb/'):
                sid = int(path.rsplit('/', 1)[1])
                with self.world.lock:
                    png = to_png(self.world.scenes[sid]['frames'][-1])
                return self.send(200, png, 'image/png')
            self.send(404, {'error': 'not found'})

        def do_POST(self):
            with self.world.lock:  # one request at a time on the GPU
                return self.post()

        def post(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                path = self.path.split('?')[0]
                if path == '/api/start':  # {scene} -> {session, frames: the 3 context frames}
                    scene = int(body.get('scene', 0))
                    sid = self.world.new_session(scene)
                    return self.send(200, {'session': sid, 'frames': [b64png(f) for f in self.world.scenes[scene]['frames']]})
                if path == '/api/reset':  # {session} -> the same scene again
                    s = self.world.sessions[body['session']]
                    s['context'], s['t'] = self.world.scenes[s['scene']]['frames'].clone(), 0
                    return self.send(200, {'session': body['session'], 'frames': [b64png(f) for f in s['context']]})
                if path == '/api/step':  # {session, label | vector, steps, seed?} -> {frame, ms, t}
                    s = self.world.sessions.get(body.get('session'))
                    if s is None:
                        return self.send(410, {'error': 'unknown session, start again'})
                    steps = int(body.get('steps', default_steps))
                    assert 1 <= steps <= 64
                    a = self.world.action_vector(body.get('label'), body.get('vector'))
                    frame, ms = self.world.step(s, a, steps, body.get('seed'))
                    return self.send(200, {'frame': b64png(frame), 'ms': round(ms, 1), 't': s['t'],
                                           'vector': [round(v, 4) for v in a.tolist()]})
                self.send(404, {'error': 'not found'})
            except Exception as e:  # noqa: BLE001 - report to the page
                self.send(400, {'error': f'{type(e).__name__}: {e}'})

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='a joint checkpoint directory (model_state_dict.pt, ema_flow_state_dict.pt, state.pt)')
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8793)
    p.add_argument('--scenes', type=int, default=24, help='number of held-out start scenes')
    p.add_argument('--steps', type=int, default=8, help='default Euler steps (the eval uses 32)')
    args = p.parse_args()
    holder = {}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(holder, args.steps))  # bind first: a busy port fails fast
    world = World(args.checkpoint, args.device, args.scenes)
    # warm up the kernels so the first key press is not slow
    sid = world.new_session(0)
    world.step(world.sessions[sid], world.action_vector('STANDING'), 2)
    world.sessions.pop(sid)
    print(f'ready on {args.device}: http://{args.host}:{args.port}', flush=True)
    holder['world'] = world
    server.serve_forever()


if __name__ == '__main__':
    main()
