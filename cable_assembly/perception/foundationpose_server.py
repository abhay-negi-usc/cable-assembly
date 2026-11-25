"""The FoundationPose estimator (~/abhay_ws/FoundationPose-abhay: NVlabs' model-based FoundationPose, its refiner and
scorer networks, render-and-compare on the part's coloured mesh), kept loaded in a process of its own -- for the HELD
plug's in-hand pose (pose6d.in_hand.foundationpose; the user, 2026-11-23: "update the in-hand pose estimator with the
implementation of ~/abhay_ws/FoundationPose-abhay").

    <foundationpose env python> -u foundationpose_server.py --repo ~/abhay_ws/FoundationPose-abhay \
        --mesh usb_plug=assets/objects/usb_plug/usb_plug.ply [--mesh usb_socket=...] [--max_batch 32]

WHY A PROCESS OF ITS OWN: it runs in the `foundationpose` env (its torch, nvdiffrast, pytorch3d, the repo's mycpp),
which the `cable` env cannot import; loading its two networks takes a few seconds and the first registration
compiles the renderer's kernels. Started once and kept (cable_assembly/perception/foundationpose.py starts it).

THE PROTOCOL, as pose6d_server.py's: one JSON object per line on stdin, one reply per line on stdout; progress on
stderr. First it prints {"ready": true, "mesh": ..., "diameter_m": ...}. Requests:

    {"op": "load", "id": n, "object": "usb_socket", "mesh": path}    -> {"objects": {...}}: one more mesh, the
     networks shared (they are the GPU memory: the plug and the socket in one process)
    {"op": "estimate", "id": n, "object": "usb_plug", "npz": "/dev/shm/....npz", "mode": "register" | "refine",
     "prior": 4x4 T_cam_obj (m, the MESH's frame) or null, "extra": [4x4, ...] or [], "iters": 5, "top_k": 8}
    {"op": "quit"}

  The npz holds rgb (H, W, 3 uint8, RGB), depth_m (H, W float32, 0 = none), K (3, 3), mask (H, W bool: the part's
  pixels for the registration -- the client cuts it from the depth about its belief).
  register: FoundationPose's own registration -- its viewpoint x in-plane rotation grid at the mask's centre, every
  hypothesis refined (`iters`), all scored together -- with the rotations of `prior` and of each `extra` pose added
  to the grid (the belief, and the belief turned about the plug's axis: hypotheses the grid only comes near). Reply:
  the `top_k` best, best first: {"poses": [4x4 T_cam_obj], "scores": [...], "fits": [...], "n_hyp": n, "ms": ...}.
  refine: FoundationPose's tracking step from `prior` alone (`iters` refinements; ~50-100 ms): one pose.
  fit (each pose): of the mesh's rendered pixels (eroded 2 px) with depth, the fraction the camera's depth agrees with
  to fit_tol_m (max(1 cm, a quarter of the diameter)) -- out of those agreeing or seen THROUGH the model; depth in
  front of it is taken as occlusion. NaN with too little depth to say (FoundationPose-abhay live_pose/tracker.py).

SELF-CONTAINED: numpy, torch, OpenCV, trimesh and the FoundationPose repo -- never cable_assembly.
"""

import argparse
import json
import logging
import os
import sys
import time
import traceback

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def say(msg):
    print(f'[foundationpose] {msg}', file=sys.stderr, flush=True)


_OUT = None      # the protocol's stream: a private copy of fd 1, which itself goes to stderr (C code prints there too)


def reply(obj):
    _OUT.write(json.dumps(obj) + '\n')
    _OUT.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--mesh', action='append', required=True,
                    help="name=path (repeatable; a bare path is named 'default'): a mesh (m), relative to --repo or absolute")
    ap.add_argument('--max_batch', type=int, default=32, help='hypotheses per network pass (GPU memory); 0 = all')
    a = ap.parse_args()
    repo = os.path.abspath(os.path.expanduser(a.repo))
    # stdout is the protocol's: anything else printed -- Python or C, the repo's or its extensions' -- goes to stderr
    global _OUT
    sys.stdout.flush()
    _OUT = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    objects = {}
    try:
        sys.path.insert(0, repo)
        import cv2
        import numpy as np
        import torch
        import trimesh
        import nvdiffrast.torch as dr
        from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
        from Utils import make_mesh_tensors, nvdiffrast_render, set_seed
        logging.getLogger().setLevel(logging.WARNING)       # its INFO lines, one per step, would bury the run's
        t0 = time.time()
        glctx = dr.RasterizeCudaContext()
        # THE NETWORKS ONCE, SHARED BY EVERY OBJECT (the plug's and the socket's): they are the GPU memory; an object
        # is its mesh, its rotation grid and its render tensors
        refiner, scorer = PoseRefinePredictor(), ScorePredictor()
        if a.max_batch:
            refiner.max_batch = scorer.max_batch = scorer.model.max_batch = a.max_batch

        def load(name, path):
            path = path if os.path.isabs(os.path.expanduser(path)) else os.path.join(repo, path)
            path = os.path.expanduser(path)
            mesh = trimesh.load(path, force='mesh')
            est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer,
                                 refiner=refiner, glctx=glctx, debug=0, debug_dir='/tmp/foundationpose_server_debug')
            logging.getLogger().setLevel(logging.WARNING)   # the repo resets it
            tf_c = est.get_tf_to_centered_mesh()            # centred <-> the mesh's own frame
            objects[name] = dict(est=est, path=path, mesh_tensors=make_mesh_tensors(mesh), diameter=float(est.diameter),
                                 fit_tol=max(0.01, 0.25 * float(est.diameter)), base_grid=est.rot_grid.clone(),
                                 tf_c=tf_c, tf_c_inv=torch.linalg.inv(tf_c))
            say(f'{name}: {path} (diameter {1000 * float(est.diameter):.1f} mm, grid {len(est.rot_grid)})')
            return objects[name]

        for spec in a.mesh:
            name, _, path = spec.partition('=') if '=' in spec else ('default', '', spec)
            load(name, path)
    except Exception as exc:                                # noqa: BLE001
        reply({'ready': False, 'error': f'{type(exc).__name__}: {exc}'})
        traceback.print_exc(file=sys.stderr)
        return

    @torch.no_grad()
    def depth_fit(ob, pose, depth, K):
        H, W = depth.shape[:2]
        _, rd, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=torch.as_tensor(pose, device='cuda', dtype=torch.float)[None],
                                     glctx=glctx, mesh_tensors=ob['mesh_tensors'], output_size=(H, W))
        rd = rd[0].cpu().numpy()
        rm = rd > 0.001
        core = cv2.erode(rm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() < 10:
            core = rm
        obs, ren = depth[core], rd[core]
        valid = obs > 0.001
        if valid.sum() < max(10, 0.1 * core.sum()):
            return float('nan'), int(rm.sum())
        diff = obs[valid] - ren[valid]
        agree, behind = np.abs(diff) < ob['fit_tol'], diff >= ob['fit_tol']
        den = agree.sum() + behind.sum()
        return (float(agree.sum() / den) if den else float('nan')), int(rm.sum())

    def estimate(req):
        t = time.time()
        name = req.get('object') or next(iter(objects))
        if name not in objects:
            return {'error': f'no object {name!r} loaded (op load)'}
        ob = objects[name]
        est, base_grid, tf_c = ob['est'], ob['base_grid'], ob['tf_c']
        z = np.load(req['npz'])
        rgb, depth, K = np.ascontiguousarray(z['rgb']), np.asarray(z['depth_m'], np.float32), np.asarray(z['K'], float)
        depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
        iters = int(req.get('iters', 5))
        mode = str(req.get('mode', 'register'))
        prior = req.get('prior')
        if mode == 'refine':
            if prior is None:
                return {'error': 'refine needs a prior'}
            set_seed(0)
            est.pose_last = torch.as_tensor(np.asarray(prior, float), device='cuda', dtype=torch.float) @ ob['tf_c_inv']
            pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=iters)
            fit, px = depth_fit(ob, pose, depth, K)
            return {'poses': [pose.tolist()], 'scores': [None], 'fits': [fit], 'render_px': [px], 'n_hyp': 1,
                    'ms': round(1000.0 * (time.time() - t), 1)}
        mask = np.asarray(z['mask'], bool) if 'mask' in z.files else None
        if mask is None or mask.sum() < 20:
            return {'error': f"no mask to register from ({0 if mask is None else int(mask.sum())} px)"}
        extra = [prior] if prior is not None else []
        extra += list(req.get('extra') or [])
        grid = base_grid
        local = req.get('local_deg')
        if local and extra:
            # LOCAL: only rotations near the prior (and each `extra`): each turned by every angle in local_deg about 13
            # axes -- not FoundationPose's whole-sphere grid, whose top-scored pose for a part showing little of itself
            # can be far off with a near-equal score (2026-11-23: the body-held plug, 110 deg off ranked first)
            grid = torch.as_tensor(local_grid(np.asarray(extra, float), [float(x) for x in local]), device='cuda',
                                   dtype=torch.float)
        elif extra:
            R = torch.as_tensor(np.asarray(extra, float), device='cuda', dtype=torch.float)
            R[:, :3, 3] = 0.0                               # the grid's: rotations only, placed at the mask's centre
            grid = torch.cat([base_grid, R], 0)
        est.rot_grid = grid
        try:
            est.register(K=K, rgb=rgb, depth=depth, ob_mask=mask, iteration=iters)
        finally:
            est.rot_grid = base_grid
        if getattr(est, 'poses', None) is None:
            return {'error': 'no valid depth in the mask'}
        k = max(1, int(req.get('top_k', 8)))
        poses = (est.poses[:k] @ tf_c).cpu().numpy()
        scores = [float(s) for s in est.scores[:k].cpu().numpy()]
        fits, pxs = zip(*[depth_fit(ob, P, depth, K) for P in poses])
        est.poses = None
        return {'poses': poses.tolist(), 'scores': scores, 'fits': list(fits), 'render_px': list(pxs),
                'n_hyp': int(len(grid)), 'mask_px': int(mask.sum()), 'ms': round(1000.0 * (time.time() - t), 1)}

    def local_grid(Ts, angles_deg):
        """(n, 4, 4) rotations: each of Ts's, and it turned by +-each angle about 13 axes (the cube's faces, edges,
        corners, one of each opposite pair), translations zero."""
        axes = []
        for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
                  (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)):
            axes.append(np.asarray(v, float) / np.linalg.norm(v))
        out = []
        for T in Ts:
            R0 = np.asarray(T, float)[:3, :3]
            rots = [np.eye(3)]
            for a in angles_deg:
                for k in axes:
                    for sgn in (1.0, -1.0):
                        th = np.radians(sgn * a)
                        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                        rots.append(np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx)
            for dR in rots:
                M = np.eye(4)
                M[:3, :3] = R0 @ dR
                out.append(M)
        return np.stack(out)

    def info():
        return {k: {'mesh': o['path'], 'diameter_m': o['diameter'], 'grid': int(len(o['base_grid']))}
                for k, o in objects.items()}

    say(f'ready in {time.time() - t0:.1f} s: {", ".join(objects)}')
    first = next(iter(objects.values()))
    reply({'ready': True, 'objects': info(), 'mesh': first['path'], 'diameter_m': first['diameter']})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            reply({'error': f'bad request: {exc}'})
            continue
        op, rid = req.get('op'), req.get('id')
        if op == 'quit':
            break
        try:
            if op == 'estimate':
                out = estimate(req)
            elif op == 'load':
                if req['object'] not in objects:
                    load(req['object'], req['mesh'])
                out = {'objects': info()}
            else:
                out = {'error': f'unknown op {op!r}'}
        except Exception as exc:                            # noqa: BLE001 -- a bad view, not the process
            traceback.print_exc(file=sys.stderr)
            out = {'error': f'{type(exc).__name__}: {exc}'}
            try:
                torch.cuda.empty_cache()
            except Exception:                               # noqa: BLE001
                pass
        reply(dict(out, id=rid))


if __name__ == '__main__':
    main()
