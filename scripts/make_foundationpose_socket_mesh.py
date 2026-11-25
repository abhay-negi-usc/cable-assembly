"""The USB socket AS MOUNTED, as a vertex-coloured mesh for FoundationPose (pose6d.socket_method: foundationpose; the user,
2026-11-23: "implement FoundationPose-abhay methodology option for the USB socket").

    ~/miniconda3/envs/foundationpose/bin/python scripts/make_foundationpose_socket_mesh.py \
        [--rag ~/abhay_ws/RAG-6DPose-code-abhay] [--out ~/abhay_ws/FoundationPose-abhay/assets/objects/usb_socket/usb_socket_mount.ply]

THE SAME MODEL THE RAG-6DPose ESTIMATOR FITS (objects.yaml usb_adapter_mount, obj 13: the 4574N11 adapter from its flange's
back face forward + the lab's mounting box and its M3 cap screws), in ITS frame -- so a FoundationPose pose is the
socket's pose with no transform (perception/foundationpose.py T_MESH_PART: identity) -- scaled mm -> m.

FoundationPose's refiner and scorer use colour as well as depth, and the model has none: coloured from the geometry, as
the bench's look (2026-11-12 views): the mounting box navy, the adapter's face and flange (|x| < 13.5, |y| < 16 mm,
proud of the box's front face at z -2.6) black, the receptacle's metal shell (|x| < 7, |y| < 3.5 mm, from z -2.2) silver.
"""

import argparse
import os

import numpy as np
import trimesh

NAVY, BLACK, SILVER = (38, 44, 78, 255), (26, 26, 28, 255), (180, 180, 186, 255)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--rag', default='~/abhay_ws/RAG-6DPose-code-abhay')
    ap.add_argument('--obj', type=int, default=13, help="objects.yaml obj_id (usb_adapter_mount: 13)")
    ap.add_argument('--out', default='~/abhay_ws/FoundationPose-abhay/assets/objects/usb_socket/usb_socket_mount.ply')
    a = ap.parse_args()
    src = os.path.join(os.path.expanduser(a.rag), 'data', 'bnc', 'models', f'obj_{a.obj:06d}.ply')
    m = trimesh.load(src, force='mesh')
    v = np.asarray(m.vertices, float)                       # mm, the socket's frame
    col = np.tile(np.array(NAVY, np.uint8), (len(v), 1))
    face = (np.abs(v[:, 0]) < 13.5) & (np.abs(v[:, 1]) < 16.0) & (v[:, 2] > -2.3)
    col[face] = BLACK
    shell = (np.abs(v[:, 0]) < 7.0) & (np.abs(v[:, 1]) < 3.5) & (v[:, 2] > -2.2)
    col[shell] = SILVER
    out = trimesh.Trimesh(v / 1000.0, m.faces, process=False)
    out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=col)
    path = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.export(path)
    print(f'wrote {path}: {len(v)} vertices, extents {out.extents.round(4)} m (navy {int((~face).sum())}, '
          f'black {int((face & ~shell).sum())}, silver {int(shell.sum())}) from {src}')


if __name__ == '__main__':
    main()
