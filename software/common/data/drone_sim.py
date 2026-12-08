#!/usr/bin/env python3
"""Drone flyover in an off-the-shelf simulator (PyBullet, software TinyRenderer) with exact
ground truth for every pixel.

Scene: a photo-textured ground (Middlebury Grove2 as terrain), photo-textured buildings
(Hydrangea/Dimetrodon/RubberWhale as facades) and one FAST-moving textured vehicle crossing the
field of view. Camera: a quadrotor-like flight (forward speed, gentle turn, small roll/pitch
oscillation, a shake segment), pitched down, rendered at HIGH FRAME RATE (default 500 fps),
288x288 -> area-downsampled to 144x144 grayscale (anti-aliased).

Ground truth: PyBullet returns the depth and segmentation buffers; with the per-frame
view/projection matrices every pixel back-projects to a world point (static scene) or to a
point on the vehicle (its motion is known), and re-projects into any later frame -> exact
sub-pixel truth for tracked features, parallax and occlusion included.

  python software/common/data/drone_sim.py --out <dir> [--frames 600] [--fps 500]
writes <dir>/drone_frames.npy (uint8 F x 144 x 144), drone_truth.npz (view/proj per frame,
depth + seg at 144x144, vehicle trajectory) and a preview GIF.

Other resolutions (same scene, same trajectory in time): --size N renders at --ss*N (default
2N) and area-downsamples to N x N; depth + seg are rendered at N x N. Scale --fps with N
(e.g. 180 @ 625 fps, 240 @ 2500/3 fps) to keep the image motion in pixels per frame. The shake
window defaults to frames [int(0.6 F), int(0.75 F)); --shake-s A B makes it the time window
[A, B) s instead, so that it does not depend on the frame count (0.6 0.75 reproduces the default
for 500 frames at 500 fps). --textures (or $DRONE_SIM_TEXTURES) points at Middlebury
other-data-gray. Defaults reproduce the original 144 / 288 / frame-based shake behaviour.
"""
from __future__ import annotations

import argparse
import math
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MB = Path(os.environ.get("DRONE_SIM_TEXTURES", ROOT / "tools/flow_data/middlebury/other-data-gray"))
N_OUT = 144
N_REN = 288
FOV = 60.0
VEHICLE_ID = None


def write_quad_obj(path, size_x, size_y):
    """A textured quad (two triangles) in the XY plane, UV spanning the whole texture once."""
    hx, hy = size_x / 2, size_y / 2
    path.write_text(
        f"v {-hx} {-hy} 0\nv {hx} {-hy} 0\nv {hx} {hy} 0\nv {-hx} {hy} 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
        "f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")


def write_box_obj(path, sx, sy, sz):
    """A textured box, every face mapped to the whole texture."""
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    V = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)]
    lines = [f"v {x} {y} {z}" for x, y, z in V] + ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1"]
    for a, b, c, d in faces:
        lines.append(f"f {a+1}/1 {b+1}/2 {c+1}/3")
        lines.append(f"f {a+1}/1 {c+1}/3 {d+1}/4")
    path.write_text("\n".join(lines) + "\n")


def build_scene(p, work: Path):
    """Returns the vehicle body id."""
    p.resetSimulation()
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    # ground 96 x 72 m, terrain photo
    write_quad_obj(work / "ground.obj", 96, 72)
    tex_ground = p.loadTexture(str(MB / "Grove2/frame10.png"))
    vs = p.createVisualShape(p.GEOM_MESH, fileName=str(work / "ground.obj"))
    g = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vs, basePosition=[0, 0, 0])
    p.changeVisualShape(g, -1, textureUniqueId=tex_ground)
    # buildings: photo-textured boxes
    facades = [MB / "Hydrangea/frame10.png", MB / "Dimetrodon/frame10.png", MB / "RubberWhale/frame10.png",
               MB / "Venus/frame10.png"]
    rng = np.random.default_rng(11)
    bid = 0
    for i in range(14):
        sx, sy, sz = rng.uniform(3, 7), rng.uniform(3, 7), rng.uniform(2, 9)
        write_box_obj(work / f"box{i}.obj", sx, sy, sz)
        vsb = p.createVisualShape(p.GEOM_MESH, fileName=str(work / f"box{i}.obj"))
        x, y = rng.uniform(-30, 30), rng.uniform(-14, 26)
        b = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vsb, basePosition=[x, y, sz / 2])
        p.changeVisualShape(b, -1, textureUniqueId=p.loadTexture(str(facades[bid % len(facades)])))
        bid += 1
    # the fast vehicle: a 6 x 3 x 3 m textured box (a truck) crossing at 30 m/s
    write_box_obj(work / "car.obj", 6.0, 3.0, 3.0)
    vsc = p.createVisualShape(p.GEOM_MESH, fileName=str(work / "car.obj"))
    car = p.createMultiBody(baseMass=0, baseVisualShapeIndex=vsc, basePosition=[0, 0, 1.5])
    p.changeVisualShape(car, -1, textureUniqueId=p.loadTexture(str(MB / "Urban2/frame10.png")))
    return car


def camera_pose(t, dt, shake_from, shake_to):
    """Quadrotor-like flight: forward at v, gentle left turn, small roll/pitch oscillation,
    a shake segment. Returns eye, target, up (world z up)."""
    v = 12.0                     # m/s
    h = 20.0                     # altitude
    r = 90.0                     # turn radius
    w = v / r
    ang = -math.pi / 2 + w * t * dt          # circle centred at (0, r): starts at (0, 0) heading +x
    cx = r * math.cos(ang); cy = r + r * math.sin(ang)
    heading = ang + math.pi / 2  # tangent
    pitch = math.radians(-58) + math.radians(1.5) * math.sin(2 * math.pi * 1.3 * t * dt)
    roll = math.radians(2.0) * math.sin(2 * math.pi * 0.9 * t * dt)
    hz = h + 0.4 * math.sin(2 * math.pi * 0.7 * t * dt)
    if shake_from <= t < shake_to:            # violent shake: 30-40 Hz, ~1 degree
        pitch += math.radians(0.6) * math.sin(2 * math.pi * 33 * t * dt)
        roll += math.radians(0.7) * math.sin(2 * math.pi * 39 * t * dt + 1)
        heading += math.radians(0.4) * math.sin(2 * math.pi * 36 * t * dt + 2)
    # forward vector from heading/pitch, up from roll
    fx = math.cos(heading) * math.cos(pitch); fy = math.sin(heading) * math.cos(pitch); fz = math.sin(pitch)
    eye = np.array([cx, cy, hz])
    fwd = np.array([fx, fy, fz])
    right = np.cross(fwd, np.array([0, 0, 1.0])); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up = math.cos(roll) * up + math.sin(roll) * right
    return eye, eye + fwd, up


def main():
    global MB, N_OUT, N_REN
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--fps", type=lambda v: float(Fraction(v)), default=500.0,
                    help="frame rate; a fraction such as 2500/3 is accepted")
    ap.add_argument("--size", type=int, default=N_OUT, help="output N (N x N)")
    ap.add_argument("--ss", type=int, default=N_REN // N_OUT, help="supersampling factor")
    ap.add_argument("--shake-s", type=float, nargs=2, metavar=("FROM", "TO"), default=None,
                    help="shake time window [FROM, TO) in seconds (default: frames 0.6F..0.75F)")
    ap.add_argument("--textures", default=None, help="Middlebury other-data-gray directory")
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args()
    if args.textures:
        MB = Path(args.textures)
    N_OUT, N_REN = args.size, args.size * args.ss
    import pybullet as p
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    work = out / "scene"; work.mkdir(exist_ok=True)
    p.connect(p.DIRECT)
    car = build_scene(p, work)
    dt = 1.0 / args.fps
    nf = args.frames
    if args.shake_s is None:
        shake_from, shake_to = int(nf * 0.6), int(nf * 0.75)
    else:  # first frame index t with t * dt >= the bound
        shake_from, shake_to = (math.ceil(round(s * args.fps, 9)) for s in args.shake_s)
    proj = p.computeProjectionMatrixFOV(fov=FOV, aspect=1.0, nearVal=0.5, farVal=200.0)
    frames = np.zeros((nf, N_OUT, N_OUT), np.uint8)
    depth = np.zeros((nf, N_OUT, N_OUT), np.float32)
    seg = np.zeros((nf, N_OUT, N_OUT), np.int16)
    views = np.zeros((nf, 16), np.float64)
    car_pos = np.zeros((nf, 3), np.float64)
    # vehicle: crosses the view at 30 m/s along +x under the flight path
    car_v = np.array([0.0, -30.0, 0.0])          # crosses the flight direction ~26 m ahead
    car_p0 = np.array([24.0, 20.0, 1.5])
    from PIL import Image
    gif = []
    for t in range(nf):
        cp = car_p0 + car_v * (t * dt)
        p.resetBasePositionAndOrientation(car, cp.tolist(), p.getQuaternionFromEuler([0, 0, math.atan2(car_v[1], car_v[0])]))
        car_pos[t] = cp
        eye, tgt, up = camera_pose(t, dt, shake_from, shake_to)
        view = p.computeViewMatrix(eye.tolist(), tgt.tolist(), up.tolist())
        views[t] = view
        w, h, rgb, dep, sg = p.getCameraImage(N_REN, N_REN, view, proj, renderer=p.ER_TINY_RENDERER,
                                              flags=p.ER_NO_SEGMENTATION_MASK if False else 0)
        rgb = np.array(rgb, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].astype(np.float64)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        g144 = gray.reshape(N_OUT, args.ss, N_OUT, args.ss).mean(axis=(1, 3))
        frames[t] = np.clip(np.rint(g144), 0, 255).astype(np.uint8)
        # depth + segmentation rendered AT N_OUT x N_OUT: the pixel centres coincide with the
        # ss x ss block centres of the N_REN render, so the truth is exact for the output pixels
        _, _, _, dep, sg = p.getCameraImage(N_OUT, N_OUT, view, proj, renderer=p.ER_TINY_RENDERER)
        depth[t] = np.array(dep, dtype=np.float32).reshape(N_OUT, N_OUT)
        seg[t] = np.array(sg).reshape(N_OUT, N_OUT).astype(np.int16)
        if args.gif and t % 4 == 0:
            gif.append(Image.fromarray(frames[t]).resize((2 * N_OUT, 2 * N_OUT), Image.NEAREST))
        if t % 100 == 0:
            print(f"frame {t}/{nf}", flush=True)
    np.save(out / "drone_frames.npy", frames)
    np.savez_compressed(out / "drone_truth.npz", views=views, proj=np.array(proj), depth=depth, seg=seg,
                        car_pos=car_pos, car_id=car, fps=args.fps, near=0.5, far=200.0, n=N_OUT)
    if gif:
        gif[0].save(out / "drone_preview.gif", save_all=True, append_images=gif[1:], duration=40, loop=0)
    print("wrote", out)


if __name__ == "__main__":
    main()
