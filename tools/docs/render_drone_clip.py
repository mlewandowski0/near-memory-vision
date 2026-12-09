"""Render the high-frame-rate drone clip of the landing page's "Tracking" chapter with Isaac Sim.

Two quadrotors cross the view of a fixed camera, one near and one far, in opposite directions.  The clip is sampled
at --hz (1,000 frames per second by default), so that nothing moves by more than about half a pixel between frames:
Descriptor-in-Pixel tracking assumes such small steps, which is what a camera read out at kilohertz rates gives.

Run it with Isaac Sim's own Python (tested with Isaac Sim 6.1):

    ISAAC=~/tools/isaac
    env -u LD_LIBRARY_PATH -u PYTHONPATH $ISAAC/python.sh --no-ros-env tools/docs/render_drone_clip.py \
        --out build/drone_clip --hdri urban_courtyard_4k.hdr [--frames 480] [--hz 1000] [--test]
    python tools/docs/make_hero_dip.py build/drone_clip/frames.u8 0 moving

Scene.
  * Drone: the Crazyflie model bundled with Isaac Sim's Newton extension (exts/isaacsim.pip.newton/.../crazyflie.usd),
    enlarged 8 times to a span of about 0.75 m.  Each drone flies a straight line with a slow vertical sway, banked
    into its direction of travel.  The motion is prescribed, not simulated.
  * Rotors: each propeller turns about its own hub at --rpm, the two pairs in opposite senses, and its angle is set
    for every exposure sample from the sample's time.
  * Exposure: a frame is the mean of --shutter-samples path-traced images spread over --shutter of the frame period
    (averaged in linear light), so the blades smear by the angle they turn during the exposure, as on a real sensor.
    Isaac's own motion blur, denoiser and frame generation are off.
  * Background: an HDRI on the dome light (the site uses "Urban Courtyard" from Poly Haven, CC0), at infinity.

Output: <out>/rgb/NNNN.png (--res square, sRGB), <out>/frames.u8 (240 x 240 greyscale, the tracker's input),
<out>/metadata.json.  --test renders three frames only.
"""
import argparse
import json
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--hdri", type=Path, required=True)
p.add_argument("--asset", type=Path, default=None, help="crazyflie.usd (default: the copy bundled with Isaac Sim)")
p.add_argument("--frames", type=int, default=480)
p.add_argument("--hz", type=float, default=1000.0)
p.add_argument("--res", type=int, default=480)
p.add_argument("--spp", type=int, default=32, help="path-tracing samples per pixel and exposure sample")
p.add_argument("--shutter", type=float, default=0.5, help="exposure as a fraction of the frame period")
p.add_argument("--shutter-samples", type=int, default=3)
p.add_argument("--rpm", type=float, default=5400.0)
p.add_argument("--cam-yaw", type=float, default=0.0, help="camera heading in degrees (picks the background)")
p.add_argument("--cam-pitch", type=float, default=6.0)
p.add_argument("--dome-intensity", type=float, default=1000.0)
p.add_argument("--test", action="store_true")
args = p.parse_args()
(args.out / "rgb").mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "PathTracing", "multi_gpu": False, "anti_aliasing": 0,
                     "width": args.res, "height": args.res})
import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402

if args.asset is None:
    import isaacsim
    root = Path(isaacsim.__file__).resolve()
    found = [q for up in root.parents[:6] for q in up.glob("exts/isaacsim.pip.newton/pip_prebundle/newton/examples/assets/crazyflie.usd")]
    assert found, "crazyflie.usd not found; pass --asset"
    args.asset = found[0]

#: The two drones: distance from the camera (m), speed (m/s), direction (+1 left to right), height above the view
#: axis (m), sway amplitude (m) and sway period (s), yaw for a three-quarter view (degrees).
DRONES = [dict(distance=2.0, speed=4.0, dir=+1, height=-0.22, sway=0.12, period=0.9, yaw=30.0),
          dict(distance=3.4, speed=5.5, dir=-1, height=+0.55, sway=0.10, period=0.7, yaw=-40.0)]
SCALE, BANK = 8.0, 12.0
SETTINGS = {"/rtx/rendermode": "PathTracing", "/rtx/post/motionblur/enabled": False, "/rtx-transient/dlssg/enabled": False,
            "/rtx/pathtracing/spp": args.spp, "/rtx/pathtracing/totalSpp": args.spp,
            "/rtx/pathtracing/optixDenoiser/enabled": False, "/rtx/pathtracing/optixDenoiser/temporalMode/enabled": False}

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
dome.CreateIntensityAttr(args.dome_intensity)
dome.CreateTextureFileAttr(str(args.hdri.resolve()))
dome.CreateTextureFormatAttr("latlong")


def add_drone(path):
    """A drone under `path`: returns its translate and orient ops and one rotate op per propeller (with its sense)."""
    body = UsdGeom.Xform.Define(stage, path)
    move, turn = body.AddTranslateOp(), body.AddOrientOp()
    asset = UsdGeom.Xform.Define(stage, path + "/Asset")
    asset.GetPrim().GetReferences().AddReference(str(args.asset))
    centre = asset.AddTranslateOp()                        # puts the model's bounding-box centre on the drone origin
    asset.AddRotateXOp().Set(90.0)                         # the model is Y-up, the stage Z-up
    asset.AddScaleOp().Set(Gf.Vec3d(SCALE, SCALE, SCALE))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(asset.GetPrim()).ComputeAlignedRange()
    centre.Set(-(box.GetMin() + box.GetMax()) / 2)
    spins = []
    for prim in asset.GetPrim().GetChildren():
        if not prim.GetName().startswith("propeller"):
            continue
        # Turn the propeller about the vertical (model Y) axis through its hub, the centre of its bounding box in
        # the model's frame: hub translate, rotation, inverse translate, in front of whatever the model had.
        hub = cache.ComputeLocalBound(prim).ComputeAlignedRange()
        hub = (hub.GetMin() + hub.GetMax()) / 2
        x = UsdGeom.Xformable(prim)
        old = x.GetOrderedXformOps()
        to = x.AddTranslateOp(opSuffix="hub")
        rot = x.AddRotateYOp(opSuffix="spin")
        back = x.AddTranslateOp(opSuffix="unhub")
        to.Set(Gf.Vec3d(hub)); back.Set(-Gf.Vec3d(hub)); rot.Set(0.0)
        x.SetXformOpOrder([to, rot, back] + old)
        spins.append((rot, -1.0 if "_cw_" in prim.GetName() else 1.0))
    assert len(spins) == 4, [c.GetName() for c in asset.GetPrim().GetChildren()]
    return move, turn, spins


drones = [add_drone(f"/World/Drone{i}") for i in range(len(DRONES))]

cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateFocalLengthAttr(0.35); cam.CreateHorizontalApertureAttr(0.36); cam.CreateVerticalApertureAttr(0.36)
cam.CreateClippingRangeAttr((0.05, 1000.0))
yaw, pitch = math.radians(args.cam_yaw), math.radians(args.cam_pitch)
fwd = np.array([-math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
right = np.array([math.cos(yaw), math.sin(yaw), 0.0])
up = np.cross(right, fwd)
eye = np.array([0.0, 0.0, 1.5])
UsdGeom.Xformable(cam).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*(eye + fwd)), Gf.Vec3d(0, 0, 1)).GetInverse())
product = rep.create.render_product("/World/Cam", (args.res, args.res))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(product)
heading = math.degrees(math.atan2(-fwd[0], fwd[1]))
for d, (_, turn, _) in zip(DRONES, drones):
    q = (Gf.Rotation(Gf.Vec3d(*fwd), d["dir"] * BANK) * Gf.Rotation(Gf.Vec3d(0, 0, 1), heading + d["yaw"])).GetQuat()
    turn.Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()])))

DURATION = (args.frames - 1) / args.hz


def place(t):
    """Every drone and rotor at time t (seconds).  Each drone crosses the middle of the view at DURATION / 2."""
    for d, (move, _, spins) in zip(DRONES, drones):
        s = t - DURATION / 2
        pos = (eye + d["distance"] * fwd + d["dir"] * d["speed"] * s * right
               + (d["height"] + d["sway"] * math.sin(2 * math.pi * s / d["period"])) * up)
        move.Set(Gf.Vec3d(*pos))
        for rot, sense in spins:
            rot.Set(float((sense * 360.0 * args.rpm / 60.0 * t) % 360.0))


def capture(first):
    rep.orchestrator.step(rt_subframes=8 if first else 2, delta_time=0.0, pause_timeline=False)
    tries = 0
    while rgb.get_data().ndim != 3 and tries < 400:        # the first image can take many updates to arrive
        app.update(); rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False); tries += 1
    assert rgb.get_data().ndim == 3, "the renderer returned no image"
    return np.array(rgb.get_data()[:, :, :3], copy=True)


def frame(k, first=False):
    """Frame k: the mean, in linear light, of the exposure samples."""
    total = np.zeros((args.res, args.res, 3))
    for j in range(args.shutter_samples):
        place(k / args.hz + args.shutter / args.hz * (j + 0.5) / args.shutter_samples)
        app.update()                                       # commit the poses before the capture
        total += (capture(first and j == 0) / 255.0) ** 2.2
    return np.uint8(np.round(255.0 * (total / args.shutter_samples) ** (1 / 2.2)))


app.update()
settings = carb.settings.get_settings()
for key, value in SETTINGS.items():
    settings.set(key, value)

todo = [0, args.frames // 2, args.frames - 1] if args.test else range(args.frames)
grey = []
for n, k in enumerate(todo):
    image = frame(k, n == 0)
    Image.fromarray(image).save(args.out / "rgb" / f"{k:04d}.png")
    grey.append(np.asarray(Image.fromarray(image).convert("L").resize((240, 240), Image.LANCZOS)))
    if n % 20 == 0:
        print("CAPTURE", k, flush=True)
if not args.test:
    np.stack(grey).tofile(args.out / "frames.u8")
observed = {k: settings.get(k) for k in SETTINGS}
(args.out / "metadata.json").write_text(json.dumps(dict(
    tool="tools/docs/render_drone_clip.py", frames=args.frames, sample_hz=args.hz, res=args.res, spp=args.spp,
    shutter=args.shutter, shutter_samples=args.shutter_samples, rotor_rpm=args.rpm,
    rotor_degrees_per_frame=360.0 * args.rpm / 60.0 / args.hz, drones=DRONES, scale=SCALE, hdri=args.hdri.name,
    asset=args.asset.name, renderer=observed), indent=1))
print("CAPTURE_COMPLETE", flush=True)
app.close()
