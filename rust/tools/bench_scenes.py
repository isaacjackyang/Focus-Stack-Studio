"""Synthetic focus stacks with a known answer, and the scores of a stacked result.

    python bench_scenes.py make  OUT_DIR [SCENE ...]
    python bench_scenes.py score OUT_DIR SCENE RESULT_IMAGE REFERENCE_INDEX
    python bench_scenes.py depth OUT_DIR SCENE DEPTH_IMAGE REFERENCE_INDEX
    python bench_scenes.py poses OUT_DIR SCENE REPORT.json

Every scene is painted at twice the size as separate objects, each with its own depth. For every
focus position the objects are blurred by their distance from the focus and laid over each other
from back to front, so that the light of a blurred edge spills over what is behind it, as it does
in a real photograph. Focus breathing, drift, flicker and noise are added afterwards. The answer
is the same scene with everything in focus, seen through the geometry of the reference frame.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

S = 2  # painted at this many times the final size


@dataclass
class Scene:
    width: int = 1200
    height: int = 800
    frames: int = 14
    blur: float = 11.0  # radius in final pixels for the whole depth
    breathing: float = 0.03
    drift: float = 1.5
    turn: float = 0.0  # degrees
    radial: float = 0.0
    flicker: float = 0.0
    noise: float = 0.004
    texture: float = 1.0
    bits: int = 8
    seed: int = 1
    # what the camera of a phone does as well: its whole lens moves to focus
    curve: float = 1.0  # above 1 most of the breathing happens at the far end of the sweep
    radial4: float = 0.0
    centre: float = 0.0  # how far the axis of the lens is from the middle, 1 is half the width
    keystone: float = 0.0  # tilt of the hand between the frames
    jitter: float = 0.0  # pixels, by the stabilizer
    pupil: float = 0.0  # near things grow more than far ones
    bokeh: float = 0.0  # spherical aberration: light spots are rings on one side of the focus and soft on the other
    light: bool = False  # the light is blurred and the camera saves it with a curve, as real ones do
    wind: float = 0.0  # so many pixels the hairs move between the frames


SCENES = {
    "relic": Scene(),
    "deep": Scene(frames=12, blur=18.0, seed=2),
    "few": Scene(frames=4, blur=7.0, seed=3),
    "ceramic": Scene(frames=12, texture=0.12, noise=0.008, seed=4),
    "handheld": Scene(frames=18, drift=5.0, turn=0.35, radial=0.0015, flicker=0.03, noise=0.006, seed=5),
    "fine16": Scene(frames=16, noise=0.0012, bits=16, seed=6),
    "large": Scene(width=3000, height=2000, frames=8, blur=16.0, drift=3.0, seed=7),
    # focus breathing of phones
    "phone": Scene(width=1600, height=1200, frames=12, blur=12.0, breathing=0.09, curve=1.7, radial=0.006, radial4=-0.003,
                   centre=0.06, jitter=9.0, noise=0.007, seed=11),
    "phone_few": Scene(width=1600, height=1200, frames=5, blur=9.0, breathing=0.14, curve=1.4, radial=0.008, radial4=-0.004,
                       centre=0.06, jitter=9.0, noise=0.007, seed=12),
    "phone_hand": Scene(width=1600, height=1200, frames=10, blur=12.0, breathing=0.08, curve=1.7, radial=0.006, radial4=-0.003,
                        centre=0.06, jitter=14.0, turn=0.5, keystone=0.004, flicker=0.02, noise=0.007, seed=13),
    "phone_macro": Scene(width=1600, height=1200, frames=12, blur=14.0, breathing=0.10, curve=1.7, radial=0.006, radial4=-0.003,
                         centre=0.06, jitter=9.0, pupil=0.004, noise=0.007, seed=14),
    # lenses that are not perfect
    "bokeh": Scene(bokeh=0.7, seed=21),
    "phone_bokeh": Scene(width=1600, height=1200, frames=10, blur=12.0, breathing=0.08, curve=1.7, radial=0.006, radial4=-0.003,
                         centre=0.06, jitter=9.0, noise=0.007, bokeh=0.6, seed=22),
    "light": Scene(light=True, seed=23),
    "wind": Scene(wind=2.5, seed=24),
}


def fractal(rng, h, w, low, high):
    out = np.zeros((h, w), np.float32)
    n = low
    while n <= high:
        g = rng.standard_normal((max(2, h * n // max(h, w)) + 2, max(2, w * n // max(h, w)) + 2)).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) / n**0.35
        n *= 2
    return out / (np.abs(out).max() + 1e-6)


def paint(sc: Scene):
    """The objects from back to front: colour, coverage and depth (0 near, 1 far)."""
    rng = np.random.default_rng(sc.seed)
    h, w = sc.height * S, sc.width * S
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / w, y / h
    detail = min(w, h) // 3

    def surface(base, amount, low=6):
        t = fractal(rng, h, w, low, detail) * amount * sc.texture
        c = fractal(rng, h, w, 3, 24) * 0.05
        return np.clip(np.dstack([base[0] + t + c, base[1] + t, base[2] + t * 0.9 - c]), 0.02, 0.98).astype(np.float32)

    ones = np.ones((h, w), np.float32)
    ground = surface((0.42, 0.50, 0.58), 0.45)
    for i in range(9):
        cv2.putText(ground, "MUSEUM 1893", (int(w * 0.03), int(h * (0.12 + i * 0.105))), cv2.FONT_HERSHEY_COMPLEX,
                    h / 1100, (0.12, 0.13, 0.15), max(1, h // 520), cv2.LINE_AA)
    objects = [(ground, ones, 0.95 - 0.40 * v)]

    # a dome: its depth changes continuously and its rim covers the ground
    cx, cy, r = 0.60 * w, 0.52 * h, 0.27 * h
    d2 = ((x - cx) ** 2 + (y - cy) ** 2) / r**2
    dome = surface((0.30, 0.45, 0.66), 0.4, 12)
    dome *= (0.55 + 0.45 * np.sqrt(np.clip(1 - d2, 0, 1)))[..., None]
    cover = np.clip((1 - np.sqrt(d2)) * r / S + 0.5, 0, 1)
    objects.append((dome, cover, 0.55 - 0.30 * np.sqrt(np.clip(1 - d2, 0, 1))))

    # a bright plate and a dark one with sharp edges
    for (a, b, c, d), tone, z in (((0.05, 0.10, 0.20, 0.42), (0.80, 0.86, 0.90), 0.30), ((0.80, 0.55, 0.96, 0.93), (0.10, 0.10, 0.12), 0.18)):
        inside = np.minimum(np.minimum(u - a, c - u) * w, np.minimum(v - b, d - v) * h)
        objects.append((surface(tone, 0.12, 20), np.clip(inside / S + 0.5, 0, 1), ones * z))

    # hairs in front of everything
    hair, mask = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for i in range(16):
        p = rng.uniform(0.1, 0.9, (4, 2)) * (w, h)
        t = np.linspace(0, 1, 160)[:, None]
        c = ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t**2 * (1 - t) * p[2] + t**3 * p[3]) * 16
        cv2.polylines(mask, [c.astype(np.int32)], False, 1.0, int(S * (1 + i % 3)), cv2.LINE_AA, 4)
    hair[:] = (0.10, 0.16, 0.24)
    objects.append((hair, mask, ones * 0.06))
    return objects


def disc(radius, bokeh=0.0):
    n = int(np.ceil(radius)) * 2 + 1
    y, x = np.mgrid[0:n, 0:n] - n // 2
    k = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    k *= 1 + bokeh * (2 * np.minimum((x * x + y * y) / radius**2, 1) - 1)
    return k / k.sum()


def defocus(objects, focus, blur, bokeh=0.0):
    out = None
    steps = np.array([0, 0.7, 1.2, 1.8, 2.5, 3.4, 4.6, 6, 8, 10.5, 14, 18, 23, 29, 36, 44]) * S / 2
    for colour, cover, depth in objects:
        side = np.sign(depth.mean() - focus)
        r = np.abs(depth - focus) * blur * S
        layer = np.dstack([colour * cover[..., None], cover])
        lo, hi = float(r.min()), float(r.max())
        used = [i for i in range(len(steps)) if (i + 1 == len(steps) or steps[i + 1] > lo) and (i == 0 or steps[i - 1] < hi)]
        mixed = np.zeros_like(layer)
        for i in used:
            weight = np.interp(r, steps, np.eye(len(steps))[i]).astype(np.float32)
            image = layer if steps[i] < 0.3 else cv2.filter2D(layer, -1, disc(steps[i], bokeh * side), borderType=cv2.BORDER_REFLECT)
            mixed += image * weight[..., None]
        out = mixed[..., :3] if out is None else out * (1 - mixed[..., 3:]) + mixed[..., :3]
    return out


def geometry(sc: Scene, i: int):
    rng = np.random.default_rng(sc.seed * 100 + i)
    q = i / max(1, sc.frames - 1)
    t = q - 0.5
    drift = rng.uniform(-1, 1, 2) * sc.drift * 0.5 + np.array([t, -0.6 * t]) * sc.drift
    turn, flicker = np.deg2rad(sc.turn) * rng.uniform(-1, 1), 1 + sc.flicker * rng.uniform(-1, 1)
    drift = drift + rng.uniform(-1, 1, 2) * sc.jitter
    return 1 + sc.breathing * (q**sc.curve - 0.5), turn, drift, sc.radial * t * 2, flicker


def place(sc: Scene, i: int, x, y):
    """Where the frame i looks for a place, both in pixels from the middle."""
    zoom, turn, drift, radial, _ = geometry(sc, i)
    q, half = i / max(1, sc.frames - 1), sc.width / 2
    if sc.keystone:
        tilt = np.random.default_rng(sc.seed * 100 + i + 50).uniform(-1, 1, 2) * sc.keystone / half
        depth = 1 + tilt[0] * x + tilt[1] * y
        x, y = x / depth, y / depth
    cx, cy = sc.centre * half, -0.6 * sc.centre * half
    x, y = x - cx, y - cy
    r2 = (x * x + y * y) / half**2
    k = zoom * (1 + radial * r2 + sc.radial4 * (2 * q - 1) * r2 * r2)
    x, y = x * k + cx, y * k + cy
    return np.cos(turn) * x - np.sin(turn) * y + drift[0], np.sin(turn) * x + np.cos(turn) * y + drift[1]


def parallax(sc: Scene, objects, i):
    """The objects as the lens sees them from where it is for frame i."""
    if not sc.pupil:
        return list(objects)
    h, w = objects[0][1].shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x - (w - 1) / 2, y - (h - 1) / 2
    amount = sc.pupil * (2 * (i / (sc.frames - 1)) ** sc.curve - 1)
    out = []
    for colour, cover, depth in objects:
        k = 1 + amount * (np.clip(1 - depth, 0, 1) ** 1.5 - 0.5)
        read = lambda v: cv2.remap(v, x * k + (w - 1) / 2, y * k + (h - 1) / 2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        out.append((np.clip(read(colour), 0, 1), np.clip(read(cover), 0, 1), read(depth)))
    return out


def photograph(sc: Scene, big, i):
    w, h = sc.width, sc.height
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = place(sc, i, x - (w - 1) / 2, y - (h - 1) / 2)
    sx, sy = sx + (w - 1) / 2, sy + (h - 1) / 2
    soft = cv2.GaussianBlur(big, (0, 0), 0.5 * S)
    return cv2.remap(soft, (sx * S + (S - 1) / 2).astype(np.float32), (sy * S + (S - 1) / 2).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def save(sc: Scene, image):
    """The numbers that the camera writes into the file."""
    return np.clip(image, 0, 1) ** (1 / 2.2) if sc.light else image


def make(root: Path, name: str):
    sc = SCENES[name]
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    objects = paint(sc)
    if sc.light:
        objects = [(colour**2.2, cover, depth) for colour, cover, depth in objects]

    def one(i):
        shown = parallax(sc, objects, i)
        if sc.wind:
            way = np.random.default_rng(sc.seed * 100 + i + 70).normal(0, sc.wind * S, 2).round().astype(int)
            shown[-1:] = [tuple(np.roll(v, way, (0, 1)) for v in shown[-1])]
        image = photograph(sc, defocus(shown, i / (sc.frames - 1), sc.blur, sc.bokeh), i) * geometry(sc, i)[4]
        image = save(sc, image)
        rng = np.random.default_rng(sc.seed * 1000 + i)
        image = image + rng.standard_normal(image.shape).astype(np.float32) * sc.noise * np.sqrt(0.25 + 1.5 * np.clip(image, 0, 1))
        top = 65535 if sc.bits == 16 else 255
        kind = np.uint16 if sc.bits == 16 else np.uint8
        cv2.imwrite(str(folder / f"frame_{i:02d}.png"), np.clip(np.rint(image * top), 0, top).astype(kind))

    with ThreadPoolExecutor(2 if sc.width > 2000 else 3) as pool:
        list(pool.map(one, range(sc.frames)))
    edges = np.zeros((sc.height * S, sc.width * S), np.float32)
    for _, cover, _ in objects[1:]:
        edges = np.maximum(edges, cv2.morphologyEx(cover, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    np.savez(folder / "edges.npz", edges=(edges > 0.1).astype(np.uint8))
    cv2.imwrite(str(folder / "all_in_focus.tif"), np.clip(np.rint(defocus(objects, 0.0, 0.0) * 65535), 0, 65535).astype(np.uint16))
    (folder / "scene.json").write_text(json.dumps(asdict(sc)))


def ssim(a, b):
    g = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, vab = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return ((2 * ma * mb + 1e-4) * (2 * vab + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))


def score(root: Path, name: str, result: Path, reference: int) -> dict[str, float]:
    sc = Scene(**json.loads((root / name / "scene.json").read_text()))
    sharp = root / name / "all_in_focus.tif"
    if sc.pupil:
        sharp = root / name / f"all_in_focus_{reference}.tif"
        if not sharp.exists():
            big = defocus(parallax(sc, paint(sc), reference), 0.0, 0.0)
            part = sharp.with_name(f"{os.getpid()}_{sharp.name}")
            cv2.imwrite(str(part), np.clip(np.rint(big * 65535), 0, 65535).astype(np.uint16))
            part.replace(sharp)
    big = cv2.imread(str(sharp), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    truth = save(sc, photograph(sc, big, reference) * geometry(sc, reference)[4])
    got = cv2.imread(str(result), cv2.IMREAD_UNCHANGED)
    got = got[..., :3].astype(np.float32) / (65535 if got.dtype == np.uint16 else 255)
    if got.shape != truth.shape:
        got = cv2.resize(got, (sc.width, sc.height), interpolation=cv2.INTER_CUBIC)
    edges = np.load(root / name / "edges.npz")["edges"].astype(np.float32)
    band = photograph(sc, cv2.dilate(edges, np.ones((20 * S + 1,) * 2, np.uint8)), reference) > 0.5
    m = 24  # most frames do not show the very edge, it has a score of its own
    rim = ((got - truth) ** 2).mean(2)
    rim[m:-m, m:-m] = np.nan
    truth, got, band = truth[m:-m, m:-m], got[m:-m, m:-m], band[m:-m, m:-m]
    error = (got - truth) ** 2
    psnr = lambda e: float(-10 * np.log10(e.mean() + 1e-12))
    gray = lambda v: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
    a, b = gray(truth), gray(got)
    high = lambda v: v - cv2.GaussianBlur(v, (0, 0), 1.0)
    ha, hb = high(a), high(b)
    low = np.abs(cv2.GaussianBlur(got - truth, (0, 0), 8)).mean()
    return {
        "psnr": psnr(error),
        "ssim": float(ssim(a, b).mean()),
        "edge_psnr": psnr(error[band]),
        "inner_psnr": psnr(error[~band]),
        "rim_psnr": float(-10 * np.log10(np.nanmean(rim) + 1e-12)),
        # how much of the true fine detail is there (1 is perfect, above 1 is oversharpened)
        "detail": float((ha * hb).sum() / (ha * ha).sum()),
        "tone_error": float(low * 255),
    }


def depth(root: Path, name: str, result: Path, reference: int) -> dict[str, float]:
    """How many frames the depth is wrong."""
    sc = Scene(**json.loads((root / name / "scene.json").read_text()))
    known = root / name / "depth.npy"
    if known.exists():
        big = np.load(known)
    else:
        big = np.zeros((sc.height * S, sc.width * S), np.float32)
        for _, cover, z in paint(sc):
            big = np.where(cover > 0.5, z, big).astype(np.float32)
        np.save(known, big)
    truth = photograph(sc, big, reference)
    got = cv2.imread(str(result), cv2.IMREAD_UNCHANGED).astype(np.float32)
    got = (got if got.ndim == 2 else got[..., 1]) / 65535
    m = 24
    error = np.abs(got - truth)[m:-m, m:-m] * (sc.frames - 1)
    return {"depth_mean": float(error.mean()), "depth_wrong_%": float((error > 1.5).mean() * 100)}


def poses(root: Path, name: str, report: Path) -> dict[str, float]:
    """How far the poses that were found are from the true ones, in pixels, and the gains."""
    sc = Scene(**json.loads((root / name / "scene.json").read_text()))
    known = json.loads(report.read_text())
    ref, unit = known["reference"], sc.width / 2
    gx, gy = np.meshgrid(np.linspace(-0.45, 0.45, 9) * sc.width, np.linspace(-0.45, 0.45, 7) * sc.height)
    grid = np.stack([gx.ravel(), gy.ravel()], 1)

    where = lambda i, p: np.stack(place(sc, i, p[:, 0], p[:, 1]), 1)
    want = where(ref, grid)
    errors, gains = [], []
    for i, frame in enumerate(known["frames"]):
        m, p = np.array(frame["pose"]), grid / unit
        r2 = (p**2).sum(1)
        grow = frame["bend"] * r2 + frame.get("bend4", 0) * r2**2 + p @ np.array(frame.get("tilt", [0, 0]))
        q = (p @ m[:, :2].T + m[:, 2] + p * grow[:, None] + np.outer(r2, frame.get("lean", [0, 0]))) * unit
        zoom = geometry(sc, i)[0]
        errors.append(np.sqrt((((where(i, q) - want) / zoom) ** 2).sum(1).mean()))
        gains.append(np.mean(frame["gain"]) * geometry(sc, i)[4] / geometry(sc, ref)[4] - 1)
    return {"reference": ref, "pose_mean": float(np.mean(errors)), "pose_worst": float(np.max(errors)), "gain_worst_%": float(np.abs(gains).max() * 100)}


cv2.setNumThreads(2)

if __name__ == "__main__":
    command, root = sys.argv[1], Path(sys.argv[2])
    if command == "make":
        names = sys.argv[3:] or list(SCENES)
        with ProcessPoolExecutor(7) as pool:
            list(pool.map(make, [root] * len(names), names))
    else:
        if command == "poses":
            values = poses(root, sys.argv[3], Path(sys.argv[4]))
        elif command == "depth":
            values = depth(root, sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]))
        else:
            values = score(root, sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]))
        print("  ".join(f"{key} {value:.4f}" for key, value in values.items()))
