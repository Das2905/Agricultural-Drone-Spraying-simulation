"""Procedural agricultural field: 1 cm/px ground texture + ground-truth plant list.

Writes out/field_tex.npy (uint8 RGB, row 0 = north edge), out/field_plants.npz,
out/field_tex_3d.jpg (texture for the 3D view) and out/field_map.png (top-down map).
"""
import os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from params import *

rng = np.random.default_rng(SEED)
W = int(round((TEX_X1 - TEX_X0) / TEX_RES)); H = int(round((TEX_Y1 - TEX_Y0) / TEX_RES))


def w2px(x, y):
    return (x - TEX_X0) / TEX_RES, (TEX_Y1 - y) / TEX_RES


def noise(scale_m, amp, shape=(H, W)):
    """Smooth value noise with feature size scale_m (m), zero-mean, +-amp."""
    h = max(2, int(shape[0] * TEX_RES / scale_m) + 2); w = max(2, int(shape[1] * TEX_RES / scale_m) + 2)
    n = rng.standard_normal((h, w)).astype(np.float32)
    n = cv2.resize(n, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return n * (amp / (n.std() + 1e-6))


def xgrid():
    return (np.arange(W, dtype=np.float32) * TEX_RES + TEX_X0)[None, :]


def ygrid():
    return (TEX_Y1 - np.arange(H, dtype=np.float32) * TEX_RES)[:, None]


def bare_mask():
    X, Y = xgrid(), ygrid()
    m = np.zeros((H, W), bool)
    edge = noise(1.5, 1.0)
    for (cx, cy), r in BARE_PATCHES:
        m |= np.hypot(X - cx, Y - cy) + edge < r
    return m


t0 = time.time()
X, Y = xgrid(), ygrid()
in_field = (X >= 0) & (X <= FIELD_W) & (Y >= 0) & (Y <= FIELD_H)
in_head = (X >= -HEADLAND) & (X <= FIELD_W + HEADLAND) & (Y >= -HEADLAND) & (Y <= FIELD_H + HEADLAND)

# --- soil: brown, row beds (ridges along x), clods, moisture variation
lum = 1.0 + noise(6.0, 0.07) + noise(0.6, 0.05) + noise(0.04, 0.05) + rng.standard_normal((H, W)).astype(np.float32) * 0.035
ridge = np.cos(2 * np.pi * (Y - ROW_SPACING / 2) / ROW_SPACING).astype(np.float32)
fallow = (X >= FALLOW_X[0]) & (X <= FALLOW_X[1]) & in_field
lum += np.where(in_field & ~fallow, 0.06 * ridge, 0.0).astype(np.float32)
soil = np.empty((H, W, 3), np.float32)
base = np.array([112, 84, 60], np.float32) / 255
soil[:] = base
soil[fallow] = np.array([140, 112, 84], np.float32) / 255            # dry, lighter, tilled
bare = bare_mask() & in_field
cx, cy = BARE_PATCHES[1][0]
wet = bare & (np.hypot(X - cx, Y - cy) < BARE_PATCHES[1][1] + 1.5)
soil[bare & ~wet] = np.array([128, 98, 70], np.float32) / 255
soil[wet] = np.array([78, 62, 50], np.float32) / 255                  # waterlogged
for ty in TRAMLINES_Y:                                                # compacted wheel tracks
    for off in (-0.9, 0.9):
        trk = in_field & (np.abs(Y - (ty + off)) < 0.17)
        soil[trk] *= 0.88
tex = soil * lum[..., None]
del soil

# --- headland grass, farm track, concrete pad
gl = 1.0 + noise(3.0, 0.08) + noise(0.3, 0.07) + rng.standard_normal((H, W)).astype(np.float32) * 0.09
grass = np.array([84, 118, 50], np.float32) / 255
gmask = in_head & ~in_field
tex[gmask] = (grass[None, :] * gl[gmask][:, None])
track = ~in_head
gr = 1.0 + noise(0.8, 0.05) + rng.standard_normal((H, W)).astype(np.float32) * 0.08
tex[track] = (np.array([150, 140, 118], np.float32) / 255)[None, :] * gr[track][:, None]
del gl, gr, lum

# grass blades: short random strokes
img = np.clip(tex * 255, 0, 255).astype(np.uint8); del tex
nb = int(gmask.sum() * TEX_RES ** 2 * 140)
gx = rng.uniform(-HEADLAND, FIELD_W + HEADLAND, nb * 2); gy = rng.uniform(-HEADLAND, FIELD_H + HEADLAND, nb * 2)
keep = ~((gx >= 0) & (gx <= FIELD_W) & (gy >= 0) & (gy <= FIELD_H)); gx, gy = gx[keep][:nb], gy[keep][:nb]; nb = len(gx)
u, v = w2px(gx, gy); ang = rng.uniform(0, np.pi, nb); ln = rng.uniform(2, 6, nb)
shade = rng.uniform(0.75, 1.3, nb)
for i in range(nb):
    c = tuple(int(min(255, k * shade[i])) for k in (70, 112, 40))
    p0 = (int(u[i]), int(v[i])); p1 = (int(u[i] + ln[i] * np.cos(ang[i])), int(v[i] - ln[i] * np.sin(ang[i])))
    cv2.line(img, p0, p1, c, 1, cv2.LINE_AA)

pu, pv = w2px(*HOME); s = int(1.6 / TEX_RES)
cv2.rectangle(img, (int(pu - s), int(pv - s)), (int(pu + s), int(pv + s)), (168, 168, 162), -1)
cv2.rectangle(img, (int(pu - s), int(pv - s)), (int(pu + s), int(pv + s)), (120, 120, 116), 6)
cv2.circle(img, (int(pu), int(pv)), int(1.25 / TEX_RES), (235, 190, 30), 9, cv2.LINE_AA)
hw, hh, bw = int(0.45 / TEX_RES), int(0.7 / TEX_RES), int(0.13 / TEX_RES)
cv2.rectangle(img, (int(pu - hw), int(pv - hh)), (int(pu - hw + bw), int(pv + hh)), (240, 240, 240), -1)
cv2.rectangle(img, (int(pu + hw - bw), int(pv - hh)), (int(pu + hw), int(pv + hh)), (240, 240, 240), -1)
cv2.rectangle(img, (int(pu - hw), int(pv - bw // 2)), (int(pu + hw), int(pv + bw // 2)), (240, 240, 240), -1)
print(f"ground {time.time() - t0:.1f}s")

# --- crop plants: rosettes on rows along x
size_field = noise(8.0, 1.0, (int(FIELD_H * 4), int(FIELD_W * 4)))      # 25 cm grid, growth variability
bm = bare_mask()
plants = []
ys = np.arange(ROW_SPACING / 2, FIELD_H, ROW_SPACING)
for yr in ys:
    if any(abs(yr - ty) < 0.35 for ty in TRAMLINES_Y):
        continue
    xs = np.arange(PLANT_SPACING / 2 + rng.uniform(0, PLANT_SPACING), FIELD_W - 0.1, PLANT_SPACING)
    for xp in xs:
        x = xp + rng.normal(0, 0.03); y = yr + rng.normal(0, 0.025)
        if FALLOW_X[0] - 0.1 <= x <= FALLOW_X[1] + 0.1 or rng.random() < MISSING_FRAC:
            continue
        u, v = w2px(x, y)
        if bm[int(v), int(u)]:
            continue
        gfac = float(np.clip(0.5 + 0.25 * size_field[int(y * 4) % size_field.shape[0], int(x * 4) % size_field.shape[1]], 0, 1))
        r = PLANT_R[0] + (PLANT_R[1] - PLANT_R[0]) * gfac + rng.normal(0, 0.012)
        plants.append((x, y, r, rng.uniform(0, 2 * np.pi), rng.uniform(0.85, 1.12), 0))
# weeds (small, sparse, random positions inside the crop area)
nw = int(FIELD_W * FIELD_H * WEED_DENSITY)
for x, y in zip(rng.uniform(0.2, FIELD_W - 0.2, nw), rng.uniform(0.2, FIELD_H - 0.2, nw)):
    plants.append((x, y, rng.uniform(0.025, 0.05), rng.uniform(0, 2 * np.pi), rng.uniform(0.8, 1.1), 1))
plants = np.array(plants)

sun = np.array([0.06, -0.05])   # shadow offset, m (sun from the north-west, late morning)
for x, y, r, rot, sh, typ in plants:
    u, v = w2px(x, y); R = r / TEX_RES
    # shadow
    su, sv = w2px(x + sun[0] * r / 0.15, y + sun[1] * r / 0.15)
    cv2.circle(img, (int(su), int(sv)), int(R * 0.95), (60, 46, 34), -1, cv2.LINE_AA)
    nl = 7 if typ == 0 else 4
    for k in range(nl):
        a = rot + k * 2 * np.pi / nl + rng.normal(0, 0.15)
        L = R * rng.uniform(0.55, 0.62); Wd = R * rng.uniform(0.28, 0.36)
        cu, cvv = u + np.cos(a) * L * 0.85, v - np.sin(a) * L * 0.85
        dark = (int(46 * sh), int(108 * sh), int(38 * sh)) if typ == 0 else (int(70 * sh), int(120 * sh), int(40 * sh))
        lite = (int(84 * sh), int(150 * sh), int(60 * sh)) if typ == 0 else (int(98 * sh), int(150 * sh), int(58 * sh))
        cv2.ellipse(img, (int(cu), int(cvv)), (max(1, int(L)), max(1, int(Wd))), -np.degrees(a), 0, 360, dark, -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(cu), int(cvv)), (max(1, int(L * 0.8)), max(1, int(Wd * 0.62))), -np.degrees(a), 0, 360, lite, -1, cv2.LINE_AA)
        cv2.line(img, (int(u), int(v)), (int(u + np.cos(a) * L * 1.5), int(v - np.sin(a) * L * 1.5)),
                 (int(140 * sh), int(185 * sh), int(110 * sh)), 1, cv2.LINE_AA)
    if typ == 0:   # heart of the rosette
        cv2.circle(img, (int(u), int(v)), max(1, int(R * 0.28)), (int(120 * sh), int(170 * sh), int(80 * sh)), -1, cv2.LINE_AA)
print(f"plants {len(plants)} ({int((plants[:, 5] == 0).sum())} crop) {time.time() - t0:.1f}s")

np.save(f"{OUT}/field_tex.npy", img)
np.savez(f"{OUT}/field_plants.npz", plants=plants)
small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(f"{OUT}/field_tex_3d.jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
mp = cv2.resize(img, (W // 10, H // 10), interpolation=cv2.INTER_AREA)
cv2.imwrite(f"{OUT}/field_map.png", cv2.cvtColor(mp, cv2.COLOR_RGB2BGR))
print(f"done {W}x{H} {time.time() - t0:.1f}s")
