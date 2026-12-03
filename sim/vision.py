"""Onboard camera model (gimbal-stabilised pinhole over the ground plane) and crop detection.

The ground is planar, so the camera image is an exact perspective warp (homography) of the 1 cm/px
ground texture. Detection uses only the rendered RGB image: Excess-Green index -> Otsu threshold ->
morphology -> connected components -> size/shape filter in ground units.
"""
import numpy as np
import cv2
from params import *

f_px = (CAM_W / 2) / np.tan(CAM_HFOV / 2)
K = np.array([[f_px, 0, CAM_W / 2], [0, f_px, CAM_H / 2], [0, 0, 1.0]])
A_TEX = np.array([[TEX_RES, 0, TEX_X0], [0, -TEX_RES, TEX_Y1], [0, 0, 1.0]])   # texture px -> world xy

# crop map (what the drone has learned from the camera), 10 cm cells, row 0 = MAP_Y0
MAP_RES = 0.10
MAP_X0, MAP_Y0 = -HEADLAND, -HEADLAND
MAP_W, MAP_H = int((FIELD_W + 2 * HEADLAND) / MAP_RES), int((FIELD_H + 2 * HEADLAND) / MAP_RES)
A_MAP = np.array([[MAP_RES, 0, MAP_X0], [0, MAP_RES, MAP_Y0], [0, 0, 1.0]])       # map px -> world xy


def cam_pose(p_cam, yaw, pitch=CAM_PITCH, roll_err=0.0, pitch_err=0.0):
    """Rotation world<-cam (columns = cam x right, y down, z optical axis) and camera centre."""
    th = pitch + pitch_err
    d = np.array([np.cos(th) * np.cos(yaw), np.cos(th) * np.sin(yaw), -np.sin(th)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    dn = np.cross(d, r)
    if roll_err:
        c, s = np.cos(roll_err), np.sin(roll_err)
        r, dn = c * r + s * dn, -s * r + c * dn
    return np.column_stack([r, dn, d]), np.asarray(p_cam, float)


def H_ground_to_img(Rwc, C):
    Rt = Rwc.T
    M = np.column_stack([Rt[:, 0], Rt[:, 1], -Rt @ C])
    return K @ M


def render(tex, Rwc, C, rng=None, blur=0.0):
    H = H_ground_to_img(Rwc, C) @ A_TEX
    img = cv2.warpPerspective(tex, H, (CAM_W, CAM_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if blur > 0.6:
        k = int(min(9, blur)) | 1
        img = cv2.blur(img, (k, 1))
    img = img.astype(np.float32)
    # lens vignetting + sensor noise + slight exposure variation
    yy, xx = np.mgrid[0:CAM_H, 0:CAM_W]
    rr = ((xx - CAM_W / 2) ** 2 + (yy - CAM_H / 2) ** 2) / (CAM_W / 2) ** 2
    img *= (1 - 0.22 * rr)[..., None]
    if rng is not None:
        img += rng.normal(0, 3.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def ground_area_per_px(Hgi, u, v):
    """m2 covered by one image pixel at (u, v), from the Jacobian of the image->ground homography."""
    Hig = np.linalg.inv(Hgi)
    p = Hig @ np.array([u, v, 1.0]); w = p[2]
    J = (Hig[:2, :2] * w - np.outer(p[:2], Hig[2, :2])) / w ** 2
    return abs(np.linalg.det(J))


KER3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
KER7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def detect(img, Hgi):
    """Returns (crop_mask uint8, list of detections (x, y, w, h, cls, area_m2), exg_threshold)."""
    f = img.astype(np.float32) + 1.0
    s = f.sum(-1)
    exg = (2 * f[..., 1] - f[..., 0] - f[..., 2]) / s          # excess green on chromatic coordinates
    e8 = np.clip((exg + 0.1) * 400, 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(e8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, 72)                                         # floor: bare-soil-only frames have no green mode
    m = (e8 > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KER3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KER7)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, np.uint8)
    dets = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 6:
            continue
        a_m2 = a * ground_area_per_px(Hgi, cent[i][0], cent[i][1])
        if a_m2 > 0.6:                                         # large continuous vegetation = grass headland
            dets.append((x, y, w, h, "grass", a_m2))
            continue
        if a_m2 < 0.012:                                       # too small for a crop plant = weed / noise
            dets.append((x, y, w, h, "weed", a_m2))
            continue
        keep[i] = 1
        dets.append((x, y, w, h, "crop", a_m2))
    return keep[lab] * 255, dets, thr


class CropMap:
    def __init__(self):
        self.crop = np.zeros((MAP_H, MAP_W), np.uint8)
        self.seen = np.zeros((MAP_H, MAP_W), np.uint8)
        self.ones = np.full((CAM_H, CAM_W), 255, np.uint8)
        self.ones[: int(CAM_H * 0.08)] = 0                     # ignore the far, low-resolution top band

    def update(self, mask, Hgi):
        Hmi = np.linalg.inv(A_MAP) @ np.linalg.inv(Hgi)        # image px -> map px
        fp = cv2.warpPerspective(self.ones, Hmi, (MAP_W, MAP_H), flags=cv2.INTER_NEAREST) > 0
        cm = cv2.warpPerspective(mask, Hmi, (MAP_W, MAP_H), flags=cv2.INTER_LINEAR) > 64
        self.crop[fp] = cm[fp] * 255
        self.seen[fp] = 255

    def query(self, x, y, hx, hy, half_along, half_across):
        """Fraction of crop cells and fraction of observed cells in a rotated rectangle."""
        a = np.arange(-half_along, half_along + 1e-9, MAP_RES)
        c = np.arange(-half_across, half_across + 1e-9, MAP_RES)
        A, Cc = np.meshgrid(a, c)
        X = x + A * hx - Cc * hy; Y = y + A * hy + Cc * hx
        j = ((X - MAP_X0) / MAP_RES).astype(int); i = ((Y - MAP_Y0) / MAP_RES).astype(int)
        ok = (i >= 0) & (i < MAP_H) & (j >= 0) & (j < MAP_W)
        if not ok.any():
            return 0.0, 0.0
        return (self.crop[i[ok], j[ok]] > 0).mean(), (self.seen[i[ok], j[ok]] > 0).mean()
