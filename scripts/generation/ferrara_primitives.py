"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Image-level pilot based on Ferrara et al. (2017), sections II.A–C."""
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/generation/fvc2004_db1_a_v1'
OUT = ROOT / 'outputs/generation/pilota_ferrara_fvc2004'


def orientations(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    average = lambda values: cv2.boxFilter(values, -1, (23, 23))
    x = average(gx**2 - gy**2)
    y = average(2 * gx * gy)
    power = average(gx**2 + gy**2)
    angle = (np.arctan2(y, x) / 2 + np.pi / 2) % np.pi
    mean = average(image)
    mask = (average(image**2) - mean**2 > 80) & (mean < 245)
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((13, 13), "uint8"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError('No usable foreground')
    foreground = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return angle, np.where(foreground, np.hypot(x, y) / (power + 1e-6), 0)


def window_slices(delta, length):
    return slice(max(delta, 0), min(length, length + delta)), slice(max(-delta, 0), min(length, length - delta))


def align(a, b, ta, ra, tb, rb):
    h, w = a.shape
    center = (w / 2, h / 2)
    ta, ra = ta[::4, ::4], ra[::4, ::4]
    rows, cols = ra.shape
    minimum = .6 * max(np.count_nonzero(ra), np.count_nonzero(rb[::4, ::4]))
    best = None
    for degrees in range(-45, 46, 5):
        matrix = cv2.getRotationMatrix2D(center, degrees, 1)
        warp = lambda values: cv2.warpAffine(values, matrix, (w, h), flags=cv2.INTER_NEAREST)[::4, ::4]
        theta, reliability = warp(tb), warp(rb)
        theta = (theta - np.deg2rad(degrees)) % np.pi
        for dy in range(-20, 21):
            ya, yb = window_slices(dy, rows)
            for dx in range(-20, 21):
                xa, xb = window_slices(dx, cols)
                r1, r2 = ra[ya, xa], reliability[yb, xb]
                common = (r1 > 0) & (r2 > 0)
                if common.sum() < minimum:
                    continue
                weight = (r1 + r2)[common]
                similarity = 1 - 2 * np.abs(ta[ya, xa] - theta[yb, xb])[common] / np.pi
                score = float(weight @ similarity / weight.sum())
                if best is None or score > best[0]:
                    transform = matrix.copy()
                    transform[:, 2] += (dx * 4, dy * 4)
                    best = score, transform
    if best is None:
        raise ValueError('No alignment reaches minimum overlap0.60')
    return best


def frequency(image, angles, y, x):
    offsets = np.arange(-11, 12, dtype=np.float32)
    theta = angles[y, x, None]
    mx = (x[:, None] - np.sin(theta) * offsets).astype("float32")
    my = (y[:, None] + np.cos(theta) * offsets).astype("float32")
    profile = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    profile -= profile.mean(axis=1, keepdims=True)
    grid = np.linspace(1/15, 1/5, 81)
    spectrum = np.abs((profile * np.hanning(23)) @ np.exp(-2j*np.pi*offsets[:, None]*grid))
    return grid[spectrum.argmax(axis=1)]


def minutiae(image, mask):
    with TemporaryDirectory() as name:
        folder = Path(name)
        source = folder / "input.png"
        Image.fromarray(np.where(mask, image, 255).astype("uint8")).save(source, dpi=(500, 500))
        output = folder / "minutiae"
        subprocess.run([ROOT / 'scripts/third_party/nbis/bin/mindtct', "-m1", source, output],
                       check=True, capture_output=True)
        return np.array([list(map(int, line.split()[:2]))
                         for line in output.with_suffix(".xyt").read_text().splitlines()]).reshape(-1, 2)






# Support module: historical standalone execution intentionally disabled.
