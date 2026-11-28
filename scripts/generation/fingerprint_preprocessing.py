"""Shared fingerprint foreground/contrast preparation used by current Ferrara-v2 identifier references.
The old image fusion generator is intentionally not included.
"""
import cv2
import numpy as np

def prepare(arr, max_side=320):
    h, w = arr.shape
    scale = max_side / max(h, w)
    im = cv2.resize(arr, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    x = im.astype(np.float32)
    mean = cv2.GaussianBlur(x, (0, 0), 5)
    variance = np.maximum(cv2.GaussianBlur(x*x, (0, 0), 5) - mean*mean, 0)
    mask = ((variance > 80) & (mean < 245)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1: raise ValueError('No usable foreground segmented')
    mask = (labels == 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    if mask.sum() < .1*mask.size: raise ValueError('Segmented area too small')
    lo, hi = np.percentile(x[mask], [2, 98])
    x = np.clip((x-lo)*255/max(hi-lo, 1), 0, 255)
    x[~mask] = 255
    return x.astype(np.float32), mask, scale

