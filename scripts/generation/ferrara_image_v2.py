"""Versioned image-level adaptation: paper tau and transported orientation maps.

MINDTCT and the spectral frequency estimator remain declared substitutions.
The v1 implementation and existing generated images are never modified.
"""
import cv2
import numpy as np

from ferrara_primitives import align, frequency, minutiae, orientations

PARAMETERS = dict(version="ferrara_image_v2", sigmoid_mu=15., sigmoid_tau=.3,
                  orientation_map="transport original map and reliability; nearest-neighbour",
                  alignment_rotation_degrees=[-45, 45, 5], translation_pixels=[-80, 80, 4],
                  cut_degrees=[0, 177, 3], minimum_overlap=.6, band_pixels=30,
                  weights=[1/3, 1/3, 1/3],
                  substitutions=["MINDTCT minutiae", "single-profile spectral frequencies",
                                 "local foreground segmentation and finite alignment search"])


def transport(theta, reliability, transform, shape):
    """Transport axial angles in image coordinates using the rigid affine matrix."""
    height, width = shape
    rotated = cv2.warpAffine(theta, transform, (width, height), flags=cv2.INTER_NEAREST)
    quality = cv2.warpAffine(reliability, transform, (width, height), flags=cv2.INTER_NEAREST)
    # atan2 of the first matrix column gives the image-coordinate angle change.
    delta = np.arctan2(transform[1, 0], transform[0, 0])
    return (rotated + delta) % np.pi, quality


def sigmoid(counts):
    return 1 / (1 + np.exp(-PARAMETERS["sigmoid_tau"] *
                           (np.asarray(counts, dtype=float) - PARAMETERS["sigmoid_mu"])))


def generate(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('Sources must have identical two-dimensional geometry')
    ta, ra = orientations(a)
    tb_original, rb = orientations(b)
    alignment, transform = align(a, b, ta, ra, tb_original, rb)
    b = cv2.warpAffine(b, transform, a.shape[::-1], borderValue=255)
    tb, qb = transport(tb_original, rb, transform, a.shape)
    common = (ra > 0) & (qb > 0)
    # Use the same sampled geometry and original-map denominator as align().
    denominator = max(np.count_nonzero(ra[::4, ::4]), np.count_nonzero(rb[::4, ::4]))
    overlap = np.count_nonzero(common[::4, ::4]) / max(denominator, 1)
    if not common.any() or overlap < PARAMETERS["minimum_overlap"]:
        raise ValueError('Final overlap below0.60 in orientation-map geometry')
    cy, cx = np.argwhere(common).mean(axis=0)
    y, x = np.where(common[::4, ::4])
    y, x = 4*y, 4*x
    f1, f2 = frequency(a, ta, y, x), frequency(b, tb, y, x)
    m1, m2 = minutiae(a, common), minutiae(b, common)
    best = None
    for degrees in range(0, 180, 3):
        angle = np.deg2rad(degrees)
        normal = np.sin(angle), np.cos(angle)
        distance = lambda xx, yy: (xx-cx)*normal[0] + (yy-cy)*normal[1]
        band = np.abs(distance(x, y)) <= 30
        if not band.any():
            continue
        xx, yy = x[band], y[band]
        orientation = np.average(1-2*np.abs(ta[yy, xx]-tb[yy, xx])/np.pi,
                                 weights=ra[yy, xx]+qb[yy, xx])
        frequency_score = np.mean(1-np.abs(f1[band]-f2[band])/(1/5-1/15))
        p1 = np.count_nonzero(distance(*m1.T) >= 0)
        p2 = np.count_nonzero(distance(*m2.T) >= 0)
        counts = [(p1, len(m2)-p2), (p2, len(m1)-p1)]
        balance = [float(sigmoid(pair).mean()) for pair in counts]
        swap = balance[1] > balance[0]
        score = (orientation + frequency_score + max(balance)) / 3
        if best is None or score > best[0]:
            best = (score, degrees, normal, swap, counts[int(swap)],
                    dict(orientation=float(orientation), frequency=float(frequency_score),
                         minutiae=float(max(balance))))
    if best is None:
        raise ValueError('No valid cut band')
    score, degrees, normal, swap, counts, components = best
    yy, xx = np.indices(a.shape)
    weight = np.clip(.5 + ((xx-cx)*normal[0] + (yy-cy)*normal[1])/60, 0, 1)
    positive, negative = (b, a) if swap else (a, b)
    pixels = np.where(common, positive*weight + negative*(1-weight), 255)
    return pixels.round().astype("uint8"), dict(
        version=PARAMETERS["version"], alignment=float(alignment), transform=transform.tolist(),
        sampled_overlap=float(overlap), center=[float(cx), float(cy)],
        cut_score=float(score), cut_degrees=degrees, positive_source="B" if swap else "A",
        retained_minutiae=list(map(int, counts)), score_components=components)
