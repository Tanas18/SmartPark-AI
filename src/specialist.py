"""Conservative refinement for ambiguous parking scenes."""
import cv2
import numpy as np


def refine(views, baseline, image_area):
    count = len(baseline[0])
    if count < 5:
        return baseline
    points = np.concatenate([p for p, _ in views])
    scores = np.concatenate([s for _, s in views])
    source = np.repeat(np.arange(len(views)), [len(s) for _, s in views])
    areas = np.array([cv2.contourArea(q) for q in points])
    rects = [cv2.minAreaRect(q) for q in points]
    ids = np.asarray(cv2.dnn.NMSBoxesRotated(
        rects, scores.tolist(), .055, .28), dtype=int).ravel()
    low, high = points.min(1), points.max(1)
    rank = []
    for i in ids:
        # Count only the best overlapping vote per model and scale.
        support = np.zeros(len(views))
        nearby = ((high > low[i]) & (low < high[i])).all(1)
        for j in np.flatnonzero(nearby):
            overlap = cv2.intersectConvexConvex(points[i], points[j])[0]
            if overlap > .32 * (areas[i] + areas[j] - overlap):
                support[source[j]] = max(support[source[j]], scores[j])
        rank.append(.55 * scores[i] + .45 * support.mean())
    rank = np.asarray(rank)
    reliable = ids[rank > .20]
    if len(reliable) < 5 or len(ids) < count:
        return baseline
    fraction = np.median(areas[reliable]) / image_area
    coverage = fraction * count
    # Limit corrections when the projected area suggests distant rows
    # or a large near-field footprint. Tiny boxes require stronger support.
    if fraction < .0035 and coverage < .25:
        minimum = .12 if fraction < .002 else .08
        count = max(count, min(round(count * 1.12), np.count_nonzero(rank >= minimum)))
    elif fraction >= .005 and coverage > .22:
        count = min(count, max(round(count * .9), np.count_nonzero(rank >= .30)))
    selected = ids[np.argsort(-rank)[:count]]
    return points[selected], scores[selected]
