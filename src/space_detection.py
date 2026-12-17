"""Scale selection for oriented parking-space detections."""
import cv2
import numpy as np


def _boxes(result):
    if result.obb is None or not len(result.obb):
        return np.empty((0, 4, 2), np.float32), np.empty(0, np.float32)
    p = result.obb.xyxyxyxy.cpu().numpy().astype(np.float32, copy=False)
    s = result.obb.conf.cpu().numpy()
    valid = np.isfinite(p).all(axis=(1, 2)) & np.isfinite(s)
    return p[valid], s[valid]


def combine_views(base, detail, image_area):
    """Merge overlapping rectangles without counting a space twice."""
    p, s = base
    areas = [cv2.contourArea(q) for q in p]
    # Small projected spaces are more easily missed in distant rows.
    fraction = np.median(areas) / image_area if len(areas) >= 5 else 1.0
    threshold = .10 if fraction < .004 else .16 if fraction < .007 else .25
    points = np.concatenate([p, detail[0]])
    scores = np.concatenate([s, detail[1]])
    if not len(points):
        return points, scores
    rects = [cv2.minAreaRect(q) for q in points]
    keep = cv2.dnn.NMSBoxesRotated(rects, scores.tolist(), .09, .28)
    selected = []
    low, high = points.min(1), points.max(1)
    areas = [cv2.contourArea(q) for q in points]
    for i in keep:
        # Only the other scale can corroborate a candidate. Use the best
        # match so adjacent spaces cannot inflate the confidence.
        other = (np.arange(len(points)) < len(p)) != (i < len(p))
        nearby = ((high > low[i]) & (low < high[i])).all(1)
        support = 0.
        for j in np.flatnonzero(other & nearby):
            overlap = cv2.intersectConvexConvex(points[i], points[j])[0]
            if overlap > .32 * (areas[i] + areas[j] - overlap):
                support = max(support, scores[j])
        if .75 * scores[i] + .25 * support >= threshold:
            selected.append(i)
    return points[selected], scores[selected]


def detect_spaces(model, image, threshold=None, specialist=None):
    def predict(size, cutoff):
        return _boxes(model.predict(
            source=image, imgsz=size, conf=cutoff, iou=.30,
            max_det=1000, device="cpu", verbose=False
        )[0])

    floor = .25 if threshold is None else threshold
    base = predict(640, floor)
    points, scores = base
    if len(scores) >= 5 and np.median(scores) >= .80:
        keep = scores >= max(floor, .55)
        return points[keep], scores[keep]
    if threshold is not None:
        return predict(960, threshold)
    area = image.shape[0] * image.shape[1]
    detail = predict(960, .055 if specialist is not None else .10)
    mask = detail[1] >= .10
    baseline = combine_views(base, (detail[0][mask], detail[1][mask]), area)
    if specialist is None or len(baseline[0]) < 5:
        return baseline
    if __package__:
        from .specialist import refine
    else:
        from specialist import refine
    extra = _boxes(specialist.predict(
        source=image, imgsz=640, conf=.055, iou=.30,
        max_det=1000, device="cpu", verbose=False
    )[0])
    return refine((base, detail, extra), baseline, area)
