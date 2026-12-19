"""Two-stage bacillus detector, shared by train_detector.py and code.ipynb.

Stage 1 (candidates): a loose colour threshold that catches almost every
bacillus, along with plenty of debris.
Stage 2 (classifier): a trained model scores each candidate from its shape and
colour, and keeps the ones that look like bacilli.

All values assume images at WORK_WIDTH, as produced by load_rgb().
"""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, measure, morphology
from skimage.segmentation import relabel_sequential

WORK_WIDTH = 1024

LOCAL_SIGMA = 10        # neighbourhood size for "more purple than surroundings"
CANDIDATE_Z = 3.0       # loose on purpose: stage 2 removes the false candidates
CANDIDATE_MIN_AREA = 15
CANDIDATE_MAX_AREA = 6000
RING_WIDTH = 6          # width in pixels of the background ring around an object
MAX_TRAINING_DISTANCE = 4.5   # 99% of training images score below 3.75
MERGE_GAP = 8           # detections this close are treated as one bacillus (chosen on val)

FEATURE_NAMES = [
    # size and shape
    "area", "length", "width", "elongation", "eccentricity", "solidity", "extent",
    "circularity", "skeleton_length", "thickness", "curviness", "touches_border",
    # colour score
    "z_mean", "z_max", "z_std",
    # object colour
    "r", "g", "b", "saturation", "value", "L", "a", "b_lab", "L_std", "a_std",
    # contrast with the ring around the object
    "delta_L", "delta_a", "delta_b", "delta_saturation",
    # whole-image context
    "image_L", "image_a", "image_b", "image_z_spread", "candidate_density",
]


def load_rgb(path, width=WORK_WIDTH):
    """Load an image as RGB floats 0..1 at the working width (same as the notebook)."""
    with Image.open(path) as image:
        arr = np.array(image.convert("RGB"))
    rgb = arr.astype(np.float32) / 255.0
    h, w = rgb.shape[:2]
    if w == width:
        return rgb
    new_h = round(h * width / w)
    resized = Image.fromarray((rgb * 255).astype(np.uint8)).resize((width, new_h), Image.BILINEAR)
    return np.asarray(resized).astype(np.float32) / 255.0


def purple_score(rgb, sigma=LOCAL_SIGMA):
    """Robust z-score of how much more purple each pixel is than its surroundings.

    Returns the score and the image's spread, which is used as a feature.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    purple = (r + b) / 2 - g
    local = purple - ndi.gaussian_filter(purple, sigma)
    med = np.median(local)
    spread = np.median(np.abs(local - med)) * 1.4826 + 1e-6
    return (local - med) / spread, spread


def find_candidates(z, min_area=CANDIDATE_MIN_AREA, max_area=CANDIDATE_MAX_AREA, threshold=CANDIDATE_Z):
    """Label image of everything loosely purple enough and of a plausible size."""
    labels = measure.label(morphology.opening(z > threshold, morphology.disk(1)))
    sizes = np.bincount(labels.ravel())
    too_big_or_small = (sizes < min_area) | (sizes > max_area)
    too_big_or_small[0] = False
    labels[too_big_or_small[labels]] = 0
    return relabel_sequential(labels)[0]


def candidate_features(rgb, z, spread, labels):
    """Return (regions, feature matrix) with one row per candidate."""
    regions = measure.regionprops(labels)
    if not regions:
        return [], np.zeros((0, len(FEATURE_NAMES)), np.float32)

    hsv = color.rgb2hsv(rgb)
    lab = color.rgb2lab(rgb)
    height, width = labels.shape
    image_context = [
        np.median(lab[..., 0]), np.median(lab[..., 1]), np.median(lab[..., 2]),
        spread, len(regions) / (height * width) * 1e6,
    ]

    rows = []
    for r in regions:
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        length, minor = r.axis_major_length, r.axis_minor_length
        elongation = length / (minor + 1e-6)
        perimeter = max(r.perimeter, 1.0)

        # Background ring: pixels near the object that belong to no candidate.
        pad = RING_WIDTH + 1
        y0, x0 = max(r.bbox[0] - pad, 0), max(r.bbox[1] - pad, 0)
        y1, x1 = min(r.bbox[2] + pad, height), min(r.bbox[3] + pad, width)
        crop = labels[y0:y1, x0:x1]
        ring = ndi.binary_dilation(crop == r.label, iterations=RING_WIDTH) & (crop == 0)
        if ring.any():
            ring_lab = lab[y0:y1, x0:x1][ring].mean(axis=0)
            ring_saturation = hsv[y0:y1, x0:x1, 1][ring].mean()
        else:
            ring_lab = lab[rr, cc].mean(axis=0)
            ring_saturation = hsv[rr, cc, 1].mean()

        skeleton_length = float(morphology.skeletonize(r.image).sum())
        object_lab = lab[rr, cc]
        object_rgb = rgb[rr, cc]
        object_z = z[rr, cc]
        saturation = hsv[rr, cc, 1].mean()
        value = hsv[rr, cc, 2].mean()
        touches = r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == height or r.bbox[3] == width

        rows.append([
            r.area, length, minor, elongation, r.eccentricity, r.solidity, r.extent,
            4 * np.pi * r.area / perimeter ** 2, skeleton_length,
            r.area / (skeleton_length + 1e-6), skeleton_length / (length + 1e-6), float(touches),
            object_z.mean(), object_z.max(), object_z.std(),
            *object_rgb.mean(axis=0), saturation, value,
            *object_lab.mean(axis=0), object_lab[:, 0].std(), object_lab[:, 1].std(),
            *(object_lab.mean(axis=0) - ring_lab), saturation - ring_saturation,
            *image_context,
        ])
    return regions, np.asarray(rows, np.float32)


def detect_bacilli(rgb, model, threshold):
    """Return (label image, scores). Labels are 0 = background, 1..N = bacilli.

    scores[i] is the classifier's confidence for label i + 1.
    """
    z, spread = purple_score(rgb)
    labels = find_candidates(z)
    regions, features = candidate_features(rgb, z, spread, labels)
    if not regions:
        return np.zeros(labels.shape, np.int32), np.zeros(0)
    probabilities = model.predict_proba(features)[:, 1]

    confidence_of_label = np.zeros(labels.max() + 1, np.float32)
    for region, probability in zip(regions, probabilities):
        if probability >= threshold:
            confidence_of_label[region.label] = probability
    confidence = confidence_of_label[labels]
    kept = confidence > 0
    if not kept.any():
        return np.zeros(labels.shape, np.int32), np.zeros(0)

    # Pieces of one bacillus lying within MERGE_GAP pixels become a single object.
    merged = measure.label(morphology.dilation(kept, morphology.disk(MERGE_GAP))) * kept
    merged = relabel_sequential(merged)[0].astype(np.int32)
    scores = ndi.maximum(confidence, merged, index=np.arange(1, merged.max() + 1))
    return merged, np.asarray(scores)


def background_colour(rgb):
    """Median L, a, b of the image, sampled every 4th pixel."""
    lab = color.rgb2lab(rgb[::4, ::4])
    return np.median(lab.reshape(-1, 3), axis=0)


def distance_from_training(rgb, reference):
    """How unusual this image's background is compared with the training images.

    Mahalanobis distance: roughly "how many spreads from typical". Above
    MAX_TRAINING_DISTANCE the detector's counts should not be trusted.
    """
    difference = background_colour(rgb) - np.asarray(reference["mean"])
    return float(np.sqrt(difference @ np.asarray(reference["inverse_covariance"]) @ difference))


def rule_based_detect(rgb, z_threshold=5.0, min_area=30, max_area=3000, min_elongation=1.5,
                      max_saturation=0.5, min_rel_brightness=0.90):
    """The original hand-tuned detector, kept unchanged as the baseline."""
    z, _ = purple_score(rgb)
    labels = measure.label(morphology.opening(z > z_threshold, morphology.disk(1)))
    hsv = color.rgb2hsv(rgb)
    background_brightness = np.median(hsv[..., 2])
    for r in measure.regionprops(labels):
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        elongation = r.axis_major_length / (r.axis_minor_length + 1e-6)
        keep = (
            min_area <= r.area <= max_area
            and elongation >= min_elongation
            and hsv[rr, cc, 1].mean() <= max_saturation
            and hsv[rr, cc, 2].mean() / background_brightness >= min_rel_brightness
        )
        if not keep:
            labels[rr, cc] = 0
    return relabel_sequential(labels)[0]


def read_boxes(label_file, height, width):
    """YOLO label file -> list of (x0, y0, x1, y1) in pixels."""
    boxes = []
    for line in Path(label_file).read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        boxes.append((max(int((cx - bw / 2) * width), 0), max(int((cy - bh / 2) * height), 0),
                      min(int((cx + bw / 2) * width) + 1, width), min(int((cy + bh / 2) * height) + 1, height)))
    return boxes


def score_image(labels, boxes):
    """Count matches for one image under two rules.

    Returns (boxes, detections, found_lenient, correct_lenient, matched_strict).

    Lenient is the notebook's section 12 rule: every detection centred in a box
    is correct, even if several share one box.
    Strict allows one detection per box, so extra pieces count as false alarms.
    """
    regions = measure.regionprops(labels)
    found = np.zeros(len(boxes), bool)
    taken = np.zeros(len(boxes), bool)
    correct = matched = 0
    for r in regions:
        cy, cx = r.centroid
        inside = [i for i, (x0, y0, x1, y1) in enumerate(boxes) if x0 <= cx < x1 and y0 <= cy < y1]
        if not inside:
            continue
        correct += 1
        found[inside] = True
        free = [i for i in inside if not taken[i]]
        if free:
            taken[free[0]] = True
            matched += 1
    return len(boxes), len(regions), int(found.sum()), correct, matched


def metrics(totals):
    """Recall, precision and F1 under both rules from summed score_image() rows."""
    n_boxes, n_detections, found, correct, matched = np.asarray(totals, float).sum(axis=0)
    f1 = lambda recall, precision: 2 * recall * precision / (recall + precision + 1e-9)
    lenient_r, lenient_p = found / max(n_boxes, 1), correct / max(n_detections, 1)
    strict_r, strict_p = matched / max(n_boxes, 1), matched / max(n_detections, 1)
    return {
        "lenient_recall": lenient_r, "lenient_precision": lenient_p, "lenient_f1": f1(lenient_r, lenient_p),
        "strict_recall": strict_r, "strict_precision": strict_p, "strict_f1": f1(strict_r, strict_p),
    }
