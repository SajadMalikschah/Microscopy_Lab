"""Train the bacillus classifier used by bacillus_detector.py.

Steps:   dedupe   find images repeated across splits, so they can't inflate the score
         extract  measure every candidate in a split and cache the result
         train    fit on the train split, pick the threshold on val, save the model
         reference  record the training images' typical background colour
         final    score the saved model on the test split, once, at the very end

Run from the project folder with the notebook's Python:
    python Python_Code/train_detector.py dedupe
    python Python_Code/train_detector.py extract train
    python Python_Code/train_detector.py extract val
    python Python_Code/train_detector.py train
    python Python_Code/train_detector.py reference
    python Python_Code/train_detector.py final
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image
from scipy import ndimage as ndi

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "Python_Code"))
sys.path.append(str(PROJECT / ".python_libs"))   # fallback only: contains Linux builds

import joblib
import numpy as np
from skimage import measure
from sklearn.ensemble import HistGradientBoostingClassifier

import bacillus_detector as bd

DATASET = PROJECT / "Datasets" / "ZN_Sputum"
CACHE = PROJECT / "Python_Code" / ".feature_cache"
MODEL_PATH = PROJECT / "Python_Code" / "bacillus_model.joblib"
INFO_PATH = PROJECT / "Python_Code" / "bacillus_model_info.json"
EXCLUSIONS_PATH = PROJECT / "Python_Code" / "excluded_images.json"
MIN_OVERLAP = 0.5   # share of a candidate's pixels that must lie inside expert boxes
TWIN_CORRELATION = 0.7   # 0.99+ = same field; about 0.7-0.9 = likely the same microscope session


def split_images(split):
    return sorted((DATASET / "images" / split).iterdir())


def label_file(split, path):
    return DATASET / "labels" / split / f"{path.stem}.txt"


def dedupe():
    """List images too similar to one in a later split.

    The test split is never altered. Train images resembling val or test images
    are dropped from training, and val images resembling test images are dropped
    from tuning.
    """
    fingerprints, names = [], []
    for split in ("train", "val", "test"):
        for path in split_images(split):
            with Image.open(path) as image:
                gray = np.asarray(image.convert("L").resize((128, 96), Image.BILINEAR), np.float32)
            gray = gray - ndi.gaussian_filter(gray, 6)    # ignore overall lighting
            fingerprints.append(((gray - gray.mean()) / (gray.std() + 1e-6)).ravel())
            names.append((split, path.name))
    fingerprints = np.stack(fingerprints)
    similarity = fingerprints @ fingerprints.T / fingerprints.shape[1]
    splits = np.array([split for split, _ in names])

    excluded = {"train": set(), "val": set()}
    for i, (split, name) in enumerate(names):
        later = {"train": ("val", "test"), "val": ("test",)}.get(split)
        if later and (similarity[i, np.isin(splits, later)] > TWIN_CORRELATION).any():
            excluded[split].add(name)
    EXCLUSIONS_PATH.write_text(json.dumps({k: sorted(v) for k, v in excluded.items()}, indent=2))
    print({k: len(v) for k, v in excluded.items()}, "images excluded")


def without_excluded(data, excluded):
    """Copy of cached data with the listed images removed."""
    kept = [i for i, name in enumerate(data["names"]) if name not in set(excluded)]
    renumber = -np.ones(len(data["names"]), int)
    renumber[kept] = np.arange(len(kept))
    mask = renumber[data["image"]] >= 0
    return {
        "X": data["X"][mask], "y": data["y"][mask], "image": renumber[data["image"][mask]],
        "box_ids": [data["box_ids"][i] for i in kept], "n_boxes": data["n_boxes"][kept],
        "names": [data["names"][i] for i in kept],
    }


def process_image(job):
    """Measure one image's candidates and label each one as bacillus or not."""
    split, path = job
    rgb = bd.load_rgb(path)
    height, width = rgb.shape[:2]
    boxes = bd.read_boxes(label_file(split, path), height, width)
    z, spread = bd.purple_score(rgb)
    labels = bd.find_candidates(z)
    regions, features = bd.candidate_features(rgb, z, spread, labels)

    in_any_box = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in boxes:
        in_any_box[y0:y1, x0:x1] = True

    targets, box_ids = [], []
    for r in regions:
        cy, cx = r.centroid
        inside = [i for i, (x0, y0, x1, y1) in enumerate(boxes) if x0 <= cx < x1 and y0 <= cy < y1]
        overlap = in_any_box[r.coords[:, 0], r.coords[:, 1]].mean()
        targets.append(bool(inside) and overlap >= MIN_OVERLAP)
        box_ids.append(inside)
    return features, np.asarray(targets, bool), box_ids, len(boxes)


def extract(split):
    CACHE.mkdir(exist_ok=True)
    paths = split_images(split)
    start = time.time()
    with Pool(3) as pool:
        results = []
        for i, result in enumerate(pool.imap(process_image, [(split, p) for p in paths], chunksize=4), 1):
            results.append(result)
            if i % 50 == 0:
                print(f"{split}: {i}/{len(paths)} ({time.time() - start:.0f}s)", flush=True)

    candidates_per_image = np.array([len(r[1]) for r in results])
    joblib.dump({
        "X": np.vstack([r[0] for r in results]),
        "y": np.concatenate([r[1] for r in results]),
        "image": np.repeat(np.arange(len(results)), candidates_per_image),
        "box_ids": [r[2] for r in results],
        "n_boxes": np.array([r[3] for r in results]),
        "names": [p.name for p in paths],
    }, CACHE / f"{split}.joblib", compress=3)
    print(f"{split}: {candidates_per_image.sum()} candidates from {len(paths)} images "
          f"in {time.time() - start:.0f}s", flush=True)


def score_at(data, probabilities, threshold):
    """Strict and lenient scores from cached candidates, at one threshold."""
    keep = probabilities >= threshold
    rows = []
    for i, n_boxes in enumerate(data["n_boxes"]):
        taken, found = set(), set()
        correct = matched = detections = 0
        for candidate in np.flatnonzero(keep & (data["image"] == i)):
            detections += 1
            inside = data["box_ids"][i][candidate - np.searchsorted(data["image"], i)]
            if inside:
                correct += 1
                found.update(inside)
                free = [b for b in inside if b not in taken]
                if free:
                    taken.add(free[0])
                    matched += 1
        rows.append((n_boxes, detections, len(found), correct, matched))
    return bd.metrics(rows), np.array(rows)


def train():
    excluded = json.loads(EXCLUSIONS_PATH.read_text())
    train_data = without_excluded(joblib.load(CACHE / "train.joblib"), excluded["train"])
    val_data = without_excluded(joblib.load(CACHE / "val.joblib"), excluded["val"])
    print(f"train: {len(train_data['names'])} images, {len(train_data['y'])} candidates, "
          f"{train_data['y'].mean():.1%} bacilli")
    print(f"val:   {len(val_data['names'])} images, {len(val_data['y'])} candidates, "
          f"{val_data['y'].mean():.1%} bacilli")

    best = None
    for leaves in (15, 31):
        for iterations in (150, 300, 500):
            model = HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=iterations, max_leaf_nodes=leaves,
                l2_regularization=1.0, early_stopping=False, random_state=0,
            ).fit(train_data["X"], train_data["y"])
            probabilities = model.predict_proba(val_data["X"])[:, 1]
            for threshold in np.arange(0.15, 0.86, 0.05):
                scores, _ = score_at(val_data, probabilities, threshold)
                if best is None or scores["strict_f1"] > best["scores"]["strict_f1"]:
                    best = {"model": model, "threshold": float(round(threshold, 2)),
                            "leaves": leaves, "iterations": iterations, "scores": scores}
            print(f"leaves={leaves} iterations={iterations}: best val strict F1 so far "
                  f"{best['scores']['strict_f1']:.3f}", flush=True)

    joblib.dump(best["model"], MODEL_PATH, compress=3)
    INFO_PATH.write_text(json.dumps({
        "threshold": best["threshold"], "leaves": best["leaves"], "iterations": best["iterations"],
        "candidate_z": bd.CANDIDATE_Z, "val_scores": {k: round(float(v), 4) for k, v in best["scores"].items()},
    }, indent=2))
    print("chosen:", {k: v for k, v in best.items() if k != "model"})


def reference():
    """Save the training images' typical background colour for the out-of-range check."""
    colours = np.array([bd.background_colour(bd.load_rgb(p)) for p in split_images("train")])
    info = json.loads(INFO_PATH.read_text())
    info["background_reference"] = {
        "mean": colours.mean(axis=0).tolist(),
        "inverse_covariance": np.linalg.inv(np.cov(colours.T)).tolist(),
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    for split in ("train", "val", "test"):
        distances = [bd.distance_from_training(bd.load_rgb(p), info["background_reference"])
                     for p in split_images(split)]
        flagged = sum(d > bd.MAX_TRAINING_DISTANCE for d in distances)
        print(f"{split}: {flagged}/{len(distances)} images flagged", flush=True)


def compare_on(split, gap=0):
    """Run the real detector end to end, beside the rule-based baseline."""
    model = joblib.load(MODEL_PATH)
    threshold = json.loads(INFO_PATH.read_text())["threshold"]
    new_rows, old_rows = [], []
    for path in split_images(split):
        rgb = bd.load_rgb(path)
        boxes = bd.read_boxes(label_file(split, path), *rgb.shape[:2])
        new_rows.append(bd.score_image(bd.detect_bacilli(rgb, model, threshold)[0], boxes))
        old_rows.append(bd.score_image(bd.rule_based_detect(rgb), boxes))

    report = {}
    for name, rows in (("old_rules", old_rows), ("new_classifier", new_rows)):
        rows = np.array(rows)
        scores = {k: round(float(v), 3) for k, v in bd.metrics(rows).items()}
        scores["count_error_per_image"] = round(float(np.abs(rows[:, 1] - rows[:, 0]).mean()), 2)
        report[name] = scores
    print(split, json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "dedupe":
        dedupe()
    elif step == "extract":
        extract(sys.argv[2])
    elif step == "train":
        train()
    elif step == "reference":
        reference()
    elif step == "compare":
        compare_on(sys.argv[2])
    elif step == "final":
        report = compare_on("test")
        info = json.loads(INFO_PATH.read_text())
        info["test_report"] = report
        INFO_PATH.write_text(json.dumps(info, indent=2))
