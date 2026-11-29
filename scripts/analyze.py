"""Compare R1 runs on test A at the operating point of Plan.md, section 7.

Each variant gets the lowest confidence threshold with precision (any class) >= 0.90 on the whole test A (fit "test_a",
the primary one) and, as a sensitivity check, on test A without the clutter scenes (fit "no_clutter"): their foreign
objects have no annotations, so a box on one is a false alarm. Recall_any, and for c60 runs Recall_cls and the
class-confusion share, are reported per occlusion group and, for bins up to 60%, per D2S scene type. Groups "... no
clutter" leave out the objects of the clutter scenes. Variants of c1 runs end with _c1.
95% CIs come from 1000 bootstrap draws of the 120 scenes; each draw refits the threshold and all variants share the
draws, so differences between them are paired.

Near-identical boxes are removed first by class-agnostic NMS (--nms, IoU 0.9), from every variant alike: a c60 model
leaves boxes of different classes on one object and all but one would be false alarms. 0.9 and not the usual 0.7,
because in test B 0.7 would cost even a perfect detector half of the objects with box IoU > 0.7 that RQ2 is about.
--nms 1 turns it off.

The fit "no_clutter" goes to separate files: <out>_no_clutter.csv and <out>_no_clutter_diff.csv.

Usage: uv run python scripts/analyze.py runs/*/pred_test_a*.json [--gt data/d2s_yolo/test_a_gt.json]
       [--annotations data/d2s/annotations] [--out results/test_a_op_nms.csv]
"""

import argparse
import collections
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from evaluate import RUN, assign, groups
from pycocotools import mask as M

PRECISION = 0.90
DRAWS = 1000
SUBSETS = ("wo_occlusion", "occlusion", "clutter", "random_background_wo_clutter")
MODEL_PAIRS = (
    ("rfdetrs", "yolo11s"),
    ("rfdetrs", "yolo26s_e2e"),
    ("rfdetrs", "yolo26s_nms"),
    ("yolo26s_e2e", "yolo11s"),
    ("yolo26s_nms", "yolo11s"),
    ("yolo26s_nms", "yolo26s_e2e"),
)
PAIRS = (
    *MODEL_PAIRS,
    *((f"{a}_c1", f"{b}_c1") for a, b in MODEL_PAIRS),
    *((f"{v}_c1", v) for v in ("yolo11s", "yolo26s_e2e", "yolo26s_nms", "rfdetrs")),
)


def operating_point(scores: np.ndarray, tp: np.ndarray, weight: np.ndarray) -> float:
    """Lowest threshold with precision >= PRECISION; scores sorted descending, tied boxes stay together."""
    tie_end = np.r_[scores[1:] != scores[:-1], True]
    ok = (np.cumsum(weight * tp) >= PRECISION * np.cumsum(weight)) & tie_end
    assert ok.any(), "precision target never reached"
    return float(scores[np.flatnonzero(ok)[-1]])


def check_operating_point() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.7])
    assert operating_point(scores, np.array([1, 1, 0, 1]), np.ones(4)) == 0.8  # the tie at 0.7 gives precision 3/4
    assert operating_point(scores, np.array([1, 1, 0, 1]), np.array([1, 1, 0, 1])) == 0.7  # the false box not drawn


def nms(dt: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Indices of the boxes that class-agnostic NMS keeps; boxes are COCO [x, y, w, h]."""
    ious = np.asarray(M.iou(dt, dt, [0] * len(dt)))
    keep: list[int] = []
    for d in np.argsort(-scores, kind="stable"):
        if not (ious[d, keep] > iou).any():
            keep.append(int(d))
    return np.array(keep, int)


def check_nms() -> None:
    two = np.array([[0, 0, 10, 10], [1, 0, 10, 10], [50, 0, 10, 10]], float)  # IoU of the first two is 9/11
    assert nms(two, np.array([0.8, 0.9, 0.1]), 0.7).tolist() == [1, 2]
    assert nms(two, np.array([0.8, 0.9, 0.1]), 0.9).tolist() == [1, 0, 2]


def recall(score: np.ndarray, mask: np.ndarray, weight: np.ndarray, threshold: float) -> float:
    total = weight[mask].sum()
    return float((weight[mask] * (score[mask] >= threshold)).sum() / total) if total else np.nan


def variant_name(path: Path) -> str:
    run = RUN.fullmatch(path.parent.name)
    assert run, f"{path.parent.name} is not a run folder of train.py"
    assert run[2] == "R1", path  # shortcut: R1 only, extend when R2 runs exist
    head = "" if run[1] != "yolo26s" else "_nms" if path.stem.endswith("_nms") else "_e2e"
    return run[1] + head + ("_c1" if run[3] == "c1" else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, nargs="+", help="pred_test_a*.json files in run folders")
    ap.add_argument("--gt", type=Path, default=Path("data/d2s_yolo/test_a_gt.json"))
    ap.add_argument("--annotations", type=Path, default=Path("data/d2s/annotations"))
    ap.add_argument("--out", type=Path, default=Path("results/test_a_op_nms.csv"))
    ap.add_argument("--nms", type=float, default=0.9, metavar="IOU", help="class-agnostic NMS, 1 turns it off")
    args = ap.parse_args()
    check_operating_point()
    check_nms()

    gt = json.loads(args.gt.read_text())
    anns = gt["annotations"]
    names = {c["id"]: c["name"] for c in gt["categories"]}
    gt_box = np.array([a["bbox"] for a in anns], float)
    gt_cls = np.array([a["category_id"] for a in anns])
    objects: collections.defaultdict[int, list[int]] = collections.defaultdict(list)
    for i, a in enumerate(anns):
        objects[a["image_id"]].append(i)

    scenes = sorted({i["scene_id"] for i in gt["images"]})
    scene_index = {s: k for k, s in enumerate(scenes)}
    image_scene = {i["id"]: scene_index[i["scene_id"]] for i in gt["images"]}
    obj_scene = np.array([image_scene[a["image_id"]] for a in anns])

    subset_of = np.full(len(scenes), "other", dtype=object)
    for subset in SUBSETS:
        ids = [i["id"] for i in json.loads((args.annotations / f"D2S_validation_{subset}.json").read_text())["images"]]
        members = sorted({image_scene[i] for i in ids})
        assert (subset_of[members] == "other").all(), f"{subset} overlaps another subset"
        subset_of[members] = subset

    masks = groups(anns)
    occlusion = np.array([np.nan if a["occlusion"] is None else a["occlusion"] for a in anns])
    masks = {"0%": (occlusion == 0) & ~masks["truncated"]} | masks
    clutter = subset_of == "clutter"
    for g in ("all", "0-20", "20-40", "40-60"):
        masks[f"{g} no clutter"] = masks[g] & ~clutter[obj_scene]
    for subset in (*SUBSETS, "other"):  # occlusion bins within one scene type, so scene mix cannot explain the trend
        for occlusion_bin in ("0-20", "20-40", "40-60"):
            masks[f"{occlusion_bin} {subset}"] = masks[occlusion_bin] & (subset_of[obj_scene] == subset)

    counts = np.random.default_rng(0).multinomial(len(scenes), [1 / len(scenes)] * len(scenes), size=DRAWS)
    fits = {"test_a": np.ones(len(scenes), bool), "no_clutter": ~clutter}  # scenes the threshold is fitted on
    rows: dict[str, list[dict[str, Any]]] = {fit: [] for fit in fits}
    draws_any: dict[tuple[str, str], dict[str, np.ndarray]] = {}  # keyed by fit and variant
    points_any: dict[tuple[str, str], dict[str, float]] = {}

    for path in args.preds:
        name = variant_name(path)
        assert ("test_a", name) not in draws_any, f"two files for {name}: pass one seed"
        agnostic = name.endswith("_c1")
        boxes: collections.defaultdict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for p in json.loads(path.read_text()):
            boxes[p["image_id"]].append(p)

        score_any, score_cls = np.full(len(anns), -1.0), np.full(len(anns), -1.0)
        box_cls = np.zeros(len(anns), int)
        det_score, det_tp, det_scene = [], [], []
        for image in gt["images"]:  # images without objects still contribute false positives
            ds = boxes[image["id"]]
            if not ds:
                continue
            idx = np.array(objects[image["id"]], int)
            dt = np.array([d["bbox"] for d in ds], float)
            dt_cls, s = np.array([d["category_id"] for d in ds]), np.array([d["score"] for d in ds])
            if args.nms < 1:  # not just NMS at 1: rounding gives identical boxes an IoU slightly above 1
                kept = nms(dt, s, args.nms)
                dt, dt_cls, s = dt[kept], dt_cls[kept], s[kept]
            a = assign(gt_box[idx], gt_cls[idx], dt, dt_cls, s, same_class=False)
            c = assign(gt_box[idx], gt_cls[idx], dt, dt_cls, s, same_class=True)
            score_any[idx[a >= 0]], box_cls[idx[a >= 0]] = s[a[a >= 0]], dt_cls[a[a >= 0]]
            score_cls[idx[c >= 0]] = s[c[c >= 0]]
            tp = np.zeros(len(s), bool)
            tp[a[a >= 0]] = True
            det_score.append(s)
            det_tp.append(tp)
            det_scene.append(np.full(len(s), image_scene[image["id"]]))

        order = np.argsort(-np.concatenate(det_score), kind="stable")
        sorted_score, sorted_tp = np.concatenate(det_score)[order], np.concatenate(det_tp)[order]
        sorted_scene = np.concatenate(det_scene)[order]
        for fit, keep in fits.items():
            threshold = operating_point(sorted_score, sorted_tp, keep[sorted_scene])

            boot_any = {g: np.empty(DRAWS) for g in masks}
            boot_cls = {g: np.full(DRAWS, np.nan) for g in masks}
            for b, c in enumerate(counts):
                t = operating_point(sorted_score, sorted_tp, (c * keep)[sorted_scene])
                for g, m in masks.items():
                    boot_any[g][b] = recall(score_any, m, c[obj_scene], t)
                    if not agnostic:
                        boot_cls[g][b] = recall(score_cls, m, c[obj_scene], t)
            draws_any[fit, name] = boot_any

            unit = np.ones(len(anns))
            points_any[fit, name] = {g: recall(score_any, m, unit, threshold) for g, m in masks.items()}
            print(f"\n{name}, fit {fit}: threshold {threshold:.4f}, boxes kept {(sorted_score >= threshold).sum()}")
            print(
                f"{'group':38} {'n':>6} {'scenes':>6}  {'recall_any [95% CI]':24} {'recall_cls [95% CI]':24} confusion"
            )
            for g, m in masks.items():
                r_any, r_cls = points_any[fit, name][g], np.nan if agnostic else recall(score_cls, m, unit, threshold)
                any_lo, any_hi = np.nanpercentile(boot_any[g], [2.5, 97.5])
                cls_lo, cls_hi = (np.nan, np.nan) if agnostic else np.nanpercentile(boot_cls[g], [2.5, 97.5])
                share = (r_any - r_cls) / r_any if r_any else np.nan
                n_scenes = len(set(obj_scene[m].tolist()))
                print(
                    f"{g:38} {m.sum():6d} {n_scenes:6d}  {r_any:.3f} [{any_lo:.3f}, {any_hi:.3f}]     "
                    f"{r_cls:.3f} [{cls_lo:.3f}, {cls_hi:.3f}]     {share:.3f}"
                )
                rows[fit].append(
                    {
                        "variant": name,
                        "group": g,
                        "objects": int(m.sum()),
                        "scenes": n_scenes,
                        "threshold": round(threshold, 5),
                        "recall_any": round(r_any, 4),
                        "any_lo": round(float(any_lo), 4),
                        "any_hi": round(float(any_hi), 4),
                        "recall_cls": round(r_cls, 4),
                        "cls_lo": round(float(cls_lo), 4),
                        "cls_hi": round(float(cls_hi), 4),
                        "confusion_share": round(share, 4),
                    }
                )

            if agnostic:
                continue
            wrong = (score_any >= threshold) & (box_cls != gt_cls)
            pairs = collections.Counter(zip(gt_cls[wrong].tolist(), box_cls[wrong].tolist(), strict=True))
            top = [f"{names[t]} -> {names.get(p, p)}: {n}" for (t, p), n in pairs.most_common(5)]
            print(f"wrong-class hits {int(wrong.sum())}; top pairs: " + "; ".join(top))

    print("\npaired differences in recall_any [95% CI]; * = CI excludes 0")
    diff_rows: dict[str, list[dict[str, Any]]] = {fit: [] for fit in fits}
    for fit, (x, y) in itertools.product(fits, PAIRS):
        if (fit, x) not in draws_any or (fit, y) not in draws_any:
            continue
        for g in masks:
            lo, hi = np.nanpercentile(draws_any[fit, x][g] - draws_any[fit, y][g], [2.5, 97.5])
            d = points_any[fit, x][g] - points_any[fit, y][g]
            diff_rows[fit].append(
                {
                    "a": x,
                    "b": y,
                    "group": g,
                    "diff": round(d, 4),
                    "lo": round(float(lo), 4),
                    "hi": round(float(hi), 4),
                }
            )
            if g in {"all", "0%", "0-20", "20-40", "40-60", "all no clutter"}:
                star = " *" if lo > 0 or hi < 0 else ""
                print(f"{fit:10} {x:14} - {y:14} {g:14} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for fit in fits:
        stem = args.out.stem + ("" if fit == "test_a" else f"_{fit}")
        for out, table in ((f"{stem}.csv", rows[fit]), (f"{stem}_diff.csv", diff_rows[fit])):
            with (args.out.parent / out).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            print(f"saved {args.out.parent / out}")


if __name__ == "__main__":
    main()
