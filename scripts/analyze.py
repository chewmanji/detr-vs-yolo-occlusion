"""Compare runs at the operating point of Plan.md, section 7, on test A and, where predicted, on test B.

Each variant gets the lowest confidence threshold with precision (any class) >= 0.90 on the whole test A (fit "test_a",
the primary one) and, as a sensitivity check, on test A without the clutter scenes (fit "no_clutter"): their foreign
objects have no annotations, so a box on one is a false alarm. Recall_any, and for c60 runs Recall_cls and the
class-confusion share, are reported per occlusion group and, for bins up to 60%, per D2S scene type. Groups "... no
clutter" leave out the objects of the clutter scenes. Variants of c1 runs end with _c1, of R2 runs with _R2.
95% CIs come from 1000 bootstrap draws of the 120 scenes; each draw refits the threshold and all variants share the
draws, so differences between them are paired.

Test B uses the threshold fitted on test A; a draw pairs the threshold of one test A draw with a draw of test B images.
Its groups: "random ..." are the occlusion bins of the random scenes (RQ1, RQ3), "iou ..." split all scenes by the
largest box IoU with another object and by whether that object has the same class (RQ2).

Near-identical boxes are removed first by class-agnostic NMS (--nms, IoU 0.9), from every variant alike: a c60 model
leaves boxes of different classes on one object and all but one would be false alarms. 0.9 and not the usual 0.7,
because in test B 0.7 would cost even a perfect detector half of the objects with box IoU > 0.7 that RQ2 is about.
--nms 1 turns it off. --precision sets another precision target (sensitivity check).

NMS sweep (RQ2): pred_iou<IoU>_test_a*.json of predict.py are variants named <variant>_iou<IoU>; the plain variant
is the default NMS IoU 0.7.

The fit "no_clutter" goes to separate files: <out>_no_clutter.csv and <out>_no_clutter_diff.csv. The test B files have
test_b instead of test_a in their names; a variant is in them if its pred_test_b*.json lies next to pred_test_a*.json.

Usage: uv run python scripts/analyze.py runs/*/pred_test_a*.json [--gt data/d2s_yolo/test_a_gt.json]
       [--gt-b data/d2s_yolo/test_b_gt.json] [--annotations data/d2s/annotations] [--out results/test_a_op_nms.csv]
"""

import argparse
import collections
import csv
import itertools
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from evaluate import RUN, assign, groups
from generate import IOU_EDGES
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
SUFFIXES = ("", "_c1", "_R2", "_c1_R2")
SWEEP = [f"{v}_iou{t}" for v in ("yolo11s", "yolo26s_nms") for t in ("0.5", "0.6", "0.8")]
VARIANTS = ("yolo11s", "yolo26s_e2e", "yolo26s_nms", "rfdetrs")
PAIRS = (
    *((x + s, y + s) for s in SUFFIXES for x, y in MODEL_PAIRS),
    *((v + s, v.split("_iou")[0] + s) for s in SUFFIXES for v in SWEEP),
    *((x + s, v + s) for s in SUFFIXES for x in ("rfdetrs", "yolo26s_e2e") for v in SWEEP),
    *((f"{v}_c1{r}", v + r) for r in ("", "_R2") for v in VARIANTS),
    *((f"{v}{c}_R2", v + c) for c in ("", "_c1") for v in VARIANTS),
)


class Test(NamedTuple):
    """Ground truth of a test and its bootstrap units: D2S scenes in test A, images in test B (scene_id in both)."""

    anns: list[dict[str, Any]]
    box: np.ndarray
    cls: np.ndarray
    objects: dict[int, list[int]]  # every image id -> indices of its objects
    image_unit: dict[int, int]
    unit: np.ndarray  # per object
    masks: dict[str, np.ndarray]  # reported groups
    counts: np.ndarray  # (draws, units)


class Hits(NamedTuple):
    score_any: np.ndarray  # per object: score of the box that finds it, -1 if none
    score_cls: np.ndarray  # the same for boxes of the right class
    box_cls: np.ndarray  # per object: class of the box behind score_any
    det_score: np.ndarray  # per box, sorted descending
    det_tp: np.ndarray
    det_unit: np.ndarray


def operating_point(scores: np.ndarray, tp: np.ndarray, weight: np.ndarray, precision: float = PRECISION) -> float:
    """Lowest threshold with at least that precision; scores sorted descending, tied boxes stay together."""
    tie_end = np.r_[scores[1:] != scores[:-1], True]
    ok = (np.cumsum(weight * tp) >= precision * np.cumsum(weight)) & tie_end
    assert ok.any(), "precision target never reached"
    return float(scores[np.flatnonzero(ok)[-1]])


def check_operating_point() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.7])
    assert operating_point(scores, np.array([1, 1, 0, 1]), np.ones(4)) == 0.8  # the tie at 0.7 gives precision 3/4
    assert operating_point(scores, np.array([1, 1, 0, 1]), np.array([1, 1, 0, 1])) == 0.7  # the false box not drawn
    assert operating_point(scores, np.array([1, 1, 0, 1]), np.ones(4), 0.75) == 0.7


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
    head = "" if run[1] != "yolo26s" else "_nms" if path.stem.endswith("_nms") else "_e2e"
    sweep = re.match(r"pred_(iou[0-9.]+)_", path.name)
    return (
        run[1]
        + head
        + (f"_{sweep[1]}" if sweep else "")
        + ("_c1" if run[3] == "c1" else "")
        + ("_R2" if run[2] == "R2" else "")
    )


def load_test(gt: dict[str, Any], rng: np.random.Generator) -> Test:
    anns = gt["annotations"]
    objects: dict[int, list[int]] = {i["id"]: [] for i in gt["images"]}
    for k, a in enumerate(anns):
        objects[a["image_id"]].append(k)
    units = {s: k for k, s in enumerate(sorted({i["scene_id"] for i in gt["images"]}))}
    image_unit = {i["id"]: units[i["scene_id"]] for i in gt["images"]}
    return Test(
        anns=anns,
        box=np.array([a["bbox"] for a in anns], float),
        cls=np.array([a["category_id"] for a in anns]),
        objects=objects,
        image_unit=image_unit,
        unit=np.array([image_unit[a["image_id"]] for a in anns]),
        masks=groups(anns),
        counts=rng.multinomial(len(units), [1 / len(units)] * len(units), size=DRAWS),
    )


def groups_a(test: Test, annotations: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Reported groups of test A, and which of its scenes are clutter scenes."""
    subset_of = np.full(test.counts.shape[1], "other", dtype=object)
    for subset in SUBSETS:
        ids = [i["id"] for i in json.loads((annotations / f"D2S_validation_{subset}.json").read_text())["images"]]
        members = sorted({test.image_unit[i] for i in ids})
        assert (subset_of[members] == "other").all(), f"{subset} overlaps another subset"
        subset_of[members] = subset

    occlusion = np.array([np.nan if a["occlusion"] is None else a["occlusion"] for a in test.anns])
    masks = {"0%": (occlusion == 0) & ~test.masks["truncated"]} | test.masks
    clutter = subset_of == "clutter"
    for g in ("all", "0-20", "20-40", "40-60"):
        masks[f"{g} no clutter"] = masks[g] & ~clutter[test.unit]
    for subset in (*SUBSETS, "other"):  # occlusion bins within one scene type, so scene mix cannot explain the trend
        for occlusion_bin in ("0-20", "20-40", "40-60"):
            masks[f"{occlusion_bin} {subset}"] = masks[occlusion_bin] & (subset_of[test.unit] == subset)
    random_background = np.isin(subset_of, ("clutter", "random_background_wo_clutter"))[test.unit]
    for g in ("0-20", "20-40"):  # the gain of R2 is compared with test B, which is all turntable (RQ3)
        masks[f"{g} turntable"] = masks[g] & ~random_background
        masks[f"{g} random background"] = masks[g] & random_background
    return masks, clutter


def groups_b(test: Test, stacked_images: set[int]) -> dict[str, np.ndarray]:
    stacked = np.array([a["image_id"] in stacked_images for a in test.anns])
    masks = {f"random {g}": m & ~stacked for g, m in test.masks.items() if m.any()}
    iou, same = np.zeros(len(test.anns)), np.zeros(len(test.anns), bool)
    for indices in test.objects.values():
        if len(indices) < 2:
            continue
        idx = np.array(indices)
        ious = np.array(M.iou(test.box[idx], test.box[idx], [0] * len(idx)))
        np.fill_diagonal(ious, 0)
        iou[idx] = ious.max(axis=1)
        same[idx] = (test.cls[idx] == test.cls[idx[ious.argmax(axis=1)]]) & (iou[idx] > 0)
    iou_bin = np.searchsorted(IOU_EDGES, iou)
    for k, g in enumerate(("0-0.3", "0.3-0.5", "0.5-0.7", ">0.7")):
        masks[f"iou {g} same class"] = (iou_bin == k) & same
        masks[f"iou {g} other class"] = (iou_bin == k) & ~same
    return masks


def find(path: Path, test: Test, nms_iou: float) -> Hits:
    """Match the boxes of a prediction file to the objects of the test."""
    boxes: collections.defaultdict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in json.loads(path.read_text()):
        boxes[p["image_id"]].append(p)
    assert set(boxes) <= set(test.objects), f"{path} has images outside the test"
    n = len(test.anns)
    score_any, score_cls, box_cls = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n, int)
    det_score, det_tp, det_unit = [], [], []
    for image_id, indices in test.objects.items():  # images without objects still contribute false positives
        ds = boxes[image_id]
        if not ds:
            continue
        idx = np.array(indices, int)
        dt = np.array([d["bbox"] for d in ds], float)
        dt_cls, s = np.array([d["category_id"] for d in ds]), np.array([d["score"] for d in ds])
        if nms_iou < 1:  # not just NMS at 1: rounding gives identical boxes an IoU slightly above 1
            kept = nms(dt, s, nms_iou)
            dt, dt_cls, s = dt[kept], dt_cls[kept], s[kept]
        a = assign(test.box[idx], test.cls[idx], dt, dt_cls, s, same_class=False)
        c = assign(test.box[idx], test.cls[idx], dt, dt_cls, s, same_class=True)
        score_any[idx[a >= 0]], box_cls[idx[a >= 0]] = s[a[a >= 0]], dt_cls[a[a >= 0]]
        score_cls[idx[c >= 0]] = s[c[c >= 0]]
        tp = np.zeros(len(s), bool)
        tp[a[a >= 0]] = True
        det_score.append(s)
        det_tp.append(tp)
        det_unit.append(np.full(len(s), test.image_unit[image_id]))
    order = np.argsort(-np.concatenate(det_score), kind="stable")
    sorted_score, sorted_tp, sorted_unit = (np.concatenate(d)[order] for d in (det_score, det_tp, det_unit))
    return Hits(score_any, score_cls, box_cls, sorted_score, sorted_tp, sorted_unit)


def report(
    name: str, test: Test, hits: Hits, threshold: float, refitted: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, np.ndarray]]:
    """Print a variant's table and return its rows, and per group recall_any and its bootstrap draws."""
    agnostic = "_c1" in name
    boot_any = {g: np.empty(DRAWS) for g in test.masks}
    boot_cls = {g: np.full(DRAWS, np.nan) for g in test.masks}
    for b, (c, t) in enumerate(zip(test.counts, refitted, strict=True)):
        for g, m in test.masks.items():
            boot_any[g][b] = recall(hits.score_any, m, c[test.unit], t)
            if not agnostic:
                boot_cls[g][b] = recall(hits.score_cls, m, c[test.unit], t)

    unit = np.ones(len(test.anns))
    points = {g: recall(hits.score_any, m, unit, threshold) for g, m in test.masks.items()}
    kept = hits.det_score >= threshold
    print(f"threshold {threshold:.4f}, boxes kept {kept.sum()}, precision {hits.det_tp[kept].mean():.3f}")
    print(f"{'group':38} {'n':>6} {'units':>6}  {'recall_any [95% CI]':24} {'recall_cls [95% CI]':24} confusion")
    rows = []
    for g, m in test.masks.items():
        r_any, r_cls = points[g], np.nan if agnostic else recall(hits.score_cls, m, unit, threshold)
        any_lo, any_hi = np.nanpercentile(boot_any[g], [2.5, 97.5])
        cls_lo, cls_hi = (np.nan, np.nan) if agnostic else np.nanpercentile(boot_cls[g], [2.5, 97.5])
        share = (r_any - r_cls) / r_any if r_any else np.nan
        n_units = len(set(test.unit[m].tolist()))
        print(
            f"{g:38} {m.sum():6d} {n_units:6d}  {r_any:.3f} [{any_lo:.3f}, {any_hi:.3f}]     "
            f"{r_cls:.3f} [{cls_lo:.3f}, {cls_hi:.3f}]     {share:.3f}"
        )
        rows.append(
            {
                "variant": name,
                "group": g,
                "objects": int(m.sum()),
                "scenes": n_units,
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
    return rows, points, boot_any


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, nargs="+", help="pred_test_a*.json files in run folders")
    ap.add_argument("--gt", type=Path, default=Path("data/d2s_yolo/test_a_gt.json"))
    ap.add_argument("--gt-b", type=Path, default=Path("data/d2s_yolo/test_b_gt.json"))
    ap.add_argument("--annotations", type=Path, default=Path("data/d2s/annotations"))
    ap.add_argument("--out", type=Path, default=Path("results/test_a_op_nms.csv"))
    ap.add_argument("--nms", type=float, default=0.9, metavar="IOU", help="class-agnostic NMS, 1 turns it off")
    ap.add_argument("--precision", type=float, default=PRECISION)
    args = ap.parse_args()
    assert "test_a" in args.out.name, "the test B files are named after --out, with test_b instead of test_a"
    check_operating_point()
    check_nms()

    rng = np.random.default_rng(0)
    gt_a, gt_b = (json.loads(p.read_text()) for p in (args.gt, args.gt_b))
    names = {c["id"]: c["name"] for c in gt_a["categories"]}
    test_a, test_b = load_test(gt_a, rng), load_test(gt_b, rng)
    masks_a, clutter = groups_a(test_a, args.annotations)
    masks_b = groups_b(test_b, {i["id"] for i in gt_b["images"] if i["stacked"]})
    tests = {"test_a": test_a._replace(masks=masks_a), "test_b": test_b._replace(masks=masks_b)}

    fits = {"test_a": np.ones(len(clutter), bool), "no_clutter": ~clutter}  # scenes the threshold is fitted on
    keys = list(itertools.product(tests, fits))  # one pair of output files each
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {k: [] for k in keys}
    points: dict[tuple[str, str], dict[str, dict[str, float]]] = {k: {} for k in keys}  # variant -> group -> recall_any
    draws: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {k: {} for k in keys}

    for path in args.preds:
        name = variant_name(path)
        assert name not in points["test_a", "test_a"], f"two files for {name}: pass one seed"
        hits = {"test_a": find(path, test_a, args.nms)}
        path_b = path.with_name(path.name.replace("test_a", "test_b"))
        if path_b.exists():
            hits["test_b"] = find(path_b, test_b, args.nms)
        a = hits["test_a"]
        for fit, keep in fits.items():
            threshold = operating_point(a.det_score, a.det_tp, keep[a.det_unit], args.precision)
            weights = [(c * keep)[a.det_unit] for c in test_a.counts]
            refitted = np.array([operating_point(a.det_score, a.det_tp, w, args.precision) for w in weights])
            for t, h in hits.items():
                print(f"\n{name}, {t}, fit {fit}: ", end="")
                table, points[t, fit][name], draws[t, fit][name] = report(name, tests[t], h, threshold, refitted)
                rows[t, fit] += table
                if "_c1" in name:
                    continue
                gt_cls = tests[t].cls
                wrong = (h.score_any >= threshold) & (h.box_cls != gt_cls)
                pairs = collections.Counter(zip(gt_cls[wrong].tolist(), h.box_cls[wrong].tolist(), strict=True))
                top = [f"{names[x]} -> {names.get(y, y)}: {n}" for (x, y), n in pairs.most_common(5)]
                print(f"wrong-class hits {int(wrong.sum())}; top pairs: " + "; ".join(top))

    print("\npaired differences in recall_any [95% CI]; * = CI excludes 0")
    diffs: dict[tuple[str, str], list[dict[str, Any]]] = {k: [] for k in keys}
    for (t, fit), (x, y) in itertools.product(keys, PAIRS):
        point, boot = points[t, fit], draws[t, fit]
        if x not in point or y not in point:
            continue
        for g in tests[t].masks:
            lo, hi = np.nanpercentile(boot[x][g] - boot[y][g], [2.5, 97.5])
            d = point[x][g] - point[y][g]
            diffs[t, fit].append(
                {
                    "a": x,
                    "b": y,
                    "group": g,
                    "diff": round(d, 4),
                    "lo": round(float(lo), 4),
                    "hi": round(float(hi), 4),
                }
            )
            if t == "test_b" or g in {"all", "0%", "0-20", "20-40", "40-60", "all no clutter"}:
                star = " *" if lo > 0 or hi < 0 else ""
                print(f"{t} {fit:10} {x:17} - {y:17} {g:23} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for t, fit in keys:
        stem = args.out.stem.replace("test_a", t) + ("" if fit == "test_a" else f"_{fit}")
        for out, table in ((f"{stem}.csv", rows[t, fit]), (f"{stem}_diff.csv", diffs[t, fit])):
            if not table:
                continue
            with (args.out.parent / out).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
            print(f"saved {args.out.parent / out}")


if __name__ == "__main__":
    main()
