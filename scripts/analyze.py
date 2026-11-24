"""Compare R1/c60 runs on test A at the operating point of Plan.md, section 7.

Each variant gets the lowest confidence threshold with precision (any class) >= 0.90 on the whole test A. Recall_any,
Recall_cls and the class-confusion share are reported per occlusion group and, for bins up to 60%, per D2S scene type.
95% CIs come from 1000 bootstrap draws of the 120 scenes; each draw refits the threshold and all variants share the
draws, so differences between them are paired.

Usage: uv run python scripts/analyze.py runs/*/pred_test_a*.json [--gt data/d2s_yolo/test_a_gt.json]
       [--annotations data/d2s/annotations] [--out results/test_a_op.csv]
"""

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from evaluate import RUN, assign, groups

PRECISION = 0.90
DRAWS = 1000
SUBSETS = ("wo_occlusion", "occlusion", "clutter", "random_background_wo_clutter")
PAIRS = (
    ("rfdetrs", "yolo11s"),
    ("rfdetrs", "yolo26s_e2e"),
    ("rfdetrs", "yolo26s_nms"),
    ("yolo26s_e2e", "yolo11s"),
    ("yolo26s_nms", "yolo11s"),
    ("yolo26s_nms", "yolo26s_e2e"),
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


def recall(score: np.ndarray, mask: np.ndarray, weight: np.ndarray, threshold: float) -> float:
    total = weight[mask].sum()
    return float((weight[mask] * (score[mask] >= threshold)).sum() / total) if total else np.nan


def variant_name(path: Path) -> str:
    run = RUN.fullmatch(path.parent.name)
    assert run, f"{path.parent.name} is not a run folder of train.py"
    # shortcut: R1/c60 only because Recall_cls needs 60 classes, extend when c1 and R2 runs exist
    assert run[2] == "R1" and run[3] == "c60", path
    return run[1] + ("" if run[1] != "yolo26s" else "_nms" if path.stem.endswith("_nms") else "_e2e")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, nargs="+", help="pred_test_a*.json files in run folders")
    ap.add_argument("--gt", type=Path, default=Path("data/d2s_yolo/test_a_gt.json"))
    ap.add_argument("--annotations", type=Path, default=Path("data/d2s/annotations"))
    ap.add_argument("--out", type=Path, default=Path("results/test_a_op.csv"))
    args = ap.parse_args()
    check_operating_point()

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
    for subset in (*SUBSETS, "other"):  # occlusion bins within one scene type, so scene mix cannot explain the trend
        for occlusion_bin in ("0-20", "20-40", "40-60"):
            masks[f"{occlusion_bin} {subset}"] = masks[occlusion_bin] & (subset_of[obj_scene] == subset)

    counts = np.random.default_rng(0).multinomial(len(scenes), [1 / len(scenes)] * len(scenes), size=DRAWS)
    rows: list[dict[str, Any]] = []
    draws_any: dict[str, dict[str, np.ndarray]] = {}
    points_any: dict[str, dict[str, float]] = {}

    for path in args.preds:
        name = variant_name(path)
        assert name not in draws_any, f"two files for {name}: pass one seed"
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
            a = assign(gt_box[idx], gt_cls[idx], dt, dt_cls, s, same_class=False)
            c = assign(gt_box[idx], gt_cls[idx], dt, dt_cls, s, same_class=True)
            score_any[idx[a >= 0]], box_cls[idx[a >= 0]] = s[a[a >= 0]], dt_cls[a[a >= 0]]
            score_cls[idx[c >= 0]] = s[c[c >= 0]]
            tp = np.zeros(len(ds), bool)
            tp[a[a >= 0]] = True
            det_score.append(s)
            det_tp.append(tp)
            det_scene.append(np.full(len(ds), image_scene[image["id"]]))

        order = np.argsort(-np.concatenate(det_score), kind="stable")
        sorted_score, sorted_tp = np.concatenate(det_score)[order], np.concatenate(det_tp)[order]
        sorted_scene = np.concatenate(det_scene)[order]
        threshold = operating_point(sorted_score, sorted_tp, np.ones(len(order)))

        boot_any = {g: np.empty(DRAWS) for g in masks}
        boot_cls = {g: np.empty(DRAWS) for g in masks}
        for b, c in enumerate(counts):
            t = operating_point(sorted_score, sorted_tp, c[sorted_scene])
            for g, m in masks.items():
                boot_any[g][b] = recall(score_any, m, c[obj_scene], t)
                boot_cls[g][b] = recall(score_cls, m, c[obj_scene], t)
        draws_any[name] = boot_any

        unit = np.ones(len(anns))
        points_any[name] = {g: recall(score_any, m, unit, threshold) for g, m in masks.items()}
        print(f"\n{name}: threshold {threshold:.4f}, boxes kept {(sorted_score >= threshold).sum()}")
        print(f"{'group':38} {'n':>6} {'scenes':>6}  {'recall_any [95% CI]':24} {'recall_cls [95% CI]':24} confusion")
        for g, m in masks.items():
            r_any, r_cls = points_any[name][g], recall(score_cls, m, unit, threshold)
            any_lo, any_hi = np.nanpercentile(boot_any[g], [2.5, 97.5])
            cls_lo, cls_hi = np.nanpercentile(boot_cls[g], [2.5, 97.5])
            share = (r_any - r_cls) / r_any if r_any else np.nan
            n_scenes = len(set(obj_scene[m].tolist()))
            print(
                f"{g:38} {m.sum():6d} {n_scenes:6d}  {r_any:.3f} [{any_lo:.3f}, {any_hi:.3f}]     "
                f"{r_cls:.3f} [{cls_lo:.3f}, {cls_hi:.3f}]     {share:.3f}"
            )
            rows.append(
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

        wrong = (score_any >= threshold) & (box_cls != gt_cls)
        pairs = collections.Counter(zip(gt_cls[wrong].tolist(), box_cls[wrong].tolist(), strict=True))
        top = [f"{names[t]} -> {names.get(p, p)}: {n}" for (t, p), n in pairs.most_common(5)]
        print(f"wrong-class hits {int(wrong.sum())}; top pairs: " + "; ".join(top))

    print("\npaired differences in recall_any [95% CI]; * = CI excludes 0")
    diff_rows: list[dict[str, Any]] = []
    for x, y in PAIRS:
        if x not in draws_any or y not in draws_any:
            continue
        for g in masks:
            lo, hi = np.nanpercentile(draws_any[x][g] - draws_any[y][g], [2.5, 97.5])
            d = points_any[x][g] - points_any[y][g]
            diff_rows.append(
                {"a": x, "b": y, "group": g, "diff": round(d, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
            )
            if g in {"all", "0%", "0-20", "20-40", "40-60"}:
                print(f"{x:12} - {y:12} {g:6} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for out, table in ((args.out, rows), (args.out.with_name(args.out.stem + "_diff.csv"), diff_rows)):
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
