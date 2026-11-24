"""Generate copy-paste scenes with exact per-object occlusion: training regime R2 and test B (Plan.md, stage 3).

Backgrounds: an empty turntable for every D2S training scene and lighting, the per-pixel median over the scene's
10 rotations with object masks (grown by 10 px to drop contact shadows) left out; pixels that no rotation uncovers
are inpainted. One background per lighting would not do, because the turntable color differs between D2S scenes.
A scene with more than 2% of pixels never uncovered (an object on the rotation axis) gives no background: the
object's shadow and reflected light stay in the median there.

Cutouts are cut from the 1024 px dataset images; the object mask resized to 1024 px is the cutout's alpha.
  R2 pool: train/ images (not the validation rotations), objects touching neither another mask nor the frame edge.
  Test B pool: D2S val (test A) objects with occlusion 0 in D2S Amodal that do not touch the frame edge, from
  scenes on the turntable (random-background scenes have no turntable to correct exposure by). Two classes have
  no such object, so test B has 58 classes.

Exposure: D2S scenes differ in camera exposure / white balance, and an object's color follows its scene's turntable
color (slope ~1 per channel), so a cutout is multiplied by a per-channel gain: the median ratio of the turntable
color of the background to that of the cutout's source image, compared in 64 px cells at the same positions so
that vignetting cancels out.

A scene: a random background, 4-15 objects of uniformly drawn classes from cutouts in the background's lighting,
pasted one after another with a random rotation, the center uniform in a disk on the turntable and the whole
object inside the frame. A later object covers earlier ones: visible mask = full mask minus the masks pasted later,
occlusion = 1 - visible / full, and the box is the box of the visible mask, as in D2S. A placement is redrawn (up
to TRIES times, then the object is dropped) when it would leave an earlier object with less than 5000 px visible
at 1920 px (R2, the rule of the D2S augmentation) or more than 80% occluded (test B, so no ignore regions needed).

Stacked scenes (test B only, for RQ2): random placement rarely gives two objects with nearly the same box, which is
the case NMS can get wrong. These scenes paste objects in pairs, the second on top of the first, with a box IoU of
at least 0.5 or 0.7 (drawn per pair). Half of the pairs share a class, because per-class NMS only suppresses those;
the rest pair a similar-sized object of another class.

Output, next to the R1 datasets in --data:
  c60_r2/, c1_r2/   R1 train/ and valid/ (hard links) plus as many synthetic scenes in train/ as R1 has images
  test_b/images/    test B: random scenes until every bin 0-20/20-40/40-60/60-80% holds --per-bin objects, then
                    stacked scenes until every box IoU bin 0-0.3/0.3-0.5/0.5-0.7/>0.7 does too
  test_b_gt.json    COCO ground truth in the format of test_a_gt.json: per-object occlusion, truncated always
                    false, scene_id = image id, stacked per image; an image's annotations are in paste order
                    (last = on top)

Usage: uv run python scripts/generate.py [--d2s data/d2s] [--data data/d2s_yolo] [--per-bin 1000] [--seed 0]
"""

import argparse
import collections
import json
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from prepare_d2s import SCALE, VAL_ROTATIONS, Ann, load
from pycocotools import mask as M

W, H = round(1920 * SCALE), round(1440 * SCALE)  # the dataset images
CENTER, RADIUS = (502, 384), 400  # object centers; 99% of D2S val objects lie within 425 px of CENTER
N_OBJECTS = (4, 15)
TRIES = 50
MIN_VISIBLE = 5000 * SCALE**2  # R2
MAX_OCCLUSION = 0.8  # test B
BIN_EDGES = [0.2, 0.4, 0.6, 0.8]  # upper edges; a bin includes its upper edge, as in evaluate.py
IOU_EDGES = [0.3, 0.5, 0.7]  # the RQ2 axis: largest IoU of an object's box with another box of its scene
STACK_IOU = (0.5, 0.7)  # stacked pairs of test B: smallest box IoU of the two objects, drawn per pair
STACK_TRIES = 200  # a random pose rarely gives two boxes this similar
STACK_JITTER = 0.15  # sd of the top object's center around the lower one's, as a share of the lower box
SAME_CLASS = 0.5  # share of stacked pairs of one class: per-class NMS can only suppress those
SIZE_CANDIDATES = 20  # cutouts of other classes to pick the one closest in size from
SHADOW = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
MAX_HOLE = 0.02  # share of a background that no rotation uncovers
CELL = 64  # px, cells of the turntable color profile
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 95]
THREADS = 8


class Cutout(NamedTuple):
    category_id: int
    lighting: int
    rgb: np.ndarray  # crop of the object's box
    alpha: np.ndarray  # uint8 0-255, same crop
    profile: np.ndarray  # turntable_profile of the source image


Pool = dict[tuple[int, int], list[Cutout]]  # (category_id, lighting) -> cutouts
Background = tuple[int, np.ndarray, np.ndarray]  # lighting, image, turntable_profile
Obj = dict[str, Any]  # one pasted object: category_id, bbox, area, occlusion


def read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    assert img is not None and img.shape == (H, W, 3), path
    return img


def alpha(ann: Ann) -> np.ndarray:
    """The object's mask at the dataset resolution, 0-255 with soft edges."""
    m = M.decode(ann["segmentation"]).astype(np.float32)
    return np.round(cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)


def touches_edge(m: np.ndarray) -> bool:
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def cutout(img: np.ndarray, a: np.ndarray, category_id: int, lighting: int, profile: np.ndarray) -> Cutout:
    ys, xs = np.nonzero(a)
    crop = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    return Cutout(category_id, lighting, img[crop].copy(), a[crop].copy(), profile)


def turntable_profile(img: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Median color of the free turntable in every CELL x CELL cell of the disk; NaN where objects cover half a cell."""
    out = np.full((H // CELL, W // CELL, 3), np.nan, np.float32)
    for i in range(H // CELL):
        for j in range(W // CELL):
            cell = slice(i * CELL, (i + 1) * CELL), slice(j * CELL, (j + 1) * CELL)
            free = ~covered[cell]
            if np.hypot((j + 0.5) * CELL - CENTER[0], (i + 0.5) * CELL - CENTER[1]) < RADIUS and free.mean() >= 0.5:
                out[i, j] = np.median(img[cell][free], axis=0)
    return out


def gain(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-channel exposure gain between two turntable profiles: the median ratio over the cells free in both."""
    g = np.nanmedian((target / source).reshape(-1, 3), axis=0)
    assert np.isfinite(g).all(), "no turntable cell free in both images"
    return g


def train_scene(scene: int, anns: dict[int, list[Ann]], data: Path) -> tuple[list[Background], list[Cutout]]:
    """Backgrounds of one D2S training scene (one per lighting, or none) and its cutouts from train/ images."""
    backgrounds, cutouts = [], []
    for lighting in range(3):
        images, covered = [], []
        for iid in range(scene * 100 + lighting * 10, scene * 100 + lighting * 10 + 10):
            split = "valid" if iid % 10 in VAL_ROTATIONS else "train"
            img = read(data / "c60" / split / "images" / f"D2S_{iid:06d}.jpg")
            alphas = [alpha(an) for an in anns[iid]]
            count = np.zeros((H, W), int)  # objects covering each pixel
            for a in alphas:
                count += a > 0
            images.append(img)
            covered.append(cv2.dilate((count > 0).astype(np.uint8), SHADOW) > 0)
            if split == "train":
                profile = turntable_profile(img, covered[-1])
                for an, a in zip(anns[iid], alphas, strict=True):
                    m = a > 0
                    grown = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                    if not touches_edge(m) and not (grown & (count - m > 0)).any():
                        cutouts.append(cutout(img, a, an["category_id"], lighting, profile))
        stack = np.stack(images).astype(np.float32)
        stack[np.stack(covered)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # pixels covered in every rotation become holes
            median = np.nanmedian(stack, axis=0)
        hole = np.isnan(median[..., 0])
        if hole.mean() <= MAX_HOLE:
            bg = cv2.inpaint(
                np.nan_to_num(median).round().astype(np.uint8), hole.astype(np.uint8), 5, cv2.INPAINT_TELEA
            )
            backgrounds.append((lighting, bg, turntable_profile(bg, np.zeros((H, W), bool))))
    return backgrounds, cutouts


def val_cutouts(image: dict[str, Any], anns: list[Ann], occlusion: dict[int, float | None], data: Path) -> list[Cutout]:
    if not any(occlusion[an["id"]] == 0 for an in anns):  # None: no amodal annotation
        return []
    img = read(data / "c60/test/images" / image["file_name"])
    alphas = [alpha(an) for an in anns]
    covered = cv2.dilate(np.any([a > 0 for a in alphas], axis=0).astype(np.uint8), SHADOW) > 0
    profile = turntable_profile(img, covered)
    return [
        cutout(img, a, an["category_id"], image["id"] % 100 // 10, profile)
        for an, a in zip(anns, alphas, strict=True)
        if occlusion[an["id"]] == 0 and not touches_edge(a > 0)
    ]


def by_class_and_lighting(cutouts: list[Cutout]) -> Pool:
    pool: collections.defaultdict[tuple[int, int], list[Cutout]] = collections.defaultdict(list)
    for c in cutouts:
        pool[(c.category_id, c.lighting)].append(c)
    classes = {c for c, _ in pool}
    assert set(pool) == {(c, lighting) for c in classes for lighting in range(3)}, "a class misses a lighting"
    return pool


def visible_masks(full: list[np.ndarray]) -> list[np.ndarray]:
    """Visible part of every pasted object: its mask minus the masks pasted after it."""
    if not full:
        return []
    out, above = [], np.zeros_like(full[0])
    for m in reversed(full):
        out.append(m & ~above)
        above = above | m
    return out[::-1]


def box(m: np.ndarray) -> list[float]:
    """COCO [x, y, w, h] of a binary mask, the D2S convention."""
    return M.toBbox(M.encode(np.asfortranarray(m.astype(np.uint8)))).tolist()


def max_box_iou(boxes: list[list[float]]) -> list[float]:
    """For every box, its largest IoU with another box of the scene."""
    if len(boxes) < 2:
        return [0.0] * len(boxes)
    b = np.array(boxes, float)
    ious = np.array(M.iou(b, b, [0] * len(b)))
    np.fill_diagonal(ious, 0)
    return ious.max(axis=1).tolist()


def self_check() -> None:
    a, b = np.zeros((10, 20), bool), np.zeros((10, 20), bool)
    a[:, :10], b[:, 5:15] = True, True  # b is pasted on the right half of a
    va, vb = visible_masks([a, b])
    assert 1 - va.sum() / a.sum() == 0.5 and (vb == b).all()
    assert box(va) == [0, 0, 5, 10] and box(vb) == [5, 0, 10, 10]
    assert np.allclose(max_box_iou([box(a), box(b), [0, 0, 1, 1]]), [1 / 3, 1 / 3, 0.01])
    img, covered = np.full((H, W, 3), 100, np.uint8), np.zeros((H, W), bool)
    covered[:, : W // 2] = True
    profile = turntable_profile(img, covered)
    assert np.isnan(profile[:, 0]).all() and gain(profile, turntable_profile(img // 2, covered)).tolist() == [0.5] * 3


def compose(
    bg: Background, cutouts: list[Cutout], rng: np.random.Generator, test_b: bool, stacked: bool = False
) -> tuple[np.ndarray, list[Obj]]:
    """Paste cutouts one after another (dropping those without an allowed placement): the image and its objects.

    stacked: cutouts form pairs (0, 1), (2, 3), ...; the second of a pair goes on top of the first.
    """
    img = bg[1].astype(np.float32)
    cats: list[int] = []
    full: list[np.ndarray] = []
    placed = -1  # index of the last pasted cutout
    for i, cut in enumerate(cutouts):
        h, w = cut.alpha.shape
        exposure = gain(cut.profile, bg[2])
        lower = box(full[-1]) if stacked and i % 2 and placed == i - 1 else None
        min_iou = float(rng.choice(STACK_IOU)) if lower is not None else 0.0
        for _ in range(TRIES if lower is None else STACK_TRIES):
            if lower is None:
                r, t = RADIUS * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
                cx, cy = CENTER[0] + r * np.cos(t), CENTER[1] + r * np.sin(t)
            else:
                x, y, bw, bh = lower
                cx = x + bw / 2 + rng.normal(0, STACK_JITTER * bw)
                cy = y + bh / 2 + rng.normal(0, STACK_JITTER * bh)
            A = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), 1)
            A[:, 2] += (cx - w / 2, cy - h / 2)
            a = cv2.warpAffine(cut.alpha, A, (W, H))
            if touches_edge(a > 0):
                continue
            m = a >= 128
            vis = visible_masks([*full, m])[:-1]
            if test_b:
                ok = all(v.sum() >= (1 - MAX_OCCLUSION) * f.sum() for v, f in zip(vis, full, strict=True))
            else:
                ok = all(v.sum() >= MIN_VISIBLE for v in vis)
            if ok and lower is not None:
                ok = max_box_iou([box(vis[-1]), box(m)])[0] >= min_iou
            if ok:
                weight = a[..., None].astype(np.float32) / 255
                img = img * (1 - weight) + cv2.warpAffine(cut.rgb, A, (W, H)) * exposure * weight
                cats.append(cut.category_id)
                full.append(m)
                placed = i
                break
    objects = [
        {"category_id": c, "bbox": box(v), "area": int(v.sum()), "occlusion": round(1 - v.sum() / f.sum(), 4)}
        for c, f, v in zip(cats, full, visible_masks(full), strict=True)
    ]
    return np.clip(img, 0, 255).round().astype(np.uint8), objects


def random_scene(
    rng: np.random.Generator, backgrounds: list[Background], pool: Pool, test_b: bool, stacked: bool = False
) -> tuple[np.ndarray, list[Obj]]:
    bg = backgrounds[rng.integers(len(backgrounds))]

    def draw(c: int) -> Cutout:
        same = pool[(int(c), bg[0])]
        return same[rng.integers(len(same))]

    def area(c: Cutout) -> int:
        return int(np.count_nonzero(c.alpha >= 128))

    ids = sorted({c for c, _ in pool})
    cuts: list[Cutout] = []
    for i, c in enumerate(rng.choice(ids, rng.integers(N_OBJECTS[0], N_OBJECTS[1] + 1))):
        if not (stacked and i % 2):
            cuts.append(draw(c))
        elif rng.random() < SAME_CLASS:
            cuts.append(draw(cuts[-1].category_id))
        else:  # another class of a similar size, or the two boxes cannot match
            others = [draw(o) for o in rng.choice(ids, SIZE_CANDIDATES) if o != cuts[-1].category_id]
            cuts.append(min(others, key=lambda o: abs(np.log(area(o) / area(cuts[-1])))))
    return compose(bg, cuts, rng, test_b, stacked)


def histogram(objects: list[Obj]) -> dict[str, int]:
    counts = np.bincount(np.searchsorted(BIN_EDGES, [o["occlusion"] for o in objects]), minlength=5)
    return dict(zip(["0-20", "20-40", "40-60", "60-80", "80-100"], counts.tolist(), strict=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d2s", type=Path, default=Path("data/d2s"))
    ap.add_argument("--data", type=Path, default=Path("data/d2s_yolo"), help="output of prepare_d2s.py")
    ap.add_argument("--per-bin", type=int, default=1000, help="test B objects in every occlusion bin")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = args.data
    outputs = [data / "c60_r2", data / "c1_r2", data / "test_b", data / "test_b_gt.json"]
    if any(p.exists() for p in outputs):
        sys.exit(f"remove {', '.join(str(p) for p in outputs if p.exists())} first")
    self_check()

    anns: collections.defaultdict[int, list[Ann]] = collections.defaultdict(list)
    for split in ("training", "validation"):
        for an in load(args.d2s / f"annotations/D2S_{split}.json")["annotations"]:
            anns[an["image_id"]].append(an)
    test_a = load(data / "test_a_gt.json")
    val_ids = {i["id"] for i in test_a["images"]}
    train_scenes = sorted({iid // 100 for iid in anns if iid not in val_ids})

    print(f"backgrounds and R2 cutouts from {len(train_scenes)} training scenes (a few minutes)...")
    with ThreadPoolExecutor(THREADS) as ex:
        per_scene = list(ex.map(lambda s: train_scene(s, anns, data), train_scenes))
    backgrounds = [bg for bgs, _ in per_scene for bg in bgs]
    pool = by_class_and_lighting([c for _, cuts in per_scene for c in cuts])
    assert len(pool) == 3 * 60, "R2 lacks a class"
    del per_scene
    print(f"{len(backgrounds)} of {3 * len(train_scenes)} backgrounds, R2 pool: {sum(map(len, pool.values()))} cutouts")

    for mode in ("c60", "c1"):
        for split in ("train", "valid"):
            for sub in ("images", "labels"):
                (data / f"{mode}_r2" / split / sub).mkdir(parents=True)
                for f in (data / mode / split / sub).iterdir():
                    os.link(f, data / f"{mode}_r2" / split / sub / f.name)
        yaml = (data / mode / "data.yaml").read_text().splitlines(keepends=True)
        (data / f"{mode}_r2" / "data.yaml").write_text("".join(line for line in yaml if not line.startswith("test:")))
    n_r1 = len(os.listdir(data / "c60/train/images"))

    def r2_scene(k: int) -> list[Obj]:
        img, objects = random_scene(np.random.default_rng([args.seed, 0, k]), backgrounds, pool, False)
        c60, c1 = (data / f"{mode}_r2/train" for mode in ("c60", "c1"))
        assert cv2.imwrite(str(c60 / f"images/R2_{k:06d}.jpg"), img, JPEG), k
        os.link(c60 / f"images/R2_{k:06d}.jpg", c1 / f"images/R2_{k:06d}.jpg")
        boxes = [
            f"{(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n"
            for x, y, w, h in (o["bbox"] for o in objects)
        ]
        (c60 / f"labels/R2_{k:06d}.txt").write_text(
            "".join(f"{o['category_id'] - 1} {b}" for o, b in zip(objects, boxes, strict=True))
        )
        (c1 / f"labels/R2_{k:06d}.txt").write_text("".join(f"0 {b}" for b in boxes))
        return objects

    print(f"{n_r1} R2 scenes...")
    with ThreadPoolExecutor(THREADS) as ex:
        r2 = [o for objects in ex.map(r2_scene, range(n_r1)) for o in objects]
    assert min(o["area"] for o in r2) >= MIN_VISIBLE
    print(f"R2: {len(r2) / n_r1:.1f} objects per scene, occlusion bins {histogram(r2)}")
    del pool

    occlusion = {a["id"]: a["occlusion"] for a in test_a["annotations"]}
    random_bg = {i["id"] for i in load(args.d2s / "annotations/D2S_validation_random_background.json")["images"]}
    turntable = [i for i in test_a["images"] if i["id"] not in random_bg]
    with ThreadPoolExecutor(THREADS) as ex:
        val_cuts = ex.map(lambda i: val_cutouts(i, anns[i["id"]], occlusion, data), turntable)
        pool = by_class_and_lighting([c for cuts in val_cuts for c in cuts])
    missing = sorted(set(range(1, 61)) - {c for c, _ in pool})
    print(f"test B pool: {sum(map(len, pool.values()))} cutouts from {len(turntable)} images, no cutouts of {missing}")

    (data / "test_b/images").mkdir(parents=True)

    def b_scene(k: int, stacked: bool) -> tuple[dict[str, Any], list[Obj]]:
        rng = np.random.default_rng([args.seed, 2 if stacked else 1, k])
        img, objects = random_scene(rng, backgrounds, pool, True, stacked)
        image = {
            "id": k + 1,
            "file_name": f"B_{k + 1:06d}.jpg",
            "width": W,
            "height": H,
            "scene_id": k + 1,
            "stacked": stacked,
        }
        assert cv2.imwrite(str(data / "test_b/images" / image["file_name"]), img, JPEG), k
        return image, [{**o, "image_id": k + 1, "iscrowd": 0, "truncated": False} for o in objects]

    images: list[dict[str, Any]] = []
    objects: list[Obj] = []
    ious: list[float] = []

    def add_batch(ex: ThreadPoolExecutor, stacked: bool) -> None:
        assert len(images) < 20_000, "test B bins fill too slowly"
        for image, objs in ex.map(lambda k: b_scene(k, stacked), range(len(images), len(images) + 100)):
            images.append(image)
            objects.extend(objs)
            ious.extend(max_box_iou([o["bbox"] for o in objs]))

    with ThreadPoolExecutor(THREADS) as ex:
        while min(list(histogram(objects).values())[:4]) < args.per_bin:
            add_batch(ex, False)
        n_random = len(images)
        while np.bincount(np.searchsorted(IOU_EDGES, ious), minlength=4).min() < args.per_bin:
            add_batch(ex, True)
    for i, o in enumerate(objects):
        x, y, w, h = o["bbox"]
        assert 0 <= o["occlusion"] <= MAX_OCCLUSION and x >= 0 and y >= 0 and x + w <= W and y + h <= H, o
        o["id"] = i + 1
    gt = {"categories": test_a["categories"], "images": images, "annotations": objects}
    (data / "test_b_gt.json").write_text(json.dumps(gt))
    print(f"test B: {n_random} random + {len(images) - n_random} stacked images, {len(objects)} objects")
    print(f"occlusion bins {histogram(objects)}")
    print(f"box IoU bins 0-0.3/0.3-0.5/0.5-0.7/>0.7: {np.bincount(np.searchsorted(IOU_EDGES, ious)).tolist()}")


if __name__ == "__main__":
    main()
