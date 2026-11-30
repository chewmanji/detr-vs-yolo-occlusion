# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Data preparation, training, prediction, a minimal evaluation on test A and the R2 / test B scene generator done. Python 3.11 with dependencies managed by uv (`pyproject.toml` + `uv.lock`):

- `uv sync` installs the locked environment into `.venv`
- `uv run python <script>` runs inside it
- `uv add <pkg>` adds a dependency (`--dev` for tools)
- `uv run ruff check .` lints, `uv run ruff format .` formats and `uv run pyright` type-checks; run all three before committing. Config is in `pyproject.toml`: line length 120, type hints required on every function. Pyright uses the same engine and config as Pylance and checks only `scripts/`; add new code folders to its `include`
- `uv run python scripts/prepare_d2s.py` builds `data/d2s_yolo/` from `data/d2s` and `data/d2s_amodal` (about 5 min): `c60/` and `c1/` YOLO datasets readable by both packages, plus `test_a_gt.json` with per-object `occlusion` and `truncated`. It refuses to overwrite an existing output; its asserts are the checks.
- `uv run python scripts/generate.py` (about 25 min, after `prepare_d2s.py`) adds to `data/d2s_yolo/` the R2 datasets `c60_r2/` and `c1_r2/` (R1 train/valid as hard links plus 3504 synthetic scenes) and test B: `test_b/images/` with `test_b_gt.json` in the format of `test_a_gt.json`. It refuses to overwrite its outputs; its asserts and `self_check()` are the checks. Scripts import from each other (`from prepare_d2s import ...`), so run them as `scripts/<name>.py`.
- `uv run python scripts/train.py --model {yolo11s,yolo26s,rfdetr-s} --regime {R1,R2} --labels {c60,c1} --seed N --epochs E [--data DIR] [--out runs]` trains one run into `runs/{model}_{regime}_{labels}_s{seed}/`; rerunning the same command resumes from the last epoch checkpoint. Each finished session appends a row (versions, GPU, time, peak GPU memory, last validation mAP) to `runs/runs.csv`. On Windows set `PYTHONUTF8=1`, or RF-DETR crashes printing its validation table.
- `uv run python scripts/predict.py runs/<run> [--test {a,b}]` writes `pred_test_<a|b>.json` (COCO results, top 100 boxes per image, score >= 0.001) into the run folder from its final weights; YOLO26 runs also write `pred_test_<a|b>_nms.json` (one-to-many head with NMS; the plain file is the end-to-end head). `--nms-iou T` (default 0.7) writes the NMS sweep files `pred_iou<T>_test_<a|b>*.json`, which `analyze.py` takes as variants `<variant>_iou<T>`.
- `uv run python scripts/evaluate.py runs/*/pred_test_a*.json` prints and saves to `results/test_a.csv` mAP@50:95, mAP@50 and recall (any class / right class) per occlusion bin; the run folder name gives the label mode. For test B add `--gt data/d2s_yolo/test_b_gt.json --out results/test_b.csv`. It checks its matching with asserts.
- `uv run python scripts/analyze.py runs/*/pred_test_a*.json` compares runs (R1 and R2, c60 and c1, one seed) at the operating point of Plan.md, section 7, with bootstrap CIs, and saves `results/test_a_op_nms*.csv` and, for runs with `pred_test_b*.json` next to the test A file, `results/test_b_op_nms*.csv` (threshold from test A). It first removes near-identical boxes (class-agnostic NMS, IoU 0.9); `--nms 1 --out results/test_a_op.csv` gives the results without that, `--precision 0.95 --out results/test_a_op_nms_p95.csv` the sensitivity check (c60 runs only, RF-DETR R1 c1 never reaches 0.95).
- `notebooks/kaggle.ipynb` runs training on Kaggle: it clones the repo from GitHub (push first), installs the `uv.lock` versions of `ultralytics` and `rfdetr`, and runs `train.py` and then `predict.py` (test A, and test B if the dataset version has it) for each entry in its `RUNS` list.
- `uv tool run --env-file .env --with six kaggle <command>` runs the Kaggle CLI (it is not a project dependency, and version 2.2.5 is missing its `six` dependency). `.env` is gitignored and holds `KAGGLE_API_TOKEN`.

The GitHub repo is public: never commit data, tokens or literature PDFs.

Locally torch is the CPU build, used for data prep, evaluation and CPU latency. Training runs on Kaggle, which keeps its own CUDA torch and installs only the locked `ultralytics` and `rfdetr` versions. There is no test suite yet: scripts check themselves with asserts.

## Project

A solo academic project (written in Polish) that measures how object detectors degrade under occlusion in crowded self-checkout scenes. `docs/Temat.md` is the source of truth for scope, research questions (RQ1–RQ4), schedule and literature. Read it before proposing any design.

Core comparison (models of similar size, so the comparison is fair):
- **YOLO11-S**: CNN with classic NMS (baseline)
- **YOLO26-S**: CNN, end-to-end without NMS. It isolates the NMS effect. It also has an optional one-to-many head with NMS, so NMS can be compared on a single model.
- **RF-DETR Small**: transformer with a DINOv2 backbone, without NMS. It isolates the architecture effect.

Experiment matrix: 3 models × 2 training regimes (R1 = isolated objects only, R2 = R1 + synthetic copy-paste scenes) × 2 label modes (60 classes / class-agnostic "product") = 12 runs, plus a second seed for the 6 60-class configs = 18 runs.

## Planned stack and data decisions

- PyTorch, `ultralytics` and `rfdetr` packages, Kaggle free GPU, input resolution ~640 px.
- Both packages accept YOLO-format annotations, so the plan relies on **one** D2S → YOLO conversion shared by all models.
- Dataset: MVTec D2S. The D2S train split has isolated objects on a uniform background, and val has crowded scenes. Test annotations are not public, so **D2S val serves as the test set**. Validation is 2 of the 10 rotations of each training scene, used only to monitor training; models are tested on their final weights. Fallback dataset: RPC.
- Data lives in `data/d2s` and `data/d2s_amodal` (gitignored except `.md` files). Image id = scene × 100 + k, rotation = k % 10, lighting = k // 10; never split one scene between training and testing.
- Test A: real occlusion on D2S val, with exact per-object occlusion from D2S Amodal: 1 − visible/amodal area inside the frame. Amodal images are zero-padded, so masks are shifted back to D2S coordinates; objects cut by the image edge are tracked separately. Test A has few objects above 40% occlusion.
- Test B: synthetic scenes built from D2S mask cutouts, where the exact occlusion % is known. Results are binned at 0–20/20–40/40–60/60–80%; placements that would hide an object by more than 80% are redrawn. Cutouts come from unoccluded objects in D2S val on the turntable (not the random-background scenes), which no model trains on; two classes have none, so test B has 58 classes. It has 800 random scenes plus 400 stacked scenes for RQ2 (`stacked` in `test_b_gt.json`): pairs with box IoU >= 0.5 or 0.7, half of one class by construction, so RQ2 reports same-class and different-class pairs separately and RQ1 uses the random scenes.
- Synthetic scenes (R2 and test B) use one background per D2S training scene and lighting, from different scenes for R2 and test B (split by photo session), because turntable color and camera exposure differ between scenes; each cutout is scaled per channel by the turntable color where it is pasted over the turntable color where it was photographed (fitted in lighting 2, where nothing saturates; lighting 1 = 2 × lighting 0 clipped).
- Primary metric: recall at IoU 0.5 per occlusion bin (a missed product = an unscanned product). Also COCO mAP@50:95 and mAP@50, the class-confusion share, and CPU latency (ms/img).
- Scope is limited to closed-set detection on the 60 D2S classes. No embeddings, open-set matching or video: those belong to the future master's thesis.
- Licensing: D2S is non-commercial and Ultralytics is AGPL-3.0, so the project stays purely academic.
- GPU budget checkpoint (M1, 2026-11-03): if RF-DETR epoch time makes 18 runs infeasible, drop the second seed.

## Commits

Follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/): `<type>[optional scope]: <description>`, imperative, lowercase description, no trailing period. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `build`, `ci`, `perf`, `style`. Breaking change: `!` after type/scope or a `BREAKING CHANGE:` footer. Example: `feat(data): add D2S to YOLO converter`.

## Repo notes

- `docs/Przegląd/` (literature PDFs) is gitignored and local only.
- `docs/Plan.md` is the detailed work plan: stages with task checklists, methodological decisions and open decisions. Tick its checkboxes as tasks get done.
