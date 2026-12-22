# PhotoCurator

[简体中文](README.md) | **English**

A desktop tool for Windows and macOS that **scores, classifies, reviews, filters and exports photos**.

It automatically picks a scoring template based on each photo's subject, uses local explainable algorithms to produce multi-dimensional scores and deduction reasons, optionally calls MiniMax for semantic review with parameter-level editing tips, and finally copies/moves the selected photos to a target directory safely.

```mermaid
flowchart TD
    A[Source directory] --> B[L0 scan / decode / EXIF / hash / thumbnails / SQLite cache]
    B --> C[L1 deterministic operators<br/>focus · exposure · noise · white balance · horizon]
    B --> D[L2 dimensions & classification<br/>quality · composition · aesthetics + subject template]
    C --> E[L3 normalization + classification-weighted fusion]
    D --> E
    E --> F[Per-photo provisional score<br/>stars appear during scoring]
    F --> G[Batch fusion write-back<br/>total 0-100 + 4 dimensions + deduction reasons]
    G --> H[phash similar-group dedup<br/>only the best of each group is exported]
    H --> I{AI review selected?}
    I -->|yes| J[L4 MiniMax review<br/>dimension scores + text tips]
    J --> K[Fuse with local score by user weights]
    I -->|no| L[GUI review]
    K --> L
    L --> M[dry-run preview → copy/move + report]
```

> For the full scoring pipeline — principles, formulas, parameters and storage schema — see **[Scoring Pipeline](#scoring-pipeline)**.
> For which models are used, which ship with the installer, which are downloaded on demand, plus their origins and licenses, see **[Model Inventory](#model-inventory-what-ships-what-downloads)**.

## Quick Start

### Download a prebuilt version (recommended, no setup)

If you don't want to set up Python / Node, use the desktop build: open the
[latest GitHub Release](https://github.com/SilentVoice0812/PhotoCurator/releases/latest) and pick your platform:

| OS | Architecture | Download (v1.1.0) |
|---|---|---|
| Windows 10/11 | x64 | `PhotoCurator_v1.1.0_Windows_x64.zip` ([direct](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_v1.1.0_Windows_x64.zip)) |
| macOS | Apple Silicon (M1–M4) | `PhotoCurator_macOS_arm64.dmg` ([direct](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_macOS_arm64.dmg)) or the `.zip` |
| macOS | Intel | `PhotoCurator_macOS_x86_64.dmg` ([direct](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_macOS_x86_64.dmg)) or the `.zip` |

Not sure about your Mac chip? Apple menu → "About This Mac": Apple Silicon → `arm64`, Intel → `x86_64`. Don't run one architecture under Rosetta.

- **Windows**: unzip the whole archive first, then double-click `PhotoCurator.exe` inside the `PhotoCurator` folder. Don't copy the exe alone — the sibling `_internal/` folder holds the runtime and frontend. Requires WebView2 (bundled with Win11 / Edge-installed Win10); install [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) if prompted.
- **macOS**: open the dmg and drag `PhotoCurator.app` into Applications, or unzip and double-click. Built with the macOS 15 SDK using system WKWebView — no extra runtime needed. The app is **unsigned**: if Gatekeeper blocks it, right-click → "Open" → "Open" again, or run `xattr -dr com.apple.quarantine /Applications/PhotoCurator.app`.
- Data lives in `~/.photocurator/`, independent of install location. Uninstalling is just deleting the app/unzipped folder — photos and scores are kept.
- **Fully offline by default**: local scoring, classification, dedup and export need no network or API key. AI review (MiniMax-compatible endpoint) and pyiqa quality models are optional enhancements configured in Settings; failures degrade gracefully.
- **Language**: use the `中 / EN` button in the top-right to switch the UI between Chinese and English (saved locally).
- **Bilingual AI reviews**: AI reviews return both Chinese and English text (overall comment, issue list, post-processing suggestions), and the wording follows the selected UI language. The prompt is now `review-v6`; **older cached reviews** (v5 or earlier, Chinese only) still show Chinese and fall back gracefully — click "Re-review" once on such photos to get bilingual results.

### Source setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[models,clip]"                     # optional extras: pyiqa / CLIP
cd web && npm install && npm run build && cd ..     # build the frontend
```

### Command line (no GUI)

```bash
# 1. Scan a source directory (builds caches on first run)
photocurator scan D:\photos

# 2. Local scoring + classification + burst dedup
photocurator score D:\photos

# 3. Full pipeline (including AI review)
photocurator run D:\photos --review

# 4. Export (preview first)
photocurator export D:\photos --target D:\selected --dry-run

# 5. Check the AI endpoint
photocurator health
```

### Graphical interface

```bash
photocurator serve          # browser mode: http://127.0.0.1:8760
photocurator desktop        # Windows native window (pywebview + WebView2)
```

## Core Features

- **Five-stage pipeline**: L0 scan → L1 deterministic operators → L2 dimension scores + classification → L3 normalization & weighted fusion → L4 optional AI review.
- **Subject-aware scoring**: CLIP ViT-B/32 zero-shot + heuristic geometric evidence, producing multi-labels and confidence, blended into a per-subject weight template. Manual overrides take precedence, then AI review.
- **Explainability**: four dimensions (quality / composition / aesthetics / technique) with per-dimension deduction reasons and post-processing tips.
- **Absolute scores by default**: scores depend only on the photo itself, stable across batches; an optional relative (within-batch percentile) mode is available.
- **Configurable weights**: AI/local score weight and each local model's weight are adjustable in one place ("Scoring mode").
- **Similar-group dedup**: pHash + capture time; only the best member of each group is exported.
- **Safe export**: dry-run preview, XMP sidecars (including RAW negatives, named per Lightroom convention) and CSV/JSON reports; copy or move (with recycle bin) modes.
- **RAW / HEIC support**, range selection, star filtering, filename search, score-status filtering (unscored / local / AI).
- **Offline-first**: everything except AI review and optional quality models works without a network connection.

## Scoring Pipeline

### 1. Overview: five stages

| Stage | What it does | Output |
|---|---|---|
| L0 | Recursively scan, decode, extract EXIF, hash, generate thumbnails, cache in SQLite | photo records + cache |
| L1 | Five deterministic operators: focus, exposure, noise, white balance, horizon | raw operator values |
| L2 | Normalize operators into 4 dimensions; classify subject | dimension scores + category |
| L3 | Normalize + classification-weighted fusion | per-photo provisional score (0–100) |
| L4 | Optional AI review, fused with local score by user weights | final score + text tips |

Scores become visible as stars during scoring; the batch fusion writes the final values back.

### 2. L0: scanning & caching

Files are discovered recursively; each is decoded, EXIF extracted, a perceptual hash computed and a thumbnail generated. Everything is cached in SQLite so rescoring doesn't re-decode. Missing originals fall back to cached thumbnails in the UI.

### 3. L1: five deterministic operators

Focus (Laplacian variance), exposure (histogram statistics), noise (local variance), white balance (channel statistics), horizon (edge orientation). All are explainable numbers with no model dependency.

### 4. L2: dimensions & classification

Operators map into four dimensions: **technical, perceptual, composition, aesthetic**. Subject classification uses CLIP ViT-B/32 zero-shot with prompt ensembling plus geometric heuristics (YuNet face detection, PP-HumanSeg person segmentation), producing categories such as landscape / portrait / cos / street / architecture / night / macro / flower / vehicle. The classifier version is `CLIP-v13`.

### 5. L3: normalization & fusion (core)

Dimension scores are normalized, then combined using weights from the detected subject category. Manual overrides have the highest priority, followed by AI review and then local scores. The total score is 0–100, with deduction reasons stored alongside.

### 6. L4: AI review & score fusion

If enabled, photos are sent to a MiniMax-compatible endpoint for semantic review. The returned dimension scores and text tips are fused with local scores by the configured AI/local weight; already-reviewed photos hit the cache and are not re-charged.

### 7. Manual override priority

Expert judge > AI review > local algorithm. Overrides are stored separately and are never lost when the classifier version changes or scores are recomputed.

### 8. Similar groups & export

pHash + capture time group near-duplicates; only the group representative (topmost, can be pinned by clicking) is exported. Export supports filters or explicit selection, dry-run preview, preserve-structure or flat layout, XMP sidecars and CSV/JSON reports.

### 9. Storage schema

SQLite tables hold photos, scores, classification, groups, overrides and job state. WAL mode is used for concurrency; existence checks are done through a registered SQLite `file_exists()` so list views, counts and group members share one definition of "present".

### 10. Rerun, abort & rollback

Rescore reuses cached files and AI review cache; abort stops the current job; manual overrides are never overwritten. Physical delete is irreversible and never goes to the recycle bin — always preview first.

### 11. Performance design

Scanning and inference are deliberately serial to avoid multiple CLIP/pyiqa instances exhausting memory. Thumbnails use progressive rendering, list pagination is 60 per page, and status reads are optimized for large libraries.

## Model Inventory (what ships, what downloads)

This project uses **4 models bundled with the installer** + **4 optional downloadable models** + **1 cloud model service**. **No model download is required** to run the full flow — local operators, heuristic classification and local quality scores work offline; classification and quality accuracy degrade if models are missing.

### 1. Bundled with the installer (offline, active immediately)

| Model | File / size | Origin | License | Role |
|---|---|---|---|---|
| **YuNet face detection** | `face_detection_yunet_2023mar.onnx`, 228 KB | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Apache-2.0 | Real-face evidence; prevents flowers/sunsets being classified as portraits; eye-closure detection |
| **PP-HumanSeg** | `human_segmentation_pphumanseg_2023mar.onnx`, ~6 MB | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | Apache-2.0 | Person mask; back-facing / masked cos recognition when no face is visible |
| **CLIP ViT-B/32 int8 visual encoder** | `clip_vitb32_visual_int8.onnx`, ~91 MB | Exported from `openai` CLIP weights (MIT) by this project | MIT | Subject classification on the desktop build via onnxruntime |
| **CLIP text bank** | `clip_text_bank.npz`, 48 KB | Precomputed from this project's prompt templates | — | Pre-encoded prompts; a sha1 mismatch with templates disables CLIP rather than using stale vectors |

Model lookup order: `PHOTOCURATOR_CLIP_DIR` → `~/.photocurator/models` → bundled `assets`. `PHOTOCURATOR_CLIP_BACKEND=torch|onnx|off` forces the backend. Bundled models need no torch, tokenizer or network.

### 2. Optional models (download on demand; not needed to run)

| Model | Size | Origin | License | Role / how to get it |
|---|---|---|---|---|
| CLIP ViT-B/32 (PyTorch weights) | ~350 MB | HuggingFace [`timm/vit_base_patch32_clip_224.openai`](https://huggingface.co/timm/vit_base_patch32_clip_224.openai) | MIT | Same model as the bundled int8, slightly more accurate; source builds only: `pip install -e ".[clip]"`, downloaded on first use |
| MUSIQ (pyiqa, KonIQ-10k) | 104 MB | HuggingFace [`chaofengc/IQA-PyTorch-Weights`](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) | check per weight | No-reference image quality; fused 50/50 with local quality operators; download in Settings |
| CLIP-IQA+ (pyiqa) | ~244 MB | same HF repo as above | check per weight | Alternative quality model; can be enabled together with MUSIQ and averaged |
| U²-Net (`u2netp`, rembg) | ~4.7 MB | [danielgatis/rembg](https://github.com/danielgatis/rembg) | MIT | Generic subject segmentation for photos without faces; source builds only |

pyiqa runs in a separate persistent Python process on the desktop build: a dedicated venv with CPU torch + pyiqa is created under `~/.photocurator/models/runtime`, weights go to `~/.cache/torch/hub/pyiqa/`. The main package stays small; failures degrade to local-only scores.

### 3. Cloud model (not local)

| Service | Role | Notes |
|---|---|---|
| MiniMax (default `MiniMax-M3.1-Flash`) | Semantic review / editing tips | MiniMax-compatible `base_url` / `api_key` / `model` in Settings; key stored only in server memory by default, optionally in local config |

### 4. Parts that use no model

L1's five deterministic operators, pHash grouping, thumbnails and export reports are pure algorithms with no model dependency.

### 5. Degradation when a model is missing

| Missing | Falls back to | Impact |
|---|---|---|
| CLIP (model or onnxruntime) | Pure heuristic classification | Cos recall 86.4%, daily false-positive 15.9% (with CLIP: 92.4% / 12.1%) |
| YuNet | Skin-ratio + edge centroid | Flowers/sunsets may be misread as portraits; no eye-closure detection |
| PP-HumanSeg | Face-only evidence | Back-facing / masked cos may be classified as scenery/building |
| pyiqa (MUSIQ / CLIP-IQA+) | Local quality operators only | Quality dimension less correlated with perception; other dimensions unaffected |
| U²-Net (rembg) | Edge centroid for subject | Weaker composition scoring for faceless photos |
| MiniMax key | Local scores only | No text review or editing tips; total score still available |

## Security Design

- All processing is local; the app never uploads your photos. Only AI review, if enabled, sends the selected photo to your configured endpoint.
- The API key is stored in server memory by default and optionally in `~/.photocurator/settings.json` with 0600 permissions — never uploaded or written to the database.
- The server binds to `127.0.0.1` only.
- Delete requires an explicit dry-run preview; it permanently removes files and does not use the recycle bin. Move mode uses the Windows recycle bin after copy verification.
- Export verifies byte counts after copying and never overwrites existing files (a suffix is added automatically).

## Project Structure

```
photo-curator/
├── photocurator/
│   ├── pipeline/          # scanner, dedup, scoring orchestrator, exporter
│   ├── scoring/           # classifier (torch / ONNX), IQA, person segmentation, fusion
│   ├── server/api.py      # FastAPI backend
│   ├── desktop.py         # pywebview shell
│   └── assets/            # bundled ONNX models + text bank
├── web/
│   ├── src/App.tsx        # React UI (with i18n via t())
│   ├── src/i18n.tsx       # zh/en dictionary, context, localStorage persistence
│   └── dist/              # built frontend (gitignored)
├── tests/                 # 314 tests
├── tools/                 # evaluation / calibration / export / smoke scripts
├── MODEL_POLICY.md        # model origins, licenses and distribution policy
└── README.en.md           # this file
```

## Build Status

v1.1.0 adds bilingual UI and bilingual AI reviews. All **318 tests pass**; `tsc --noEmit` and `vite build` succeed.

### Desktop packaging (Windows / macOS)

```bash
cd web && npm run build && cd ..
pyinstaller photocurator.spec --noconfirm --clean \
  --distpath dist_v24 --workpath build_v24
# Windows: dist_v24/PhotoCurator/PhotoCurator.exe (~387 MB directory, ~180 MB zip)
```

macOS cannot be cross-compiled from Windows; `.github/workflows/build-macos.yml` builds `PhotoCurator.app` on `macos-15-intel` and `macos-15` runners, packages dmg/zip and uploads to the v1.1.0 Release. Trigger it manually from the Actions tab.

- onedir layout: Windows exe ~15 MB, whole directory ~387 MB (includes the CLIP int8 model, onnxruntime, OpenCV/NumPy); macOS dmg ~70–160 MB. No Python installation needed.
- `torch` / `open_clip` / `pyiqa` / `rembg` are excluded (~2 GB); CLIP int8 + text bank, YuNet and PP-HumanSeg ship with the package.
- `web/dist` is embedded in `_internal/web/dist`; frontend build hashes are checked after packaging.

### Classifier evaluation tools

```bash
# Cache per-photo features and CLIP probabilities (slow, one-time)
python tools/eval_weak_labels.py --out eval_results/weak_v13.jsonl
python tools/eval_clip_binary.py --backend onnx --out eval_results/clip_onnx.jsonl

# Replay the exact production fusion and sweep thresholds (fast, no model rerun)
python tools/calibrate_cos_threshold.py --clip eval_results/clip_onnx.jsonl --threshold 0.80

# Verify ONNX matches PyTorch and smoke-test a packaged build
python tools/verify_clip_onnx.py --limit 40
python tools/smoke_packaged.py --exe dist_v24/PhotoCurator/PhotoCurator.exe
```

Real-library calibration (1227 photos): `clip_cos` AUC 0.897; threshold 0.80 yields 92.6% cos recall with 11.0% daily false positives (PyTorch) / 92.4% and 12.1% (ONNX int8).

## Known Limitations

1. Classification accuracy depends on the subject mix; thresholds are calibrated on specific scenes. Residual errors are mostly weak-label noise (e.g. ordinary visitors in cos directories). Manual overrides can fix any case and are never overwritten.
2. Back-facing cos photos without visible faces and with dark hair are pixel-wise indistinguishable from ordinary portraits; use manual override when needed.
3. AI review requires a configured endpoint and sends the photo off-device; it is disabled by default.
4. pyiqa on macOS requires a local Python 3 (set `PHOTOCURATOR_PYTHON=/path/to/python3`).
5. The packaged build contains CLIP ONNX, so it is ~387 MB — larger than a heuristic-only build.
6. Physical delete is irreversible; always preview first.

## License

See the repository license file and `MODEL_POLICY.md` for model origins and licenses. Some optional pyiqa weights require individual license review before commercial use.
