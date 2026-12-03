<<<<<<< HEAD
# Visual Task Factory

**Multimodal Visual Intelligence Benchmarking, Grounded Task Generation & Closed-Loop Computer Vision Platform**

Visual Task Factory is a deterministic visual benchmark and computer vision development platform. It generates seeded synthetic visual reasoning tasks across five domains, validates every task and ground-truth answer through independent TypeScript and Python reference solvers plus a 4-pillar visual-grounding gate, trains and exports closed-loop CV detectors (COCO / YOLO / KITTI), performs live camera and image inspection (vehicles, boxes, empty bays, and calibrated `LxBxH` dimensions), and runs completely offline via a persistent Reinforcement Learning + local COCO-SSD fallback pipeline.

---

## Core Architecture

1. **Five Synthetic Visual Domains (`server/generator.ts`)**:
   - `charts_graphs`: Bar and multi-series line charts across 6 realistic domain scenarios (`telemetry`, `tourism`, `finance`, `warehouse`, `blueprint`, `math_clevr`) covering exact lookup, max/min category, pairwise difference, dual-series margin, trend direction (`increasing`, `decreasing`, `mixed`), descending rank order, and series summation.
   - `tables_documents`: Structured metric specification ledgers with exact cell lookup, argmax, conditional lookup, row differences, status counts, and column totals.
   - `geometric_shapes`: Polygons and circles with shape counts, color counts, total counts, unique largest primitive, and polygon vertex sums.
   - `spatial_reasoning`: Indexed grids with markers and obstacles supporting Manhattan distance, `(Column, Row)` coordinates, compass directions, topmost marker, and BFS shortest orthogonal paths.
   - `diagrams_flowcharts`: Directed acyclic routing graphs with branch routing, shortest-cost path traversal, incoming edge counts, and bottleneck identification.

2. **Independent Reference Solvers (`server/referenceSolver.ts` & exported `solution/solve.py`)**:
   - **TypeScript Solver**: Independently recomputes the answer strictly from `structuredData` and `question` during validation and rejects ties, duplicate labels, missing entities, or ground-truth mismatches.
   - **Exported Python Solver (`solution/solve.py`)**: Uses a zero-dependency YAML parser to read **only** `source.yaml` and `task.yaml` (never `ground_truth.json`), solves the task independently, and is verified against `ground_truth.json` inside `tests/test_task.py` (including an explicit mismatch corruption check).

3. **4-Pillar Final Validation Gate & 9-Stage Visual Truth Chain (`server/integrity.ts`, `server/forgeEngines.ts`)**:
   - **Data Correctness**: Finite numeric types, unique categories/entities, non-overlapping grid placements, valid graph edges.
   - **Visual Correctness**: Rasterized PNG IHDR dimension parity, SHA-256 hash verification, bounding-box inspection, pixel CV metrics (`server/cvEngine.ts`), and visual grounding proof confirming both question entities and answer evidence appear in the rendered image.
   - **Question Clarity**: Ambiguity and tie rejection via independent solver inspection.
   - **Evaluation Validity**: Deterministic answer parity with tolerances and normalized aliases; invalid drafts are automatically rejected and regenerated via `generateValidatedTaskWithRetry`.

4. **Closed-Loop CV Development Studio (`server/cvTrainer.ts`, `src/components/CvDevelopmentStudio.tsx`)**:
   - **Real vs. Synthetic Ablation**: Evaluates detection performance across real captures, synthetic scenes, and hybrid training mixes with leak-free held-out splits.
   - **Deterministic Gap Remediation**: Identifies underperforming object classes and failure slices, then generates targeted synthetic samples (`POST /api/v1/cv-dev/remediate-gaps`) without touching held-out test sets.
   - **Live Camera & Image Sample Ingestion**: Captures real images into the training loop (`POST /api/v1/cv-dev/samples/ingest-real`), trains the calibrated `custom-cv-trained-v1` detector, and exports labeled datasets in **COCO**, **YOLO**, and **KITTI** formats (`GET /api/v1/cv-dev/export`).

5. **Open Vision Studio & Live Camera Inspection (`server/agents.ts`, `src/components/OpenVisionStudio.tsx`)**:
   - Supports live webcam capture, uploaded images, and built-in industrial/factory scenes (`/assets/scenes/`) for multi-class detection (vehicles, forklifts, boxes, pallets, docks, empty bays/slots, roofs, racks, humans, tools, garments, electronics, bottles, animals).
   - Outputs occupancy classification (`occupied` / `empty`), calibrated `LxBxH` spatial dimensions, bounding boxes with per-class NMS deduplication, and grounded visual Q&A.
   - Uses locally hosted **TensorFlow.js COCO-SSD** weights (`public/models/coco-ssd/`) fused with CV geometry + RL recovery so detection works **without internet or external APIs**.

6. **Offline RL Visual Policy & Quota-Resilient Fallback (`server/rlPolicy.ts`, `server/evaluator.ts`, `server/db.ts`)**:
   - **Offline RL Visual Policy (`local-rl-visual-policy-v1`)**: Tabular epsilon-greedy Q-learning policy persisted in SQLite (`rl_policy_state`, `rl_episodes`) that selects pure-visual SVG geometry and raster CV strategies (without ever reading `ground_truth` or `structuredData`).
   - **Automatic Fallback & RL Failure Recovery**: When `GEMINI_API_KEY` is missing, offline, or upstream quota/rate limits (`429` / `RESOURCE_EXHAUSTED`) occur, enabling `fallbackToLocalPolicy: true` seamlessly routes Evaluation, Open Vision, Blind Review, and Failure Analysis to local RL + CV/COCO-SSD inference. Failed RL episodes can also be re-solved and reinforced via `POST /api/v1/rl-policy/recover-failure`.
   - **Benchmark Analytics & Robustness**: Tracks Wilson 95% confidence intervals, `imageHash` parity, strict `live` vs. `sample` baseline separation, provider error logs (`api_error_logs`), and 10 ground-truth-preserving perturbations (`server/perturbation.ts`) with clean-vs-perturbed retention metrics and corpus diversity reports (`GET /api/analytics/diversity`).

7. **3D Spatial Web Interface & Guided Walkthrough (`src/components/SpatialScene3D.tsx`, `src/components/SectionTransition.tsx`, `src/components/SiteGuideBar.tsx`)**:
   - Scroll-choreographed **Three.js** WebGL warehouse/calibration scene (`SpatialScene3D`) paired with scroll-scrubbed 3D perspective section transitions (`SectionTransition`) and a `3D On/Off` toggle in the Hero section.
   - Built-in interactive **Site Guide Bar** (`01 Visual Lab` through `08 Failures`) with step descriptions, **Back / Next / Jump / Skip** controls, and a Hero reopen button.

---

## Project Layout

```text
├── server.ts                  # Express API + Vite dev/production server (port 3000)
├── server/
│   ├── generator.ts           # Deterministic seeded synthetic task & SVG/PNG generator
│   ├── referenceSolver.ts     # Independent TypeScript task solver
│   ├── integrity.ts           # 4-pillar validation gate & visual-grounding checks
│   ├── taskPackage.ts         # Reproducible ZIP packager & independent solution/solve.py
│   ├── perturbation.ts        # 10 visual perturbations with ground-truth preservation
│   ├── evaluator.ts           # Multimodal model runner, normalizer & Wilson CI analytics
│   ├── rlPolicy.ts            # SQLite-persisted Tabular Q-Learning visual policy
│   ├── cvEngine.ts            # Raster pixel & geometric CV feature analyzer
│   ├── cvTrainer.ts           # Closed-loop CV ablation, gap remediation & COCO/YOLO/KITTI export
│   ├── agents.ts              # Open Vision detector, blind reviewer & failure analyzer
│   ├── forgeEngines.ts        # 9-stage Visual Truth Chain & counterfactual twin engine
│   └── db.ts                  # WAL-mode SQLite schema, baseline seeding & query layer
├── src/
│   ├── App.tsx                # Application shell, 3D backdrop mount & navigation
│   └── components/            # 3D scene, guided tour, Open Vision, CV Dev Studio & analytics UI
├── public/
│   ├── assets/scenes/         # Sample warehouse & factory scene images
│   └── models/coco-ssd/       # Offline-hosted TensorFlow.js COCO-SSD model weights
├── vtf/                       # Standalone Python 3.11 visual task package & pytest suite
├── tests/benchmark.test.ts    # End-to-end TypeScript, API, RL, CV Dev & Python solver tests
├── scripts/
│   ├── init-db.ts             # SQLite initialization (--schema-only / --reset)
│   └── verify-all.sh          # Unified CI/verification script
├── Dockerfile & docker-compose.yml
└── README.md
```

---


## Standardized Docker Execution

Build and run the full stack (Node 22 + Python 3.11 + ImageMagick + Tesseract + persistent SQLite volume):

```bash
# Single-container build & run (works offline with or without GEMINI_API_KEY)
docker build -t visual-task-factory .
docker run --rm -p 3000:3000 -v "$(pwd)/data:/app/data" \
  -e GEMINI_API_KEY="${GEMINI_API_KEY:-}" visual-task-factory

# Or via Docker Compose
docker compose up --build

# Run full automated verification inside the container
docker run --rm -e REQUIRE_PYTHON_SUITE=1 visual-task-factory npm run verify
```

---

## Local Prerequisites & Setup

- **Node.js 22+** (uses built-in `node:sqlite` and `--test` TypeScript execution)
- **npm 10+**
- **Python 3.11+** (exported task packages run using Python 3.11 stdlib only; the optional standalone `vtf/` Python toolkit uses `requirements.txt`)

1. **Install Node.js dependencies**:
   ```bash
   npm install
   ```

2. **Configure environment variables** (optional — copy `.env.example` to `.env` for live Gemini inference):
   ```bash
   cp .env.example .env
   # GEMINI_API_KEY="your-key-here"
   ```
   - `GEMINI_API_KEY`: Enables live Gemini vision-language calls. When omitted or when API quota is exhausted, synthetic generation, independent validation, Open Vision local COCO-SSD/CV detection, CV Development Studio, and `local-rl-visual-policy-v1` Q-learning inference continue working offline.
   - `VTF_DB_PATH` (optional): Override SQLite database file path (defaults to `data/vtf.db`).

3. **Initialize the SQLite database** (WAL mode + baseline schema):
   ```bash
   npm run db:init
   # Optional flags:
   # npx tsx scripts/init-db.ts --schema-only   # schema without sample baseline
   # npx tsx scripts/init-db.ts --reset         # recreate fresh DB from scratch
   ```

4. **Start the development server** (Express API + Vite frontend on port 3000):
   ```bash
   npm run dev
   ```

---

## Verification & Testing

- **Unified Verification Pipeline (`tsc`, `npm test`, `vite build`, and optional `pytest vtf/tests`)**:
  ```bash
  npm run verify
  ```
- **Individual Commands**:
  ```bash
  npm run lint     # TypeScript check (tsc --noEmit)
  npm test         # Node.js integration, CV Dev, RL, COCO-SSD & Python solver suite
  npm run build    # Production Vite bundle
  ```
- **Standalone Python (`vtf/`) Suite**:
  ```bash
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements.txt
  REQUIRE_PYTHON_SUITE=1 npm run verify
  ```

---

## Key API Endpoints

- **Task Generation, Grounding & Export**:
  - `POST /api/tasks/generate` — Generate validated synthetic visual tasks (with auto-retry).
  - `POST /api/tasks/validate-grounding` — Verify question/answer visual grounding in SVG/PNG.
  - `GET /api/tasks/:id/package` & `GET /api/tasks/:id/package.zip` — Inspect or download reproducible task packages (`task.yaml`, `source.yaml`, `image.png`, `ground_truth.json`, `solution/solve.py`, `tests/test_task.py`, `validation_report.json`).
  - `POST /api/tasks/:id/reproduce` — Re-render from seed & config and verify SHA-256 image hash + answer parity.
- **Model Evaluation, RL Policy & Robustness**:
  - `POST /api/evaluations/run` & `POST /api/evaluations/compare` — Single-model or comparative evaluation (supports `local-rl-visual-policy-v1` and `fallbackToLocalPolicy: true`).
  - `GET /api/v1/rl-policy/stats`, `POST /api/v1/rl-policy/train`, `POST /api/v1/rl-policy/recover-failure` — Inspect Q-table metrics, run offline Q-learning episodes, and recover failed RL tasks via offline CV + COCO-SSD fusion.
  - `POST /api/robustness/perturb` & `POST /api/robustness/evaluate-pair` — Apply perturbations and measure clean-vs-perturbed retention.
  - `GET /api/analytics?scope=live|sample|all` & `GET /api/analytics/diversity?scope=live|sample|all` — Benchmark accuracy, Wilson 95% CI, shared-task comparison, diversity coverage, and error split.
- **Open Vision & Closed-Loop CV Development**:
  - `POST /api/v1/vision/detect` — Open Vision object, empty-bay, and `LxBxH` dimension detection (supports live camera frames, `custom-cv-trained-v1`, offline COCO-SSD, and `fallbackToLocalPolicy: true`).
  - `GET /api/v1/cv-dev/overview`, `POST /api/v1/cv-dev/samples/generate`, `POST /api/v1/cv-dev/samples/ingest-real`, `POST /api/v1/cv-dev/train`, `POST /api/v1/cv-dev/ablation`, `POST /api/v1/cv-dev/remediate-gaps`, `GET /api/v1/cv-dev/export` — Closed-loop CV dataset curation, ablation, gap remediation, training, and COCO/YOLO/KITTI export.

---

## Interactive Walkthrough

1. **Interactive Guide & 3D Backdrop**: Use the **Site Guide Bar** (`01`–`08`) to walk through each module or click **Skip**, and toggle the scroll-choreographed Three.js spatial backdrop via **3D On/Off** in the Hero.
2. **Visual Intelligence Laboratory**: Generate a task in any of the 5 domains, inspect the **4-Pillar Final Gate** and **9-Stage Visual Truth Chain**, click **Verify Reproducibility** (`SHA-256`), and export `package.zip` containing the independent `solution/solve.py`.
3. **Open Vision & Live Camera**: Inspect warehouse scenes, upload custom photos, or enable **Live Camera** to detect vehicles, boxes, empty bays, and calibrated `LxBxH` dimensions—online via Gemini or offline via COCO-SSD + `custom-cv-trained-v1`.
4. **Closed-Loop CV Development Studio**: Run **Real vs. Synthetic** ablations, trigger **Remediate Gaps**, train `custom-cv-trained-v1`, and export **COCO / YOLO / KITTI** datasets.
5. **Eval Arena, Robustness & Analytics**: Compare models on shared task sets, inject adversarial mutations in Robustness Lab to verify gate rejection, train the **Offline RL Visual Policy**, and monitor 95% CI accuracy in Analytics.

---

## Transparency & Scope Boundaries

- When `GEMINI_API_KEY` is omitted and `fallbackToLocalPolicy` is **false/omitted**, strict Gemini API endpoints return HTTP `503` and log diagnostics to `api_error_logs` rather than fabricating Gemini model outputs.
- When **Auto RL Policy Fallback** is enabled (or `local-rl-visual-policy-v1` / `custom-cv-trained-v1` is selected), inference uses deterministic pure-visual SVG/pixel CV perception, locally hosted COCO-SSD weights, and Q-learning policy selection, labeling results transparently as `local_rl_policy` or `local_rl_fallback`.
=======
# VusualTaskFactory
>>>>>>> 0755e808e32ded9aa817ab6d12671a90b27d167c
