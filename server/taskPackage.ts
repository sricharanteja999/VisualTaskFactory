import zlib from 'node:zlib';
import type { EvaluationResult, VisualTask } from '../src/types/benchmark.ts';
import { analyzeTaskWithCV } from './cvEngine.ts';
import {
  buildSceneGraph,
  buildVisualTruthChain,
  runNineCheckValidationGate,
} from './forgeEngines.ts';
import { renderSvgToPngBuffer } from './generator.ts';

export interface TaskPackageFileEntry {
  path: string;
  kind: 'text' | 'binary';
  description: string;
  sizeBytes: number;
  contentText?: string;
}

export interface BuiltTaskPackage {
  taskId: string;
  displayId: string;
  packageName: string;
  files: Array<{
    path: string;
    kind: 'text' | 'binary';
    description: string;
    data: Buffer;
  }>;
}

function yamlScalar(val: unknown): string {
  if (val === null || val === undefined) return 'null';
  if (typeof val === 'number' || typeof val === 'boolean') return String(val);
  const str = String(val);
  if (str === '' || /[:#\n\r"{}[\],&*!|>%@`]|^\s|\s$/.test(str)) {
    return JSON.stringify(str);
  }
  return str;
}

function toYaml(value: unknown, indent = 0): string {
  const pad = '  '.repeat(indent);
  if (value === null || value === undefined || typeof value !== 'object') {
    return yamlScalar(value);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return '[]';
    return value
      .map((item) => {
        if (item !== null && typeof item === 'object') {
          const inner = toYaml(item, indent + 1);
          const lines = inner.split('\n');
          const first = lines[0].replace(/^\s+/, '');
          const rest = lines.slice(1).join('\n');
          return rest ? `${pad}- ${first}\n${rest}` : `${pad}- ${first}`;
        }
        return `${pad}- ${yamlScalar(item)}`;
      })
      .join('\n');
  }

  const entries = Object.entries(value as Record<string, unknown>);
  if (entries.length === 0) return '{}';
  return entries
    .map(([key, val]) => {
      const safeKey = /^[a-zA-Z0-9_-]+$/.test(key) ? key : JSON.stringify(key);
      if (val !== null && typeof val === 'object') {
        if (Array.isArray(val) && val.length === 0) {
          return `${pad}${safeKey}: []`;
        }
        if (!Array.isArray(val) && Object.keys(val as Record<string, unknown>).length === 0) {
          return `${pad}${safeKey}: {}`;
        }
        return `${pad}${safeKey}:\n${toYaml(val, indent + 1)}`;
      }
      return `${pad}${safeKey}: ${yamlScalar(val)}`;
    })
    .join('\n');
}

function buildSolvePy(task: VisualTask): string {
  return `#!/usr/bin/env python3
"""Independent deterministic reference solver for Visual Task Factory package ${task.displayId}.

Reads ONLY source.yaml (structured_data) and task.yaml (question metadata) and
recomputes the expected visual answer from scratch without touching ground_truth.json.
"""
from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if s in ("null", "~", ""):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "[]":
        return []
    if s == "{}":
        return {}
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            try:
                return json.loads(s)
            except Exception:
                return s[1:-1]
        return s[1:-1]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _strip_key(raw_key: str) -> str:
    k = raw_key.strip()
    if k.startswith('"') and k.endswith('"'):
        try:
            return str(json.loads(k))
        except Exception:
            return k[1:-1]
    return k


def _split_kv(text: str) -> tuple[str, str]:
    in_quotes = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\\\" and in_quotes:
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            continue
        if ch == ":" and not in_quotes:
            if idx + 1 == len(text) or text[idx + 1] == " ":
                return _strip_key(text[:idx]), text[idx + 1 :].strip()
    raise ValueError(f"Invalid YAML mapping line: {text!r}")


def _parse_yaml_lines(lines: list[tuple[int, str]], idx: int, indent: int) -> tuple[Any, int]:
    if idx >= len(lines):
        return {}, idx
    if lines[idx][1].startswith("- "):
        arr: list[Any] = []
        while idx < len(lines) and lines[idx][0] == indent and lines[idx][1].startswith("- "):
            rest = lines[idx][1][2:].strip()
            idx += 1
            if ":" in rest and not rest.startswith('"'):
                try:
                    k, v = _split_kv(rest)
                    item: dict[str, Any] = {}
                    if v == "":
                        child, idx = _parse_yaml_lines(lines, idx, indent + 2)
                        item[k] = child
                    else:
                        item[k] = _parse_scalar(v)
                    while idx < len(lines) and lines[idx][0] == indent + 2 and not lines[idx][1].startswith("- "):
                        nk, nv = _split_kv(lines[idx][1])
                        idx += 1
                        if nv == "":
                            nchild, idx = _parse_yaml_lines(lines, idx, indent + 4)
                            item[nk] = nchild
                        else:
                            item[nk] = _parse_scalar(nv)
                    arr.append(item)
                    continue
                except ValueError:
                    pass
            arr.append(_parse_scalar(rest))
        return arr, idx

    obj: dict[str, Any] = {}
    while idx < len(lines) and lines[idx][0] == indent and not lines[idx][1].startswith("- "):
        k, v = _split_kv(lines[idx][1])
        idx += 1
        if v == "":
            child, idx = _parse_yaml_lines(lines, idx, indent + 2)
            obj[k] = child
        else:
            obj[k] = _parse_scalar(v)
    return obj, idx


def load_yaml_file(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(raw_text)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    parsed_lines: list[tuple[int, str]] = []
    for line in raw_text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        parsed_lines.append((indent, line.strip()))
    data, _ = _parse_yaml_lines(parsed_lines, 0, 0)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict at root of {path}")
    return data


def _quoted_tokens(question: str) -> list[str]:
    return [m.strip() for m in re.findall(r'"([^"]+)"', question) if m.strip()]


def _infer_template_id(category: str, question: str, explicit_tid: str) -> str:
    base = re.sub(r"_counterfactual$", "", (explicit_tid or "").strip())
    if base and base not in ("v2", "migrated", "legacy_migrated_v1", "adversarial", "perturbed_inherit"):
        return base
    q = question.lower()
    if category == "charts_graphs":
        if "exact value" in q:
            return "chart_exact_value_v2"
        if "highest value" in q:
            return "chart_max_category_v2"
        if "lowest value" in q:
            return "chart_min_category_v2"
        if "absolute difference" in q:
            return "chart_pair_difference_v2"
        if "largest margin" in q or "exceed" in q:
            return "chart_series_margin_v2"
        if "total sum" in q:
            return "chart_series_sum_v2"
        if "overall" in q and "trend" in q:
            return "chart_trend_direction_v2"
        if "rank" in q or "highest to lowest" in q:
            return "chart_rank_order_v2"
        return "chart_max_category_v2"
    if category == "tables_documents":
        if "highest" in q:
            return "table_max_throughput_v2"
        if "lowest" in q:
            return "table_conditional_lookup_v2"
        if "absolute difference" in q:
            return "table_row_diff_v2"
        if "how many rows" in q:
            return "table_conditional_count_v2"
        if "total combined" in q or "summed across" in q:
            return "table_column_total_v2"
        return "table_cell_lookup_v2"
    if category == "geometric_shapes":
        if "colored geometric objects" in q:
            return "geo_color_count_v2"
        if "total number of geometric shapes" in q:
            return "geo_total_count_v2"
        if "largest geometric object" in q:
            return "geo_largest_object_v2"
        if "sum of polygon vertices" in q:
            return "geo_vertex_sum_v2"
        return "geo_shape_count_v2"
    if category == "spatial_reasoning":
        if "manhattan distance" in q:
            return "spatial_manhattan_v2"
        if "grid coordinates" in q:
            return "spatial_coordinates_v2"
        if "compass direction" in q:
            return "spatial_direction_v2"
        if "closest to the top edge" in q:
            return "spatial_topmost_marker_v2"
        if "shortest orthogonal path" in q:
            return "spatial_bfs_path_v2"
        return "spatial_manhattan_v2"
    if category == "diagrams_flowcharts":
        if "takes branch" in q:
            return "dag_branch_routing_v2"
        if "minimum total node cost" in q:
            return "dag_shortest_path_v2"
        if "incoming directed edges" in q:
            return "dag_in_degree_v2"
        if "highest individual cost" in q:
            return "dag_bottleneck_node_v2"
        return "dag_branch_routing_v2"
    raise ValueError(f"Unsupported category: {category}")


def solve_from_source(source_data: dict[str, Any], task_meta: dict[str, Any]) -> str:
    category = str(source_data.get("category") or task_meta.get("category") or "")
    sd = source_data.get("structured_data") or {}
    question = str(task_meta.get("question") or "")
    tid = _infer_template_id(category, question, str(task_meta.get("question_template_id") or ""))
    quoted = _quoted_tokens(question)

    if category == "charts_graphs":
        cats = [str(c) for c in sd["categories"]]
        series = sd["series"]
        primary = [int(v) for v in series[0]["values"]]
        if tid == "chart_exact_value_v2":
            cat = next(t for t in quoted if t in cats)
            return str(primary[cats.index(cat)])
        if tid == "chart_max_category_v2":
            return cats[primary.index(max(primary))]
        if tid == "chart_min_category_v2":
            return cats[primary.index(min(primary))]
        if tid == "chart_pair_difference_v2":
            matched = [t for t in quoted if t in cats]
            return str(abs(primary[cats.index(matched[0])] - primary[cats.index(matched[1])]))
        if tid == "chart_series_margin_v2":
            sec = [int(v) for v in series[1]["values"]]
            margins = [sec[i] - primary[i] for i in range(len(cats))]
            return cats[margins.index(max(margins))]
        if tid == "chart_series_sum_v2":
            return str(sum(primary))
        if tid == "chart_trend_direction_v2":
            if all(primary[i] < primary[i + 1] for i in range(len(primary) - 1)):
                return "increasing"
            if all(primary[i] > primary[i + 1] for i in range(len(primary) - 1)):
                return "decreasing"
            return "mixed"
        if tid == "chart_rank_order_v2":
            ranked = [c for c, _ in sorted(zip(cats, primary), key=lambda x: (-x[1], x[0]))]
            return ", ".join(ranked)

    elif category == "tables_documents":
        rows = sd["rows"]
        if tid == "table_cell_lookup_v2":
            row = next(r for r in rows if r["module"] in quoted)
            return str(row["latencyMs"])
        if tid == "table_max_throughput_v2":
            best = max(rows, key=lambda r: int(r["throughputRps"]))
            return str(best["module"])
        if tid == "table_conditional_lookup_v2":
            fastest = min(rows, key=lambda r: int(r["latencyMs"]))
            return str(fastest["accuracyPct"])
        if tid == "table_row_diff_v2":
            r_a = next(r for r in rows if r["module"] == quoted[0])
            r_b = next(r for r in rows if r["module"] == quoted[1])
            return str(abs(int(r_a["throughputRps"]) - int(r_b["throughputRps"])))
        if tid == "table_conditional_count_v2":
            target_status = quoted[0]
            return str(sum(1 for r in rows if r["status"] == target_status))
        if tid == "table_column_total_v2":
            return str(sum(int(r["throughputRps"]) for r in rows))

    elif category == "geometric_shapes":
        objs = sd["objects"]
        side_map = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "circle": 0}
        if tid == "geo_shape_count_v2":
            m = re.search(r"\\b(triangle|square|pentagon|hexagon|circle)s?\\b", question.lower())
            target = m.group(1) if m else ""
            return str(sum(1 for o in objs if str(o["shape"]).lower() == target))
        if tid == "geo_color_count_v2":
            m = re.search(r"\\b(cyan|violet|amber|emerald|rose)-colored\\b", question.lower())
            target = m.group(1) if m else ""
            return str(sum(1 for o in objs if str(o["colorName"]).lower() == target))
        if tid == "geo_total_count_v2":
            return str(len(objs))
        if tid == "geo_largest_object_v2":
            largest = max(objs, key=lambda o: float(o["r"]))
            return f"{largest['colorName']} {largest['shape']}"
        if tid == "geo_vertex_sum_v2":
            return str(sum(int(o.get("sides", side_map.get(str(o["shape"]).lower(), 0))) for o in objs))

    elif category == "spatial_reasoning":
        grid_size = int(sd["gridSize"])
        markers = sd["markers"]
        obstacles = sd.get("obstacles", [])
        marker_tokens = [t for t in quoted if re.fullmatch(r"[A-Z0-9]+", t)]
        by_label = {m["label"]: m for m in markers}
        if tid == "spatial_manhattan_v2":
            ma, mb = by_label[marker_tokens[0]], by_label[marker_tokens[1]]
            return str(abs(int(ma["col"]) - int(mb["col"])) + abs(int(ma["row"]) - int(mb["row"])))
        if tid == "spatial_coordinates_v2":
            target = next((t for t in marker_tokens if t in by_label), markers[1]["label"])
            m = by_label[target]
            return f"({int(m['col']) + 1}, {int(m['row']) + 1})"
        if tid == "spatial_direction_v2":
            ma, mb = by_label[marker_tokens[0]], by_label[marker_tokens[1]]
            dx = int(mb["col"]) - int(ma["col"])
            dy = int(mb["row"]) - int(ma["row"])
            ns = "North" if dy < 0 else "South" if dy > 0 else ""
            ew = "East" if dx > 0 else "West" if dx < 0 else ""
            if ns and ew:
                return f"{ns}-{ew}"
            return ns or ew or "Same"
        if tid == "spatial_topmost_marker_v2":
            top = min(markers, key=lambda m: (int(m["row"]), int(m["col"])))
            return str(top["label"])
        if tid == "spatial_bfs_path_v2":
            ma, mb = by_label[marker_tokens[0]], by_label[marker_tokens[1]]
            blocked = {(int(o["col"]), int(o["row"])) for o in obstacles}
            q: deque[tuple[int, int, int]] = deque([(int(ma["col"]), int(ma["row"]), 0)])
            seen = {(int(ma["col"]), int(ma["row"]))}
            while q:
                c, r, d = q.popleft()
                if c == int(mb["col"]) and r == int(mb["row"]):
                    return str(d)
                for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nc, nr = c + dc, r + dr
                    if 0 <= nc < grid_size and 0 <= nr < grid_size and (nc, nr) not in blocked and (nc, nr) not in seen:
                        seen.add((nc, nr))
                        q.append((nc, nr, d + 1))
            raise ValueError("No unblocked orthogonal path found")

    elif category == "diagrams_flowcharts":
        nodes = sd["nodes"]
        edges = sd["edges"]
        if tid == "dag_branch_routing_v2":
            start_id, branch_label = quoted[0], quoted[1]
            edge = next(e for e in edges if e["from"] == start_id and e["label"] == branch_label)
            return str(edge["to"])
        if tid == "dag_shortest_path_v2":
            start_id, end_id = quoted[0], quoted[1]
            cost_map = {n["id"]: int(n["cost"]) for n in nodes}
            best = {start_id: cost_map[start_id]}
            q_dag: deque[tuple[str, int]] = deque([(start_id, cost_map[start_id])])
            while q_dag:
                cur, cur_cost = q_dag.popleft()
                for e in edges:
                    if e["from"] == cur:
                        nxt = e["to"]
                        nc = cur_cost + cost_map[nxt]
                        if nxt not in best or nc < best[nxt]:
                            best[nxt] = nc
                            q_dag.append((nxt, nc))
            return str(best[end_id])
        if tid == "dag_in_degree_v2":
            node_ids = {n["id"] for n in nodes}
            target_id = next(t for t in quoted if t in node_ids)
            return str(sum(1 for e in edges if e["to"] == target_id))
        if tid == "dag_bottleneck_node_v2":
            bottleneck = max(nodes, key=lambda n: int(n["cost"]))
            return str(bottleneck["id"])

    raise ValueError(f"Unsupported category/template combination: {category} / {tid}")


def solve(root: Path = ROOT) -> str:
    source_data = load_yaml_file(root / "source.yaml")
    task_meta = load_yaml_file(root / "task.yaml")
    return solve_from_source(source_data, task_meta)


def verify_ground_truth_matches_solver(expected_answer: str, root: Path = ROOT) -> str:
    computed = solve(root)
    if computed.strip().lower() != str(expected_answer).strip().lower():
        raise AssertionError(
            f"Ground truth mismatch: independent solver computed {computed!r}, expected {expected_answer!r}"
        )
    return computed


if __name__ == "__main__":
    print(solve())
`;
}

function buildTestTaskPy(task: VisualTask): string {
  return `"""Automated verification suite for Visual Task Factory package ${task.displayId}."""
import json
import struct
from pathlib import Path
from solution.solve import solve, verify_ground_truth_matches_solver

ROOT = Path(__file__).resolve().parent.parent


def test_required_package_artifacts_exist():
    required = [
        "task.yaml",
        "source.yaml",
        "instruction.md",
        "image.png",
        "ground_truth.json",
        "scene_graph.json",
        "cv_results/quality.json",
        "cv_results/evidence.json",
        "truth_chain.json",
        "solution/solve.py",
        "tests/test_task.py",
        "validation_report.json",
        "eval.sh",
    ]
    for rel in required:
        assert (ROOT / rel).exists(), f"Missing artifact: {rel}"


def test_png_dimensions_match_manifest():
    raw = (ROOT / "image.png").read_bytes()
    assert raw[:8] == b"\\x89PNG\\r\\n\\x1a\\n"
    assert raw[12:16] == b"IHDR"
    width, height = struct.unpack(">II", raw[16:24])
    assert width == ${task.width}
    assert height == ${task.height}


def test_visual_grounding_and_reference_solver():
    gt = json.loads((ROOT / "ground_truth.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "validation_report.json").read_text(encoding="utf-8"))
    chain = json.loads((ROOT / "truth_chain.json").read_text(encoding="utf-8"))
    assert report["taskIntegrityVerified"] is True
    assert report["visualGrounding"]["valid"] is True
    assert report["visualGrounding"]["questionEvident"] is True
    assert report["visualGrounding"]["answerEvident"] is True
    pillars = report.get("validationPillars", {})
    for key in ("dataCorrectness", "visualCorrectness", "questionClarity", "evaluationValidity"):
        if key in pillars:
            assert pillars[key]["passed"] is True, f"Pillar failed: {key}"
    assert len(chain["steps"]) == 9

    computed = solve(ROOT)
    assert computed == str(gt["answer"]), f"Solver {computed!r} != ground_truth {gt['answer']!r}"
    assert verify_ground_truth_matches_solver(str(gt["answer"]), ROOT) == computed

    # Prove validation rejects a corrupted ground truth that disagrees with source.yaml
    mismatch_caught = False
    try:
        verify_ground_truth_matches_solver("__CORRUPTED_MISMATCH__", ROOT)
    except AssertionError:
        mismatch_caught = True
    assert mismatch_caught, "Expected solver verification to fail when ground_truth disagrees"


def test_truth_chain_and_scene_graph():
    sg = json.loads((ROOT / "scene_graph.json").read_text(encoding="utf-8"))
    qual = json.loads((ROOT / "cv_results/quality.json").read_text(encoding="utf-8"))
    evid = json.loads((ROOT / "cv_results/evidence.json").read_text(encoding="utf-8"))
    chain = json.loads((ROOT / "truth_chain.json").read_text(encoding="utf-8"))
    assert len(sg["nodes"]) >= 1
    assert qual["width"] == ${task.width}
    assert qual["height"] == ${task.height}
    assert isinstance(evid["detectedRegions"], list)
    assert len(chain["steps"]) == 9
`;
}

export function buildTaskPackage(
  task: VisualTask,
  evaluations: EvaluationResult[] = [],
): BuiltTaskPackage {
  const pngBuffer = renderSvgToPngBuffer(
    task.svgMarkup,
    task.perturbationType === 'reduced_resolution'
      ? { mode: 'width', value: task.width }
      : { mode: 'original' },
  );

  const cvAnalysis = analyzeTaskWithCV({
    taskId: task.id,
    pngBuffer,
    svgMarkup: task.svgMarkup,
    category: task.category,
    expectedWidth: task.width,
    expectedHeight: task.height,
  });
  const sceneGraph = buildSceneGraph(task);
  const gateReport = runNineCheckValidationGate(task, cvAnalysis, null);
  const truthChain = buildVisualTruthChain(task, cvAnalysis, sceneGraph, gateReport);

  const taskYamlObj = {
    task_id: task.id,
    display_id: task.displayId,
    benchmark: 'Visual Task Factory Track 2',
    generator_version: task.integrity?.generatorVersion ?? '2.2.0',
    seed: task.seed,
    category: task.category,
    scenario: task.scenario ?? (task.structuredData?.scenario as string) ?? 'telemetry',
    difficulty: task.difficulty,
    question_type: task.questionType,
    question_template_id: task.integrity?.questionTemplateId ?? 'v2',
    question: task.question,
    reasoning_category: task.reasoningCategory,
    complexity: task.complexity,
    variation: task.variation,
    resolution: task.resolution,
    width: task.width,
    height: task.height,
    generator_config: {
      category: task.category,
      scenario: task.scenario ?? (task.structuredData?.scenario as string) ?? 'telemetry',
      seed: task.seed,
      difficulty: task.difficulty,
      question_type: task.questionType,
      complexity: task.complexity,
      variation: task.variation,
      resolution: task.resolution,
    },
    image_path: 'image.png',
    source_path: 'source.yaml',
    instruction_path: 'instruction.md',
    ground_truth_path: 'ground_truth.json',
    scene_graph_path: 'scene_graph.json',
    cv_quality_path: 'cv_results/quality.json',
    cv_evidence_path: 'cv_results/evidence.json',
    truth_chain_path: 'truth_chain.json',
    solution_path: 'solution/solve.py',
    tests_path: 'tests/test_task.py',
    validation_report_path: 'validation_report.json',
    created_at: task.createdAt,
  };

  const sourceYamlObj = {
    title: task.title,
    category: task.category,
    scenario: task.scenario ?? (task.structuredData?.scenario as string) ?? 'telemetry',
    seed: task.seed,
    dimensions: { width: task.width, height: task.height },
    structured_data: task.structuredData,
  };

  const instructionMd = `# ${task.displayId} — ${task.title}

## Visual Question
${task.question}

## Image Reference
Inspect \`image.png\` (${task.width}x${task.height} PNG, SHA-256 \`${task.integrity?.imageHash ?? ''}\`).

## Task Metadata
- **Category**: \`${task.category}\`
- **Scenario**: \`${task.scenario ?? 'telemetry'}\`
- **Difficulty**: \`${task.difficulty}\`
- **Reasoning Type**: \`${task.reasoningCategory}\`
- **Template ID**: \`${task.integrity?.questionTemplateId ?? 'v2'}\`
- **Answer Format**: \`${task.groundTruth.answerType}\`${task.groundTruth.unit ? ` (${task.groundTruth.unit})` : ''}
- **CV Quality**: \`${cvAnalysis.quality.qualityScore}/100 (${cvAnalysis.quality.qualityStatus})\`
- **Validation Gate**: \`${gateReport.verdict}\`
`;

  const groundTruthJson = {
    taskId: task.id,
    displayId: task.displayId,
    category: task.category,
    scenario: task.scenario ?? 'telemetry',
    questionTemplateId: task.integrity?.questionTemplateId ?? 'v2',
    question: task.question,
    answer: task.groundTruth.answer,
    numericValue: task.groundTruth.numericValue,
    unit: task.groundTruth.unit ?? null,
    answerType: task.groundTruth.answerType,
    tolerancePct: task.groundTruth.tolerancePct,
    acceptedAliases: task.groundTruth.acceptedAliases,
    explanation: task.groundTruth.explanation,
    validationMethod: task.groundTruth.validationMethod,
    verificationStatus: task.groundTruth.verificationStatus,
  };

  const validationReportJson = {
    taskId: task.id,
    displayId: task.displayId,
    generatedAt: task.createdAt,
    imageHashSha256: task.integrity?.imageHash ?? '',
    renderedDimensions: {
      width: task.integrity?.renderedWidth ?? task.width,
      height: task.integrity?.renderedHeight ?? task.height,
    },
    taskIntegrityVerified: Boolean(task.integrity?.taskIntegrityVerified),
    visualGroundingValidated: Boolean(task.integrity?.visualGroundingValidated),
    questionClarityValidated: Boolean(task.integrity?.questionClarityValidated ?? true),
    evaluationValidityValidated: Boolean(task.integrity?.evaluationValidityValidated ?? true),
    validationPillars: task.integrity?.validationPillars ?? null,
    checks: task.integrity?.checks ?? [],
    visualGrounding: task.integrity?.visualGrounding ?? null,
    nineCheckGate: gateReport,
    evaluationSummary: {
      totalEvaluations: evaluations.length,
      scores: evaluations.map((e) => ({
        evaluationId: e.id,
        modelId: e.modelId,
        modelLabel: e.modelLabel,
        outcome: e.outcome,
        score: e.score,
        parsedAnswer: e.parsedAnswer,
        latencyMs: e.latencyMs,
        createdAt: e.createdAt,
      })),
    },
  };

  const evalSh = `#!/usr/bin/env bash
set -euo pipefail
python3 solution/solve.py
python3 -c 'import sys; sys.path.insert(0, "."); from tests.test_task import test_required_package_artifacts_exist, test_png_dimensions_match_manifest, test_visual_grounding_and_reference_solver; test_required_package_artifacts_exist(); test_png_dimensions_match_manifest(); test_visual_grounding_and_reference_solver(); print("ALL_PACKAGE_CHECKS_PASSED")'
`;

  const rawFiles: Array<{
    path: string;
    kind: 'text' | 'binary';
    description: string;
    data: Buffer;
  }> = [
    {
      path: 'task.yaml',
      kind: 'text',
      description: 'Task manifest, seed, scenario, and file pointers',
      data: Buffer.from(`${toYaml(taskYamlObj)}\n`, 'utf8'),
    },
    {
      path: 'source.yaml',
      kind: 'text',
      description: 'Deterministic structured data rendered into the visual artifact',
      data: Buffer.from(`${toYaml(sourceYamlObj)}\n`, 'utf8'),
    },
    {
      path: 'instruction.md',
      kind: 'text',
      description: 'Model evaluation prompt and task instructions',
      data: Buffer.from(instructionMd, 'utf8'),
    },
    {
      path: 'image.png',
      kind: 'binary',
      description: `Rasterized PNG visual stimulus (${task.width}x${task.height})`,
      data: pngBuffer,
    },
    {
      path: 'ground_truth.json',
      kind: 'text',
      description: 'Independently computed ground-truth answer and tolerances',
      data: Buffer.from(`${JSON.stringify(groundTruthJson, null, 2)}\n`, 'utf8'),
    },
    {
      path: 'scene_graph.json',
      kind: 'text',
      description: 'Typed visual objects, attributes, normalized bboxes, and spatial edges',
      data: Buffer.from(`${JSON.stringify(sceneGraph, null, 2)}\n`, 'utf8'),
    },
    {
      path: 'cv_results/quality.json',
      kind: 'text',
      description: 'Pixel-level blur, RMS contrast, dhash, and border clipping telemetry',
      data: Buffer.from(`${JSON.stringify(cvAnalysis.quality, null, 2)}\n`, 'utf8'),
    },
    {
      path: 'cv_results/evidence.json',
      kind: 'text',
      description: 'Normalized [0..1] CV-detected regions and OCR anchor bounding boxes',
      data: Buffer.from(
        `${JSON.stringify(
          {
            pipelineVersion: cvAnalysis.pipelineVersion,
            visualSummary: cvAnalysis.visualSummary,
            ocrTokens: cvAnalysis.ocrTokens,
            detectedRegions: cvAnalysis.detectedRegions,
            fusionConflicts: cvAnalysis.fusionConflicts,
          },
          null,
          2,
        )}\n`,
        'utf8',
      ),
    },
    {
      path: 'truth_chain.json',
      kind: 'text',
      description: '9-stage end-to-end Visual Truth Chain provenance trace',
      data: Buffer.from(`${JSON.stringify(truthChain, null, 2)}\n`, 'utf8'),
    },
    {
      path: 'solution/solve.py',
      kind: 'text',
      description: 'Deterministic Python reference verification script',
      data: Buffer.from(buildSolvePy(task), 'utf8'),
    },
    {
      path: 'tests/test_task.py',
      kind: 'text',
      description: 'Automated Python package validation & truth chain assertions',
      data: Buffer.from(buildTestTaskPy(task), 'utf8'),
    },
    {
      path: 'validation_report.json',
      kind: 'text',
      description: '6-stage integrity audit, 9-check validation gate, and model evaluation scores',
      data: Buffer.from(`${JSON.stringify(validationReportJson, null, 2)}\n`, 'utf8'),
    },
    {
      path: 'eval.sh',
      kind: 'text',
      description: 'Self-contained shell runner for package solution & verification tests',
      data: Buffer.from(evalSh, 'utf8'),
    },
  ];

  return {
    taskId: task.id,
    displayId: task.displayId,
    packageName: `${task.displayId.toLowerCase()}-task-package`,
    files: rawFiles,
  };
}

export function serializePackagePreview(pkg: BuiltTaskPackage): {
  taskId: string;
  displayId: string;
  packageName: string;
  files: TaskPackageFileEntry[];
} {
  return {
    taskId: pkg.taskId,
    displayId: pkg.displayId,
    packageName: pkg.packageName,
    files: pkg.files.map((f) => ({
      path: f.path,
      kind: f.kind,
      description: f.description,
      sizeBytes: f.data.length,
      contentText: f.kind === 'text' ? f.data.toString('utf8') : undefined,
    })),
  };
}

// ============================================================================
// Pure-Node ZIP archive builder (CRC-32 + Deflate, zero external dependencies)
// ============================================================================
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[i] = c >>> 0;
}

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function buildZipBuffer(entries: Array<{ name: string; data: Buffer }>): Buffer {
  const localChunks: Buffer[] = [];
  const centralChunks: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name, 'utf8');
    const uncompressed = entry.data;
    const compressed = zlib.deflateRawSync(uncompressed);
    const crc = crc32(uncompressed);

    // Local File Header (30 bytes + filename)
    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0); // signature
    localHeader.writeUInt16LE(20, 4); // version needed (2.0)
    localHeader.writeUInt16LE(0x0800, 6); // UTF-8 flag
    localHeader.writeUInt16LE(8, 8); // compression method: deflate
    localHeader.writeUInt16LE(0, 10); // mod time
    localHeader.writeUInt16LE(0x5421, 12); // mod date
    localHeader.writeUInt32LE(crc, 14);
    localHeader.writeUInt32LE(compressed.length, 18);
    localHeader.writeUInt32LE(uncompressed.length, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28); // extra len

    localChunks.push(localHeader, nameBuf, compressed);

    // Central Directory Header (46 bytes + filename)
    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0); // signature
    centralHeader.writeUInt16LE(20, 4); // version made by
    centralHeader.writeUInt16LE(20, 6); // version needed
    centralHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
    centralHeader.writeUInt16LE(8, 10); // deflate
    centralHeader.writeUInt16LE(0, 12); // mod time
    centralHeader.writeUInt16LE(0x5421, 14); // mod date
    centralHeader.writeUInt32LE(crc, 16);
    centralHeader.writeUInt32LE(compressed.length, 20);
    centralHeader.writeUInt32LE(uncompressed.length, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30); // extra len
    centralHeader.writeUInt16LE(0, 32); // comment len
    centralHeader.writeUInt16LE(0, 34); // disk start
    centralHeader.writeUInt16LE(0, 36); // internal attrs
    centralHeader.writeUInt32LE(0, 38); // external attrs
    centralHeader.writeUInt32LE(offset, 42); // relative offset of local header

    centralChunks.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + compressed.length;
  }

  const centralDir = Buffer.concat(centralChunks);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0); // EOCD signature
  eocd.writeUInt16LE(0, 4); // disk num
  eocd.writeUInt16LE(0, 6); // disk start
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralDir.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20); // comment len

  return Buffer.concat([...localChunks, centralDir, eocd]);
}
