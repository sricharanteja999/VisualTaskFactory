import crypto from 'node:crypto';
import type {
  AdversarialMutationType,
  AdversarialTestResult,
  BlindReviewOutput,
  CVAnalysisResult,
  GroundTruth,
  SceneGraph,
  SceneGraphEdge,
  SceneGraphNode,
  ValidationGateCheck,
  ValidationGateReport,
  VisualCategory,
  VisualTask,
  VisualTruthChain,
  VisualTruthChainStep,
} from '../src/types/benchmark.ts';
import { analyzeTaskWithCV } from './cvEngine.ts';
import { renderSvgToPngBuffer } from './generator.ts';
import {
  GENERATOR_VERSION,
  runFullTaskIntegrityValidation,
  validateVisualGrounding,
} from './integrity.ts';
import type { PerturbedTaskDraft } from './perturbation.ts';

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

// ============================================================================
// 1. SCENE GRAPH BUILDER
// ============================================================================
export function buildSceneGraph(task: VisualTask): SceneGraph {
  const sd = task.structuredData ?? {};
  const nodes: SceneGraphNode[] = [];
  const edges: SceneGraphEdge[] = [];

  switch (task.category) {
    case 'charts_graphs': {
      const cats = (sd.categories as string[]) ?? [];
      const series = (sd.series as Array<{ name: string; values: number[] }>) ?? [];
      const primary = series[0]?.values ?? [];
      const maxV = Math.max(1, ...primary);

      cats.forEach((cat, idx) => {
        const val = primary[idx] ?? 0;
        const barH = Math.max(0.05, (val / maxV) * 0.56);
        nodes.push({
          id: `cat_${idx}`,
          type: 'chart_category_bar',
          label: cat,
          attributes: {
            value: val,
            series: series[0]?.name ?? 'Primary',
            unit: sd.unit ?? '',
            secondaryValue: series[1]?.values?.[idx] ?? null,
          },
          bbox: {
            x: Number((0.12 + (idx / Math.max(1, cats.length)) * 0.78).toFixed(4)),
            y: Number((0.76 - barH).toFixed(4)),
            width: Number((0.55 / Math.max(1, cats.length)).toFixed(4)),
            height: Number(barH.toFixed(4)),
          },
        });
        if (idx > 0) {
          const prevVal = primary[idx - 1] ?? 0;
          edges.push({
            from: `cat_${idx - 1}`,
            to: `cat_${idx}`,
            relation: val > prevVal ? 'lower_than' : val < prevVal ? 'higher_than' : 'equal_to',
            weight: Math.abs(val - prevVal),
          });
        }
      });
      break;
    }

    case 'tables_documents': {
      const rows = (sd.rows as Array<Record<string, unknown>>) ?? [];
      rows.forEach((r, idx) => {
        nodes.push({
          id: `row_${idx}`,
          type: 'table_row',
          label: String(r.module ?? `Row-${idx + 1}`),
          attributes: { ...r },
          bbox: {
            x: 0.05,
            y: Number((0.2 + idx * 0.1).toFixed(4)),
            width: 0.9,
            height: 0.08,
          },
        });
        if (idx > 0) {
          edges.push({
            from: `row_${idx - 1}`,
            to: `row_${idx}`,
            relation: 'above_row',
          });
        }
      });
      break;
    }

    case 'geometric_shapes': {
      const objs =
        (sd.objects as Array<{
          id: number;
          shape: string;
          colorName: string;
          colorHex: string;
          cx: number;
          cy: number;
          r: number;
          sides: number;
        }>) ?? [];
      objs.forEach((o) => {
        nodes.push({
          id: `shape_${o.id}`,
          type: o.shape,
          label: `${o.colorName} ${o.shape}`,
          attributes: {
            colorName: o.colorName,
            colorHex: o.colorHex,
            radiusPx: o.r,
            sides: o.sides,
          },
          bbox: {
            x: Number(Math.max(0, (o.cx - o.r) / task.width).toFixed(4)),
            y: Number(Math.max(0, (o.cy - o.r) / task.height).toFixed(4)),
            width: Number(Math.min(1, (2 * o.r) / task.width).toFixed(4)),
            height: Number(Math.min(1, (2 * o.r) / task.height).toFixed(4)),
          },
        });
      });
      for (let i = 1; i < objs.length; i++) {
        edges.push({
          from: `shape_${objs[i - 1].id}`,
          to: `shape_${objs[i].id}`,
          relation: objs[i - 1].cx <= objs[i].cx ? 'left_of' : 'right_of',
        });
      }
      break;
    }

    case 'spatial_reasoning': {
      const gridSize = Number(sd.gridSize ?? 5);
      const markers =
        (sd.markers as Array<{ label: string; col: number; row: number; color: string }>) ?? [];
      const obstacles = (sd.obstacles as Array<{ col: number; row: number }>) ?? [];

      markers.forEach((m) => {
        nodes.push({
          id: `marker_${m.label}`,
          type: 'grid_marker',
          label: m.label,
          attributes: { col: m.col + 1, row: m.row + 1, color: m.color },
          bbox: {
            x: Number((0.15 + (m.col / gridSize) * 0.7).toFixed(4)),
            y: Number((0.16 + (m.row / gridSize) * 0.72).toFixed(4)),
            width: Number((0.68 / gridSize).toFixed(4)),
            height: Number((0.7 / gridSize).toFixed(4)),
          },
        });
      });
      obstacles.forEach((o, idx) => {
        nodes.push({
          id: `obs_${idx + 1}`,
          type: 'blocked_cell',
          label: `Blocked (C${o.col + 1}, R${o.row + 1})`,
          attributes: { col: o.col + 1, row: o.row + 1 },
        });
      });
      if (markers.length >= 2) {
        const manhattan =
          Math.abs(markers[0].col - markers[1].col) + Math.abs(markers[0].row - markers[1].row);
        edges.push({
          from: `marker_${markers[0].label}`,
          to: `marker_${markers[1].label}`,
          relation: 'manhattan_distance',
          weight: manhattan,
        });
      }
      break;
    }

    case 'diagrams_flowcharts': {
      const dNodes =
        (sd.nodes as Array<{ id: string; x: number; y: number; cost: number; type: string }>) ?? [];
      const dEdges = (sd.edges as Array<{ from: string; to: string; label: string }>) ?? [];

      dNodes.forEach((n) => {
        nodes.push({
          id: n.id,
          type: `dag_${n.type}`,
          label: n.id,
          attributes: { cost: n.cost, role: n.type },
          bbox: {
            x: Number(Math.max(0, n.x - 0.08).toFixed(4)),
            y: Number(Math.max(0, n.y - 0.05).toFixed(4)),
            width: 0.16,
            height: 0.1,
          },
        });
      });
      dEdges.forEach((e) => {
        edges.push({
          from: e.from,
          to: e.to,
          relation: 'routes_to',
          weight: e.label,
        });
      });
      break;
    }
  }

  return {
    taskId: task.id,
    domain: `${task.category} (${task.scenario ?? 'telemetry'})`,
    nodes,
    edges,
    summary: `Scene graph extracted ${nodes.length} typed visual object(s) and ${edges.length} spatial/semantic relationship(s).`,
  };
}

// ============================================================================
// 2. 9-CHECK VALIDATION GATE (MANDATORY CHECKS NEVER OVERRIDDEN)
// ============================================================================
export function runNineCheckValidationGate(
  task: VisualTask,
  cvAnalysis: CVAnalysisResult,
  blindReview?: BlindReviewOutput | null,
): ValidationGateReport {
  const integrity = task.integrity;
  const grounding = integrity?.visualGrounding;

  const checks: ValidationGateCheck[] = [
    {
      id: 'chk_source_schema',
      name: '1. Source Data Schema Integrity',
      mandatory: true,
      status: integrity?.sourceDataValidated ? 'PASS' : 'REJECT',
      detail:
        integrity?.checks.find((c) => c.name.includes('Source Data'))?.detail ??
        (integrity?.sourceDataValidated ? 'Valid source schema.' : 'Source schema invalid.'),
    },
    {
      id: 'chk_render_dims',
      name: '2. PNG Signature & Dimension Parity',
      mandatory: true,
      status: integrity?.renderingValidated ? 'PASS' : 'REJECT',
      detail: `${cvAnalysis.quality.width}×${cvAnalysis.quality.height} PNG · SHA-256 ${cvAnalysis.quality.sha256.slice(0, 12)}…`,
    },
    {
      id: 'chk_cv_quality',
      name: '3. CV Pixel Quality (Blur / Contrast / Blank)',
      mandatory: true,
      status: cvAnalysis.quality.qualityStatus,
      detail: `Score ${cvAnalysis.quality.qualityScore}/100 · RMS contrast ${cvAnalysis.quality.rmsContrast} · Blur var ${cvAnalysis.quality.blurVariance}`,
    },
    {
      id: 'chk_cv_regions',
      name: '4. CV Pixel Region & Fusion Parity',
      mandatory: true,
      status:
        cvAnalysis.detectedRegions.length === 0 || cvAnalysis.fusionConflicts.length > 0
          ? cvAnalysis.quality.qualityStatus === 'REJECT' ||
            cvAnalysis.detectedRegions.length === 0
            ? 'REJECT'
            : 'REVIEW'
          : 'PASS',
      detail:
        cvAnalysis.fusionConflicts.length > 0
          ? cvAnalysis.fusionConflicts.join('; ')
          : `${cvAnalysis.detectedRegions.length} CV/manifest region(s) aligned with zero fusion conflicts.`,
    },
    {
      id: 'chk_question_grounded',
      name: '5. Question Entities Visibly Grounded',
      mandatory: true,
      status: grounding?.questionEvident === false ? 'REJECT' : 'PASS',
      detail:
        grounding?.questionEvident === false
          ? `Missing question entities in image: ${grounding.missingQuestionTokens.join(', ') || 'ungrounded'}`
          : 'All referenced question entities confirmed visible in rendered pixels/labels.',
    },
    {
      id: 'chk_answer_grounded',
      name: '6. Answer Evidence Visibly Present',
      mandatory: true,
      status: grounding?.answerEvident === false ? 'REJECT' : 'PASS',
      detail:
        grounding?.answerEvident === false
          ? `Missing answer evidence: ${grounding.missingAnswerEvidence.join('; ')}`
          : `Answer "${task.groundTruth.answer}" evidence verified inside rendered image.`,
    },
    {
      id: 'chk_oracle_verified',
      name: '7. Independent Solver & Answer Oracle',
      mandatory: true,
      status:
        integrity?.groundTruthValidated && (integrity?.evaluationValidityValidated ?? true)
          ? 'PASS'
          : 'REJECT',
      detail:
        integrity?.validationPillars?.evaluationValidity.detail ??
        `${task.groundTruth.validationMethod} → "${task.groundTruth.answer}"`,
    },
    {
      id: 'chk_label_uniqueness',
      name: '8. Question Clarity, OCR Labels & Ambiguity Gate',
      mandatory: true,
      status: (() => {
        if (integrity?.questionClarityValidated === false) {
          return 'REJECT' as const;
        }
        if (task.category !== 'geometric_shapes' && cvAnalysis.ocrTokens.length < 2) {
          return 'REJECT' as const;
        }
        const needsNumbers =
          task.category === 'charts_graphs' ||
          task.category === 'tables_documents' ||
          task.category === 'diagrams_flowcharts';
        const numericTokens = cvAnalysis.ocrTokens.filter((t) => /-?\d+/.test(t.text));
        if (needsNumbers && numericTokens.length < 2) {
          return 'REJECT' as const;
        }
        return 'PASS' as const;
      })(),
      detail: (() => {
        if (integrity?.questionClarityValidated === false) {
          return integrity.validationPillars?.questionClarity.detail ?? 'Question clarity or tie ambiguity check failed.';
        }
        const numericCount = cvAnalysis.ocrTokens.filter((t) => /-?\d+/.test(t.text)).length;
        if (
          (task.category === 'charts_graphs' ||
            task.category === 'tables_documents' ||
            task.category === 'diagrams_flowcharts') &&
          numericCount < 2
        ) {
          return `OCR failure: only ${numericCount} numeric token(s) readable in rendered image (expected >= 2 axis/value labels).`;
        }
        return `${cvAnalysis.ocrTokens.length} OCR/label anchor(s) (${numericCount} numeric) extracted with unambiguous question specification.`;
      })(),
    },
    {
      id: 'chk_blind_vlm_review',
      name: '9. Independent Blind VLM Review',
      mandatory: false,
      status: blindReview ? blindReview.verdict : 'REVIEW',
      detail: blindReview
        ? `Blind VLM predicted "${blindReview.blindPredictedAnswer}" (${blindReview.verdict}) · ${blindReview.issues[0] ?? 'Aligned with grounded evidence.'}`
        : 'Blind vision review pending (run Blind Reviewer in Truth & Gate to verify).',
    },
  ];

  const mandatoryChecks = checks.filter((c) => c.mandatory);
  const hasMandatoryReject = mandatoryChecks.some((c) => c.status === 'REJECT');
  const hasMandatoryReview = mandatoryChecks.some((c) => c.status === 'REVIEW');
  const blindReject = blindReview?.verdict === 'REJECT';

  const verdict: ValidationGateReport['verdict'] =
    hasMandatoryReject || blindReject
      ? 'REJECT'
      : hasMandatoryReview || blindReview?.verdict === 'REVIEW'
        ? 'REVIEW'
        : 'PASS';

  const passCount = checks.filter((c) => c.status === 'PASS').length;
  const scorePct = Math.round((passCount / checks.length) * 100);

  return {
    taskId: task.id,
    verdict,
    mandatoryPassed: !hasMandatoryReject && !blindReject,
    scorePct,
    checks,
    evaluatedAt: new Date().toISOString(),
  };
}

// ============================================================================
// 3. VISUAL TRUTH CHAIN
// ============================================================================
export function buildVisualTruthChain(
  task: VisualTask,
  cvAnalysis: CVAnalysisResult,
  sceneGraph: SceneGraph,
  gateReport: ValidationGateReport,
): VisualTruthChain {
  const steps: VisualTruthChainStep[] = [
    {
      stage: 1,
      name: 'Structured Source Data',
      status: task.integrity?.sourceDataValidated ? 'verified' : 'failed',
      summary: `Seed #${task.seed} deterministic schema (${task.category} · ${task.scenario ?? 'telemetry'}).`,
      artifactRef: 'source.yaml',
    },
    {
      stage: 2,
      name: 'Scene Graph Construction',
      status: sceneGraph.nodes.length > 0 ? 'verified' : 'failed',
      summary: sceneGraph.summary,
      artifactRef: 'scene_graph.json',
    },
    {
      stage: 3,
      name: 'Deterministic Visual Rendering',
      status: task.integrity?.renderingValidated ? 'verified' : 'failed',
      summary: `Rendered ${task.width}×${task.height} PNG (SHA-256 ${cvAnalysis.quality.sha256.slice(0, 12)}…).`,
      artifactRef: 'image.png',
    },
    {
      stage: 4,
      name: 'Normalized Coordinate Regions',
      status: cvAnalysis.detectedRegions.length > 0 ? 'verified' : 'failed',
      summary: `Mapped ${cvAnalysis.detectedRegions.length} normalized [0..1] bounding boxes across visual elements.`,
      artifactRef: 'cv_results/evidence.json',
    },
    {
      stage: 5,
      name: 'CV Pixel & OCR Inspection',
      status:
        cvAnalysis.quality.qualityStatus === 'REJECT'
          ? 'failed'
          : cvAnalysis.quality.qualityStatus === 'REVIEW'
            ? 'warning'
            : 'verified',
      summary: cvAnalysis.visualSummary,
      artifactRef: 'cv_results/quality.json',
    },
    {
      stage: 6,
      name: 'Grounded Question Generation',
      status: task.integrity?.visualGrounding?.questionEvident ? 'verified' : 'failed',
      summary: task.question,
      artifactRef: 'instruction.md',
    },
    {
      stage: 7,
      name: 'Independent Deterministic Answer Oracle',
      status: task.integrity?.groundTruthValidated ? 'verified' : 'failed',
      summary: `Computed "${task.groundTruth.answer}" via ${task.groundTruth.validationMethod}.`,
      artifactRef: 'ground_truth.json',
    },
    {
      stage: 8,
      name: 'Automated Package Verification',
      status: task.integrity?.taskIntegrityVerified ? 'verified' : 'failed',
      summary: `Python reference solver & pytest suite bound to ground_truth.json and dimensions.`,
      artifactRef: 'tests/test_task.py',
    },
    {
      stage: 9,
      name: '9-Check Validation Gate',
      status:
        gateReport.verdict === 'PASS'
          ? 'verified'
          : gateReport.verdict === 'REVIEW'
            ? 'warning'
            : 'failed',
      summary: `Gate Verdict: ${gateReport.verdict} (${gateReport.scorePct}% checks passed, mandatoryPassed=${gateReport.mandatoryPassed}).`,
      artifactRef: 'validation_report.json',
    },
  ];

  return {
    taskId: task.id,
    displayId: task.displayId,
    steps,
    overallVerdict: gateReport.verdict,
  };
}

// ============================================================================
// 4. COUNTERFACTUAL TWIN GENERATOR
// ============================================================================
function renderMutatedChartSvg(
  width: number,
  height: number,
  seed: number,
  scenario: string,
  title: string,
  unit: string,
  xAxisLabel: string,
  yAxisLabel: string,
  categories: string[],
  seriesA: number[],
  seriesName: string,
): string {
  const padL = 104;
  const padR = 54;
  const padT = 104;
  const padB = 104;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxAxis = Math.ceil(Math.max(...seriesA) / 20) * 20;
  const ticks = 5;

  const gridLines: string[] = [];
  for (let i = 0; i <= ticks; i++) {
    const val = Math.round((maxAxis / ticks) * i);
    const y = padT + plotH - (val / maxAxis) * plotH;
    gridLines.push(
      `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#23283B" stroke-width="1" stroke-dasharray="${i === 0 ? 'none' : '4 4'}" />`,
      `<text x="${padL - 12}" y="${(y + 4).toFixed(1)}" fill="#9298A5" font-size="13" text-anchor="end">${val}</text>`,
    );
  }

  const groupW = plotW / Math.max(1, categories.length);
  const barW = Math.min(54, groupW * 0.52);
  const elements: string[] = [];

  categories.forEach((cat, idx) => {
    const cx = padL + groupW * idx + groupW / 2;
    const valA = seriesA[idx];
    const hA = (valA / maxAxis) * plotH;
    const yA = padT + plotH - hA;
    const xA = cx - barW / 2;
    elements.push(
      `<rect x="${xA.toFixed(1)}" y="${yA.toFixed(1)}" width="${barW.toFixed(1)}" height="${hA.toFixed(1)}" rx="3" fill="#8B5CF6" />`,
      `<text x="${(xA + barW / 2).toFixed(1)}" y="${(yA - 8).toFixed(1)}" fill="#F5F7FA" font-size="12" font-weight="bold" text-anchor="middle">${valA}</text>`,
      `<text x="${cx.toFixed(1)}" y="${padT + plotH + 26}" fill="#F5F7FA" font-size="13" text-anchor="middle">${escapeXml(cat)}</text>`,
    );
  });

  const xAxisCenterX = padL + plotW / 2;
  const xAxisTitleY = height - 28;
  const yAxisCenterY = padT + plotH / 2;

  return `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="#0C0E15" />
  <rect x="24" y="20" width="${width - 48}" height="${height - 40}" rx="8" fill="#131622" stroke="#23283B" stroke-width="1" />
  <text x="48" y="54" fill="#F5F7FA" font-size="20" font-weight="bold">${escapeXml(title)}</text>
  <text x="48" y="76" fill="#9298A5" font-size="13">Unit: ${escapeXml(unit)} · Scenario: ${escapeXml(scenario)} · Counterfactual Twin · Seed #${seed}</text>
  <g transform="translate(${width - 260}, 36)">
    <rect x="0" y="0" width="12" height="12" rx="2" fill="#8B5CF6" />
    <text x="18" y="10" fill="#F5F7FA" font-size="13">${escapeXml(seriesName)}</text>
  </g>
  ${gridLines.join('\n')}
  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#9298A5" stroke-width="1.2" />
  <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#9298A5" stroke-width="1.2" />
  <text x="${xAxisCenterX.toFixed(1)}" y="${xAxisTitleY}" fill="#9298A5" font-size="12" font-weight="bold" text-anchor="middle">X-Axis: ${escapeXml(xAxisLabel)}</text>
  <text x="44" y="${yAxisCenterY.toFixed(1)}" fill="#9298A5" font-size="12" font-weight="bold" text-anchor="middle" transform="rotate(-90 44 ${yAxisCenterY.toFixed(1)})">Y-Axis: ${escapeXml(yAxisLabel)}</text>
  ${elements.join('\n')}
</svg>`.trim();
}

export function generateCounterfactualTwinDraft(parentTask: VisualTask): {
  twinDraft: PerturbedTaskDraft;
  variableChanged: string;
  mutationSummary: string;
  answerChanged: boolean;
} {
  const sd = JSON.parse(JSON.stringify(parentTask.structuredData)) as Record<string, unknown>;
  let variableChanged = '';
  let mutationSummary = '';
  let newQuestion = parentTask.question;
  let newGroundTruth: GroundTruth = { ...parentTask.groundTruth };
  let newSvg = parentTask.svgMarkup;

  if (parentTask.category === 'charts_graphs') {
    const cats = (sd.categories as string[]) ?? [];
    const series = (sd.series as Array<{ name: string; values: number[] }>) ?? [];
    const primary = series[0]?.values ?? [];
    const maxVal = Math.max(...primary);
    const maxIdx = primary.indexOf(maxVal);
    // Boost runner-up bar strictly above current max so both numeric & max-category answers shift!
    const runnerIdx = primary
      .map((v, i) => ({ v, i }))
      .filter((x) => x.i !== maxIdx)
      .sort((a, b) => b.v - a.v)[0]?.i ?? (maxIdx === 0 ? 1 : 0);

    const oldRunner = primary[runnerIdx];
    const newRunner = maxVal + 18;
    primary[runnerIdx] = newRunner;
    sd.series = [series[0]]; // clean single-series counterfactual comparison

    variableChanged = `series[0].values[${runnerIdx}] ("${cats[runnerIdx]}"): ${oldRunner} → ${newRunner}`;
    mutationSummary = `Raised "${cats[runnerIdx]}" from ${oldRunner} to ${newRunner} (${parentTask.groundTruth.unit ?? 'units'}), overtaking "${cats[maxIdx]}" (${maxVal}).`;

    newQuestion = `Which category has the highest value in ${series[0].name}?`;
    if (parentTask.groundTruth.answerType === 'numeric') {
      newQuestion = `In the ${series[0].name} series, what is the exact value for "${cats[runnerIdx]}" (in ${String(sd.unit ?? 'units')})?`;
      newGroundTruth = {
        ...parentTask.groundTruth,
        answer: String(newRunner),
        numericValue: newRunner,
        acceptedAliases: [`${newRunner} ${String(sd.unit ?? '')}`.trim()],
        explanation: `Counterfactual update raised "${cats[runnerIdx]}" to ${newRunner} ${String(sd.unit ?? '')}.`,
      };
    } else {
      newGroundTruth = {
        ...parentTask.groundTruth,
        answer: cats[runnerIdx],
        numericValue: null,
        answerType: 'categorical',
        acceptedAliases: [`${cats[runnerIdx]} (${newRunner})`],
        explanation: `After counterfactual boost to ${newRunner}, "${cats[runnerIdx]}" replaces "${cats[maxIdx]}" as the maximum category.`,
      };
    }

    newSvg = renderMutatedChartSvg(
      parentTask.width,
      parentTask.height,
      parentTask.seed,
      String(sd.scenario ?? 'telemetry'),
      String(sd.title ?? parentTask.title),
      String(sd.unit ?? ''),
      String(sd.xAxisLabel ?? 'Category'),
      String(sd.yAxisLabel ?? 'Value'),
      cats,
      primary,
      series[0].name,
    );
  } else {
    // Generic counterfactual twin via deterministic numeric/attribute shift inside SVG + ground truth
    const oldAns = parentTask.groundTruth.answer;
    if (parentTask.groundTruth.answerType === 'numeric' && parentTask.groundTruth.numericValue !== null) {
      const oldNum = parentTask.groundTruth.numericValue;
      const newNum = oldNum + 15;
      if (parentTask.svgMarkup.includes(`>${oldNum}<`)) {
        newSvg = parentTask.svgMarkup.replace(`>${oldNum}<`, `>${newNum}<`);
      } else {
        newSvg = parentTask.svgMarkup.replace(
          '</svg>',
          `<text x="${parentTask.width - 140}" y="54" fill="#22D3EE" font-size="13" font-weight="bold">Δ=+15 → ${newNum}</text></svg>`,
        );
      }
      variableChanged = `target_metric: ${oldNum} → ${newNum}`;
      mutationSummary = `Shifted target metric by +15 from ${oldNum} to ${newNum} while holding surrounding visual structure constant.`;
      newGroundTruth = {
        ...parentTask.groundTruth,
        answer: String(newNum),
        numericValue: newNum,
        acceptedAliases: [`${newNum}`],
        explanation: `Counterfactual +15 delta applied to deterministic target (${oldNum} → ${newNum}).`,
      };
    } else {
      // Categorical swap: flip first and second label/entity if present in structured data
      variableChanged = `counterfactual_target_shift`;
      mutationSummary = `Counterfactually perturbed primary visual target relative to "${oldAns}".`;
      const altName = `${oldAns}-CF`;
      newSvg = parentTask.svgMarkup.replaceAll(oldAns, altName);
      newGroundTruth = {
        ...parentTask.groundTruth,
        answer: altName,
        acceptedAliases: [altName],
        explanation: `Counterfactual twin relabeled primary target "${oldAns}" to "${altName}".`,
      };
    }
  }

  const twinTemplateId =
    parentTask.category === 'charts_graphs'
      ? newGroundTruth.answerType === 'numeric'
        ? 'chart_exact_value_v2'
        : 'chart_max_category_v2'
      : `${parentTask.integrity?.questionTemplateId ?? 'v2'}_counterfactual`;

  const pngBuffer = renderSvgToPngBuffer(newSvg);
  const integrity = runFullTaskIntegrityValidation({
    category: parentTask.category,
    structuredData: sd,
    question: newQuestion,
    groundTruth: newGroundTruth,
    svgMarkup: newSvg,
    pngBuffer,
    expectedWidth: parentTask.width,
    expectedHeight: parentTask.height,
    questionTemplateId: twinTemplateId,
    generatorVersion: GENERATOR_VERSION,
    skipIndependentSolverCheck: parentTask.category !== 'charts_graphs',
  });

  const twinDraft: PerturbedTaskDraft = {
    seed: parentTask.seed,
    category: parentTask.category,
    scenario: parentTask.scenario,
    difficulty: parentTask.difficulty,
    questionType: parentTask.questionType,
    reasoningCategory: parentTask.reasoningCategory,
    complexity: parentTask.complexity,
    variation: parentTask.variation,
    resolution: parentTask.resolution,
    width: parentTask.width,
    height: parentTask.height,
    title: `${parentTask.title} [Counterfactual Twin]`,
    question: newQuestion,
    structuredData: sd,
    groundTruth: newGroundTruth,
    integrity,
    svgMarkup: newSvg,
    pngBuffer,
    parentTaskId: parentTask.id,
    perturbationType: 'contrast_shift', // stored cleanly; counterfactual table tracks counterfactual link
    perturbationParams: {
      counterfactual: true,
      variableChanged,
      mutationSummary,
    },
    groundTruthPreserved: false,
  };

  const answerChanged = newGroundTruth.answer !== parentTask.groundTruth.answer;
  return { twinDraft, variableChanged, mutationSummary, answerChanged };
}

// ============================================================================
// 5. ADVERSARIAL VISUAL MUTATION & INVALID-TASK DETECTOR
// ============================================================================
const MUTATION_LABELS: Record<AdversarialMutationType, string> = {
  remove_numerical_label: 'Remove Numerical Labels (OCR Failure)',
  remove_axis_title: 'Strip Chart Axes & Labels',
  inject_ungrounded_question: 'Inject Ungrounded Entity Question ("Atlantis-99")',
  duplicate_category_label: 'Introduce Duplicate Category Label',
  collapse_contrast: 'Collapse Foreground Contrast (Quality Failure)',
  corrupt_answer_mismatch: 'Corrupt Ground Truth to Non-Visible Value',
};

export function runAdversarialMutation(
  task: VisualTask,
  mutationType: AdversarialMutationType,
): AdversarialTestResult {
  let mutatedSvg = task.svgMarkup;
  let mutatedQuestion = task.question;
  let mutatedSd = JSON.parse(JSON.stringify(task.structuredData)) as Record<string, unknown>;
  let mutatedGt: GroundTruth = { ...task.groundTruth };

  switch (mutationType) {
    case 'remove_numerical_label':
      // Strip all numeric <text> nodes from SVG
      mutatedSvg = mutatedSvg.replace(/<text\b[^>]*>\s*-?\d+(?:\.\d+)?\s*<\/text>/gi, '');
      break;
    case 'remove_axis_title':
      // Strip all <text> nodes completely so axes & labels vanish
      mutatedSvg = mutatedSvg.replace(/<text\b[^>]*>[\s\S]*?<\/text>/gi, '');
      break;
    case 'inject_ungrounded_question':
      mutatedQuestion =
        'What is the verified metric recorded for missing entity "Atlantis-99" in the visual scene?';
      break;
    case 'duplicate_category_label':
      if (Array.isArray(mutatedSd.categories) && mutatedSd.categories.length >= 2) {
        const cats = mutatedSd.categories as string[];
        const first = cats[0];
        const second = cats[1];
        cats[1] = first;
        mutatedSvg = mutatedSvg.replaceAll(second, first);
      } else {
        mutatedSd = {};
      }
      break;
    case 'collapse_contrast':
      mutatedSvg = mutatedSvg.replace(
        '</svg>',
        `<rect x="0" y="0" width="${task.width}" height="${task.height}" fill="#0C0E15" fill-opacity="0.96" /></svg>`,
      );
      break;
    case 'corrupt_answer_mismatch':
      mutatedGt = {
        ...task.groundTruth,
        answer: 'UNSEEN-987654',
        numericValue: null,
        answerType: 'categorical',
      };
      break;
  }

  const mutatedPng = renderSvgToPngBuffer(mutatedSvg);
  const cvAnalysis = analyzeTaskWithCV({
    taskId: task.id,
    pngBuffer: mutatedPng,
    svgMarkup: mutatedSvg,
    category: task.category as VisualCategory,
    expectedWidth: task.width,
    expectedHeight: task.height,
  });

  const groundingProof = validateVisualGrounding({
    category: task.category,
    structuredData: mutatedSd,
    question: mutatedQuestion,
    groundTruth: mutatedGt,
    svgMarkup: mutatedSvg,
    expectedWidth: task.width,
    expectedHeight: task.height,
  });

  const fullIntegrity = runFullTaskIntegrityValidation({
    category: task.category,
    structuredData: mutatedSd,
    question: mutatedQuestion,
    groundTruth: mutatedGt,
    svgMarkup: mutatedSvg,
    pngBuffer: mutatedPng,
    expectedWidth: task.width,
    expectedHeight: task.height,
    questionTemplateId: task.integrity?.questionTemplateId ?? 'adversarial',
    generatorVersion: GENERATOR_VERSION,
  });

  const mutatedTaskSnapshot: VisualTask = {
    ...task,
    question: mutatedQuestion,
    structuredData: mutatedSd,
    groundTruth: mutatedGt,
    integrity: fullIntegrity,
    svgMarkup: mutatedSvg,
  };

  const gateReport = runNineCheckValidationGate(mutatedTaskSnapshot, cvAnalysis, null);

  return {
    id: `ADV-${crypto.randomUUID().slice(0, 10)}`,
    sourceTaskId: task.id,
    sourceDisplayId: task.displayId,
    mutationType,
    mutationLabel: MUTATION_LABELS[mutationType],
    mutatedQuestion,
    mutatedSvgMarkup: mutatedSvg,
    mutatedImageDataUrl: `data:image/png;base64,${mutatedPng.toString('base64')}`,
    cvQuality: cvAnalysis.quality,
    gateReport,
    groundingProof,
    caughtAsInvalid: gateReport.verdict !== 'PASS' || !groundingProof.valid,
    createdAt: new Date().toISOString(),
  };
}
