import { Resvg } from '@resvg/resvg-js';
import fs from 'node:fs';
import type {
  DatasetVariation,
  DifficultyLevel,
  GroundTruth,
  ImageResolution,
  QuestionType,
  ReasoningCategory,
  ScenarioTheme,
  TaskConfig,
  TaskIntegrity,
  VisualCategory,
  VisualComplexity,
} from '../src/types/benchmark.ts';
import { GENERATOR_VERSION, runFullTaskIntegrityValidation } from './integrity.ts';

const FONT_REGULAR = '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf';
const FONT_BOLD = '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf';

function getFontFiles(): string[] {
  const files: string[] = [];
  if (fs.existsSync(FONT_REGULAR)) files.push(FONT_REGULAR);
  if (fs.existsSync(FONT_BOLD)) files.push(FONT_BOLD);
  return files;
}

export function renderSvgToPngBuffer(
  svgMarkup: string,
  fitTo?: { mode: 'width'; value: number } | { mode: 'original' },
): Buffer {
  const fontFiles = getFontFiles();
  const resvg = new Resvg(svgMarkup, {
    font: {
      fontFiles,
      loadSystemFonts: fontFiles.length === 0,
      defaultFontFamily: 'Noto Sans',
    },
    fitTo: fitTo ?? { mode: 'original' },
  });
  const rendered = resvg.render();
  return Buffer.from(rendered.asPng());
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick<T>(rng: () => number, arr: T[]): T {
  return arr[Math.floor(rng() * arr.length)];
}

function randInt(rng: () => number, min: number, max: number): number {
  return Math.floor(rng() * (max - min + 1)) + min;
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function parseResolution(res: ImageResolution): { width: number; height: number } {
  const [w, h] = res.split('x').map(Number);
  return { width: w || 1024, height: h || 768 };
}

export interface GeneratedTaskPayload {
  seed: number;
  category: VisualCategory;
  scenario?: ScenarioTheme;
  difficulty: DifficultyLevel;
  questionType: QuestionType;
  reasoningCategory: ReasoningCategory;
  complexity: VisualComplexity;
  variation: DatasetVariation;
  resolution: ImageResolution;
  width: number;
  height: number;
  title: string;
  question: string;
  structuredData: Record<string, unknown>;
  groundTruth: GroundTruth;
  integrity: TaskIntegrity;
  svgMarkup: string;
  pngBuffer: Buffer;
}

const PALETTE = {
  bg: '#0C0E15',
  panel: '#131622',
  grid: '#23283B',
  gridSubtle: '#1A1E2E',
  text: '#F5F7FA',
  muted: '#9298A5',
  violet: '#8B5CF6',
  cyan: '#22D3EE',
  indigo: '#6366F1',
  emerald: '#10B981',
  amber: '#F59E0B',
  rose: '#F43F5E',
};

function renderNoiseAndGridOverlay(
  rng: () => number,
  width: number,
  height: number,
  variation: DatasetVariation,
  complexity: VisualComplexity,
): string {
  const layers: string[] = [];
  if (variation === 'noisy_grid' || complexity === 'high') {
    const step = variation === 'noisy_grid' ? 28 : 48;
    for (let x = 0; x <= width; x += step) {
      layers.push(
        `<line x1="${x}" y1="0" x2="${x}" y2="${height}" stroke="#2A314A" stroke-width="0.6" opacity="0.45" />`,
      );
    }
    for (let y = 0; y <= height; y += step) {
      layers.push(
        `<line x1="0" y1="${y}" x2="${width}" y2="${y}" stroke="#2A314A" stroke-width="0.6" opacity="0.45" />`,
      );
    }
  }
  if (variation === 'noisy_grid') {
    const dotCount = complexity === 'high' ? 85 : 40;
    for (let i = 0; i < dotCount; i++) {
      const cx = randInt(rng, 40, width - 40);
      const cy = randInt(rng, 40, height - 40);
      const r = randInt(rng, 1, 3);
      layers.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="#64748B" opacity="0.25" />`);
    }
  }
  return layers.join('\n');
}

interface QCandidate {
  templateId: string;
  q: string;
  a: string;
  num: number | null;
  answerType: GroundTruth['answerType'];
  tolerancePct: number;
  aliases: string[];
  explanation: string;
  rc: ReasoningCategory;
  requiresDataLabels?: boolean;
}

// ============================================================================
// 1. CHARTS & GRAPHS GENERATOR
// ============================================================================
function generateChartTask(
  seed: number,
  config: TaskConfig,
  questionIndexOffset = 0,
): Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & { questionTemplateId: string } {
  const rng = mulberry32(seed);
  const { width, height } = parseResolution(config.resolution);

  const scenario: ScenarioTheme = config.scenario ?? 'telemetry';

  const domainsByScenario: Record<
    ScenarioTheme,
    Array<{
      title: string;
      unit: string;
      xAxisLabel: string;
      yAxisLabel: string;
      labels: string[];
      seriesNames: string[];
    }>
  > = {
    telemetry: [
      {
        title: 'Quarterly Compute Node Throughput',
        unit: 'TFLOPS',
        xAxisLabel: 'Compute Cluster',
        yAxisLabel: 'Throughput (TFLOPS)',
        labels: [
          'Alpha-01',
          'Beta-02',
          'Gamma-03',
          'Delta-04',
          'Epsilon-05',
          'Zeta-06',
          'Eta-07',
          'Theta-08',
        ],
        seriesNames: ['Baseline Cluster', 'Optimized Mesh'],
      },
      {
        title: 'Multimodal Inference Latency Distribution',
        unit: 'ms',
        xAxisLabel: 'Inference Node',
        yAxisLabel: 'Latency (ms)',
        labels: ['Node A', 'Node B', 'Node C', 'Node D', 'Node E', 'Node F', 'Node G', 'Node H'],
        seriesNames: ['Cold Cache', 'Warm Pipeline'],
      },
      {
        title: 'Sensor Array Signal Yield by Sector',
        unit: 'kW',
        xAxisLabel: 'Sector Array',
        yAxisLabel: 'Signal Yield (kW)',
        labels: ['North', 'South', 'East', 'West', 'Core-1', 'Core-2', 'Relay-X', 'Relay-Y'],
        seriesNames: ['Primary Array', 'Aux Array'],
      },
    ],
    tourism: [
      {
        title: 'International Tourist Arrivals by Country',
        unit: 'M',
        xAxisLabel: 'Country',
        yAxisLabel: 'Annual Tourists (M)',
        labels: ['France', 'Spain', 'Japan', 'Italy', 'Thailand', 'Brazil', 'Canada', 'Egypt'],
        seriesNames: ['Annual Tourists', 'Prior Year'],
      },
      {
        title: 'Peak-Season Visitor Volume by Destination',
        unit: 'M',
        xAxisLabel: 'Destination Country',
        yAxisLabel: 'Visitors (Millions)',
        labels: ['Japan', 'Greece', 'Mexico', 'Turkey', 'Portugal', 'Austria', 'Morocco', 'Peru'],
        seriesNames: ['Air Arrivals', 'Land Arrivals'],
      },
    ],
    finance: [
      {
        title: 'Quarterly Portfolio Allocation & Net Return',
        unit: '$M',
        xAxisLabel: 'Asset Class',
        yAxisLabel: 'Valuation ($M)',
        labels: ['Equities', 'Treasury', 'Tech-ETF', 'REITs', 'Energy', 'Credit', 'FX-Desk', 'Gold'],
        seriesNames: ['Q4 Valuation', 'Q3 Valuation'],
      },
      {
        title: 'Enterprise Operating Revenue by Division',
        unit: '$M',
        xAxisLabel: 'Business Division',
        yAxisLabel: 'Revenue ($M)',
        labels: ['Cloud-Ops', 'Payments', 'Advisory', 'Lending', 'Custody', 'Retail', 'Markets', 'Risk'],
        seriesNames: ['Net Revenue', 'Target Budget'],
      },
    ],
    warehouse: [
      {
        title: 'Distribution Center Stock Volume by Storage Zone',
        unit: 'units',
        xAxisLabel: 'Warehouse Zone',
        yAxisLabel: 'Inventory Stock (Units)',
        labels: ['Aisle-A1', 'Aisle-B2', 'Cold-Bay', 'Pallet-E5', 'Dock-F6', 'Rack-G7', 'Zone-H8', 'Bulk-J9'],
        seriesNames: ['On-Hand Units', 'Reserved Units'],
      },
    ],
    blueprint: [
      {
        title: 'Architectural Floorplan Area by Structural Zone',
        unit: 'm²',
        xAxisLabel: 'Blueprint Zone',
        yAxisLabel: 'Floor Area (m²)',
        labels: ['Atrium', 'Lab-Wing', 'Server-Rm', 'Gallery', 'Workshop', 'Utility', 'Terrace', 'Lobby'],
        seriesNames: ['Usable Area', 'Gross Footprint'],
      },
    ],
    math_clevr: [
      {
        title: 'Discrete Function Magnitude Across Domain Inputs',
        unit: 'pts',
        xAxisLabel: 'Domain Input (x)',
        yAxisLabel: 'Function Value f(x)',
        labels: ['x=1', 'x=2', 'x=3', 'x=4', 'x=5', 'x=6', 'x=7', 'x=8'],
        seriesNames: ['f(x) Primary', 'g(x) Reference'],
      },
    ],
  };

  const domain = pick(rng, domainsByScenario[scenario] ?? domainsByScenario.telemetry);
  const barCount =
    config.difficulty === 'easy'
      ? 4
      : config.difficulty === 'medium'
        ? 5
        : config.difficulty === 'hard'
          ? 6
          : 7;

  const isMultiSeries =
    config.difficulty === 'hard' || config.difficulty === 'expert' || config.complexity === 'high';
  const chartMode: 'bar' | 'line' =
    config.difficulty === 'expert' || (config.difficulty === 'hard' && rng() > 0.45)
      ? 'line'
      : 'bar';

  const categories = domain.labels.slice(0, barCount);
  const minVal = config.difficulty === 'easy' ? 20 : 14;
  const maxVal = config.difficulty === 'easy' ? 100 : 140;

  const used = new Set<number>();
  const rawSeriesA = categories.map(() => {
    let v = randInt(rng, minVal, maxVal);
    while (used.has(v)) v += 2;
    used.add(v);
    return v;
  });

  // Shape seriesA deterministically from seed alone (never questionIndexOffset) so trend tasks cover increasing/decreasing/mixed
  let seriesA: number[];
  const trendRegime = Math.abs(seed) % 4;
  if (trendRegime === 1) {
    seriesA = [...rawSeriesA].sort((a, b) => a - b);
  } else if (trendRegime === 2) {
    seriesA = [...rawSeriesA].sort((a, b) => b - a);
  } else {
    seriesA = [...rawSeriesA];
    const isInc = seriesA.every((v, i) => i === 0 || seriesA[i - 1] < v);
    const isDec = seriesA.every((v, i) => i === 0 || seriesA[i - 1] > v);
    if ((isInc || isDec) && seriesA.length >= 3) {
      const tmp = seriesA[0];
      seriesA[0] = seriesA[1];
      seriesA[1] = tmp;
    }
  }

  let seriesB = isMultiSeries ? categories.map(() => randInt(rng, minVal, maxVal)) : null;
  if (seriesB) {
    // Ensure a unique maximum margin (seriesB[i] - seriesA[i]) to eliminate tie ambiguity
    for (let guard = 0; guard < 12; guard++) {
      const margins = seriesB.map((b, i) => b - seriesA[i]);
      const maxM = Math.max(...margins);
      const maxIndices = margins
        .map((m, i) => (m === maxM ? i : -1))
        .filter((i) => i >= 0);
      if (maxIndices.length <= 1) break;
      seriesB[maxIndices[0]] += 5;
    }
  }

  const structuredData = {
    scenario,
    chartType: chartMode,
    title: domain.title,
    unit: domain.unit,
    xAxisLabel: domain.xAxisLabel,
    yAxisLabel: domain.yAxisLabel,
    categories,
    series: seriesB
      ? [
          { name: domain.seriesNames[0], values: seriesA },
          { name: domain.seriesNames[1], values: seriesB },
        ]
      : [{ name: domain.seriesNames[0], values: seriesA }],
  };

  const maxIdx = seriesA.indexOf(Math.max(...seriesA));
  const minIdx = seriesA.indexOf(Math.min(...seriesA));
  const pickIdxA = randInt(rng, 0, categories.length - 1);
  let pickIdxB = randInt(rng, 0, categories.length - 1);
  if (pickIdxB === pickIdxA) pickIdxB = (pickIdxA + 1) % categories.length;

  const diffVal = Math.abs(seriesA[pickIdxA] - seriesA[pickIdxB]);
  const totalSum = seriesA.reduce((acc, v) => acc + v, 0);
  const strictlyInc = seriesA.every((v, i) => i === 0 || seriesA[i - 1] < v);
  const strictlyDec = seriesA.every((v, i) => i === 0 || seriesA[i - 1] > v);
  const trendLabel = strictlyInc ? 'increasing' : strictlyDec ? 'decreasing' : 'mixed';
  const rankedCategories = categories
    .map((cat, idx) => ({ cat, val: seriesA[idx] }))
    .sort((a, b) => b.val - a.val || a.cat.localeCompare(b.cat))
    .map((item) => item.cat);

  const candidates: QCandidate[] = [];

  if (config.questionType === 'numerical_reading' || config.questionType === 'auto') {
    candidates.push({
      templateId: 'chart_exact_value_v2',
      q: `In the ${domain.seriesNames[0]} series, what is the exact value for "${categories[pickIdxA]}" (in ${domain.unit})?`,
      a: `${seriesA[pickIdxA]}`,
      num: seriesA[pickIdxA],
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${seriesA[pickIdxA]} ${domain.unit}`],
      explanation: `Reading directly from the structured source data for ${domain.seriesNames[0]} at category "${categories[pickIdxA]}" yields ${seriesA[pickIdxA]} ${domain.unit}.`,
      rc: 'Numerical reading',
      requiresDataLabels: true,
    });
  }

  if (config.questionType === 'comparison' || config.questionType === 'auto') {
    candidates.push({
      templateId: 'chart_max_category_v2',
      q: `Which category has the highest value in ${domain.seriesNames[0]}?`,
      a: categories[maxIdx],
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`${categories[maxIdx]} (${seriesA[maxIdx]})`, `${categories[maxIdx]} ${seriesA[maxIdx]}`],
      explanation: `Across ${domain.seriesNames[0]} values [${seriesA.join(', ')}], "${categories[maxIdx]}" is the maximum at ${seriesA[maxIdx]} ${domain.unit}.`,
      rc: 'Chart interpretation',
    });
    candidates.push({
      templateId: 'chart_pair_difference_v2',
      q: `What is the absolute difference between "${categories[pickIdxA]}" and "${categories[pickIdxB]}" in ${domain.seriesNames[0]} (in ${domain.unit})?`,
      a: `${diffVal}`,
      num: diffVal,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${diffVal} ${domain.unit}`],
      explanation: `|${seriesA[pickIdxA]} - ${seriesA[pickIdxB]}| = ${diffVal} ${domain.unit}.`,
      rc: 'Visual comparison',
      requiresDataLabels: true,
    });
    candidates.push({
      templateId: 'chart_trend_direction_v2',
      q: `What is the overall trend from left to right in ${domain.seriesNames[0]} (increasing, decreasing, or mixed)?`,
      a: trendLabel,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [
        trendLabel === 'increasing'
          ? 'strictly increasing'
          : trendLabel === 'decreasing'
            ? 'strictly decreasing'
            : 'fluctuating',
      ],
      explanation: `Inspecting ${domain.seriesNames[0]} values across ordered categories [${seriesA.join(', ')}] shows a ${trendLabel} pattern.`,
      rc: 'Chart interpretation',
      requiresDataLabels: true,
    });
    if (categories.length <= 6) {
      candidates.push({
        templateId: 'chart_rank_order_v2',
        q: `Rank the ${categories.length} categories in ${domain.seriesNames[0]} from highest to lowest value (comma-separated).`,
        a: rankedCategories.join(', '),
        num: null,
        answerType: 'categorical',
        tolerancePct: 0,
        aliases: [rankedCategories.join(' > ')],
        explanation: `Sorting ${domain.seriesNames[0]} values descending yields: ${rankedCategories.map((c) => `${c} (${seriesA[categories.indexOf(c)]})`).join(', ')}.`,
        rc: 'Visual comparison',
        requiresDataLabels: true,
      });
    }
  }

  if (seriesB && (config.difficulty === 'hard' || config.difficulty === 'expert')) {
    const gapIdx = seriesB
      .map((b, i) => ({ i, gap: b - seriesA[i] }))
      .sort((x, y) => y.gap - x.gap)[0];
    candidates.push({
      templateId: 'chart_series_margin_v2',
      q: `For which category does "${domain.seriesNames[1]}" exceed "${domain.seriesNames[0]}" by the largest margin?`,
      a: categories[gapIdx.i],
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`${categories[gapIdx.i]}`],
      explanation: `Comparing series pairs, at "${categories[gapIdx.i]}" ${domain.seriesNames[1]} is ${seriesB[gapIdx.i]} vs ${seriesA[gapIdx.i]} (margin ${gapIdx.gap}).`,
      rc: 'Chart interpretation',
      requiresDataLabels: true,
    });
  } else {
    candidates.push({
      templateId: 'chart_min_category_v2',
      q: `Which category has the lowest value in ${domain.seriesNames[0]}?`,
      a: categories[minIdx],
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`${categories[minIdx]} (${seriesA[minIdx]})`],
      explanation: `The minimum value in ${domain.seriesNames[0]} is ${seriesA[minIdx]} ${domain.unit} at "${categories[minIdx]}".`,
      rc: 'Chart interpretation',
    });
  }

  if (config.difficulty === 'expert' || config.questionType === 'numerical_reading') {
    candidates.push({
      templateId: 'chart_series_sum_v2',
      q: `What is the total sum of all values in the ${domain.seriesNames[0]} series (in ${domain.unit})?`,
      a: `${totalSum}`,
      num: totalSum,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${totalSum} ${domain.unit}`],
      explanation: `Summing all ${categories.length} entries (${seriesA.join(' + ')}) equals ${totalSum} ${domain.unit}.`,
      rc: 'Numerical reading',
      requiresDataLabels: true,
    });
  }

  const chosen = candidates[questionIndexOffset % candidates.length];

  const padL = 104;
  const padR = 54;
  const padT = 104;
  const padB = config.variation === 'dense_labels' ? 124 : 104;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxAxis = Math.ceil(Math.max(...seriesA, ...(seriesB ?? [0])) / 20) * 20;
  const ticks = 5;

  const gridLines: string[] = [];
  for (let i = 0; i <= ticks; i++) {
    const val = Math.round((maxAxis / ticks) * i);
    const y = padT + plotH - (val / maxAxis) * plotH;
    gridLines.push(
      `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="${PALETTE.grid}" stroke-width="1" stroke-dasharray="${i === 0 ? 'none' : '4 4'}" />`,
      `<text x="${padL - 12}" y="${(y + 4).toFixed(1)}" fill="${PALETTE.muted}" font-size="13" text-anchor="end">${val}</text>`,
    );
  }

  // Ensure exact numerical readability whenever the question asks for exact numbers
  const showExactDataLabels =
    Boolean(chosen.requiresDataLabels) ||
    config.difficulty === 'easy' ||
    config.variation === 'dense_labels';
  const elements: string[] = [];

  if (chartMode === 'bar') {
    const groupW = plotW / categories.length;
    const barW = seriesB ? Math.min(34, groupW * 0.32) : Math.min(54, groupW * 0.52);

    categories.forEach((cat, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const valA = seriesA[idx];
      const hA = (valA / maxAxis) * plotH;
      const yA = padT + plotH - hA;
      const xA = seriesB ? cx - barW - 3 : cx - barW / 2;

      elements.push(
        `<rect x="${xA.toFixed(1)}" y="${yA.toFixed(1)}" width="${barW.toFixed(1)}" height="${hA.toFixed(1)}" rx="3" fill="${PALETTE.violet}" />`,
      );
      if (showExactDataLabels) {
        elements.push(
          `<text x="${(xA + barW / 2).toFixed(1)}" y="${(yA - 8).toFixed(1)}" fill="${PALETTE.text}" font-size="12" font-weight="bold" text-anchor="middle">${valA}</text>`,
        );
      }

      if (seriesB) {
        const valB = seriesB[idx];
        const hB = (valB / maxAxis) * plotH;
        const yB = padT + plotH - hB;
        const xB = cx + 3;
        elements.push(
          `<rect x="${xB.toFixed(1)}" y="${yB.toFixed(1)}" width="${barW.toFixed(1)}" height="${hB.toFixed(1)}" rx="3" fill="${PALETTE.cyan}" />`,
        );
        if (showExactDataLabels) {
          elements.push(
            `<text x="${(xB + barW / 2).toFixed(1)}" y="${(yB - 8).toFixed(1)}" fill="${PALETTE.cyan}" font-size="12" font-weight="bold" text-anchor="middle">${valB}</text>`,
          );
        }
      }

      const labelRotate =
        config.variation === 'dense_labels'
          ? ` transform="rotate(-22 ${cx.toFixed(1)} ${padT + plotH + 24})"`
          : '';
      elements.push(
        `<text x="${cx.toFixed(1)}" y="${padT + plotH + 26}" fill="${PALETTE.text}" font-size="13" text-anchor="middle"${labelRotate}>${escapeXml(cat)}</text>`,
      );
    });
  } else {
    const stepX = plotW / Math.max(1, categories.length - 1);
    const ptsA = seriesA.map((val, idx) => ({
      x: padL + idx * stepX,
      y: padT + plotH - (val / maxAxis) * plotH,
      val,
    }));
    elements.push(
      `<polyline fill="none" stroke="${PALETTE.violet}" stroke-width="3" points="${ptsA.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}" />`,
    );
    ptsA.forEach((p, idx) => {
      elements.push(
        `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5" fill="${PALETTE.violet}" stroke="${PALETTE.bg}" stroke-width="2" />`,
      );
      if (showExactDataLabels) {
        elements.push(
          `<text x="${p.x.toFixed(1)}" y="${(p.y - 12).toFixed(1)}" fill="${PALETTE.text}" font-size="12" font-weight="bold" text-anchor="middle">${p.val}</text>`,
        );
      }
      elements.push(
        `<text x="${p.x.toFixed(1)}" y="${padT + plotH + 26}" fill="${PALETTE.text}" font-size="13" text-anchor="middle">${escapeXml(categories[idx])}</text>`,
      );
    });

    if (seriesB) {
      const ptsB = seriesB.map((val, idx) => ({
        x: padL + idx * stepX,
        y: padT + plotH - (val / maxAxis) * plotH,
        val,
      }));
      elements.push(
        `<polyline fill="none" stroke="${PALETTE.cyan}" stroke-width="3" stroke-dasharray="6 4" points="${ptsB.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}" />`,
      );
      ptsB.forEach((p) => {
        elements.push(
          `<rect x="${(p.x - 4.5).toFixed(1)}" y="${(p.y - 4.5).toFixed(1)}" width="9" height="9" fill="${PALETTE.cyan}" stroke="${PALETTE.bg}" stroke-width="1.5" />`,
        );
        if (showExactDataLabels) {
          elements.push(
            `<text x="${p.x.toFixed(1)}" y="${(p.y + 20).toFixed(1)}" fill="${PALETTE.cyan}" font-size="12" font-weight="bold" text-anchor="middle">${p.val}</text>`,
          );
        }
      });
    }
  }

  const legend = `
    <g transform="translate(${width - 330}, 36)">
      <rect x="0" y="0" width="12" height="12" rx="2" fill="${PALETTE.violet}" />
      <text x="18" y="10" fill="${PALETTE.text}" font-size="13">${escapeXml(domain.seriesNames[0])}</text>
      ${
        seriesB
          ? `<rect x="148" y="0" width="12" height="12" rx="2" fill="${PALETTE.cyan}" />
             <text x="166" y="10" fill="${PALETTE.text}" font-size="13">${escapeXml(domain.seriesNames[1])}</text>`
          : ''
      }
    </g>
  `;

  const xAxisCenterX = padL + plotW / 2;
  const xAxisTitleY = height - 28;
  const yAxisCenterY = padT + plotH / 2;

  const svgMarkup = `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="${PALETTE.bg}" />
  ${renderNoiseAndGridOverlay(rng, width, height, config.variation, config.complexity)}
  <rect x="24" y="20" width="${width - 48}" height="${height - 40}" rx="8" fill="${PALETTE.panel}" stroke="${PALETTE.grid}" stroke-width="1" />
  <text x="48" y="54" fill="${PALETTE.text}" font-size="20" font-weight="bold">${escapeXml(domain.title)}</text>
  <text x="48" y="76" fill="${PALETTE.muted}" font-size="13">Unit: ${escapeXml(domain.unit)} · Scenario: ${escapeXml(scenario)} · Resolution: ${width}x${height} · Seed #${seed}</text>
  ${legend}
  ${gridLines.join('\n')}
  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="${PALETTE.muted}" stroke-width="1.2" />
  <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="${PALETTE.muted}" stroke-width="1.2" />
  <text x="${xAxisCenterX.toFixed(1)}" y="${xAxisTitleY}" fill="${PALETTE.muted}" font-size="12" font-weight="bold" text-anchor="middle">X-Axis: ${escapeXml(domain.xAxisLabel)}</text>
  <text x="44" y="${yAxisCenterY.toFixed(1)}" fill="${PALETTE.muted}" font-size="12" font-weight="bold" text-anchor="middle" transform="rotate(-90 44 ${yAxisCenterY.toFixed(1)})">Y-Axis: ${escapeXml(domain.yAxisLabel)}</text>
  ${elements.join('\n')}
</svg>`.trim();

  return {
    seed,
    category: config.category,
    scenario,
    difficulty: config.difficulty,
    questionType: config.questionType,
    reasoningCategory: chosen.rc,
    complexity: config.complexity,
    variation: config.variation,
    resolution: config.resolution,
    width,
    height,
    title: domain.title,
    question: chosen.q,
    structuredData,
    questionTemplateId: chosen.templateId,
    groundTruth: {
      answer: chosen.a,
      numericValue: chosen.num,
      unit: domain.unit,
      answerType: chosen.answerType,
      tolerancePct: chosen.tolerancePct,
      acceptedAliases: chosen.aliases,
      explanation: chosen.explanation,
      validationMethod: 'Deterministic JSON-to-SVG Data Matrix Verification',
      verificationStatus: 'verified',
    },
    svgMarkup,
  };
}

// ============================================================================
// 2. TABLES & DOCUMENTS GENERATOR
// ============================================================================
function generateTableTask(
  seed: number,
  config: TaskConfig,
  questionIndexOffset = 0,
): Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & { questionTemplateId: string } {
  const rng = mulberry32(seed);
  const { width, height } = parseResolution(config.resolution);

  const scenario: ScenarioTheme = config.scenario ?? 'telemetry';

  const tableSpecs: Record<
    ScenarioTheme,
    {
      title: string;
      entityNoun: string;
      col1Label: string;
      col2Label: string;
      col3Label: string;
      col3Unit: string;
      headers: string[];
      entities: string[];
      secondary: string[];
      states: [string, string, string];
    }
  > = {
    telemetry: {
      title: 'Benchmark Telemetry Specification Ledger',
      entityNoun: 'module',
      col1Label: 'Latency (ms)',
      col2Label: 'Accuracy (%)',
      col3Label: 'Throughput (req/s)',
      col3Unit: 'req/s',
      headers: ['Module ID', 'Region', 'Latency (ms)', 'Accuracy (%)', 'Throughput (req/s)', 'State'],
      entities: ['Vision-Core', 'Token-Encoder', 'Spatial-Head', 'Grid-Parser', 'Depth-Map', 'OCR-Bridge', 'Flow-Router'],
      secondary: ['us-west-1', 'eu-central-2', 'ap-east-1', 'us-east-4', 'eu-north-1', 'ap-south-2', 'ca-central-1'],
      states: ['NOMINAL', 'DEGRADED', 'FAILOVER'],
    },
    tourism: {
      title: 'Global Tourism Arrivals & Capacity Ledger',
      entityNoun: 'country',
      col1Label: 'Avg Stay (hrs)',
      col2Label: 'Hotel Occ (%)',
      col3Label: 'Arrivals (k/mo)',
      col3Unit: 'k/mo',
      headers: ['Country', 'Region Hub', 'Avg Stay (hrs)', 'Hotel Occ (%)', 'Arrivals (k/mo)', 'Tier'],
      entities: ['France', 'Japan', 'Spain', 'Italy', 'Thailand', 'Canada', 'Brazil'],
      secondary: ['Paris-CDG', 'Tokyo-HND', 'Madrid-MAD', 'Rome-FCO', 'Bangkok-BKK', 'Toronto-YYZ', 'SaoPaulo-GRU'],
      states: ['PEAK', 'STEADY', 'LOW'],
    },
    finance: {
      title: 'Institutional Portfolio & Settlement Audit Ledger',
      entityNoun: 'instrument',
      col1Label: 'Duration (d)',
      col2Label: 'Yield (%)',
      col3Label: 'Volume ($M)',
      col3Unit: '$M',
      headers: ['Instrument', 'Desk', 'Duration (d)', 'Yield (%)', 'Volume ($M)', 'Rating'],
      entities: ['US-10Y-Note', 'Tech-ETF', 'Euro-Credit', 'Green-Bond', 'FX-Forward', 'REIT-Index', 'Gold-Trust'],
      secondary: ['NY-Rates', 'EQ-Alpha', 'LDN-Credit', 'ESG-Desk', 'FX-Spot', 'RealAsset', 'Commodities'],
      states: ['APPROVED', 'WATCH', 'HALTED'],
    },
    warehouse: {
      title: 'Fulfillment Warehouse SKU & Aisle Stock Sheet',
      entityNoun: 'SKU',
      col1Label: 'Pick Time (s)',
      col2Label: 'Fill Rate (%)',
      col3Label: 'Stock (units)',
      col3Unit: 'units',
      headers: ['SKU Code', 'Aisle Zone', 'Pick Time (s)', 'Fill Rate (%)', 'Stock (units)', 'Status'],
      entities: ['SKU-104A', 'SKU-209B', 'SKU-318C', 'SKU-422D', 'SKU-531E', 'SKU-640F', 'SKU-755G'],
      secondary: ['Zone-A1', 'Zone-B2', 'Cold-Bay', 'Pallet-E5', 'Dock-F6', 'Rack-G7', 'Bulk-H8'],
      states: ['IN-STOCK', 'REORDER', 'CRITICAL'],
    },
    blueprint: {
      title: 'Architectural Structural Load & Zone Schedule',
      entityNoun: 'zone',
      col1Label: 'Clear Span (m)',
      col2Label: 'Load Cap (%)',
      col3Label: 'Area (sq ft)',
      col3Unit: 'sq ft',
      headers: ['Zone ID', 'Level', 'Clear Span (m)', 'Load Cap (%)', 'Area (sq ft)', 'Signoff'],
      entities: ['Atrium-01', 'Lab-Wing', 'Server-Vault', 'Gallery-N', 'Workshop-W', 'Utility-Core', 'Terrace-E'],
      secondary: ['Level-01', 'Level-02', 'Sub-B1', 'Level-01', 'Ground', 'Sub-B2', 'Roof-03'],
      states: ['CLEARED', 'REVIEW', 'HOLD'],
    },
    math_clevr: {
      title: 'Quantitative Series & Matrix Evaluation Table',
      entityNoun: 'trial',
      col1Label: 'Delta (ms)',
      col2Label: 'Precision (%)',
      col3Label: 'Samples (n)',
      col3Unit: 'samples',
      headers: ['Trial ID', 'Partition', 'Delta (ms)', 'Precision (%)', 'Samples (n)', 'Pass'],
      entities: ['Trial-X1', 'Trial-X2', 'Trial-X3', 'Trial-X4', 'Trial-X5', 'Trial-X6', 'Trial-X7'],
      secondary: ['Set-Alpha', 'Set-Beta', 'Set-Gamma', 'Set-Delta', 'Set-Eps', 'Set-Zeta', 'Set-Eta'],
      states: ['VERIFIED', 'MARGINAL', 'FAILED'],
    },
  };

  const spec = tableSpecs[scenario] ?? tableSpecs.telemetry;

  const rowCount =
    config.difficulty === 'easy'
      ? 4
      : config.difficulty === 'medium'
        ? 5
        : config.difficulty === 'hard'
          ? 6
          : 7;

  const usedLatency = new Set<number>();
  const usedThroughput = new Set<number>();
  const rows = Array.from({ length: rowCount }, (_, i) => {
    let latency = randInt(rng, 18, 195);
    while (usedLatency.has(latency)) latency += 3;
    usedLatency.add(latency);
    const accuracy = Number((72 + rng() * 26).toFixed(1));
    let throughput = randInt(rng, 120, 980);
    while (usedThroughput.has(throughput)) throughput += 7;
    usedThroughput.add(throughput);
    const status = accuracy >= 88 ? spec.states[0] : accuracy >= 80 ? spec.states[1] : spec.states[2];
    return {
      module: spec.entities[i],
      region: spec.secondary[i],
      latencyMs: latency,
      accuracyPct: accuracy,
      throughputRps: throughput,
      status,
    };
  });

  const headers = spec.headers;
  const structuredData = {
    scenario,
    documentId: `BENCH-SPEC-${seed}`,
    headers,
    rows,
  };

  const fastestRow = [...rows].sort((a, b) => a.latencyMs - b.latencyMs)[0];
  const highestThroughputRow = [...rows].sort((a, b) => b.throughputRps - a.throughputRps)[0];
  const pickRowA = rows[randInt(rng, 0, rows.length - 1)];
  const pickRowB = rows[(rows.indexOf(pickRowA) + 1) % rows.length];
  const throughputDiff = Math.abs(pickRowA.throughputRps - pickRowB.throughputRps);
  const targetStatus = pickRowA.status;
  const statusCount = rows.filter((r) => r.status === targetStatus).length;
  const totalThroughput = rows.reduce((s, r) => s + r.throughputRps, 0);

  const candidates: QCandidate[] = [
    {
      templateId: 'table_cell_lookup_v2',
      q: `What is the ${spec.col1Label} recorded for ${spec.entityNoun} "${pickRowA.module}"?`,
      a: `${pickRowA.latencyMs}`,
      num: pickRowA.latencyMs,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${pickRowA.latencyMs}`],
      explanation: `Row "${pickRowA.module}" in the specification ledger lists ${spec.col1Label} = ${pickRowA.latencyMs}.`,
      rc: 'Numerical reading',
    },
    {
      templateId: 'table_max_throughput_v2',
      q: `Which ${spec.entityNoun} has the highest ${spec.col3Label} in the table?`,
      a: highestThroughputRow.module,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`${highestThroughputRow.module} (${highestThroughputRow.throughputRps})`],
      explanation: `"${highestThroughputRow.module}" achieves ${highestThroughputRow.throughputRps} ${spec.col3Unit}, the maximum among all ${rows.length} rows.`,
      rc: 'Visual comparison',
    },
    {
      templateId: 'table_conditional_lookup_v2',
      q: `What is the ${spec.col2Label} of the ${spec.entityNoun} with the lowest ${spec.col1Label}?`,
      a: `${fastestRow.accuracyPct}`,
      num: fastestRow.accuracyPct,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${fastestRow.accuracyPct}%`],
      explanation: `The lowest ${spec.col1Label} belongs to "${fastestRow.module}" (${fastestRow.latencyMs}), whose ${spec.col2Label} is ${fastestRow.accuracyPct}%.`,
      rc: 'Numerical reading',
    },
    {
      templateId: 'table_row_diff_v2',
      q: `What is the absolute difference in ${spec.col3Label} between "${pickRowA.module}" and "${pickRowB.module}"?`,
      a: `${throughputDiff}`,
      num: throughputDiff,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${throughputDiff} ${spec.col3Unit}`],
      explanation: `|${pickRowA.throughputRps} - ${pickRowB.throughputRps}| = ${throughputDiff} ${spec.col3Unit}.`,
      rc: 'Numerical reading',
    },
    {
      templateId: 'table_conditional_count_v2',
      q: `How many rows have the ${headers[5]} "${targetStatus}"?`,
      a: `${statusCount}`,
      num: statusCount,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${statusCount} rows`],
      explanation: `Counting rows where ${headers[5]} == "${targetStatus}" gives ${statusCount}.`,
      rc: 'Object counting',
    },
    {
      templateId: 'table_column_total_v2',
      q: `What is the total combined ${spec.col3Label} summed across all ${rows.length} rows?`,
      a: `${totalThroughput}`,
      num: totalThroughput,
      answerType: 'numeric',
      tolerancePct: 0.5,
      aliases: [`${totalThroughput} ${spec.col3Unit}`],
      explanation: `Summing the ${spec.col3Label} column (${rows.map((r) => r.throughputRps).join(' + ')}) equals ${totalThroughput} ${spec.col3Unit}.`,
      rc: 'Numerical reading',
    },
  ];

  const chosen = candidates[questionIndexOffset % candidates.length];

  const tableX = 56;
  const tableY = 128;
  const tableW = width - 112;
  const rowH = Math.min(54, Math.floor((height - 200) / (rows.length + 1)));
  const colWidths = [0.2, 0.19, 0.15, 0.15, 0.18, 0.13].map((p) => p * tableW);

  const cellSvg: string[] = [];
  let curX = tableX;
  headers.forEach((h, ci) => {
    cellSvg.push(
      `<rect x="${curX.toFixed(1)}" y="${tableY}" width="${colWidths[ci].toFixed(1)}" height="${rowH}" fill="#1A1F30" stroke="${PALETTE.grid}" stroke-width="1" />`,
      `<text x="${(curX + 12).toFixed(1)}" y="${tableY + rowH / 2 + 5}" fill="${PALETTE.cyan}" font-size="${config.variation === 'dense_labels' ? 11 : 13}" font-weight="bold">${escapeXml(h)}</text>`,
    );
    curX += colWidths[ci];
  });

  rows.forEach((r, ri) => {
    const ry = tableY + rowH * (ri + 1);
    const vals = [r.module, r.region, `${r.latencyMs}`, `${r.accuracyPct}`, `${r.throughputRps}`, r.status];
    let rx = tableX;
    vals.forEach((val, ci) => {
      const fill = ri % 2 === 0 ? '#111420' : '#141827';
      const textColor =
        ci === 5
          ? val === spec.states[0]
            ? PALETTE.emerald
            : val === spec.states[1]
              ? PALETTE.amber
              : PALETTE.rose
          : PALETTE.text;
      cellSvg.push(
        `<rect x="${rx.toFixed(1)}" y="${ry}" width="${colWidths[ci].toFixed(1)}" height="${rowH}" fill="${fill}" stroke="${PALETTE.grid}" stroke-width="1" />`,
        `<text x="${(rx + 12).toFixed(1)}" y="${ry + rowH / 2 + 5}" fill="${textColor}" font-size="${config.variation === 'dense_labels' ? 12 : 13.5}">${escapeXml(val)}</text>`,
      );
      rx += colWidths[ci];
    });
  });

  const svgMarkup = `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="${PALETTE.bg}" />
  ${renderNoiseAndGridOverlay(rng, width, height, config.variation, config.complexity)}
  <rect x="28" y="24" width="${width - 56}" height="${height - 48}" rx="8" fill="${PALETTE.panel}" stroke="${PALETTE.grid}" stroke-width="1" />
  <text x="56" y="64" fill="${PALETTE.text}" font-size="20" font-weight="bold">${escapeXml(spec.title)}</text>
  <text x="56" y="88" fill="${PALETTE.muted}" font-size="13">Document ID: BENCH-SPEC-${seed} · Scenario: ${escapeXml(scenario)} · Rows: ${rows.length} · Resolution: ${width}x${height}</text>
  ${cellSvg.join('\n')}
  <text x="56" y="${height - 44}" fill="${PALETTE.muted}" font-size="12">All figures recorded under calibrated synthetic load profiles. Seed #${seed}.</text>
</svg>`.trim();

  return {
    seed,
    category: config.category,
    scenario,
    difficulty: config.difficulty,
    questionType: config.questionType,
    reasoningCategory: chosen.rc,
    complexity: config.complexity,
    variation: config.variation,
    resolution: config.resolution,
    width,
    height,
    title: spec.title,
    question: chosen.q,
    structuredData,
    questionTemplateId: chosen.templateId,
    groundTruth: {
      answer: chosen.a,
      numericValue: chosen.num,
      answerType: chosen.answerType,
      tolerancePct: chosen.tolerancePct,
      acceptedAliases: chosen.aliases,
      explanation: chosen.explanation,
      validationMethod: 'Exact Structured Table Cell Lookup & Arithmetic Verification',
      verificationStatus: 'verified',
    },
    svgMarkup,
  };
}

// ============================================================================
// 3. GEOMETRIC SHAPES GENERATOR
// ============================================================================
function generateGeometricTask(
  seed: number,
  config: TaskConfig,
  questionIndexOffset = 0,
): Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & { questionTemplateId: string } {
  const rng = mulberry32(seed);
  const { width, height } = parseResolution(config.resolution);

  const shapeTypes = ['triangle', 'square', 'pentagon', 'hexagon', 'circle'] as const;
  const colorSpecs = [
    { name: 'Cyan', hex: '#22D3EE' },
    { name: 'Violet', hex: '#8B5CF6' },
    { name: 'Amber', hex: '#F59E0B' },
    { name: 'Emerald', hex: '#10B981' },
    { name: 'Rose', hex: '#F43F5E' },
  ];

  const count =
    config.difficulty === 'easy'
      ? 6
      : config.difficulty === 'medium'
        ? 10
        : config.difficulty === 'hard'
          ? 14
          : 18;

  interface GeoObj {
    id: number;
    shape: (typeof shapeTypes)[number];
    colorName: string;
    colorHex: string;
    cx: number;
    cy: number;
    r: number;
    rotation: number;
    sides: number;
  }

  const objects: GeoObj[] = [];
  const allowOverlap = config.variation === 'rotated_occluded' || config.complexity === 'high';

  for (let i = 0; i < count; i++) {
    const shape = pick(rng, [...shapeTypes]);
    const color = pick(rng, colorSpecs);
    const r = randInt(rng, 22, 46);
    let cx = randInt(rng, 92, width - 92);
    let cy = randInt(rng, 134, height - 86);

    if (!allowOverlap) {
      for (let attempt = 0; attempt < 45; attempt++) {
        const candX = randInt(rng, 92, width - 92);
        const candY = randInt(rng, 134, height - 86);
        const collides = objects.some(
          (o) => Math.hypot(o.cx - candX, o.cy - candY) < o.r + r + 14,
        );
        if (!collides) {
          cx = candX;
          cy = candY;
          break;
        }
      }
    }

    const sides =
      shape === 'triangle'
        ? 3
        : shape === 'square'
          ? 4
          : shape === 'pentagon'
            ? 5
            : shape === 'hexagon'
              ? 6
              : 0;

    objects.push({
      id: i + 1,
      shape,
      colorName: color.name,
      colorHex: color.hex,
      cx,
      cy,
      r,
      rotation: config.variation === 'rotated_occluded' ? randInt(rng, 0, 359) : randInt(rng, 0, 45),
      sides,
    });
  }

  const targetShape = pick(rng, [...shapeTypes]);
  const targetColor = pick(rng, colorSpecs);
  const shapeCount = objects.filter((o) => o.shape === targetShape).length;
  const colorCount = objects.filter((o) => o.colorName === targetColor.name).length;
  const totalVertices = objects.reduce((acc, o) => acc + o.sides, 0);
  const sortedBySize = [...objects].sort((a, b) => b.r - a.r);
  const largestObj = sortedBySize[0];
  // Guarantee unique largest radius so largest-object question is unambiguous
  if (sortedBySize.length > 1 && sortedBySize[0].r === sortedBySize[1].r) {
    largestObj.r += 8;
  }

  const candidates: QCandidate[] = [
    {
      templateId: 'geo_shape_count_v2',
      q: `How many ${targetShape}s are rendered in the visual scene?`,
      a: `${shapeCount}`,
      num: shapeCount,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${shapeCount} ${targetShape}`, `${shapeCount} ${targetShape}s`],
      explanation: `Filtering the scene manifest for shape == "${targetShape}" finds ${shapeCount} instance(s).`,
      rc: 'Object counting',
    },
    {
      templateId: 'geo_color_count_v2',
      q: `How many ${targetColor.name}-colored geometric objects appear in the image?`,
      a: `${colorCount}`,
      num: colorCount,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${colorCount} ${targetColor.name.toLowerCase()}`],
      explanation: `Counting objects with color == "${targetColor.name}" returns ${colorCount}.`,
      rc: 'Object counting',
    },
    {
      templateId: 'geo_total_count_v2',
      q: `What is the total number of geometric shapes shown in the canvas?`,
      a: `${objects.length}`,
      num: objects.length,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${objects.length} shapes`],
      explanation: `The scene manifest contains exactly ${objects.length} geometric primitives.`,
      rc: 'Object counting',
    },
    {
      templateId: 'geo_largest_object_v2',
      q: `What is the color and shape of the largest geometric object (e.g., "Cyan hexagon")?`,
      a: `${largestObj.colorName} ${largestObj.shape}`,
      num: null,
      answerType: 'composite',
      tolerancePct: 0,
      aliases: [`${largestObj.colorName.toLowerCase()} ${largestObj.shape}`],
      explanation: `The object with unique maximum radius (r=${largestObj.r}px) is a ${largestObj.colorName} ${largestObj.shape}.`,
      rc: 'Visual comparison',
    },
    {
      templateId: 'geo_vertex_sum_v2',
      q: `What is the sum of polygon vertices across all polygons (counting circles as 0 vertices)?`,
      a: `${totalVertices}`,
      num: totalVertices,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${totalVertices} vertices`],
      explanation: `Summing polygon side counts (3 for triangle, 4 for square, 5 for pentagon, 6 for hexagon, 0 for circle) equals ${totalVertices}.`,
      rc: 'Object counting',
    },
  ];

  const chosen = candidates[questionIndexOffset % candidates.length];

  function polygonPoints(cx: number, cy: number, r: number, sides: number, rotDeg: number): string {
    const pts: string[] = [];
    for (let s = 0; s < sides; s++) {
      const ang = ((rotDeg - 90 + (360 / sides) * s) * Math.PI) / 180;
      pts.push(`${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`);
    }
    return pts.join(' ');
  }

  const shapesSvg = objects
    .map((o) => {
      if (o.shape === 'circle') {
        return `<circle cx="${o.cx}" cy="${o.cy}" r="${o.r}" fill="${o.colorHex}" fill-opacity="0.76" stroke="#F5F7FA" stroke-width="1.6" />`;
      }
      return `<polygon points="${polygonPoints(o.cx, o.cy, o.r, o.sides, o.rotation)}" fill="${o.colorHex}" fill-opacity="0.76" stroke="#F5F7FA" stroke-width="1.6" />`;
    })
    .join('\n');

  const scenario: ScenarioTheme = config.scenario ?? 'telemetry';
  const geoTitle =
    scenario === 'math_clevr'
      ? 'CLEVR-Style Multi-Polygon & Vertex Field'
      : scenario === 'blueprint'
        ? 'Blueprint Structural Geometry & Section Field'
        : scenario === 'warehouse'
          ? 'Warehouse Parcel & Geometry Detection Field'
          : 'Synthetic Polygon & Object Counting Field';

  const svgMarkup = `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="${PALETTE.bg}" />
  ${renderNoiseAndGridOverlay(rng, width, height, config.variation, config.complexity)}
  <rect x="24" y="20" width="${width - 48}" height="${height - 40}" rx="8" fill="${PALETTE.panel}" stroke="${PALETTE.grid}" stroke-width="1" />
  <text x="48" y="54" fill="${PALETTE.text}" font-size="20" font-weight="bold">${escapeXml(geoTitle)}</text>
  <text x="48" y="76" fill="${PALETTE.muted}" font-size="13">Primitives: ${objects.length} · Scenario: ${escapeXml(scenario)} · Variation: ${config.variation} · Seed #${seed}</text>
  ${shapesSvg}
</svg>`.trim();

  return {
    seed,
    category: config.category,
    scenario,
    difficulty: config.difficulty,
    questionType: config.questionType,
    reasoningCategory: chosen.rc,
    complexity: config.complexity,
    variation: config.variation,
    resolution: config.resolution,
    width,
    height,
    title: geoTitle,
    question: chosen.q,
    structuredData: { scenario, objects },
    questionTemplateId: chosen.templateId,
    groundTruth: {
      answer: chosen.a,
      numericValue: chosen.num,
      answerType: chosen.answerType,
      tolerancePct: chosen.tolerancePct,
      acceptedAliases: chosen.aliases,
      explanation: chosen.explanation,
      validationMethod: 'Deterministic Scene Graph Manifest Counting',
      verificationStatus: 'verified',
    },
    svgMarkup,
  };
}

// ============================================================================
// 4. SPATIAL REASONING GENERATOR
// ============================================================================
function computeShortestGridPath(
  gridSize: number,
  start: { col: number; row: number },
  end: { col: number; row: number },
  obstacles: Array<{ col: number; row: number }>,
): number | null {
  const blocked = new Set(obstacles.map((o) => `${o.col},${o.row}`));
  const queue: Array<{ col: number; row: number; dist: number }> = [{ ...start, dist: 0 }];
  const seen = new Set<string>([`${start.col},${start.row}`]);
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (cur.col === end.col && cur.row === end.row) return cur.dist;
    for (const [dc, dr] of dirs) {
      const nc = cur.col + dc;
      const nr = cur.row + dr;
      const key = `${nc},${nr}`;
      if (nc >= 0 && nc < gridSize && nr >= 0 && nr < gridSize && !blocked.has(key) && !seen.has(key)) {
        seen.add(key);
        queue.push({ col: nc, row: nr, dist: cur.dist + 1 });
      }
    }
  }
  return null;
}

function generateSpatialTask(
  seed: number,
  config: TaskConfig,
  questionIndexOffset = 0,
): Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & { questionTemplateId: string } {
  const rng = mulberry32(seed);
  const { width, height } = parseResolution(config.resolution);

  const gridSize =
    config.difficulty === 'easy'
      ? 4
      : config.difficulty === 'medium'
        ? 5
        : config.difficulty === 'hard'
          ? 6
          : 7;

  const markers = ['A', 'B', 'C', 'D', 'E'].slice(0, config.difficulty === 'easy' ? 3 : 5);
  const occupied = new Set<string>();
  const placed: Array<{ label: string; col: number; row: number; color: string }> = [];
  const colors = [PALETTE.cyan, PALETTE.violet, PALETTE.amber, PALETTE.emerald, PALETTE.rose];

  markers.forEach((label, idx) => {
    let col = randInt(rng, 0, gridSize - 1);
    let row = randInt(rng, 0, gridSize - 1);
    while (occupied.has(`${col},${row}`)) {
      col = randInt(rng, 0, gridSize - 1);
      row = randInt(rng, 0, gridSize - 1);
    }
    occupied.add(`${col},${row}`);
    placed.push({ label, col, row, color: colors[idx % colors.length] });
  });

  const obstacleCount = config.difficulty === 'easy' ? 1 : config.difficulty === 'medium' ? 3 : 5;
  const obstacles: Array<{ col: number; row: number }> = [];
  for (let i = 0; i < obstacleCount; i++) {
    let col = randInt(rng, 0, gridSize - 1);
    let row = randInt(rng, 0, gridSize - 1);
    let tries = 0;
    while (occupied.has(`${col},${row}`) && tries < 25) {
      col = randInt(rng, 0, gridSize - 1);
      row = randInt(rng, 0, gridSize - 1);
      tries++;
    }
    if (!occupied.has(`${col},${row}`)) {
      occupied.add(`${col},${row}`);
      obstacles.push({ col, row });
    }
  }

  const mA = placed[0];
  const mB = placed[1];
  const manhattan = Math.abs(mA.col - mB.col) + Math.abs(mA.row - mB.row);
  const bfsShortest = computeShortestGridPath(gridSize, mA, mB, obstacles);

  const dx = mB.col - mA.col;
  const dy = mB.row - mA.row;
  const ns = dy < 0 ? 'North' : dy > 0 ? 'South' : '';
  const ew = dx > 0 ? 'East' : dx < 0 ? 'West' : '';
  const direction = `${ns}${ew ? (ns ? '-' : '') + ew : ''}` || 'Same';

  const rowOrder = [...placed].sort((x, y) => x.row - y.row || x.col - y.col);
  // Ensure unique topmost row if possible, otherwise note tie-breaking
  const topMost = rowOrder[0];

  const candidates: QCandidate[] = [
    {
      templateId: 'spatial_manhattan_v2',
      q: `Using grid steps (ignoring obstacles), what is the Manhattan distance between marker "${mA.label}" and marker "${mB.label}"?`,
      a: `${manhattan}`,
      num: manhattan,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${manhattan} steps`, `${manhattan} units`],
      explanation: `Marker ${mA.label} is at (C${mA.col + 1}, R${mA.row + 1}) and ${mB.label} is at (C${mB.col + 1}, R${mB.row + 1}). |${mA.col - mB.col}| + |${mA.row - mB.row}| = ${manhattan}.`,
      rc: 'Spatial reasoning',
    },
    {
      templateId: 'spatial_coordinates_v2',
      q: `What are the 1-indexed grid coordinates "(Column, Row)" of marker "${mB.label}" (where top-left is (1, 1))?`,
      a: `(${mB.col + 1}, ${mB.row + 1})`,
      num: null,
      answerType: 'coordinate',
      tolerancePct: 0,
      aliases: [`${mB.col + 1}, ${mB.row + 1}`, `(${mB.col + 1},${mB.row + 1})`, `C${mB.col + 1}, R${mB.row + 1}`],
      explanation: `Counting columns from left (C1..C${gridSize}) and rows from top (R1..R${gridSize}), marker "${mB.label}" sits at Column ${mB.col + 1}, Row ${mB.row + 1}.`,
      rc: 'Spatial reasoning',
    },
    {
      templateId: 'spatial_direction_v2',
      q: `Relative to marker "${mA.label}", in which compass direction (North, South, East, West, or intercardinal like North-East) is marker "${mB.label}" located?`,
      a: direction,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [direction.toLowerCase(), direction.replace('-', '')],
      explanation: `From ${mA.label} (${mA.col + 1}, ${mA.row + 1}) to ${mB.label} (${mB.col + 1}, ${mB.row + 1}): horizontal delta = ${dx}, vertical delta = ${dy} → ${direction}.`,
      rc: 'Spatial reasoning',
    },
    {
      templateId: 'spatial_topmost_marker_v2',
      q: `Which marker is positioned closest to the top edge of the grid (lowest Row number, tie-breaking left-to-right)?`,
      a: topMost.label,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`Marker ${topMost.label}`],
      explanation: `Marker "${topMost.label}" is at Row ${topMost.row + 1}, Column ${topMost.col + 1}, the topmost occupied cell.`,
      rc: 'Spatial reasoning',
    },
  ];

  if (bfsShortest !== null) {
    candidates.push({
      templateId: 'spatial_bfs_path_v2',
      q: `Avoiding blocked cells marked with X, what is the shortest orthogonal path length (in steps) from "${mA.label}" to "${mB.label}"?`,
      a: `${bfsShortest}`,
      num: bfsShortest,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${bfsShortest} steps`],
      explanation: `Breadth-first traversal on the ${gridSize}×${gridSize} grid around ${obstacles.length} obstacle(s) yields a shortest path of ${bfsShortest} step(s).`,
      rc: 'Spatial reasoning',
    });
  }

  const chosen = candidates[questionIndexOffset % candidates.length];

  const gridBoxSize = Math.min(width - 220, height - 180);
  const cellPx = gridBoxSize / gridSize;
  const startX = (width - gridBoxSize) / 2;
  const startY = 118;

  const gridCells: string[] = [];
  for (let r = 0; r < gridSize; r++) {
    gridCells.push(
      `<text x="${(startX - 18).toFixed(1)}" y="${(startY + r * cellPx + cellPx / 2 + 5).toFixed(1)}" fill="${PALETTE.muted}" font-size="13" text-anchor="end">R${r + 1}</text>`,
    );
    for (let c = 0; c < gridSize; c++) {
      if (r === 0) {
        gridCells.push(
          `<text x="${(startX + c * cellPx + cellPx / 2).toFixed(1)}" y="${(startY - 12).toFixed(1)}" fill="${PALETTE.muted}" font-size="13" text-anchor="middle">C${c + 1}</text>`,
        );
      }
      const x = startX + c * cellPx;
      const y = startY + r * cellPx;
      const isObstacle = obstacles.some((o) => o.col === c && o.row === r);
      gridCells.push(
        `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellPx.toFixed(1)}" height="${cellPx.toFixed(1)}" fill="${isObstacle ? '#262B3D' : '#10131D'}" stroke="${PALETTE.grid}" stroke-width="1.2" />`,
      );
      if (isObstacle) {
        gridCells.push(
          `<line x1="${(x + 8).toFixed(1)}" y1="${(y + 8).toFixed(1)}" x2="${(x + cellPx - 8).toFixed(1)}" y2="${(y + cellPx - 8).toFixed(1)}" stroke="#475569" stroke-width="1.5" />`,
          `<line x1="${(x + cellPx - 8).toFixed(1)}" y1="${(y + 8).toFixed(1)}" x2="${(x + 8).toFixed(1)}" y2="${(y + cellPx - 8).toFixed(1)}" stroke="#475569" stroke-width="1.5" />`,
        );
      }
    }
  }

  const markersSvg = placed
    .map((m) => {
      const cx = startX + m.col * cellPx + cellPx / 2;
      const cy = startY + m.row * cellPx + cellPx / 2;
      const rad = Math.min(24, cellPx * 0.34);
      return `
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad.toFixed(1)}" fill="${m.color}" fill-opacity="0.22" stroke="${m.color}" stroke-width="2.5" />
        <text x="${cx.toFixed(1)}" y="${(cy + 6).toFixed(1)}" fill="${PALETTE.text}" font-size="16" font-weight="bold" text-anchor="middle">${m.label}</text>
      `;
    })
    .join('\n');

  const scenario: ScenarioTheme = config.scenario ?? 'telemetry';
  const spatialTitle =
    scenario === 'warehouse'
      ? `Warehouse AGV Obstacle Navigation Grid (${gridSize}×${gridSize})`
      : scenario === 'blueprint'
        ? `Architectural Floorplan Room & Pillar Grid (${gridSize}×${gridSize})`
        : scenario === 'tourism'
          ? `City Transit & Landmark Navigation Grid (${gridSize}×${gridSize})`
          : scenario === 'math_clevr'
            ? `Discrete 2D Lattice Coordinate Plane (${gridSize}×${gridSize})`
            : `Spatial Coordinate & Path Grid (${gridSize}×${gridSize})`;

  const svgMarkup = `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="${width}" height="${height}" fill="${PALETTE.bg}" />
  ${renderNoiseAndGridOverlay(rng, width, height, config.variation, config.complexity)}
  <rect x="24" y="20" width="${width - 48}" height="${height - 40}" rx="8" fill="${PALETTE.panel}" stroke="${PALETTE.grid}" stroke-width="1" />
  <text x="48" y="54" fill="${PALETTE.text}" font-size="20" font-weight="bold">${escapeXml(spatialTitle)}</text>
  <text x="48" y="76" fill="${PALETTE.muted}" font-size="13">North = Up · East = Right · Blocked cells marked X · Scenario: ${escapeXml(scenario)} · Seed #${seed}</text>
  ${gridCells.join('\n')}
  ${markersSvg}
</svg>`.trim();

  return {
    seed,
    category: config.category,
    scenario,
    difficulty: config.difficulty,
    questionType: config.questionType,
    reasoningCategory: chosen.rc,
    complexity: config.complexity,
    variation: config.variation,
    resolution: config.resolution,
    width,
    height,
    title: spatialTitle,
    question: chosen.q,
    structuredData: { scenario, gridSize, markers: placed, obstacles },
    questionTemplateId: chosen.templateId,
    groundTruth: {
      answer: chosen.a,
      numericValue: chosen.num,
      answerType: chosen.answerType,
      tolerancePct: chosen.tolerancePct,
      acceptedAliases: chosen.aliases,
      explanation: chosen.explanation,
      validationMethod: 'Exact 2D Coordinate, Manhattan & BFS Path Solver',
      verificationStatus: 'verified',
    },
    svgMarkup,
  };
}

// ============================================================================
// 5. DIAGRAMS & FLOWCHARTS GENERATOR
// ============================================================================
function generateDiagramTask(
  seed: number,
  config: TaskConfig,
  questionIndexOffset = 0,
): Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & { questionTemplateId: string } {
  const rng = mulberry32(seed);
  const { width, height } = parseResolution(config.resolution);

  const usedCosts = new Set<number>();
  const nextCost = (min: number, max: number) => {
    let c = randInt(rng, min, max);
    while (usedCosts.has(c)) c += 1;
    usedCosts.add(c);
    return c;
  };

  const scenario: ScenarioTheme = config.scenario ?? 'telemetry';

  const dagSpecByScenario: Record<
    ScenarioTheme,
    {
      title: string;
      nodeIds: [string, string, string, string, string, string];
      branchCondPass: string;
      branchCondAlt: string;
      costUnit: string;
    }
  > = {
    telemetry: {
      title: 'Multimodal Verification Routing Graph',
      nodeIds: ['Ingest', 'Preprocess', 'OCR-Gate', 'Verify-A', 'Verify-B', 'Commit'],
      branchCondPass: 'score >= 0.8',
      branchCondAlt: 'score < 0.8',
      costUnit: 'ms',
    },
    tourism: {
      title: 'International Airport Customs & Transit Flow',
      nodeIds: ['Arrival', 'Fast-Track', 'Visa-Desk', 'Customs-A', 'Customs-B', 'Exit-Gate'],
      branchCondPass: 'e-visa',
      branchCondAlt: 'manual',
      costUnit: 'min',
    },
    finance: {
      title: 'Institutional Trade Clearing & Settlement DAG',
      nodeIds: ['Order-In', 'Risk-OK', 'Margin-Check', 'Clear-A', 'Clear-B', 'Settle'],
      branchCondPass: 'tier-1',
      branchCondAlt: 'flagged',
      costUnit: 'ms',
    },
    warehouse: {
      title: 'Automated Fulfillment & Dispatch Pipeline',
      nodeIds: ['Pick-Order', 'Auto-Bin', 'Manual-QA', 'Pack-A', 'Pack-B', 'Dispatch'],
      branchCondPass: 'in-stock',
      branchCondAlt: 'restock',
      costUnit: 's',
    },
    blueprint: {
      title: 'Building HVAC & Circuit Distribution DAG',
      nodeIds: ['Main-Feed', 'Chiller-1', 'Backup-Loop', 'Zone-A', 'Zone-B', 'Exhaust'],
      branchCondPass: 'load <= 80%',
      branchCondAlt: 'overload',
      costUnit: 'kW',
    },
    math_clevr: {
      title: 'Directed Acyclic State Proof Transition Graph',
      nodeIds: ['Axiom-0', 'Lemma-1', 'Branch-2', 'Proof-A', 'Proof-B', 'Theorem'],
      branchCondPass: 'x > 0',
      branchCondAlt: 'x <= 0',
      costUnit: 'ops',
    },
  };

  const dSpec = dagSpecByScenario[scenario] ?? dagSpecByScenario.telemetry;
  const [n0, n1, n2, n3, n4, n5] = dSpec.nodeIds;

  const nodes = [
    { id: n0, x: 0.14, y: 0.52, cost: nextCost(4, 14), type: 'entry' },
    { id: n1, x: 0.36, y: 0.30, cost: nextCost(8, 22), type: 'stage' },
    { id: n2, x: 0.36, y: 0.74, cost: nextCost(10, 26), type: 'stage' },
    { id: n3, x: 0.61, y: 0.28, cost: nextCost(12, 32), type: 'decision' },
    { id: n4, x: 0.61, y: 0.74, cost: nextCost(6, 18), type: 'stage' },
    { id: n5, x: 0.85, y: 0.52, cost: nextCost(5, 15), type: 'exit' },
  ];

  const edges = [
    { from: n0, to: n1, label: dSpec.branchCondPass },
    { from: n0, to: n2, label: dSpec.branchCondAlt },
    { from: n1, to: n3, label: 'pass' },
    { from: n2, to: n4, label: 'parsed' },
    { from: n2, to: n3, label: 'escalate' },
    { from: n3, to: n5, label: 'valid' },
    { from: n4, to: n5, label: 'valid' },
  ];

  if (config.difficulty === 'hard' || config.difficulty === 'expert') {
    edges.push({ from: n1, to: n4, label: 'fallback' });
  }

  const costMap = new Map(nodes.map((n) => [n.id, n.cost]));
  function findPaths(cur: string, acc: string[]): string[][] {
    if (cur === n5) return [acc];
    const outs = edges.filter((e) => e.from === cur);
    return outs.flatMap((e) => findPaths(e.to, [...acc, e.to]));
  }
  const allPaths = findPaths(n0, [n0]);
  const scoredPaths = allPaths.map((p) => ({
    path: p,
    totalCost: p.reduce((s, id) => s + (costMap.get(id) ?? 0), 0),
  }));
  scoredPaths.sort((a, b) => a.totalCost - b.totalCost);
  const minPath = scoredPaths[0];
  const bottleneck = [...nodes].sort((a, b) => b.cost - a.cost)[0];
  const verifyAInDegree = edges.filter((e) => e.to === n3).length;

  const candidates: QCandidate[] = [
    {
      templateId: 'dag_branch_routing_v2',
      q: `If the flow starts at "${n0}" and takes branch "${dSpec.branchCondAlt}", which node does execution route to immediately next?`,
      a: n2,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [n2.replace('-', ' ')],
      explanation: `Following the edge labeled "${dSpec.branchCondAlt}" out of "${n0}" leads directly to "${n2}".`,
      rc: 'Diagram understanding',
    },
    {
      templateId: 'dag_shortest_path_v2',
      q: `What is the minimum total node cost (${dSpec.costUnit}) along a valid directed path from "${n0}" to "${n5}" (summing the node ${dSpec.costUnit} values along the path)?`,
      a: `${minPath.totalCost}`,
      num: minPath.totalCost,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${minPath.totalCost} ${dSpec.costUnit}`],
      explanation: `Evaluating all ${allPaths.length} directed paths from ${n0} to ${n5}, the lowest-cost path is ${minPath.path.join(' -> ')} with total cost ${minPath.totalCost} ${dSpec.costUnit}.`,
      rc: 'Diagram understanding',
    },
    {
      templateId: 'dag_in_degree_v2',
      q: `How many incoming directed edges terminate at node "${n3}"?`,
      a: `${verifyAInDegree}`,
      num: verifyAInDegree,
      answerType: 'numeric',
      tolerancePct: 0,
      aliases: [`${verifyAInDegree} edges`],
      explanation: `Node "${n3}" has ${verifyAInDegree} incoming directed arrow(s) from ${edges.filter((e) => e.to === n3).map((e) => e.from).join(', ')}.`,
      rc: 'Diagram understanding',
    },
    {
      templateId: 'dag_bottleneck_node_v2',
      q: `Which node in the flowchart has the highest individual cost (${dSpec.costUnit})?`,
      a: bottleneck.id,
      num: null,
      answerType: 'categorical',
      tolerancePct: 0,
      aliases: [`${bottleneck.id} (${bottleneck.cost} ${dSpec.costUnit})`],
      explanation: `Inspecting all 6 node costs, "${bottleneck.id}" has the unique highest cost at ${bottleneck.cost} ${dSpec.costUnit}.`,
      rc: 'Visual comparison',
    },
  ];

  const chosen = candidates[questionIndexOffset % candidates.length];

  const nodeW = 148;
  const nodeH = 60;
  const nodePos = new Map(
    nodes.map((n) => [
      n.id,
      {
        x: Math.round(n.x * (width - 120) + 60),
        y: Math.round(n.y * (height - 150) + 110),
        node: n,
      },
    ]),
  );

  const edgesSvg = edges
    .map((e) => {
      const from = nodePos.get(e.from)!;
      const to = nodePos.get(e.to)!;
      const x1 = from.x + nodeW / 2;
      const y1 = from.y;
      const x2 = to.x - nodeW / 2 - 6;
      const y2 = to.y;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 10;
      return `
        <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${PALETTE.cyan}" stroke-width="2" marker-end="url(#arrow)" />
        <rect x="${mx - 42}" y="${my - 11}" width="84" height="18" rx="4" fill="#0C0E15" stroke="#28304A" stroke-width="1" />
        <text x="${mx}" y="${my + 2}" fill="${PALETTE.cyan}" font-size="11" text-anchor="middle">${escapeXml(e.label)}</text>
      `;
    })
    .join('\n');

  const nodesSvg = nodes
    .map((n) => {
      const pos = nodePos.get(n.id)!;
      const stroke =
        n.type === 'entry' ? PALETTE.emerald : n.type === 'exit' ? PALETTE.cyan : PALETTE.violet;
      return `
        <rect x="${pos.x - nodeW / 2}" y="${pos.y - nodeH / 2}" width="${nodeW}" height="${nodeH}" rx="8" fill="#181C2C" stroke="${stroke}" stroke-width="2" />
        <text x="${pos.x}" y="${pos.y - 4}" fill="${PALETTE.text}" font-size="14" font-weight="bold" text-anchor="middle">${escapeXml(n.id)}</text>
        <text x="${pos.x}" y="${pos.y + 16}" fill="${PALETTE.muted}" font-size="12" text-anchor="middle">${n.cost} ${escapeXml(dSpec.costUnit)}</text>
      `;
    })
    .join('\n');

  const svgMarkup = `
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="${PALETTE.cyan}" />
    </marker>
  </defs>
  <rect width="${width}" height="${height}" fill="${PALETTE.bg}" />
  ${renderNoiseAndGridOverlay(rng, width, height, config.variation, config.complexity)}
  <rect x="24" y="20" width="${width - 48}" height="${height - 40}" rx="8" fill="${PALETTE.panel}" stroke="${PALETTE.grid}" stroke-width="1" />
  <text x="48" y="54" fill="${PALETTE.text}" font-size="20" font-weight="bold">${escapeXml(dSpec.title)}</text>
  <text x="48" y="76" fill="${PALETTE.muted}" font-size="13">Directed Acyclic State Flow · Scenario: ${escapeXml(scenario)} · Edge Labels Indicate Branch Conditions · Seed #${seed}</text>
  ${edgesSvg}
  ${nodesSvg}
</svg>`.trim();

  return {
    seed,
    category: config.category,
    scenario,
    difficulty: config.difficulty,
    questionType: config.questionType,
    reasoningCategory: chosen.rc,
    complexity: config.complexity,
    variation: config.variation,
    resolution: config.resolution,
    width,
    height,
    title: dSpec.title,
    question: chosen.q,
    structuredData: { scenario, nodes, edges },
    questionTemplateId: chosen.templateId,
    groundTruth: {
      answer: chosen.a,
      numericValue: chosen.num,
      answerType: chosen.answerType,
      tolerancePct: chosen.tolerancePct,
      acceptedAliases: chosen.aliases,
      explanation: chosen.explanation,
      validationMethod: 'Directed Acyclic Graph Traversal & Path Solver',
      verificationStatus: 'verified',
    },
    svgMarkup,
  };
}

export function generateSyntheticTask(
  config: TaskConfig,
  customSeed?: number,
  questionIndexOffset = 0,
): GeneratedTaskPayload {
  const seed = customSeed ?? Math.floor(100000 + Math.random() * 899999);
  let draft: Omit<GeneratedTaskPayload, 'integrity' | 'pngBuffer'> & {
    questionTemplateId: string;
  };

  switch (config.category) {
    case 'charts_graphs':
      draft = generateChartTask(seed, config, questionIndexOffset);
      break;
    case 'tables_documents':
      draft = generateTableTask(seed, config, questionIndexOffset);
      break;
    case 'geometric_shapes':
      draft = generateGeometricTask(seed, config, questionIndexOffset);
      break;
    case 'spatial_reasoning':
      draft = generateSpatialTask(seed, config, questionIndexOffset);
      break;
    case 'diagrams_flowcharts':
      draft = generateDiagramTask(seed, config, questionIndexOffset);
      break;
  }

  // Pipeline: Structured JSON -> Image Rendering -> Question & GT -> Integrity Verification
  const pngBuffer = renderSvgToPngBuffer(draft.svgMarkup);
  const integrity = runFullTaskIntegrityValidation({
    category: draft.category,
    structuredData: draft.structuredData,
    question: draft.question,
    groundTruth: draft.groundTruth,
    svgMarkup: draft.svgMarkup,
    pngBuffer,
    expectedWidth: draft.width,
    expectedHeight: draft.height,
    questionTemplateId: draft.questionTemplateId,
    generatorVersion: GENERATOR_VERSION,
  });

  if (!integrity.taskIntegrityVerified) {
    const failed = integrity.checks.filter((c) => !c.passed).map((c) => `${c.name}: ${c.detail}`);
    throw new Error(`Task integrity verification failed: ${failed.join('; ')}`);
  }

  return {
    seed: draft.seed,
    category: draft.category,
    scenario: draft.scenario,
    difficulty: draft.difficulty,
    questionType: draft.questionType,
    reasoningCategory: draft.reasoningCategory,
    complexity: draft.complexity,
    variation: draft.variation,
    resolution: draft.resolution,
    width: draft.width,
    height: draft.height,
    title: draft.title,
    question: draft.question,
    structuredData: draft.structuredData,
    groundTruth: draft.groundTruth,
    integrity,
    svgMarkup: draft.svgMarkup,
    pngBuffer,
  };
}

export function generateValidatedTaskWithRetry(
  config: TaskConfig,
  customSeed?: number,
  questionIndexOffset = 0,
  maxAttempts = 5,
): GeneratedTaskPayload {
  if (customSeed !== undefined) {
    return generateSyntheticTask(config, customSeed, questionIndexOffset);
  }
  let lastError: Error | null = null;
  for (let attempt = 0; attempt < Math.max(1, maxAttempts); attempt++) {
    try {
      return generateSyntheticTask(config, undefined, questionIndexOffset);
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
    }
  }
  throw lastError ?? new Error('Unable to generate a validated task after retries.');
}
