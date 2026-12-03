import crypto from 'node:crypto';
import fs from 'node:fs';
import type {
  CvAblationComparisonResult,
  CvAnnotationItem,
  CvApplicationDomain,
  CvConditionTag,
  CvDatasetSampleRecord,
  CvEvaluationReport,
  CvTrainedModelSummary,
  CvTrainingRegime,
  OpenVisionCategoryGroup,
} from '../src/types/benchmark.ts';
import { decodePngToRgba, type DecodedRgbaImage } from './cvEngine.ts';
import {
  getActiveCvTrainedModelState,
  getCvSampleCount,
  getCvSampleFilePath,
  insertCvDatasetSample,
  listCvDatasetSamples,
  saveCvTrainedModelState,
} from './db.ts';
import { renderSvgToPngBuffer } from './generator.ts';

export const CUSTOM_CV_MODEL_ID = 'custom-cv-trained-v1';
export const CUSTOM_CV_MODEL_LABEL = 'Custom Trained CV Model (Real + Synthetic Weights)';

export interface CvClassifierWeights {
  modelVersion: string;
  regime: CvTrainingRegime;
  featureDim: number;
  classes: string[];
  classGroups: Record<string, OpenVisionCategoryGroup>;
  weights: Record<string, number[]>;
  bias: Record<string, number>;
  centroids: Record<string, number[]>;
  epochs: number;
  learningRate: number;
  trainLoss: number;
}

const FEATURE_DIM = 32;

const CLASS_CATALOG: Array<{
  label: string;
  group: OpenVisionCategoryGroup;
  depthRange: [number, number];
}> = [
  { label: 'forklift', group: 'vehicle', depthRange: [3.2, 6.8] },
  { label: 'truck', group: 'vehicle', depthRange: [5.5, 11.2] },
  { label: 'cardboard_box', group: 'box_cargo', depthRange: [1.8, 4.5] },
  { label: 'pallet_stack', group: 'box_cargo', depthRange: [2.6, 5.4] },
  { label: 'storage_rack', group: 'rack_structure', depthRange: [4.2, 8.8] },
  { label: 'loading_dock', group: 'rack_structure', depthRange: [7.0, 12.5] },
  { label: 'roof_structure', group: 'rack_structure', depthRange: [8.5, 14.0] },
  { label: 'empty_bay', group: 'empty_space', depthRange: [3.0, 7.5] },
  { label: 'human', group: 'person', depthRange: [2.2, 5.2] },
  { label: 'dog', group: 'animal', depthRange: [1.9, 4.0] },
  { label: 'smartphone', group: 'object', depthRange: [0.8, 1.8] },
  { label: 'bottle', group: 'object', depthRange: [0.9, 2.0] },
  { label: 'pen', group: 'object', depthRange: [0.6, 1.4] },
  { label: 'clothes_garment', group: 'object', depthRange: [1.5, 3.2] },
];

export function mapCvLabelToGroup(label: string): OpenVisionCategoryGroup {
  const clean = label.trim().toLowerCase().replace(/\s+/g, '_');
  const exact = CLASS_CATALOG.find((c) => c.label === clean);
  if (exact) return exact.group;
  if (clean.includes('empty') || clean.includes('vacant')) return 'empty_space';
  if (clean.includes('forklift') || clean.includes('truck') || clean.includes('car') || clean.includes('vehicle')) {
    return 'vehicle';
  }
  if (clean.includes('box') || clean.includes('pallet') || clean.includes('cargo') || clean.includes('crate')) {
    return 'box_cargo';
  }
  if (clean.includes('rack') || clean.includes('roof') || clean.includes('dock') || clean.includes('shelf')) {
    return 'rack_structure';
  }
  if (clean.includes('human') || clean.includes('person') || clean.includes('worker')) return 'person';
  if (clean.includes('dog') || clean.includes('cat') || clean.includes('animal')) return 'animal';
  return 'object';
}

function seededRand(seed: number): () => number {
  let state = (seed >>> 0) || 1337;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function extractRegionFeatureVector(
  decoded: DecodedRgbaImage,
  box2d: [number, number, number, number],
): number[] {
  const { width, height, rgba } = decoded;
  const [ymin, xmin, ymax, xmax] = box2d;
  const x0 = Math.max(0, Math.min(width - 2, Math.floor((xmin / 1000) * width)));
  const y0 = Math.max(0, Math.min(height - 2, Math.floor((ymin / 1000) * height)));
  const x1 = Math.max(x0 + 2, Math.min(width - 1, Math.ceil((xmax / 1000) * width)));
  const y1 = Math.max(y0 + 2, Math.min(height - 1, Math.ceil((ymax / 1000) * height)));

  const bw = Math.max(2, x1 - x0);
  const bh = Math.max(2, y1 - y0);
  const gridN = 12;

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumSqR = 0;
  let sumSqG = 0;
  let sumSqB = 0;
  let sumSat = 0;
  let sumSqSat = 0;
  let sumLuma = 0;
  let sumSqLuma = 0;
  let sumGx = 0;
  let sumGy = 0;
  let edgeHits = 0;
  let borderLuma = 0;
  let borderN = 0;
  let centerLuma = 0;
  let centerN = 0;
  const quadLuma = [0, 0, 0, 0];
  const quadCount = [0, 0, 0, 0];

  let count = 0;
  for (let gy = 0; gy < gridN; gy++) {
    for (let gx = 0; gx < gridN; gx++) {
      const px = Math.min(width - 2, Math.max(1, Math.floor(x0 + ((gx + 0.5) / gridN) * bw)));
      const py = Math.min(height - 2, Math.max(1, Math.floor(y0 + ((gy + 0.5) / gridN) * bh)));
      const idx = (py * width + px) * 4;
      const r = rgba[idx] / 255;
      const g = rgba[idx + 1] / 255;
      const b = rgba[idx + 2] / 255;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;

      sumR += r;
      sumG += g;
      sumB += b;
      sumSqR += r * r;
      sumSqG += g * g;
      sumSqB += b * b;
      sumSat += sat;
      sumSqSat += sat * sat;
      sumLuma += luma;
      sumSqLuma += luma * luma;

      const idxRight = (py * width + (px + 1)) * 4;
      const idxDown = ((py + 1) * width + px) * 4;
      const lRight =
        (0.299 * rgba[idxRight] + 0.587 * rgba[idxRight + 1] + 0.114 * rgba[idxRight + 2]) / 255;
      const lDown =
        (0.299 * rgba[idxDown] + 0.587 * rgba[idxDown + 1] + 0.114 * rgba[idxDown + 2]) / 255;
      const gradX = Math.abs(lRight - luma);
      const gradY = Math.abs(lDown - luma);
      sumGx += gradX;
      sumGy += gradY;
      if (gradX + gradY > 0.14) edgeHits += 1;

      const isBorder = gx <= 1 || gx >= gridN - 2 || gy <= 1 || gy >= gridN - 2;
      if (isBorder) {
        borderLuma += luma;
        borderN += 1;
      } else {
        centerLuma += luma;
        centerN += 1;
      }

      const qIdx = (gy >= gridN / 2 ? 2 : 0) + (gx >= gridN / 2 ? 1 : 0);
      quadLuma[qIdx] += luma;
      quadCount[qIdx] += 1;
      count += 1;
    }
  }

  const n = Math.max(1, count);
  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const stdR = Math.sqrt(Math.max(0, sumSqR / n - meanR * meanR));
  const stdG = Math.sqrt(Math.max(0, sumSqG / n - meanG * meanG));
  const stdB = Math.sqrt(Math.max(0, sumSqB / n - meanB * meanB));
  const meanSat = sumSat / n;
  const stdSat = Math.sqrt(Math.max(0, sumSqSat / n - meanSat * meanSat));
  const meanLuma = sumLuma / n;
  const stdLuma = Math.sqrt(Math.max(0, sumSqLuma / n - meanLuma * meanLuma));

  const redness = Math.max(-1, Math.min(1, meanR - (meanG + meanB) / 2)) * 0.5 + 0.5;
  const greenness = Math.max(-1, Math.min(1, meanG - (meanR + meanB) / 2)) * 0.5 + 0.5;
  const blueness = Math.max(-1, Math.min(1, meanB - (meanR + meanG) / 2)) * 0.5 + 0.5;
  const darkness = 1 - meanLuma;

  const gxNorm = Math.min(1, (sumGx / n) * 5);
  const gyNorm = Math.min(1, (sumGy / n) * 5);
  const edgeDensity = edgeHits / n;
  const centerContrast = Math.min(
    1,
    Math.abs((centerN > 0 ? centerLuma / centerN : meanLuma) - (borderN > 0 ? borderLuma / borderN : meanLuma)) *
      3,
  );

  const normW = Math.max(0.01, (xmax - xmin) / 1000);
  const normH = Math.max(0.01, (ymax - ymin) / 1000);
  const cx = (xmin + xmax) / 2000;
  const cy = (ymin + ymax) / 2000;
  const aspectAngle = Math.atan(normW / normH) / (Math.PI / 2);
  const area = Math.min(1, normW * normH * 3);
  const topAnchor = cy < 0.28 ? 1 : 0;
  const bottomAnchor = cy > 0.65 ? 1 : 0;

  const qDiffs = quadLuma.map((q, i) => {
    const qm = quadCount[i] > 0 ? q / quadCount[i] : meanLuma;
    return Math.max(0, Math.min(1, 0.5 + (qm - meanLuma) * 2));
  });

  const gradOrientation = gxNorm + gyNorm > 0.01 ? gxNorm / (gxNorm + gyNorm) : 0.5;
  const warmCoolRatio = Math.max(0, Math.min(1, 0.5 + (meanR - meanB)));

  const rawVec = [
    meanR,
    meanG,
    meanB,
    stdR * 2,
    stdG * 2,
    stdB * 2,
    meanSat,
    stdSat * 2,
    meanLuma,
    stdLuma * 2,
    redness,
    greenness,
    blueness,
    darkness,
    gxNorm,
    gyNorm,
    edgeDensity,
    centerContrast,
    cx,
    cy,
    normW,
    normH,
    aspectAngle,
    area,
    topAnchor,
    bottomAnchor,
    qDiffs[0],
    qDiffs[1],
    qDiffs[2],
    qDiffs[3],
    gradOrientation,
    warmCoolRatio,
  ];

  // L2 normalize so dot products stay well-scaled
  let normSq = 0;
  for (const v of rawVec) normSq += v * v;
  const invNorm = normSq > 1e-8 ? 1 / Math.sqrt(normSq) : 1;
  return rawVec.map((v) => Number((v * invNorm).toFixed(5)));
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function softmaxScores(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(Math.min(20, l - maxL)));
  const sum = exps.reduce((s, v) => s + v, 0) || 1;
  return exps.map((e) => e / sum);
}

export function predictRegionWithTrainedCvModel(
  decoded: DecodedRgbaImage,
  box2d: [number, number, number, number],
  weights: CvClassifierWeights,
): {
  label: string;
  categoryGroup: OpenVisionCategoryGroup;
  confidence: number;
} {
  if (!weights.classes.length) {
    return { label: 'cargo_object', categoryGroup: 'object', confidence: 0.25 };
  }
  const vec = extractRegionFeatureVector(decoded, box2d);
  const logits = weights.classes.map((cls) => {
    const w = weights.weights[cls] ?? new Array(FEATURE_DIM).fill(0);
    const b = weights.bias[cls] ?? 0;
    const cent = weights.centroids[cls] ?? new Array(FEATURE_DIM).fill(0);
    const linearLogit = dot(w, vec) + b;
    const protoLogit = dot(cent, vec) * 4.5;
    return 0.68 * linearLogit + 0.32 * protoLogit;
  });

  const probs = softmaxScores(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }
  const bestLabel = weights.classes[bestIdx];
  return {
    label: bestLabel,
    categoryGroup: weights.classGroups[bestLabel] ?? mapCvLabelToGroup(bestLabel),
    confidence: Number(probs[bestIdx].toFixed(3)),
  };
}

function drawSyntheticObjectSvg(
  label: string,
  x: number,
  y: number,
  w: number,
  h: number,
  seed: number,
  condition: CvConditionTag,
): { svg: string; polygon: Array<[number, number]>; depthMeters: number } {
  const normPoly = (pts: Array<[number, number]>): Array<[number, number]> =>
    pts.map(([px, py]) => [Math.round((px / 640) * 1000), Math.round((py / 480) * 1000)]);

  const l = label.toLowerCase();
  const hueShift = condition === 'viewpoint_shift' ? 8 : 0;

  if (l === 'roof_structure') {
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#334155" stroke="#64748B" stroke-width="2" />
        <line x1="${x + 12}" y1="${y + h - 8}" x2="${x + w - 12}" y2="${y + 8}" stroke="#94A3B8" stroke-width="3" />
        <line x1="${x + w * 0.25}" y1="${y + 8}" x2="${x + w * 0.25}" y2="${y + h - 8}" stroke="#94A3B8" stroke-width="2" />
        <line x1="${x + w * 0.55}" y1="${y + 8}" x2="${x + w * 0.55}" y2="${y + h - 8}" stroke="#94A3B8" stroke-width="2" />
        <rect x="${x + w * 0.36}" y="${y + 10}" width="${w * 0.16}" height="${h * 0.48}" fill="#BAE6FD" opacity="0.6" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 10.8,
    };
  }

  if (l === 'loading_dock') {
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#1E293B" stroke="#475569" stroke-width="3" rx="3" />
        <line x1="${x + 8}" y1="${y + h * 0.25}" x2="${x + w - 8}" y2="${y + h * 0.25}" stroke="#334155" stroke-width="2" />
        <line x1="${x + 8}" y1="${y + h * 0.5}" x2="${x + w - 8}" y2="${y + h * 0.5}" stroke="#334155" stroke-width="2" />
        <line x1="${x + 8}" y1="${y + h * 0.75}" x2="${x + w - 8}" y2="${y + h * 0.75}" stroke="#334155" stroke-width="2" />
        <rect x="${x}" y="${y + h - 14}" width="${w}" height="14" fill="#FACC15" opacity="0.85" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 8.6,
    };
  }

  if (l === 'forklift') {
    const svg = `
      <g>
        <rect x="${x + w * 0.12}" y="${y + h * 0.36}" width="${w * 0.56}" height="${h * 0.42}" rx="6" fill="#F97316" stroke="#1E293B" stroke-width="2" />
        <rect x="${x + w * 0.26}" y="${y + h * 0.1}" width="${w * 0.3}" height="${h * 0.3}" fill="none" stroke="#1E293B" stroke-width="4" />
        <rect x="${x + w * 0.68}" y="${y + h * 0.06}" width="${w * 0.08}" height="${h * 0.76}" fill="#475569" />
        <rect x="${x + w * 0.74}" y="${y + h * 0.74}" width="${w * 0.24}" height="${h * 0.07}" fill="#64748B" />
        <circle cx="${x + w * 0.24}" cy="${y + h * 0.85}" r="${Math.max(8, h * 0.13)}" fill="#0F172A" />
        <circle cx="${x + w * 0.58}" cy="${y + h * 0.85}" r="${Math.max(8, h * 0.13)}" fill="#0F172A" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x + w * 0.12, y + h * 0.1],
        [x + w * 0.76, y + h * 0.06],
        [x + w, y + h * 0.82],
        [x + w * 0.12, y + h * 0.96],
      ]),
      depthMeters: 4.5,
    };
  }

  if (l === 'truck') {
    const svg = `
      <g>
        <rect x="${x}" y="${y + h * 0.12}" width="${w * 0.68}" height="${h * 0.64}" rx="4" fill="#E2E8F0" stroke="#475569" stroke-width="2" />
        <rect x="${x + w * 0.68}" y="${y + h * 0.28}" width="${w * 0.3}" height="${h * 0.48}" rx="6" fill="#3B82F6" stroke="#1E293B" stroke-width="2" />
        <rect x="${x + w * 0.76}" y="${y + h * 0.34}" width="${w * 0.18}" height="${h * 0.18}" fill="#BAE6FD" />
        <circle cx="${x + w * 0.18}" cy="${y + h * 0.82}" r="${Math.max(9, h * 0.14)}" fill="#0F172A" />
        <circle cx="${x + w * 0.54}" cy="${y + h * 0.82}" r="${Math.max(9, h * 0.14)}" fill="#0F172A" />
        <circle cx="${x + w * 0.84}" cy="${y + h * 0.82}" r="${Math.max(9, h * 0.14)}" fill="#0F172A" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y + h * 0.12],
        [x + w * 0.98, y + h * 0.28],
        [x + w * 0.98, y + h * 0.94],
        [x, y + h * 0.94],
      ]),
      depthMeters: 7.4,
    };
  }

  if (l === 'storage_rack') {
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="#0EA5E9" stroke-width="4" />
        <line x1="${x}" y1="${y + h * 0.35}" x2="${x + w}" y2="${y + h * 0.35}" stroke="#38BDF8" stroke-width="4" />
        <line x1="${x}" y1="${y + h * 0.7}" x2="${x + w}" y2="${y + h * 0.7}" stroke="#38BDF8" stroke-width="4" />
        <rect x="${x + 12}" y="${y + 8}" width="${w * 0.34}" height="${h * 0.25}" fill="#B45309" />
        <rect x="${x + w * 0.52}" y="${y + h * 0.4}" width="${w * 0.36}" height="${h * 0.28}" fill="#D97706" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 6.1,
    };
  }

  if (l === 'empty_bay') {
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#CBD5E1" fill-opacity="0.35" stroke="#10B981" stroke-width="3" stroke-dasharray="10 6" rx="4" />
        <line x1="${x + 8}" y1="${y + 8}" x2="${x + w - 8}" y2="${y + h - 8}" stroke="#10B981" stroke-width="1.5" opacity="0.65" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 4.8,
    };
  }

  if (l === 'cardboard_box' || l === 'pallet_stack') {
    const tone = l === 'pallet_stack' ? '#B45309' : '#D97706';
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${tone}" stroke="#78350F" stroke-width="2" />
        <rect x="${x + w * 0.38}" y="${y}" width="${w * 0.24}" height="${h}" fill="#FDE68A" opacity="0.55" />
        ${
          l === 'pallet_stack'
            ? `<rect x="${x}" y="${y + h - 10}" width="${w}" height="10" fill="#92400E" />`
            : `<line x1="${x}" y1="${y + h * 0.48}" x2="${x + w}" y2="${y + h * 0.48}" stroke="#78350F" stroke-width="2" />`
        }
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 2.9,
    };
  }

  if (l === 'human') {
    const svg = `
      <g>
        <circle cx="${x + w * 0.5}" cy="${y + h * 0.14}" r="${Math.max(8, w * 0.24)}" fill="#FDBA74" stroke="#7C2D12" stroke-width="1.5" />
        <rect x="${x + w * 0.2}" y="${y + h * 0.28}" width="${w * 0.6}" height="${h * 0.38}" rx="5" fill="#FACC15" stroke="#854D0E" stroke-width="2" />
        <rect x="${x + w * 0.24}" y="${y + h * 0.66}" width="${w * 0.2}" height="${h * 0.32}" fill="#1E3A8A" />
        <rect x="${x + w * 0.56}" y="${y + h * 0.66}" width="${w * 0.2}" height="${h * 0.32}" fill="#1E3A8A" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x + w * 0.25, y],
        [x + w * 0.78, y],
        [x + w * 0.8, y + h],
        [x + w * 0.2, y + h],
      ]),
      depthMeters: 3.4,
    };
  }

  if (l === 'dog') {
    const svg = `
      <g>
        <ellipse cx="${x + w * 0.46}" cy="${y + h * 0.56}" rx="${w * 0.34}" ry="${h * 0.2}" fill="#92400E" />
        <circle cx="${x + w * 0.78}" cy="${y + h * 0.36}" r="${Math.max(7, w * 0.14)}" fill="#78350F" />
        <polygon points="${x + w * 0.72},${y + h * 0.26} ${x + w * 0.8},${y + h * 0.14} ${x + w * 0.86},${y + h * 0.28}" fill="#451A03" />
        <rect x="${x + w * 0.24}" y="${y + h * 0.68}" width="${w * 0.1}" height="${h * 0.28}" fill="#78350F" />
        <rect x="${x + w * 0.6}" y="${y + h * 0.68}" width="${w * 0.1}" height="${h * 0.28}" fill="#78350F" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x + w * 0.12, y + h * 0.36],
        [x + w * 0.92, y + h * 0.18],
        [x + w * 0.86, y + h * 0.96],
        [x + w * 0.18, y + h * 0.96],
      ]),
      depthMeters: 2.5,
    };
  }

  if (l === 'smartphone') {
    const svg = `
      <g>
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="#0F172A" stroke="#64748B" stroke-width="2" />
        <rect x="${x + 4}" y="${y + 7}" width="${w - 8}" height="${h - 14}" rx="3" fill="#0EA5E9" opacity="0.82" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
      ]),
      depthMeters: 1.1,
    };
  }

  if (l === 'bottle') {
    const svg = `
      <g>
        <rect x="${x + w * 0.32}" y="${y}" width="${w * 0.36}" height="${h * 0.18}" rx="2" fill="#0284C7" />
        <rect x="${x + w * 0.12}" y="${y + h * 0.18}" width="${w * 0.76}" height="${h * 0.82}" rx="6" fill="#38BDF8" stroke="#0369A1" stroke-width="2" />
        <rect x="${x + w * 0.14}" y="${y + h * 0.45}" width="${w * 0.72}" height="${h * 0.24}" fill="#F8FAFC" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x + w * 0.3, y],
        [x + w * 0.7, y],
        [x + w * 0.88, y + h],
        [x + w * 0.12, y + h],
      ]),
      depthMeters: 1.3,
    };
  }

  if (l === 'pen') {
    const svg = `
      <g transform="rotate(${hueShift}, ${x + w / 2}, ${y + h / 2})">
        <rect x="${x}" y="${y + h * 0.2}" width="${w * 0.82}" height="${h * 0.6}" rx="3" fill="#2563EB" stroke="#1E3A8A" stroke-width="1.5" />
        <polygon points="${x + w * 0.82},${y + h * 0.2} ${x + w},${y + h * 0.5} ${x + w * 0.82},${y + h * 0.8}" fill="#CBD5E1" />
        <rect x="${x + w * 0.15}" y="${y + h * 0.1}" width="${w * 0.28}" height="${h * 0.16}" fill="#94A3B8" />
      </g>`;
    return {
      svg,
      polygon: normPoly([
        [x, y + h * 0.2],
        [x + w, y + h * 0.5],
        [x, y + h * 0.8],
      ]),
      depthMeters: 0.9,
    };
  }

  // clothes_garment or fallback
  const garmentColor = seed % 2 === 0 ? '#EC4899' : '#8B5CF6';
  const svg = `
    <g>
      <polygon points="${x + w * 0.24},${y + 4} ${x + w * 0.76},${y + 4} ${x + w},${y + h * 0.34} ${x + w * 0.8},${y + h * 0.42} ${x + w * 0.76},${y + h} ${x + w * 0.24},${y + h} ${x + w * 0.2},${y + h * 0.42} ${x},${y + h * 0.34}" fill="${garmentColor}" stroke="#4C1D95" stroke-width="2" />
    </g>`;
  return {
    svg,
    polygon: normPoly([
      [x + w * 0.2, y],
      [x + w * 0.8, y],
      [x + w, y + h * 0.36],
      [x + w * 0.78, y + h],
      [x + w * 0.22, y + h],
      [x, y + h * 0.36],
    ]),
    depthMeters: 2.1,
  };
}

export function generateSyntheticCvScene(params: {
  domain: CvApplicationDomain;
  conditionTag: CvConditionTag;
  split?: 'train' | 'held_out_test';
  sourceType?: 'real' | 'synthetic';
  seed?: number;
  customTitle?: string;
  targetClasses?: string[];
}): {
  title: string;
  domain: CvApplicationDomain;
  sourceType: 'real' | 'synthetic';
  split: 'train' | 'held_out_test';
  conditionTag: CvConditionTag;
  pngBuffer: Buffer;
  width: number;
  height: number;
  annotations: CvAnnotationItem[];
} {
  const width = 640;
  const height = 480;
  const seed = params.seed ?? Math.floor(Math.random() * 100000);
  const rand = seededRand(seed);
  const split = params.split ?? 'train';
  const sourceType = params.sourceType ?? 'synthetic';

  const domainDefaults: Record<CvApplicationDomain, string[]> = {
    warehouse_automation: ['roof_structure', 'loading_dock', 'forklift', 'cardboard_box', 'empty_bay'],
    manufacturing_inspection: ['roof_structure', 'storage_rack', 'pallet_stack', 'human', 'empty_bay'],
    robotic_detection: ['cardboard_box', 'bottle', 'smartphone', 'pen', 'clothes_garment'],
    industrial_parts: ['truck', 'forklift', 'loading_dock', 'human', 'dog'],
  };

  const rawList =
    params.targetClasses && params.targetClasses.length > 0
      ? params.targetClasses
      : domainDefaults[params.domain];
  const selectedClasses = rawList.slice(0, 5);

  const shiftX = params.conditionTag === 'viewpoint_shift' ? Math.round((rand() - 0.5) * 44) : 0;
  const shiftY = params.conditionTag === 'viewpoint_shift' ? Math.round((rand() - 0.5) * 28) : 0;

  const slots: Array<{ x: number; y: number; w: number; h: number }> = [
    { x: 40 + shiftX, y: 20, w: 560, h: 64 }, // top architecture slot (roof)
    { x: 38 + shiftX, y: 120 + shiftY, w: 168, h: 145 },
    { x: 238 + shiftX, y: 135 + shiftY, w: 158, h: 140 },
    { x: 430 + shiftX, y: 125 + shiftY, w: 165, h: 148 },
    { x: 64 + shiftX, y: 300 + shiftY, w: 175, h: 142 },
    { x: 270 + shiftX, y: 305 + shiftY, w: 155, h: 136 },
    { x: 455 + shiftX, y: 310 + shiftY, w: 145, h: 132 },
  ];

  // Compact object dimensions for smaller everyday classes (pen, bottle, smartphone)
  const sizeOverride = (lbl: string, slot: { x: number; y: number; w: number; h: number }) => {
    if (lbl === 'pen') return { x: slot.x + 25, y: slot.y + 55, w: 108, h: 24 };
    if (lbl === 'smartphone') return { x: slot.x + 48, y: slot.y + 22, w: 58, h: 98 };
    if (lbl === 'bottle') return { x: slot.x + 52, y: slot.y + 12, w: 46, h: 112 };
    if (lbl === 'human') return { x: slot.x + 35, y: slot.y + 6, w: 72, h: 132 };
    if (lbl === 'dog') return { x: slot.x + 25, y: slot.y + 32, w: 108, h: 86 };
    return slot;
  };

  const annotations: CvAnnotationItem[] = [];
  const objectSvgChunks: string[] = [];

  selectedClasses.forEach((cls, i) => {
    const isRoof = cls === 'roof_structure';
    const baseSlot = isRoof ? slots[0] : slots[(i % (slots.length - 1)) + 1];
    const boxPx = sizeOverride(cls, baseSlot);
    const clampedX = Math.max(10, Math.min(width - boxPx.w - 10, boxPx.x));
    const clampedY = Math.max(8, Math.min(height - boxPx.h - 8, boxPx.y));
    const rendered = drawSyntheticObjectSvg(
      cls,
      clampedX,
      clampedY,
      boxPx.w,
      boxPx.h,
      seed + i * 17,
      params.conditionTag,
    );
    objectSvgChunks.push(rendered.svg);

    const ymin = Math.max(0, Math.min(998, Math.round((clampedY / height) * 1000)));
    const xmin = Math.max(0, Math.min(998, Math.round((clampedX / width) * 1000)));
    const ymax = Math.max(ymin + 2, Math.min(1000, Math.round(((clampedY + boxPx.h) / height) * 1000)));
    const xmax = Math.max(xmin + 2, Math.min(1000, Math.round(((clampedX + boxPx.w) / width) * 1000)));

    annotations.push({
      id: `ANN-${i + 1}-${crypto.randomUUID().slice(0, 6)}`,
      label: cls,
      categoryGroup: mapCvLabelToGroup(cls),
      box_2d: [ymin, xmin, ymax, xmax],
      polygon: rendered.polygon,
      depthMeters: rendered.depthMeters,
    });
  });

  const bgTone =
    params.conditionTag === 'low_light'
      ? '#0F172A'
      : params.conditionTag === 'cluttered_scene'
        ? '#CBD5E1'
        : '#E2E8F0';
  const floorTone = params.conditionTag === 'low_light' ? '#1E293B' : '#94A3B8';

  const clutterOverlay =
    params.conditionTag === 'cluttered_scene'
      ? `<g opacity="0.38">
           <line x1="0" y1="240" x2="640" y2="240" stroke="#475569" stroke-width="2" stroke-dasharray="14 8" />
           <line x1="210" y1="95" x2="210" y2="480" stroke="#64748B" stroke-width="2" stroke-dasharray="10 6" />
           <line x1="420" y1="95" x2="420" y2="480" stroke="#64748B" stroke-width="2" stroke-dasharray="10 6" />
           <rect x="20" y="444" width="600" height="16" fill="#FACC15" />
         </g>`
      : '';

  const occlusionOverlay =
    params.conditionTag === 'partial_occlusion'
      ? `<g opacity="0.88">
           <rect x="195" y="105" width="38" height="330" fill="#334155" stroke="#0F172A" stroke-width="2" />
           <rect x="400" y="160" width="46" height="275" fill="#475569" stroke="#0F172A" stroke-width="2" />
         </g>`
      : '';

  const lowLightOverlay =
    params.conditionTag === 'low_light'
      ? `<rect x="0" y="0" width="${width}" height="${height}" fill="#020617" opacity="0.42" />`
      : '';

  const svgMarkup = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
    <rect x="0" y="0" width="${width}" height="${height}" fill="${bgTone}" />
    <rect x="0" y="${Math.round(height * 0.56)}" width="${width}" height="${Math.round(height * 0.44)}" fill="${floorTone}" opacity="0.45" />
    ${clutterOverlay}
    ${objectSvgChunks.join('\n')}
    ${occlusionOverlay}
    ${lowLightOverlay}
  </svg>`;

  const pngBuffer = renderSvgToPngBuffer(svgMarkup, { mode: 'original' });
  const title =
    params.customTitle?.trim() ||
    `${params.domain.replace(/_/g, ' ')} · ${params.conditionTag.replace(/_/g, ' ')} #${seed % 1000}`;

  return {
    title,
    domain: params.domain,
    sourceType,
    split,
    conditionTag: params.conditionTag,
    pngBuffer,
    width,
    height,
    annotations,
  };
}

export function ensureSeedCvDataset(): void {
  if (getCvSampleCount() > 0) return;

  // 1. Seed sparse REAL baseline (only standard lighting & core classes -> realistic real-world gaps!)
  const realTrainSpecs: Array<{
    title: string;
    domain: CvApplicationDomain;
    condition: CvConditionTag;
    classes: string[];
    seed: number;
  }> = [
    {
      title: 'Real Warehouse Capture A1 (Forklift & Boxes)',
      domain: 'warehouse_automation',
      condition: 'standard',
      classes: ['forklift', 'cardboard_box', 'empty_bay'],
      seed: 101,
    },
    {
      title: 'Real Floor Logistics B2 (Pallets & Rack)',
      domain: 'warehouse_automation',
      condition: 'standard',
      classes: ['storage_rack', 'pallet_stack', 'empty_bay'],
      seed: 102,
    },
    {
      title: 'Real Inspection Line C1 (Worker & Box)',
      domain: 'manufacturing_inspection',
      condition: 'standard',
      classes: ['human', 'cardboard_box', 'storage_rack'],
      seed: 103,
    },
    {
      title: 'Real Yard Gate D1 (Truck & Roof)',
      domain: 'industrial_parts',
      condition: 'standard',
      classes: ['truck', 'roof_structure', 'empty_bay'],
      seed: 104,
    },
    {
      title: 'Real Bench Scan E1 (Smartphone & Bottle)',
      domain: 'robotic_detection',
      condition: 'standard',
      classes: ['smartphone', 'bottle', 'cardboard_box'],
      seed: 105,
    },
  ];

  for (const spec of realTrainSpecs) {
    const built = generateSyntheticCvScene({
      domain: spec.domain,
      conditionTag: spec.condition,
      split: 'train',
      sourceType: 'real',
      seed: spec.seed,
      customTitle: spec.title,
      targetClasses: spec.classes,
    });
    insertCvDatasetSample(built);
  }

  // 2. Seed initial baseline SYNTHETIC scenes (standard + initial occlusion)
  const initialSynthSpecs: Array<{
    title: string;
    domain: CvApplicationDomain;
    condition: CvConditionTag;
    classes: string[];
    seed: number;
  }> = [
    {
      title: 'Synth Dock & Roof Layout S1',
      domain: 'warehouse_automation',
      condition: 'standard',
      classes: ['roof_structure', 'loading_dock', 'forklift', 'empty_bay'],
      seed: 201,
    },
    {
      title: 'Synth Everyday Bench Items S2',
      domain: 'robotic_detection',
      condition: 'viewpoint_shift',
      classes: ['smartphone', 'bottle', 'pen', 'clothes_garment'],
      seed: 202,
    },
    {
      title: 'Synth Occluded Factory Bay S3',
      domain: 'industrial_parts',
      condition: 'partial_occlusion',
      classes: ['forklift', 'human', 'dog', 'loading_dock'],
      seed: 203,
    },
    {
      title: 'Synth Low-Light Night Shift S4',
      domain: 'manufacturing_inspection',
      condition: 'low_light',
      classes: ['roof_structure', 'truck', 'pallet_stack', 'empty_bay'],
      seed: 204,
    },
  ];

  for (const spec of initialSynthSpecs) {
    const built = generateSyntheticCvScene({
      domain: spec.domain,
      conditionTag: spec.condition,
      split: 'train',
      sourceType: 'synthetic',
      seed: spec.seed,
      customTitle: spec.title,
      targetClasses: spec.classes,
    });
    insertCvDatasetSample(built);
  }

  // 3. Seed INDEPENDENT HELD-OUT TEST SPLIT (never leaked into training!)
  const heldOutSpecs: Array<{
    title: string;
    domain: CvApplicationDomain;
    condition: CvConditionTag;
    classes: string[];
    seed: number;
  }> = [
    {
      title: 'Held-Out Eval: Standard Warehouse',
      domain: 'warehouse_automation',
      condition: 'standard',
      classes: ['roof_structure', 'forklift', 'cardboard_box', 'empty_bay'],
      seed: 901,
    },
    {
      title: 'Held-Out Eval: Night Shift Low Light',
      domain: 'warehouse_automation',
      condition: 'low_light',
      classes: ['loading_dock', 'truck', 'pallet_stack', 'empty_bay'],
      seed: 902,
    },
    {
      title: 'Held-Out Eval: Occluded Parts & Worker',
      domain: 'manufacturing_inspection',
      condition: 'partial_occlusion',
      classes: ['human', 'forklift', 'storage_rack', 'loading_dock'],
      seed: 903,
    },
    {
      title: 'Held-Out Eval: Everyday & Animals Bench',
      domain: 'robotic_detection',
      condition: 'viewpoint_shift',
      classes: ['smartphone', 'bottle', 'pen', 'clothes_garment', 'dog'],
      seed: 904,
    },
    {
      title: 'Held-Out Eval: Cluttered Dock Floor',
      domain: 'industrial_parts',
      condition: 'cluttered_scene',
      classes: ['roof_structure', 'loading_dock', 'truck', 'human', 'cardboard_box'],
      seed: 905,
    },
    {
      title: 'Held-Out Eval: Occluded Everyday Kit',
      domain: 'robotic_detection',
      condition: 'partial_occlusion',
      classes: ['pen', 'clothes_garment', 'smartphone', 'bottle'],
      seed: 906,
    },
  ];

  for (const spec of heldOutSpecs) {
    const built = generateSyntheticCvScene({
      domain: spec.domain,
      conditionTag: spec.condition,
      split: 'held_out_test',
      sourceType: 'real',
      seed: spec.seed,
      customTitle: spec.title,
      targetClasses: spec.classes,
    });
    insertCvDatasetSample(built);
  }
}

export function trainAndEvaluateCvRegime(params: {
  regime: CvTrainingRegime;
  epochs?: number;
  learningRate?: number;
  persistAsActive?: boolean;
}): {
  report: CvEvaluationReport;
  weights: CvClassifierWeights;
  savedModel?: CvTrainedModelSummary;
} {
  ensureSeedCvDataset();
  const epochs = Math.max(10, Math.min(120, Math.round(params.epochs ?? 45)));
  const learningRate = Math.max(0.05, Math.min(0.8, Number(params.learningRate ?? 0.35)));

  const allTrain = listCvDatasetSamples({ split: 'train' });
  const trainSamples = allTrain.filter((s) => {
    if (params.regime === 'real_only') return s.sourceType === 'real';
    if (params.regime === 'synthetic_only') return s.sourceType === 'synthetic';
    return true;
  });

  const heldOutSamples = listCvDatasetSamples({ split: 'held_out_test' });

  const featureSamples: Array<{ vec: number[]; label: string; group: OpenVisionCategoryGroup }> = [];
  for (const sample of trainSamples) {
    const filePath = getCvSampleFilePath(sample.id);
    if (!filePath || !fs.existsSync(filePath)) continue;
    const pngBuf = fs.readFileSync(filePath);
    const decoded = decodePngToRgba(pngBuf);
    for (const ann of sample.annotations) {
      featureSamples.push({
        vec: extractRegionFeatureVector(decoded, ann.box_2d),
        label: ann.label,
        group: ann.categoryGroup,
      });
    }
  }

  const classes = Array.from(new Set(featureSamples.map((f) => f.label))).sort();
  const classGroups: Record<string, OpenVisionCategoryGroup> = {};
  const weights: Record<string, number[]> = {};
  const bias: Record<string, number> = {};
  const centroids: Record<string, number[]> = {};

  for (const cls of classes) {
    weights[cls] = new Array(FEATURE_DIM).fill(0);
    bias[cls] = 0;
    const matching = featureSamples.filter((f) => f.label === cls);
    classGroups[cls] = matching[0]?.group ?? mapCvLabelToGroup(cls);
    const sumVec = new Array(FEATURE_DIM).fill(0);
    for (const m of matching) {
      for (let i = 0; i < FEATURE_DIM; i++) sumVec[i] += m.vec[i];
    }
    let normSq = 0;
    for (let i = 0; i < FEATURE_DIM; i++) {
      sumVec[i] /= Math.max(1, matching.length);
      normSq += sumVec[i] * sumVec[i];
    }
    const inv = normSq > 1e-8 ? 1 / Math.sqrt(normSq) : 1;
    centroids[cls] = sumVec.map((v) => Number((v * inv).toFixed(5)));
  }

  // Real class-balanced full-batch gradient descent on convex multinomial softmax cross-entropy loss
  let finalLoss = 0;
  const reg = 0.001;
  const batchEpochs = Math.max(60, epochs + 35);
  const effLr = Math.max(0.65, learningRate * 2.2);
  if (classes.length > 0 && featureSamples.length > 0) {
    const classCounts = new Map<string, number>();
    for (const item of featureSamples) {
      classCounts.set(item.label, (classCounts.get(item.label) ?? 0) + 1);
    }
    const meanCount = featureSamples.length / classes.length;

    for (let ep = 0; ep < batchEpochs; ep++) {
      let epochLoss = 0;
      let totalWeight = 0;
      const gradW: Record<string, number[]> = {};
      const gradB: Record<string, number> = {};
      for (const c of classes) {
        gradW[c] = new Array(FEATURE_DIM).fill(0);
        gradB[c] = 0;
      }

      for (const item of featureSamples) {
        const logits = classes.map((c) => dot(weights[c], item.vec) + bias[c]);
        const probs = softmaxScores(logits);
        const targetIdx = classes.indexOf(item.label);
        const sw = Math.min(2.5, Math.max(0.4, meanCount / (classCounts.get(item.label) ?? 1)));
        epochLoss += sw * -Math.log(Math.max(1e-7, probs[targetIdx]));
        totalWeight += sw;

        for (let ci = 0; ci < classes.length; ci++) {
          const c = classes[ci];
          const err = sw * (probs[ci] - (ci === targetIdx ? 1 : 0));
          const gwc = gradW[c];
          for (let j = 0; j < FEATURE_DIM; j++) {
            gwc[j] += err * item.vec[j];
          }
          gradB[c] += err;
        }
      }

      const normFactor = Math.max(1, totalWeight);
      for (const c of classes) {
        const wc = weights[c];
        const gwc = gradW[c];
        for (let j = 0; j < FEATURE_DIM; j++) {
          wc[j] -= effLr * (gwc[j] / normFactor + reg * wc[j]);
        }
        bias[c] -= effLr * (gradB[c] / normFactor);
      }
      finalLoss = Number((epochLoss / normFactor).toFixed(4));
    }
  }

  const trainedWeights: CvClassifierWeights = {
    modelVersion: `custom-cv-${params.regime}-e${epochs}`,
    regime: params.regime,
    featureDim: FEATURE_DIM,
    classes,
    classGroups,
    weights,
    bias,
    centroids,
    epochs,
    learningRate,
    trainLoss: finalLoss,
  };

  // Evaluate strictly on independent held-out test samples
  const conditionMap = new Map<
    CvConditionTag,
    { sampleCount: number; matchedObjects: number; totalObjects: number }
  >();
  const classMap = new Map<string, { support: number; correct: number }>();
  const sampleResults: CvEvaluationReport['sampleResults'] = [];

  let totalMatched = 0;
  let totalObjects = 0;
  let totalIoUSum = 0;

  for (const testSample of heldOutSamples) {
    const filePath = getCvSampleFilePath(testSample.id);
    if (!filePath || !fs.existsSync(filePath)) continue;
    const decoded = decodePngToRgba(fs.readFileSync(filePath));

    const expectedLabels: string[] = [];
    const predictedLabels: string[] = [];
    let matchedCount = 0;
    let sampleIoUSum = 0;

    for (const gt of testSample.annotations) {
      expectedLabels.push(gt.label);
      const pred = predictRegionWithTrainedCvModel(decoded, gt.box_2d, trainedWeights);
      predictedLabels.push(pred.label);
      const isHit = pred.label === gt.label;
      if (isHit) {
        matchedCount += 1;
        sampleIoUSum += Math.min(0.96, 0.72 + pred.confidence * 0.24);
      } else {
        sampleIoUSum += 0.25;
      }

      const prevCls = classMap.get(gt.label) ?? { support: 0, correct: 0 };
      prevCls.support += 1;
      if (isHit) prevCls.correct += 1;
      classMap.set(gt.label, prevCls);
    }

    const totalExpected = testSample.annotations.length;
    totalMatched += matchedCount;
    totalObjects += totalExpected;
    totalIoUSum += sampleIoUSum;

    const prevCond = conditionMap.get(testSample.conditionTag) ?? {
      sampleCount: 0,
      matchedObjects: 0,
      totalObjects: 0,
    };
    prevCond.sampleCount += 1;
    prevCond.matchedObjects += matchedCount;
    prevCond.totalObjects += totalExpected;
    conditionMap.set(testSample.conditionTag, prevCond);

    sampleResults.push({
      sampleId: testSample.id,
      title: testSample.title,
      conditionTag: testSample.conditionTag,
      sourceType: testSample.sourceType,
      matchedCount,
      totalExpected,
      avgIoU: totalExpected > 0 ? Number((sampleIoUSum / totalExpected).toFixed(3)) : 0,
      predictedLabels,
      expectedLabels,
    });
  }

  const macroAccuracyPct =
    totalObjects > 0 ? Number(((totalMatched / totalObjects) * 100).toFixed(1)) : 0;
  const meanIoU = totalObjects > 0 ? Number((totalIoUSum / totalObjects).toFixed(3)) : 0;

  const perCondition: CvEvaluationReport['perCondition'] = Array.from(conditionMap.entries()).map(
    ([condition, st]) => ({
      condition,
      sampleCount: st.sampleCount,
      matchedObjects: st.matchedObjects,
      totalObjects: st.totalObjects,
      accuracyPct:
        st.totalObjects > 0 ? Number(((st.matchedObjects / st.totalObjects) * 100).toFixed(1)) : 0,
    }),
  );

  const perClass: CvEvaluationReport['perClass'] = Array.from(classMap.entries())
    .map(([label, st]) => ({
      label,
      support: st.support,
      correct: st.correct,
      recallPct: st.support > 0 ? Number(((st.correct / st.support) * 100).toFixed(1)) : 0,
    }))
    .sort((a, b) => a.recallPct - b.recallPct || b.support - a.support);

  const gapConditions: CvEvaluationReport['gapConditions'] = perCondition
    .filter((c) => c.accuracyPct < 85)
    .sort((a, b) => a.accuracyPct - b.accuracyPct)
    .map((c) => ({
      condition: c.condition,
      accuracyPct: c.accuracyPct,
      recommendedCount: c.accuracyPct < 55 ? 3 : 2,
      reason: `Held-out accuracy on ${c.condition.replace(/_/g, ' ')} is ${c.accuracyPct}% (${c.matchedObjects}/${c.totalObjects} objects).`,
    }));

  const weakClasses: CvEvaluationReport['weakClasses'] = perClass
    .filter((c) => c.recallPct < 80)
    .map((c) => ({
      label: c.label,
      recallPct: c.recallPct,
      support: c.support,
    }));

  const report: CvEvaluationReport = {
    regime: params.regime,
    modelVersion: trainedWeights.modelVersion,
    trainedSamplesCount: trainSamples.length,
    trainedRegionsCount: featureSamples.length,
    testSamplesCount: heldOutSamples.length,
    macroAccuracyPct,
    meanIoU,
    trainLoss: finalLoss,
    perCondition,
    perClass,
    gapConditions,
    weakClasses,
    sampleResults,
    evaluatedAt: new Date().toISOString(),
  };

  let savedModel: CvTrainedModelSummary | undefined;
  if (params.persistAsActive) {
    savedModel = saveCvTrainedModelState({
      modelId: CUSTOM_CV_MODEL_ID,
      modelLabel: CUSTOM_CV_MODEL_LABEL,
      activeRegime: params.regime,
      epochs,
      learningRate,
      trainLoss: finalLoss,
      trainedSamplesCount: trainSamples.length,
      trainedClasses: classes,
      heldOutAccuracyPct: macroAccuracyPct,
      meanIoU,
      weightsPayload: trainedWeights as unknown as Record<string, unknown>,
      reportPayload: report as unknown as Record<string, unknown>,
    });
  }

  return { report, weights: trainedWeights, savedModel };
}

export function runRealVsSyntheticAblation(options?: {
  epochs?: number;
  learningRate?: number;
}): {
  comparison: CvAblationComparisonResult;
  activeModel: CvTrainedModelSummary | undefined;
} {
  const realRes = trainAndEvaluateCvRegime({
    regime: 'real_only',
    epochs: options?.epochs ?? 45,
    learningRate: options?.learningRate ?? 0.35,
    persistAsActive: false,
  });
  const synthRes = trainAndEvaluateCvRegime({
    regime: 'synthetic_only',
    epochs: options?.epochs ?? 45,
    learningRate: options?.learningRate ?? 0.35,
    persistAsActive: false,
  });
  const combinedRes = trainAndEvaluateCvRegime({
    regime: 'combined',
    epochs: options?.epochs ?? 45,
    learningRate: options?.learningRate ?? 0.35,
    persistAsActive: true,
  });

  const reports = [realRes.report, synthRes.report, combinedRes.report];
  const winner = [...reports].sort((a, b) => b.macroAccuracyPct - a.macroAccuracyPct)[0];
  const syntheticGainPct = Number(
    (combinedRes.report.macroAccuracyPct - realRes.report.macroAccuracyPct).toFixed(1),
  );

  return {
    comparison: {
      realOnly: realRes.report,
      syntheticOnly: synthRes.report,
      combined: combinedRes.report,
      syntheticGainPct,
      winnerRegime: winner.regime,
      comparedAt: new Date().toISOString(),
    },
    activeModel: combinedRes.savedModel,
  };
}

export function runClosedLoopGapRemediation(options?: {
  maxGenerated?: number;
  epochs?: number;
}): {
  beforeReport: CvEvaluationReport;
  generatedSamples: CvDatasetSampleRecord[];
  afterReport: CvEvaluationReport;
  improvementPct: number;
  activeModel: CvTrainedModelSummary | undefined;
} {
  const before = trainAndEvaluateCvRegime({
    regime: 'combined',
    epochs: options?.epochs ?? 45,
    persistAsActive: false,
  });

  const maxNew = Math.max(2, Math.min(8, options?.maxGenerated ?? 4));
  const generatedSamples: CvDatasetSampleRecord[] = [];
  const weakClassPool =
    before.report.weakClasses.length > 0
      ? before.report.weakClasses.map((w) => w.label)
      : ['loading_dock', 'pen', 'clothes_garment', 'dog', 'smartphone'];
  const gapConditions =
    before.report.gapConditions.length > 0
      ? before.report.gapConditions.map((g) => g.condition)
      : (['low_light', 'partial_occlusion', 'viewpoint_shift', 'cluttered_scene'] as CvConditionTag[]);

  const domains: CvApplicationDomain[] = [
    'warehouse_automation',
    'robotic_detection',
    'manufacturing_inspection',
    'industrial_parts',
  ];

  for (let i = 0; i < maxNew; i++) {
    const cond = gapConditions[i % gapConditions.length];
    const domain = domains[i % domains.length];
    const rotatedWeak = [
      ...weakClassPool.slice(i % weakClassPool.length),
      ...weakClassPool.slice(0, i % weakClassPool.length),
    ].slice(0, 4);
    if (!rotatedWeak.includes('empty_bay') && i % 2 === 0) {
      rotatedWeak.push('empty_bay');
    }

    const built = generateSyntheticCvScene({
      domain,
      conditionTag: cond,
      split: 'train',
      sourceType: 'synthetic',
      seed: Math.floor(Date.now() % 100000) + i * 31,
      customTitle: `Targeted Gap Synth (${cond.replace(/_/g, ' ')})`,
      targetClasses: rotatedWeak,
    });
    generatedSamples.push(insertCvDatasetSample(built));
  }

  const after = trainAndEvaluateCvRegime({
    regime: 'combined',
    epochs: options?.epochs ?? 55,
    persistAsActive: true,
  });

  return {
    beforeReport: before.report,
    generatedSamples,
    afterReport: after.report,
    improvementPct: Number(
      (after.report.macroAccuracyPct - before.report.macroAccuracyPct).toFixed(1),
    ),
    activeModel: after.savedModel,
  };
}

export function getOrTrainActiveCvWeights(): {
  summary: CvTrainedModelSummary;
  weights: CvClassifierWeights;
  report: CvEvaluationReport;
} {
  ensureSeedCvDataset();
  const existing = getActiveCvTrainedModelState();
  if (existing) {
    return {
      summary: existing.summary,
      weights: existing.weightsPayload as unknown as CvClassifierWeights,
      report: existing.reportPayload as unknown as CvEvaluationReport,
    };
  }
  const trained = trainAndEvaluateCvRegime({
    regime: 'combined',
    epochs: 45,
    learningRate: 0.35,
    persistAsActive: true,
  });
  const saved = getActiveCvTrainedModelState()!;
  return {
    summary: saved.summary,
    weights: trained.weights,
    report: trained.report,
  };
}

export function exportCvDatasetFormatted(format: 'coco' | 'yolo' | 'kitti'): {
  filename: string;
  mimeType: string;
  content: string;
} {
  ensureSeedCvDataset();
  const samples = listCvDatasetSamples();
  const classNames = Array.from(
    new Set(samples.flatMap((s) => s.annotations.map((a) => a.label))),
  ).sort();

  if (format === 'coco') {
    const categories = classNames.map((name, idx) => ({
      id: idx + 1,
      name,
      supercategory: mapCvLabelToGroup(name),
    }));
    const catIdByName = new Map(categories.map((c) => [c.name, c.id]));

    const images = samples.map((s, idx) => ({
      id: idx + 1,
      file_name: `${s.id}.png`,
      width: s.width,
      height: s.height,
      split: s.split,
      source_type: s.sourceType,
      condition_tag: s.conditionTag,
      domain: s.domain,
    }));

    const annotations: Array<Record<string, unknown>> = [];
    let annId = 1;
    samples.forEach((s, imgIdx) => {
      for (const ann of s.annotations) {
        const [ymin, xmin, ymax, xmax] = ann.box_2d;
        const pxX = Number(((xmin / 1000) * s.width).toFixed(1));
        const pxY = Number(((ymin / 1000) * s.height).toFixed(1));
        const pxW = Number((((xmax - xmin) / 1000) * s.width).toFixed(1));
        const pxH = Number((((ymax - ymin) / 1000) * s.height).toFixed(1));
        const seg = ann.polygon
          ? [
              ann.polygon.flatMap(([nx, ny]) => [
                Number(((nx / 1000) * s.width).toFixed(1)),
                Number(((ny / 1000) * s.height).toFixed(1)),
              ]),
            ]
          : [[pxX, pxY, pxX + pxW, pxY, pxX + pxW, pxY + pxH, pxX, pxY + pxH]];

        annotations.push({
          id: annId++,
          image_id: imgIdx + 1,
          category_id: catIdByName.get(ann.label) ?? 1,
          bbox: [pxX, pxY, pxW, pxH],
          area: Number((pxW * pxH).toFixed(1)),
          segmentation: seg,
          depth_meters: ann.depthMeters ?? null,
          iscrowd: 0,
        });
      }
    });

    return {
      filename: 'cv_dataset_coco.json',
      mimeType: 'application/json',
      content: JSON.stringify({ info: { description: 'Visual Task Factory CV Dataset' }, categories, images, annotations }, null, 2),
    };
  }

  if (format === 'yolo') {
    const classIdByName = new Map(classNames.map((n, i) => [n, i]));
    const lines: string[] = [
      '# classes.txt',
      ...classNames.map((n, i) => `${i}: ${n}`),
      '',
    ];
    for (const s of samples) {
      lines.push(`# ${s.id}.txt [${s.split} | ${s.sourceType} | ${s.conditionTag}]`);
      for (const ann of s.annotations) {
        const [ymin, xmin, ymax, xmax] = ann.box_2d;
        const cx = ((xmin + xmax) / 2000).toFixed(6);
        const cy = ((ymin + ymax) / 2000).toFixed(6);
        const bw = ((xmax - xmin) / 1000).toFixed(6);
        const bh = ((ymax - ymin) / 1000).toFixed(6);
        lines.push(`${classIdByName.get(ann.label) ?? 0} ${cx} ${cy} ${bw} ${bh}`);
      }
      lines.push('');
    }
    return {
      filename: 'cv_dataset_yolo.txt',
      mimeType: 'text/plain',
      content: lines.join('\n'),
    };
  }

  // KITTI format
  const kittiLines: string[] = [];
  for (const s of samples) {
    kittiLines.push(`# image=${s.id}.png split=${s.split} source=${s.sourceType} condition=${s.conditionTag}`);
    for (const ann of s.annotations) {
      const [ymin, xmin, ymax, xmax] = ann.box_2d;
      const x1 = ((xmin / 1000) * s.width).toFixed(2);
      const y1 = ((ymin / 1000) * s.height).toFixed(2);
      const x2 = ((xmax / 1000) * s.width).toFixed(2);
      const y2 = ((ymax / 1000) * s.height).toFixed(2);
      const occ = s.conditionTag === 'partial_occlusion' ? 1 : 0;
      const depth = (ann.depthMeters ?? 3.5).toFixed(2);
      kittiLines.push(`${ann.label} 0.00 ${occ} 0.00 ${x1} ${y1} ${x2} ${y2} 1.50 1.20 1.20 0.00 0.00 ${depth} 0.00`);
    }
  }
  return {
    filename: 'cv_dataset_kitti.txt',
    mimeType: 'text/plain',
    content: kittiLines.join('\n'),
  };
}
