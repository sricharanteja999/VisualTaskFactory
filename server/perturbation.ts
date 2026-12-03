import type {
  ImageResolution,
  PerturbationType,
  TaskIntegrity,
  VisualTask,
} from '../src/types/benchmark.ts';
import { renderSvgToPngBuffer } from './generator.ts';
import { GENERATOR_VERSION, runFullTaskIntegrityValidation } from './integrity.ts';

export interface PerturbationSpec {
  type: PerturbationType;
  label: string;
  description: string;
  defaultParams: Record<string, unknown>;
}

export const PERTURBATION_CATALOG: PerturbationSpec[] = [
  {
    type: 'reduced_resolution',
    label: 'Reduced Resolution',
    description: 'Downsamples rendered image dimensions to 50% scale while preserving source geometry.',
    defaultParams: { scale: 0.5 },
  },
  {
    type: 'mild_blur',
    label: 'Mild Gaussian Blur',
    description: 'Applies subtle optical defocus (sigma = 1.35px) across rendered glyphs and edges.',
    defaultParams: { stdDeviation: 1.35 },
  },
  {
    type: 'increased_noise',
    label: 'Increased Sensor Noise',
    description: 'Overlays deterministic high-frequency speckle interference across the visual canvas.',
    defaultParams: { density: 180, opacity: 0.22 },
  },
  {
    type: 'contrast_shift',
    label: 'Contrast Compression',
    description: 'Compresses dynamic tonal contrast (slope = 0.62) without altering numeric geometry.',
    defaultParams: { slope: 0.62, intercept: 0.19 },
  },
  {
    type: 'brightness_shift',
    label: 'Brightness Attenuation',
    description: 'Dims overall image luminance (gain = 0.72) to test low-exposure visual parsing.',
    defaultParams: { gain: 0.72 },
  },
  {
    type: 'color_palette_shift',
    label: 'Color Palette Shift',
    description: 'Shifts non-semantic structural palette & background accents while preserving label legibility.',
    defaultParams: { mode: 'cool_slate_shift' },
  },
  {
    type: 'font_size_reduction',
    label: 'Font Size Reduction',
    description: 'Reduces rendered text and tick label sizes by 24% to test small-OCR sensitivity.',
    defaultParams: { factor: 0.76, minPx: 9 },
  },
  {
    type: 'gridline_interference',
    label: 'Gridline Interference',
    description: 'Adds dense dashed calibration gridlines across the active visual region.',
    defaultParams: { stepPx: 32, opacity: 0.34 },
  },
  {
    type: 'visual_clutter',
    label: 'Visual Clutter',
    description: 'Injects peripheral telemetry reticles, ring markers, and crosshairs around visual primitives.',
    defaultParams: { elements: 28, opacity: 0.28 },
  },
  {
    type: 'background_variation',
    label: 'Background Variation',
    description: 'Applies a slate-gradient studio backdrop and ambient grid tint behind foreground elements.',
    defaultParams: { backdrop: 'gradient_slate' },
  },
];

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

function injectBeforeClosingSvg(svgMarkup: string, snippet: string): string {
  const idx = svgMarkup.lastIndexOf('</svg>');
  if (idx === -1) return svgMarkup;
  return `${svgMarkup.slice(0, idx)}\n${snippet}\n</svg>`;
}

function wrapInnerSvgWithFilter(svgMarkup: string, defsBlock: string, filterId: string): string {
  const openTagMatch = svgMarkup.match(/^<svg\b[^>]*>/);
  if (!openTagMatch) return svgMarkup;
  const openTag = openTagMatch[0];
  const inner = svgMarkup.slice(openTag.length, svgMarkup.lastIndexOf('</svg>'));
  return `${openTag}\n${defsBlock}\n<g filter="url(#${filterId})">\n${inner}\n</g>\n</svg>`;
}

export interface PerturbedTaskDraft {
  seed: number;
  category: VisualTask['category'];
  scenario?: VisualTask['scenario'];
  difficulty: VisualTask['difficulty'];
  questionType: VisualTask['questionType'];
  reasoningCategory: VisualTask['reasoningCategory'];
  complexity: VisualTask['complexity'];
  variation: VisualTask['variation'];
  resolution: ImageResolution;
  width: number;
  height: number;
  title: string;
  question: string;
  structuredData: Record<string, unknown>;
  groundTruth: VisualTask['groundTruth'];
  integrity: TaskIntegrity;
  parentTaskId: string;
  perturbationType: PerturbationType;
  perturbationParams: Record<string, unknown>;
  svgMarkup: string;
  pngBuffer: Buffer;
  groundTruthPreserved: boolean;
}

export function applyControlledPerturbation(
  originalTask: VisualTask,
  perturbationType: PerturbationType,
): PerturbedTaskDraft {
  const spec = PERTURBATION_CATALOG.find((p) => p.type === perturbationType);
  if (!spec) {
    throw new Error(`Unsupported perturbation type: ${perturbationType}`);
  }

  // Deep-clone structuredData and groundTruth unchanged to enforce answer invariance
  const clonedStructuredData = structuredClone(originalTask.structuredData);
  const clonedGroundTruth = structuredClone(originalTask.groundTruth);
  const rng = mulberry32((originalTask.seed ^ (perturbationType.length * 7919)) >>> 0);

  let targetWidth = originalTask.width;
  let targetHeight = originalTask.height;
  let svg = originalTask.svgMarkup;

  switch (perturbationType) {
    case 'reduced_resolution': {
      targetWidth = Math.max(400, Math.round(originalTask.width * 0.5));
      targetHeight = Math.max(300, Math.round(originalTask.height * 0.5));
      svg = svg.replace(
        /^<svg\b([^>]*)>/,
        (_full, attrs: string) =>
          `<svg${attrs
            .replace(/\bwidth="[^"]*"/, `width="${targetWidth}"`)
            .replace(/\bheight="[^"]*"/, `height="${targetHeight}"`)}>`,
      );
      break;
    }

    case 'mild_blur': {
      const defs = `<defs><filter id="vtf-blur"><feGaussianBlur stdDeviation="1.35" /></filter></defs>`;
      svg = wrapInnerSvgWithFilter(svg, defs, 'vtf-blur');
      break;
    }

    case 'contrast_shift': {
      const defs = `<defs><filter id="vtf-contrast"><feComponentTransfer><feFuncR type="linear" slope="0.62" intercept="0.19" /><feFuncG type="linear" slope="0.62" intercept="0.19" /><feFuncB type="linear" slope="0.62" intercept="0.19" /></feComponentTransfer></filter></defs>`;
      svg = wrapInnerSvgWithFilter(svg, defs, 'vtf-contrast');
      break;
    }

    case 'brightness_shift': {
      const defs = `<defs><filter id="vtf-bright"><feComponentTransfer><feFuncR type="linear" slope="0.72" intercept="0" /><feFuncG type="linear" slope="0.72" intercept="0" /><feFuncB type="linear" slope="0.72" intercept="0" /></feComponentTransfer></filter></defs>`;
      svg = wrapInnerSvgWithFilter(svg, defs, 'vtf-bright');
      break;
    }

    case 'increased_noise': {
      const specks: string[] = [];
      for (let i = 0; i < 220; i++) {
        const x = Math.round(rng() * originalTask.width);
        const y = Math.round(rng() * originalTask.height);
        const size = 1 + Math.round(rng() * 2);
        const color = rng() > 0.5 ? '#E2E8F0' : '#020617';
        specks.push(
          `<rect x="${x}" y="${y}" width="${size}" height="${size}" fill="${color}" fill-opacity="0.24" />`,
        );
      }
      svg = injectBeforeClosingSvg(svg, `<g data-perturbation="noise">${specks.join('')}</g>`);
      break;
    }

    case 'color_palette_shift': {
      // Shift container/structural accents; avoid renaming semantic geometric object colors when question references them
      svg = svg
        .replace(/#0C0E15/gi, '#121826')
        .replace(/#131622/gi, '#1B2234')
        .replace(/#23283B/gi, '#334155');
      if (originalTask.category !== 'geometric_shapes') {
        svg = svg
          .replace(/#8B5CF6/gi, '#EC4899')
          .replace(/#22D3EE/gi, '#38BDF8')
          .replace(/#6366F1/gi, '#A855F7');
      }
      break;
    }

    case 'font_size_reduction': {
      svg = svg.replace(/font-size="(\d+(?:\.\d+)?)"/g, (_m, sizeStr: string) => {
        const nextSize = Math.max(9, Math.round(Number(sizeStr) * 0.76));
        return `font-size="${nextSize}"`;
      });
      break;
    }

    case 'gridline_interference': {
      const lines: string[] = [];
      for (let x = 40; x < originalTask.width - 20; x += 34) {
        lines.push(
          `<line x1="${x}" y1="30" x2="${x}" y2="${originalTask.height - 30}" stroke="#64748B" stroke-width="0.9" stroke-dasharray="3 4" stroke-opacity="0.34" />`,
        );
      }
      for (let y = 40; y < originalTask.height - 20; y += 34) {
        lines.push(
          `<line x1="30" y1="${y}" x2="${originalTask.width - 30}" y2="${y}" stroke="#64748B" stroke-width="0.9" stroke-dasharray="3 4" stroke-opacity="0.34" />`,
        );
      }
      svg = injectBeforeClosingSvg(svg, `<g data-perturbation="gridline">${lines.join('')}</g>`);
      break;
    }

    case 'visual_clutter': {
      const clutter: string[] = [];
      for (let i = 0; i < 24; i++) {
        const cx = Math.round(48 + rng() * (originalTask.width - 96));
        const cy = Math.round(92 + rng() * (originalTask.height - 130));
        const r = 6 + Math.round(rng() * 10);
        // Use <path> instead of <circle>/<polygon> so geometric primitive element count remains untouched
        clutter.push(
          `<path d="M ${cx - r} ${cy} L ${cx + r} ${cy} M ${cx} ${cy - r} L ${cx} ${cy + r}" stroke="#475569" stroke-width="1" stroke-opacity="0.32" />`,
        );
      }
      svg = injectBeforeClosingSvg(svg, `<g data-perturbation="clutter">${clutter.join('')}</g>`);
      break;
    }

    case 'background_variation': {
      svg = svg
        .replace(/#0C0E15/gi, '#181E2E')
        .replace(/#131622/gi, '#1F273B')
        .replace(/#10131D/gi, '#1B2438');
      const bgOverlay = `<rect x="24" y="20" width="${originalTask.width - 48}" height="${originalTask.height - 40}" rx="8" fill="#38BDF8" fill-opacity="0.04" pointer-events="none" />`;
      svg = injectBeforeClosingSvg(svg, bgOverlay);
      break;
    }
  }

  const pngBuffer = renderSvgToPngBuffer(
    svg,
    perturbationType === 'reduced_resolution' ? { mode: 'width', value: targetWidth } : { mode: 'original' },
  );

  const integrity = runFullTaskIntegrityValidation({
    category: originalTask.category,
    structuredData: clonedStructuredData,
    question: originalTask.question,
    groundTruth: clonedGroundTruth,
    svgMarkup: svg,
    pngBuffer,
    expectedWidth: targetWidth,
    expectedHeight: targetHeight,
    questionTemplateId: originalTask.integrity?.questionTemplateId ?? 'perturbed_inherit',
    generatorVersion: originalTask.integrity?.generatorVersion ?? GENERATOR_VERSION,
  });

  if (!integrity.taskIntegrityVerified) {
    const failed = integrity.checks.filter((c) => !c.passed).map((c) => `${c.name}: ${c.detail}`);
    throw new Error(`Perturbed rendering integrity failed: ${failed.join('; ')}`);
  }

  const groundTruthPreserved =
    clonedGroundTruth.answer === originalTask.groundTruth.answer &&
    JSON.stringify(clonedStructuredData) === JSON.stringify(originalTask.structuredData);

  return {
    seed: originalTask.seed,
    category: originalTask.category,
    difficulty: originalTask.difficulty,
    questionType: originalTask.questionType,
    reasoningCategory: originalTask.reasoningCategory,
    complexity: originalTask.complexity,
    variation: originalTask.variation,
    resolution: `${targetWidth}x${targetHeight}` as ImageResolution,
    width: targetWidth,
    height: targetHeight,
    title: `${originalTask.title} [${spec.label}]`,
    question: originalTask.question,
    structuredData: clonedStructuredData,
    groundTruth: clonedGroundTruth,
    integrity,
    parentTaskId: originalTask.id,
    perturbationType,
    perturbationParams: spec.defaultParams,
    svgMarkup: svg,
    pngBuffer,
    groundTruthPreserved,
  };
}
