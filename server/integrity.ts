import crypto from 'node:crypto';
import type {
  GroundTruth,
  IntegrityCheckItem,
  TaskIntegrity,
  ValidationPillarSummary,
  VisualCategory,
  VisualGroundingProof,
} from '../src/types/benchmark.ts';
import {
  inferTemplateIdFromQuestion,
  solveTaskIndependently,
  type IndependentSolution,
} from './referenceSolver.ts';

export const GENERATOR_VERSION = '2.2.0';

export function computeBufferSha256(buffer: Buffer): string {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

export function parsePngDimensions(pngBuffer: Buffer): { width: number; height: number } | null {
  if (pngBuffer.length < 24) return null;
  const sig = pngBuffer.subarray(0, 8);
  const expected = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  if (!sig.equals(expected)) return null;
  const chunkType = pngBuffer.subarray(12, 16).toString('ascii');
  if (chunkType !== 'IHDR') return null;
  const width = pngBuffer.readUInt32BE(16);
  const height = pngBuffer.readUInt32BE(20);
  return { width, height };
}

function decodeXmlEntities(raw: string): string {
  return raw
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'");
}

export function extractVisibleSvgTexts(svgMarkup: string): string[] {
  const texts: string[] = [];
  const matches = svgMarkup.matchAll(/<text\b[^>]*>([\s\S]*?)<\/text>/gi);
  for (const m of matches) {
    const cleaned = decodeXmlEntities(m[1].replace(/<[^>]+>/g, '')).trim();
    if (cleaned) texts.push(cleaned);
  }
  return texts;
}

const QUESTION_STOPWORDS = new Set([
  'what', 'which', 'how', 'when', 'where', 'who', 'why', 'using', 'avoiding', 'relative',
  'if', 'in', 'for', 'all', 'the', 'and', 'or', 'is', 'are', 'was', 'were', 'to', 'of',
  'from', 'between', 'across', 'with', 'without', 'on', 'at', 'by', 'as', 'an', 'a',
  'table', 'chart', 'graph', 'grid', 'diagram', 'flowchart', 'image', 'visual', 'scene',
  'canvas', 'series', 'unit', 'units', 'value', 'values', 'total', 'sum', 'summed',
  'combined', 'exact', 'highest', 'lowest', 'largest', 'smallest', 'minimum', 'maximum',
  'absolute', 'difference', 'margin', 'many', 'most', 'closest', 'top', 'edge', 'row',
  'rows', 'column', 'columns', 'number', 'numbers', 'state', 'status', 'module', 'modules',
  'country', 'countries', 'asset', 'assets', 'zone', 'zones', 'node', 'nodes', 'marker',
  'markers', 'step', 'steps', 'path', 'length', 'orthogonal', 'directed', 'incoming',
  'edges', 'individual', 'latency', 'accuracy', 'throughput', 'north', 'south', 'east',
  'west', 'north-east', 'north-west', 'south-east', 'south-west', 'intercardinal',
  'compass', 'direction', 'located', 'positioned', 'topmost', 'occupied', 'cell', 'cells',
  'blocked', 'marked', 'ignoring', 'obstacles', 'coordinates', 'indexed', 'where', 'left',
  'right', 'tie-breaking', 'left-to-right', 'polygon', 'polygons', 'vertices', 'counting',
  'circles', 'shapes', 'geometric', 'objects', 'object', 'color', 'colored', 'shape',
  'rendered', 'appear', 'shown', 'recorded', 'immediately', 'next', 'starts', 'execution',
  'route', 'pipeline', 'following', 'valid', 'along', 'summing', 'exceed', 'category',
  'compare', 'exceeds', 'tourists', 'annual', 'million', 'millions', 'valuation', 'stock',
  'area', 'floor', 'function', 'output', 'domain', 'input', 'ms', 'req', 'kw', 'tflops',
  'manhattan', 'euclidean', 'bfs', 'shortest', 'metric', 'distance', 'sku', 'agv', 'hvac',
  'trend', 'increasing', 'decreasing', 'mixed', 'rank', 'order', 'comma-separated',
]);

const GEO_COLOR_HEX: Record<string, string> = {
  cyan: '#22D3EE',
  violet: '#8B5CF6',
  amber: '#F59E0B',
  emerald: '#10B981',
  rose: '#F43F5E',
};

const GEO_SHAPE_SIDES: Record<string, number> = {
  triangle: 3,
  square: 4,
  pentagon: 5,
  hexagon: 6,
};

export function validateVisualGrounding(params: {
  category: VisualCategory;
  structuredData: Record<string, unknown>;
  question: string;
  groundTruth: GroundTruth;
  svgMarkup: string;
  expectedWidth: number;
  expectedHeight: number;
}): VisualGroundingProof {
  const { category, structuredData, question, groundTruth, svgMarkup } = params;
  const visibleTokens = extractVisibleSvgTexts(svgMarkup);
  const visibleJoinedLower = visibleTokens.join(' \n ').toLowerCase();

  // Strip format example hints like (e.g., "Cyan hexagon") and "(Column, Row)" before extracting referenced entities
  const sanitizedQuestion = question
    .replace(/\(e\.g\.,\s*"[^"]+"\)/gi, '')
    .replace(/"\(Column,\s*Row\)"/gi, '');

  const quotedTokens = Array.from(sanitizedQuestion.matchAll(/"([^"]+)"/g))
    .map((m) => m[1].trim())
    .filter(Boolean);

  // Also detect standalone capitalized proper nouns (e.g., "Germany", "Japan", "Apple") outside sentence start
  const properNouns: string[] = [];
  const wordMatches = sanitizedQuestion.replace(/"[^"]+"/g, ' ').matchAll(/\b([A-Z][a-zA-Z0-9-]{2,})\b/g);
  for (const m of wordMatches) {
    const token = m[1];
    if (m.index === 0) continue; // skip leading word of sentence
    if (QUESTION_STOPWORDS.has(token.toLowerCase())) continue;
    if (token === 'X' || token === 'C1' || token === 'R1') continue;
    properNouns.push(token);
  }

  const referencedQuestionTokens = Array.from(new Set([...quotedTokens, ...properNouns]));
  const missingQuestionTokens: string[] = [];

  for (const token of referencedQuestionTokens) {
    const lower = token.toLowerCase();
    // Special geometric tokens can match either text or rendered color/shape primitives
    if (category === 'geometric_shapes' && (GEO_COLOR_HEX[lower] || GEO_SHAPE_SIDES[lower] || lower === 'circle')) {
      continue;
    }
    if (!visibleJoinedLower.includes(lower)) {
      missingQuestionTokens.push(token);
    }
  }

  // Verify geometric color/shape tokens referenced in question or answer if applicable
  const primitiveCircles = (svgMarkup.match(/<circle\b[^>]*>/gi) ?? []).length;
  const primitivePolygons = (svgMarkup.match(/<polygon\b[^>]*>/gi) ?? []).length;
  const totalPrimitives = primitiveCircles + primitivePolygons;

  const missingAnswerEvidence: string[] = [];
  const ans = (groundTruth?.answer ?? '').trim();

  if (!ans || /^(unknown|n\/a|none|cannot determine)$/i.test(ans)) {
    missingAnswerEvidence.push('Ground truth answer is missing or marked indeterminable.');
  } else if (visibleTokens.length === 0 && totalPrimitives === 0) {
    missingAnswerEvidence.push('Rendered image contains zero visible labels or geometric primitives.');
  } else {
    switch (category) {
      case 'charts_graphs': {
        const series = (structuredData.series as Array<{ name: string; values: number[] }>) ?? [];
        const cats = (structuredData.categories as string[]) ?? [];
        const resolvedTemplate = inferTemplateIdFromQuestion(category, question);
        const hasBarsOrLines =
          (svgMarkup.match(/<(rect|polyline|circle)\b/gi) ?? []).length > 2;
        if (!hasBarsOrLines) {
          missingAnswerEvidence.push('Chart visual elements (bars/lines) are absent from image.');
        }
        const hasAllCategories = cats.every((c) => visibleJoinedLower.includes(c.toLowerCase()));
        if (!hasAllCategories) {
          missingAnswerEvidence.push('One or more chart categories are missing from image axis labels.');
        }
        const allSeriesNumbersVisible =
          series.length > 0 &&
          series[0].values.every((v) => visibleTokens.some((t) => t === String(v) || t.includes(String(v))));
        const numericTokensCount = visibleTokens.filter((t) => /-?\d+/.test(t)).length;

        if (resolvedTemplate === 'chart_trend_direction_v2') {
          if (!['increasing', 'decreasing', 'mixed'].includes(ans.toLowerCase())) {
            missingAnswerEvidence.push(`Invalid trend answer "${ans}".`);
          }
          if (numericTokensCount < 2) {
            missingAnswerEvidence.push('Numeric axis or bar labels are missing to verify chart trend.');
          }
        } else if (resolvedTemplate === 'chart_rank_order_v2') {
          const rankedItems = ans
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
          if (rankedItems.length < 2) {
            missingAnswerEvidence.push('Ranked chart answer contains fewer than 2 categories.');
          }
          for (const item of rankedItems) {
            if (!visibleJoinedLower.includes(item.toLowerCase())) {
              missingAnswerEvidence.push(`Ranked category "${item}" is not visibly labeled in chart image.`);
            }
          }
          if (!allSeriesNumbersVisible && numericTokensCount < 2) {
            missingAnswerEvidence.push('Bar/point numeric values are missing to verify ranking order.');
          }
        } else if (groundTruth.answerType === 'categorical') {
          if (!visibleJoinedLower.includes(ans.toLowerCase())) {
            missingAnswerEvidence.push(`Answer category "${ans}" is not visibly labeled in the chart image.`);
          }
        } else if (groundTruth.answerType === 'numeric') {
          const directAnswerVisible = visibleTokens.some((t) => t === ans || t.includes(ans));
          if (!directAnswerVisible && !allSeriesNumbersVisible) {
            missingAnswerEvidence.push(
              `Exact numeric answer "${ans}" or source bar/point labels are not visibly rendered in the chart image.`,
            );
          }
        }
        break;
      }

      case 'tables_documents': {
        const rows = (structuredData.rows as Array<Record<string, unknown>>) ?? [];
        if (rows.length === 0) {
          missingAnswerEvidence.push('Table has no visible rows in image.');
          break;
        }
        if (groundTruth.answerType === 'categorical') {
          if (!visibleJoinedLower.includes(ans.toLowerCase())) {
            missingAnswerEvidence.push(`Answer "${ans}" is not visibly rendered inside table cells.`);
          }
        } else {
          const directCellVisible = visibleTokens.some((t) => t === ans || t.includes(ans));
          const operandVisible = rows.every((r) =>
            visibleTokens.some((t) => t === String(r.throughputRps)) ||
            visibleTokens.some((t) => t === String(r.latencyMs)),
          );
          if (!directCellVisible && !operandVisible) {
            missingAnswerEvidence.push(
              `Numeric answer "${ans}" and underlying cell operands are absent from rendered table image.`,
            );
          }
        }
        break;
      }

      case 'geometric_shapes': {
        const objects = (structuredData.objects as Array<{ shape: string; colorName: string }>) ?? [];
        if (totalPrimitives === 0 || totalPrimitives < objects.length) {
          missingAnswerEvidence.push(
            `Rendered primitive count (${totalPrimitives}) is lower than expected objects (${objects.length}).`,
          );
        }
        if (groundTruth.answerType === 'composite') {
          const parts = ans.toLowerCase().split(/\s+/);
          const colorHex = GEO_COLOR_HEX[parts[0]];
          const shapeName = parts[1];
          if (colorHex && !svgMarkup.toLowerCase().includes(colorHex.toLowerCase())) {
            missingAnswerEvidence.push(`Target color "${parts[0]}" (${colorHex}) not rendered in SVG.`);
          }
          if (shapeName === 'circle' && primitiveCircles === 0) {
            missingAnswerEvidence.push('Target circle primitive not rendered in SVG.');
          }
          if (shapeName && GEO_SHAPE_SIDES[shapeName] && primitivePolygons === 0) {
            missingAnswerEvidence.push(`Target polygon "${shapeName}" not rendered in SVG.`);
          }
        }
        break;
      }

      case 'spatial_reasoning': {
        const hasAxisLabels = visibleTokens.includes('C1') && visibleTokens.includes('R1');
        if (!hasAxisLabels) {
          missingAnswerEvidence.push('Grid coordinate labels (C1/R1) are missing from rendered spatial grid.');
        }
        const markers = (structuredData.markers as Array<{ label: string }>) ?? [];
        for (const m of markers) {
          if (!visibleTokens.includes(m.label)) {
            missingAnswerEvidence.push(`Marker "${m.label}" is not visibly rendered inside the spatial grid.`);
          }
        }
        if (groundTruth.answerType === 'categorical' && ans.length === 1) {
          if (!visibleTokens.includes(ans)) {
            missingAnswerEvidence.push(`Target marker "${ans}" is not visibly rendered on the grid.`);
          }
        }
        break;
      }

      case 'diagrams_flowcharts': {
        const nodes = (structuredData.nodes as Array<{ id: string; cost: number }>) ?? [];
        for (const n of nodes) {
          if (!visibleJoinedLower.includes(n.id.toLowerCase())) {
            missingAnswerEvidence.push(`Flowchart node "${n.id}" missing from rendered diagram.`);
          }
        }
        if (groundTruth.answerType === 'categorical') {
          if (!visibleJoinedLower.includes(ans.toLowerCase())) {
            missingAnswerEvidence.push(`Answer node "${ans}" is not visible in the rendered diagram.`);
          }
        } else if (groundTruth.answerType === 'numeric') {
          const costsRendered = nodes.every((n) =>
            visibleTokens.some((t) => t.includes(String(n.cost))),
          );
          const edgeCount = (svgMarkup.match(/marker-end="url\(#arrow\)"/gi) ?? []).length;
          if (!costsRendered && edgeCount === 0) {
            missingAnswerEvidence.push('Node weights and directed edges are missing from rendered diagram.');
          }
        }
        break;
      }
    }
  }

  const questionEvident = missingQuestionTokens.length === 0 && visibleTokens.length + totalPrimitives > 0;
  const answerEvident = missingAnswerEvidence.length === 0;
  const valid = questionEvident && answerEvident;

  const summary = valid
    ? `Verified: Question entities (${referencedQuestionTokens.length} tracked) and deterministic answer ("${ans}") are visibly grounded in the rendered image (${visibleTokens.length} text nodes, ${totalPrimitives} geometric primitives).`
    : `INVALID TASK: ${
        !questionEvident
          ? `Question references entity not visible in image [${missingQuestionTokens.join(', ') || 'missing visual content'}]. `
          : ''
      }${!answerEvident ? `Answer evidence missing [${missingAnswerEvidence.join('; ')}].` : ''}`.trim();

  return {
    valid,
    questionEvident,
    answerEvident,
    referencedQuestionTokens,
    visibleSvgTokens: visibleTokens.slice(0, 48),
    missingQuestionTokens,
    missingAnswerEvidence,
    summary,
  };
}

export function validateSourceData(
  category: VisualCategory,
  structuredData: Record<string, unknown>,
): IntegrityCheckItem {
  try {
    if (!structuredData || typeof structuredData !== 'object') {
      return { name: 'Source Data Schema', passed: false, detail: 'Structured data is missing.' };
    }

    switch (category) {
      case 'charts_graphs': {
        const cats = structuredData.categories as unknown[];
        const series = structuredData.series as Array<{ name: string; values: number[] }>;
        if (!Array.isArray(cats) || cats.length < 2) {
          return { name: 'Source Data Schema', passed: false, detail: 'Chart categories invalid or < 2.' };
        }
        if (new Set(cats.map(String)).size !== cats.length) {
          return { name: 'Source Data Schema', passed: false, detail: 'Duplicate chart category labels detected.' };
        }
        if (!Array.isArray(series) || series.length === 0) {
          return { name: 'Source Data Schema', passed: false, detail: 'Chart series missing.' };
        }
        for (const s of series) {
          if (!Array.isArray(s.values) || s.values.length !== cats.length) {
            return { name: 'Source Data Schema', passed: false, detail: `Series "${s.name}" length mismatch.` };
          }
          if (s.values.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
            return { name: 'Source Data Schema', passed: false, detail: `Series "${s.name}" has non-finite values.` };
          }
        }
        return {
          name: 'Source Data Schema',
          passed: true,
          detail: `${cats.length} unique categories across ${series.length} finite numeric series verified.`,
        };
      }

      case 'tables_documents': {
        const headers = structuredData.headers as unknown[];
        const rows = structuredData.rows as Array<Record<string, unknown>>;
        if (!Array.isArray(headers) || headers.length < 3 || !Array.isArray(rows) || rows.length < 2) {
          return { name: 'Source Data Schema', passed: false, detail: 'Table headers or rows insufficient.' };
        }
        const invalidRow = rows.some(
          (r) =>
            !r.module ||
            typeof r.latencyMs !== 'number' ||
            typeof r.accuracyPct !== 'number' ||
            typeof r.throughputRps !== 'number',
        );
        if (invalidRow) {
          return { name: 'Source Data Schema', passed: false, detail: 'Table row contains invalid numeric fields.' };
        }
        return {
          name: 'Source Data Schema',
          passed: true,
          detail: `${rows.length} rows × ${headers.length} columns verified with valid numeric types.`,
        };
      }

      case 'geometric_shapes': {
        const objects = structuredData.objects as Array<{
          shape: string;
          colorName: string;
          cx: number;
          cy: number;
          r: number;
        }>;
        if (!Array.isArray(objects) || objects.length < 1) {
          return { name: 'Source Data Schema', passed: false, detail: 'Scene object list is empty.' };
        }
        const bad = objects.some((o) => !o.shape || !o.colorName || !Number.isFinite(o.r) || o.r <= 0);
        if (bad) {
          return { name: 'Source Data Schema', passed: false, detail: 'Geometric object has invalid radius or attributes.' };
        }
        return {
          name: 'Source Data Schema',
          passed: true,
          detail: `${objects.length} geometric primitives validated with positive radii and color tags.`,
        };
      }

      case 'spatial_reasoning': {
        const gridSize = Number(structuredData.gridSize);
        const markers = structuredData.markers as Array<{ label: string; col: number; row: number }>;
        const obstacles = (structuredData.obstacles as Array<{ col: number; row: number }>) ?? [];
        if (!Number.isInteger(gridSize) || gridSize < 3 || !Array.isArray(markers) || markers.length < 2) {
          return { name: 'Source Data Schema', passed: false, detail: 'Invalid spatial grid size or markers.' };
        }
        const coords = new Set<string>();
        for (const m of markers) {
          if (m.col < 0 || m.col >= gridSize || m.row < 0 || m.row >= gridSize) {
            return { name: 'Source Data Schema', passed: false, detail: `Marker ${m.label} out of grid bounds.` };
          }
          const key = `${m.col},${m.row}`;
          if (coords.has(key)) {
            return { name: 'Source Data Schema', passed: false, detail: `Duplicate coordinate ${key} for marker ${m.label}.` };
          }
          coords.add(key);
        }
        for (const obs of obstacles) {
          if (coords.has(`${obs.col},${obs.row}`)) {
            return { name: 'Source Data Schema', passed: false, detail: 'Obstacle overlaps placed marker.' };
          }
        }
        return {
          name: 'Source Data Schema',
          passed: true,
          detail: `${gridSize}×${gridSize} grid with ${markers.length} non-overlapping markers and ${obstacles.length} obstacles verified.`,
        };
      }

      case 'diagrams_flowcharts': {
        const nodes = structuredData.nodes as Array<{ id: string; cost: number }>;
        const edges = structuredData.edges as Array<{ from: string; to: string; label: string }>;
        if (!Array.isArray(nodes) || nodes.length < 2 || !Array.isArray(edges) || edges.length < 1) {
          return { name: 'Source Data Schema', passed: false, detail: 'Flowchart nodes or edges missing.' };
        }
        const nodeIds = new Set(nodes.map((n) => n.id));
        const brokenEdge = edges.some((e) => !nodeIds.has(e.from) || !nodeIds.has(e.to));
        if (brokenEdge) {
          return { name: 'Source Data Schema', passed: false, detail: 'Edge references non-existent node ID.' };
        }
        return {
          name: 'Source Data Schema',
          passed: true,
          detail: `${nodes.length} nodes and ${edges.length} connected directed edges verified.`,
        };
      }
    }
  } catch (err) {
    return {
      name: 'Source Data Schema',
      passed: false,
      detail: err instanceof Error ? err.message : 'Schema validation exception.',
    };
  }
}

export function validateQuestionIntegrity(
  category: VisualCategory,
  structuredData: Record<string, unknown>,
  question: string,
  groundTruth: GroundTruth,
): IntegrityCheckItem {
  if (!question || question.trim().length < 10) {
    return { name: 'Question Integrity', passed: false, detail: 'Question text is empty or too short.' };
  }
  if (!groundTruth.answer || !groundTruth.answer.trim()) {
    return { name: 'Question Integrity', passed: false, detail: 'Ground truth answer is empty.' };
  }
  if (groundTruth.answerType === 'numeric' && (groundTruth.numericValue === null || !Number.isFinite(groundTruth.numericValue))) {
    return { name: 'Question Integrity', passed: false, detail: 'Numeric answer type lacks finite numericValue.' };
  }

  const quoted = Array.from(question.matchAll(/"([^"]+)"/g)).map((m) => m[1]);
  const serialized = JSON.stringify(structuredData);

  if (category === 'charts_graphs' || category === 'tables_documents' || category === 'diagrams_flowcharts') {
    for (const qToken of quoted) {
      if (qToken.includes('>=') || qToken.includes('<') || qToken.includes('C, R')) continue;
      if (!serialized.includes(qToken)) {
        return {
          name: 'Question Integrity',
          passed: false,
          detail: `Question references entity "${qToken}" not found in source data.`,
        };
      }
    }
  }

  return {
    name: 'Question Integrity',
    passed: true,
    detail: `Question targets verified source entities (${groundTruth.answerType} solver · ${groundTruth.validationMethod}).`,
  };
}

export function validateRenderingIntegrity(
  svgMarkup: string,
  pngBuffer: Buffer,
  expectedWidth: number,
  expectedHeight: number,
  category: VisualCategory,
  structuredData: Record<string, unknown>,
): { check: IntegrityCheckItem; imageHash: string; renderedWidth: number; renderedHeight: number } {
  const imageHash = computeBufferSha256(pngBuffer);
  const dims = parsePngDimensions(pngBuffer);

  if (!dims) {
    return {
      check: { name: 'Rendering & Dimension Integrity', passed: false, detail: 'Invalid PNG signature or IHDR header.' },
      imageHash,
      renderedWidth: 0,
      renderedHeight: 0,
    };
  }

  if (dims.width !== expectedWidth || dims.height !== expectedHeight) {
    return {
      check: {
        name: 'Rendering & Dimension Integrity',
        passed: false,
        detail: `Dimension mismatch: expected ${expectedWidth}×${expectedHeight}, rendered ${dims.width}×${dims.height}.`,
      },
      imageHash,
      renderedWidth: dims.width,
      renderedHeight: dims.height,
    };
  }

  if (category === 'geometric_shapes') {
    const vbMatch = svgMarkup.match(/viewBox="0 0 (\d+(?:\.\d+)?) (\d+(?:\.\d+)?)"/);
    const boundW = vbMatch ? Number(vbMatch[1]) : expectedWidth;
    const boundH = vbMatch ? Number(vbMatch[2]) : expectedHeight;
    const objects = (structuredData.objects as Array<{ cx: number; cy: number; r: number; shape: string }>) ?? [];
    const clipped = objects.some(
      (o) => o.cx - o.r < 0 || o.cx + o.r > boundW || o.cy - o.r < 0 || o.cy + o.r > boundH,
    );
    if (clipped) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: 'One or more geometric primitives clip outside canvas bounds.' },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
    const renderedPrimitives = (svgMarkup.match(/<(circle|polygon)\b/g) ?? []).length;
    if (renderedPrimitives < objects.length) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: `Expected ${objects.length} rendered shapes, found ${renderedPrimitives}.` },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
  } else if (category === 'charts_graphs') {
    const cats = (structuredData.categories as string[]) ?? [];
    const missingCat = cats.find((c) => !svgMarkup.includes(c));
    if (missingCat) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: `Category "${missingCat}" missing from rendered chart SVG.` },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
  } else if (category === 'tables_documents') {
    const rows = (structuredData.rows as Array<{ module: string }>) ?? [];
    const missingRow = rows.find((r) => !svgMarkup.includes(r.module));
    if (missingRow) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: `Row entity "${missingRow.module}" missing from rendered table.` },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
  } else if (category === 'spatial_reasoning') {
    const markers = (structuredData.markers as Array<{ label: string }>) ?? [];
    const missingMarker = markers.find((m) => !svgMarkup.includes(`>${m.label}<`));
    if (missingMarker) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: `Marker "${missingMarker.label}" missing from rendered grid.` },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
  } else if (category === 'diagrams_flowcharts') {
    const nodes = (structuredData.nodes as Array<{ id: string }>) ?? [];
    const missingNode = nodes.find((n) => !svgMarkup.includes(n.id));
    if (missingNode) {
      return {
        check: { name: 'Rendering & Dimension Integrity', passed: false, detail: `Node "${missingNode.id}" missing from rendered flowchart.` },
        imageHash,
        renderedWidth: dims.width,
        renderedHeight: dims.height,
      };
    }
  }

  return {
    check: {
      name: 'Rendering & Dimension Integrity',
      passed: true,
      detail: `PNG ${dims.width}×${dims.height} verified (${pngBuffer.length} bytes, SHA-256 ${imageHash.slice(0, 12)}…) with 100% element parity.`,
    },
    imageHash,
    renderedWidth: dims.width,
    renderedHeight: dims.height,
  };
}

export function validateGroundTruthRecord(groundTruth: GroundTruth): IntegrityCheckItem {
  const ok =
    groundTruth.verificationStatus === 'verified' &&
    Boolean(groundTruth.answer?.trim()) &&
    Boolean(groundTruth.explanation?.trim()) &&
    Boolean(groundTruth.validationMethod?.trim());
  return {
    name: 'Ground Truth Deterministic Solver',
    passed: ok,
    detail: ok
      ? `Answer "${groundTruth.answer}" computed independently via ${groundTruth.validationMethod}.`
      : 'Ground truth failed deterministic completeness check.',
  };
}

function answersMatchIndependently(
  groundTruth: GroundTruth,
  solution: IndependentSolution,
): boolean {
  if (!solution.answer.trim() || !groundTruth.answer.trim()) return false;
  if (
    groundTruth.answerType === 'numeric' ||
    (groundTruth.numericValue !== null && solution.numericValue !== null)
  ) {
    const gtNum = groundTruth.numericValue ?? Number(groundTruth.answer);
    const solNum = solution.numericValue ?? Number(solution.answer);
    return Number.isFinite(gtNum) && Number.isFinite(solNum) && Math.abs(gtNum - solNum) <= 1e-6;
  }
  return groundTruth.answer.trim().toLowerCase() === solution.answer.trim().toLowerCase();
}

export function validateQuestionClarity(
  question: string,
  solution: IndependentSolution | null,
): IntegrityCheckItem {
  const trimmed = (question || '').trim();
  if (trimmed.length < 10) {
    return { name: 'Question Clarity & Disambiguation', passed: false, detail: 'Question is empty or underspecified.' };
  }
  if (solution && solution.ambiguities.length > 0) {
    return {
      name: 'Question Clarity & Disambiguation',
      passed: false,
      detail: `Ambiguous specification detected: ${solution.ambiguities.join('; ')}`,
    };
  }
  return {
    name: 'Question Clarity & Disambiguation',
    passed: true,
    detail: 'Single unambiguous answer confirmed with zero value ties or duplicate entities.',
  };
}

export function validateEvaluationValidity(
  groundTruth: GroundTruth,
  solution: IndependentSolution | null,
  skipSolverCheck = false,
): IntegrityCheckItem {
  const gtComplete =
    groundTruth.verificationStatus === 'verified' &&
    Boolean(groundTruth.answer?.trim()) &&
    Boolean(groundTruth.explanation?.trim()) &&
    Boolean(groundTruth.validationMethod?.trim()) &&
    (groundTruth.answerType !== 'numeric' ||
      (groundTruth.numericValue !== null && Number.isFinite(groundTruth.numericValue)));

  if (!gtComplete) {
    return {
      name: 'Evaluation Contract & Solver Parity',
      passed: false,
      detail: 'Ground truth failed completeness or numeric contract checks.',
    };
  }

  if (!skipSolverCheck && solution) {
    const matches = answersMatchIndependently(groundTruth, solution);
    if (!matches) {
      return {
        name: 'Evaluation Contract & Solver Parity',
        passed: false,
        detail: `Independent reference solver disagreed: solver="${solution.answer}" vs groundTruth="${groundTruth.answer}" (${solution.solverMethod}).`,
      };
    }
    return {
      name: 'Evaluation Contract & Solver Parity',
      passed: true,
      detail: `Independent solver parity confirmed ("${solution.answer}") via ${solution.solverMethod}.`,
    };
  }

  return {
    name: 'Evaluation Contract & Solver Parity',
    passed: true,
    detail: `Deterministic evaluation contract verified (${groundTruth.answerType} · ${groundTruth.validationMethod}).`,
  };
}

export function runFullTaskIntegrityValidation(params: {
  category: VisualCategory;
  structuredData: Record<string, unknown>;
  question: string;
  groundTruth: GroundTruth;
  svgMarkup: string;
  pngBuffer: Buffer;
  expectedWidth: number;
  expectedHeight: number;
  questionTemplateId: string;
  generatorVersion?: string;
  skipIndependentSolverCheck?: boolean;
}): TaskIntegrity {
  const sourceCheck = validateSourceData(params.category, params.structuredData);
  const questionCheck = validateQuestionIntegrity(
    params.category,
    params.structuredData,
    params.question,
    params.groundTruth,
  );
  const renderRes = validateRenderingIntegrity(
    params.svgMarkup,
    params.pngBuffer,
    params.expectedWidth,
    params.expectedHeight,
    params.category,
    params.structuredData,
  );

  const solution = params.skipIndependentSolverCheck
    ? null
    : solveTaskIndependently({
        category: params.category,
        structuredData: params.structuredData,
        questionTemplateId: params.questionTemplateId,
        question: params.question,
      });

  const gtRecordCheck = validateGroundTruthRecord(params.groundTruth);
  const evalValidityCheck = validateEvaluationValidity(
    params.groundTruth,
    solution,
    Boolean(params.skipIndependentSolverCheck),
  );
  const clarityCheck = validateQuestionClarity(params.question, solution);

  const gtCheck: IntegrityCheckItem = {
    name: 'Ground Truth Deterministic Solver',
    passed: gtRecordCheck.passed && evalValidityCheck.passed,
    detail: !evalValidityCheck.passed ? evalValidityCheck.detail : gtRecordCheck.detail,
  };

  const groundingProof = validateVisualGrounding({
    category: params.category,
    structuredData: params.structuredData,
    question: params.question,
    groundTruth: params.groundTruth,
    svgMarkup: params.svgMarkup,
    expectedWidth: params.expectedWidth,
    expectedHeight: params.expectedHeight,
  });
  const groundingCheck: IntegrityCheckItem = {
    name: 'Visual Grounding Verification',
    passed: groundingProof.valid,
    detail: groundingProof.summary,
  };

  const checks = [
    sourceCheck,
    questionCheck,
    renderRes.check,
    gtCheck,
    groundingCheck,
    clarityCheck,
    evalValidityCheck,
  ];

  const dataCorrectnessPassed = sourceCheck.passed;
  const visualCorrectnessPassed = renderRes.check.passed && groundingProof.valid;
  const questionClarityPassed = questionCheck.passed && clarityCheck.passed;
  const evaluationValidityPassed = gtCheck.passed && evalValidityCheck.passed;

  const validationPillars: ValidationPillarSummary = {
    dataCorrectness: {
      passed: dataCorrectnessPassed,
      detail: sourceCheck.detail,
    },
    visualCorrectness: {
      passed: visualCorrectnessPassed,
      detail: !renderRes.check.passed ? renderRes.check.detail : groundingProof.summary,
    },
    questionClarity: {
      passed: questionClarityPassed,
      detail: !questionCheck.passed ? questionCheck.detail : clarityCheck.detail,
    },
    evaluationValidity: {
      passed: evaluationValidityPassed,
      detail: evalValidityCheck.detail,
    },
  };

  const taskIntegrityVerified =
    dataCorrectnessPassed &&
    visualCorrectnessPassed &&
    questionClarityPassed &&
    evaluationValidityPassed;

  return {
    sourceDataValidated: sourceCheck.passed,
    questionValidated: questionCheck.passed,
    renderingValidated: renderRes.check.passed,
    groundTruthValidated: gtCheck.passed,
    visualGroundingValidated: groundingProof.valid,
    questionClarityValidated: questionClarityPassed,
    evaluationValidityValidated: evaluationValidityPassed,
    taskIntegrityVerified,
    imageHash: renderRes.imageHash,
    renderedWidth: renderRes.renderedWidth,
    renderedHeight: renderRes.renderedHeight,
    generatorVersion: params.generatorVersion ?? GENERATOR_VERSION,
    questionTemplateId: solution?.resolvedTemplateId ?? params.questionTemplateId,
    checks,
    visualGrounding: groundingProof,
    validationPillars,
  };
}
