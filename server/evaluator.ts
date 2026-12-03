import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import type {
  EvaluationOutcome,
  FailureCategory,
  ModelOption,
  RLDecisionMetadata,
  VisualTask,
} from '../src/types/benchmark.ts';
import { renderSvgToPngBuffer } from './generator.ts';

export const PROMPT_VERSION = 'v2.1-strict-visual';

export const AVAILABLE_MODELS: ModelOption[] = [
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Hydrogen (Balanced)',
    provider: 'Google Gemini',
    providerModel: 'gemini-4-hydrogen',
    description: 'Multimodal reasoning with medium visual verification depth.',
    tier: 'standard',
    thinkingLevel: 'MEDIUM',
  },
  {
    id: 'gemini-4-hydrogen-high',
    label: 'Gemini 4 Hydrogen (High Reasoning)',
    provider: 'Google Gemini',
    providerModel: 'gemini-4-hydrogen',
    description: 'Deep visual chain verification with ThinkingLevel.HIGH.',
    tier: 'reasoning',
    thinkingLevel: 'HIGH',
  },
  {
    id: 'gemini-3.1-flash-lite',
    label: 'Gemini 3.1 Flash Lite (Fast)',
    provider: 'Google Gemini',
    providerModel: 'gemini-3.1-flash-lite',
    description: 'Low-latency multimodal baseline with minimal thinking.',
    tier: 'fast',
    thinkingLevel: 'MINIMAL',
  },
  {
    id: 'gemini-4-hydrogen-low',
    label: 'Gemini 4 Hydrogen (Low Thinking)',
    provider: 'Google Gemini',
    providerModel: 'gemini-4-hydrogen',
    description: 'Low-latency visual inspection with ThinkingLevel.LOW.',
    tier: 'fast',
    thinkingLevel: 'LOW',
  },
  {
    id: 'local-rl-visual-policy-v1',
    label: 'Local RL Visual Policy v1 (Offline Q-Learning)',
    provider: 'Local RL Policy',
    providerModel: 'local-rl-visual-policy-v1',
    description:
      'Zero-API epsilon-greedy Q-learning visual solver trained on scene geometry & CV regions; operates offline or when quota/tokens are exhausted.',
    tier: 'offline_rl',
    thinkingLevel: 'Q-LEARNING',
  },
  {
    id: 'custom-cv-trained-v1',
    label: 'Custom Trained CV Model (Real + Synthetic Weights)',
    provider: 'Trained CV Pipeline',
    providerModel: 'custom-cv-trained-v1',
    description:
      'Custom supervised CV classifier trained in CV Studio on real + targeted synthetic splits; evaluates held-out scenes & runs live detection offline.',
    tier: 'offline_rl',
    thinkingLevel: 'SUPERVISED+RL',
  },
];

export function classifyFallbackReason(err: unknown): string | null {
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
  if (
    msg.includes('gemini_api_key is not configured') ||
    msg.includes('api_key_invalid') ||
    msg.includes('api key not valid')
  ) {
    return 'API_KEY_UNCONFIGURED';
  }
  if (
    msg.includes('429') ||
    msg.includes('resource_exhausted') ||
    msg.includes('quota') ||
    msg.includes('rate limit') ||
    msg.includes('token') ||
    msg.includes('limit exceeded')
  ) {
    return 'QUOTA_EXHAUSTED';
  }
  if (
    msg.includes('503') ||
    msg.includes('unavailable') ||
    msg.includes('econnrefused') ||
    msg.includes('etimedout') ||
    msg.includes('fetch failed') ||
    msg.includes('network')
  ) {
    return 'UPSTREAM_UNAVAILABLE';
  }
  return null;
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY is not configured in the server environment.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'visual-task-factory',
      },
    },
  });
}

function normalizeText(value: string): string {
  return value
    .toLowerCase()
    .replace(/[()%]/g, ' ')
    .replace(/[^a-z0-9.\-,\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function stripAnswerLeadIn(value: string): string {
  return value
    .trim()
    .replace(/^[\s"'`*]+|[\s"'`*.,;:]+$/g, '')
    .replace(
      /^(?:the\s+final\s+answer\s+is|final\s+answer\s*[:\-]?|the\s+answer\s+is|answer\s*[:\-]?|result\s*[:\-]?|output\s*[:\-]?|it\s+is)\s+/i,
      '',
    )
    .replace(/^[\s"'`*]+|[\s"'`*.,;:]+$/g, '')
    .trim();
}

function extractCoordinateTuple(raw: string): string | null {
  const tupleMatch = raw.match(/\(?\s*(\d+)\s*,\s*(\d+)\s*\)?/);
  if (tupleMatch) {
    return `(${Number(tupleMatch[1])}, ${Number(tupleMatch[2])})`;
  }
  const crMatch = raw.match(/\bc\s*(\d+)\s*[,/\s]+\s*r\s*(\d+)\b/i);
  if (crMatch) {
    return `(${Number(crMatch[1])}, ${Number(crMatch[2])})`;
  }
  return null;
}

function extractAllNumbers(value: string): number[] {
  const matches = value.replace(/,/g, '').match(/-?\d+(?:\.\d+)?/g);
  if (!matches) return [];
  return matches.map(Number).filter((n) => Number.isFinite(n));
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export interface ParsedResponseResult {
  parsedAnswer: string;
  parseStatus: 'ok' | 'unparseable' | 'ambiguous' | 'refusal' | 'invalid_response';
  note: string;
}

export function normalizeAndParseModelResponse(
  task: VisualTask,
  rawModelResponse: string,
): ParsedResponseResult {
  const raw = (rawModelResponse || '').trim();
  if (!raw) {
    return { parsedAnswer: '', parseStatus: 'invalid_response', note: 'Model returned an empty response.' };
  }

  const normRaw = normalizeText(raw);
  const refusalPhrases = [
    'cannot determine',
    'unable to determine',
    'unable to read',
    'cannot read',
    'not visible',
    'too blurry',
    'unclear',
    'insufficient information',
    'n/a',
    'unknown',
  ];
  if (refusalPhrases.some((p) => normRaw === p || normRaw.includes(p))) {
    return {
      parsedAnswer: raw,
      parseStatus: 'refusal',
      note: 'Model explicitly declined or reported inability to inspect visual features.',
    };
  }

  const stripped = stripAnswerLeadIn(raw);
  const gt = task.groundTruth;

  // Check explicit ambiguity ("either A or B", "A or B", "both X and Y")
  if (
    /\b(?:either|could be|maybe|possibly)\b/i.test(raw) ||
    /^[A-E]\s+(?:or|and|\/)\s+[A-E]$/i.test(stripped)
  ) {
    return {
      parsedAnswer: stripped,
      parseStatus: 'ambiguous',
      note: 'Response hedged between multiple candidate answers.',
    };
  }

  // Coordinate extraction
  if (gt.answerType === 'coordinate') {
    const coord = extractCoordinateTuple(stripped);
    if (!coord) {
      return {
        parsedAnswer: stripped,
        parseStatus: 'unparseable',
        note: 'Could not extract "(Column, Row)" coordinate pair from response.',
      };
    }
    return {
      parsedAnswer: coord,
      parseStatus: 'ok',
      note: `Extracted normalized coordinate ${coord}.`,
    };
  }

  // Numeric extraction
  if (gt.answerType === 'numeric' || gt.numericValue !== null) {
    const nums = extractAllNumbers(stripped);
    if (nums.length === 0) {
      return {
        parsedAnswer: stripped,
        parseStatus: 'unparseable',
        note: 'Numeric answer expected, but no finite number was found in response.',
      };
    }
    // If single number or leading number before unit, pick first; if sentence has multiple numbers, check last number too
    const chosenNum = nums.length === 1 ? nums[0] : nums[nums.length - 1];
    // Prefer exact leading number if response starts with a number
    const startsWithNum = /^-?\d/.test(stripped.replace(/,/g, ''));
    const value = startsWithNum ? nums[0] : chosenNum;
    return {
      parsedAnswer: String(value),
      parseStatus: 'ok',
      note: `Extracted numeric value ${value}.`,
    };
  }

  // Trend direction normalization
  if (
    task.integrity?.questionTemplateId === 'chart_trend_direction_v2' ||
    ['increasing', 'decreasing', 'mixed'].includes(gt.answer.toLowerCase())
  ) {
    const lower = stripped.toLowerCase();
    if (/\b(?:strictly\s+increasing|increasing|upward|ascending|rising)\b/.test(lower) && !/\b(?:decreasing|mixed)\b/.test(lower)) {
      return { parsedAnswer: 'increasing', parseStatus: 'ok', note: 'Normalized trend answer to "increasing".' };
    }
    if (/\b(?:strictly\s+decreasing|decreasing|downward|descending|falling)\b/.test(lower) && !/\b(?:increasing|mixed)\b/.test(lower)) {
      return { parsedAnswer: 'decreasing', parseStatus: 'ok', note: 'Normalized trend answer to "decreasing".' };
    }
    if (/\b(?:mixed|fluctuating|non-monotonic|variable|varies|up and down)\b/.test(lower)) {
      return { parsedAnswer: 'mixed', parseStatus: 'ok', note: 'Normalized trend answer to "mixed".' };
    }
  }

  // Ordered rank-list normalization (e.g., "A > B > C" or "1. A, 2. B, 3. C")
  if (
    task.integrity?.questionTemplateId === 'chart_rank_order_v2' ||
    (gt.answer.includes(',') && task.category === 'charts_graphs')
  ) {
    const tokens = stripped
      .split(/\s*(?:,|->|>|\||;|\n)\s*/)
      .map((s) => s.replace(/^\d+[.)]\s*/, '').replace(/\s*\([^)]*\)\s*$/, '').trim())
      .filter(Boolean);
    if (tokens.length >= 2) {
      const normalizedList = tokens.join(', ');
      return {
        parsedAnswer: normalizedList,
        parseStatus: 'ok',
        note: `Normalized ordered rank list (${tokens.length} items).`,
      };
    }
  }

  // Categorical / composite / single-letter extraction
  // Check single-letter marker or option patterns like "The answer is D.", "Marker A", "(B)", "D."
  const markerMatch = stripped.match(/^(?:marker|node|option|choice)?\s*\(?([A-E])\)?\.?$/i);
  if (markerMatch && gt.answer.length === 1) {
    return {
      parsedAnswer: markerMatch[1].toUpperCase(),
      parseStatus: 'ok',
      note: `Normalized single-letter marker "${markerMatch[1].toUpperCase()}".`,
    };
  }

  // Check if ground truth or an accepted alias appears cleanly as a whole token inside a verbose sentence
  // e.g. "Category Delta-04 has the highest value." or "The answer is D."
  const candidates = [gt.answer, ...gt.acceptedAliases].filter(Boolean);
  for (const cand of candidates) {
    const pattern = new RegExp(`(^|[^a-z0-9])${escapeRegExp(cand)}([^a-z0-9]|$)`, 'i');
    if (pattern.test(stripped)) {
      return {
        parsedAnswer: cand,
        parseStatus: 'ok',
        note: `Extracted exact target token "${cand}" from normalized response.`,
      };
    }
  }

  // Handle descriptive sentence containing single-word/short answer like "Category Alpha-01 has the highest value"
  const leadSubject = stripped.match(/^([A-Za-z0-9\-_]+(?:\s+[A-Za-z0-9\-_]+)?)\s+(?:has|is|was|routes|leads)\b/i);
  if (leadSubject) {
    const cleanedSubject = leadSubject[1].replace(/^(?:category|node|marker|the)\s+/i, '').trim();
    if (cleanedSubject) {
      return {
        parsedAnswer: cleanedSubject,
        parseStatus: 'ok',
        note: `Extracted subject token "${cleanedSubject}" from sentence response.`,
      };
    }
  }

  return {
    parsedAnswer: stripped,
    parseStatus: 'ok',
    note: `Normalized categorical response "${stripped}".`,
  };
}

export interface DeterministicValidation {
  outcome: EvaluationOutcome;
  parsedAnswer: string;
  score: number;
  failureCategory: FailureCategory | null;
  failureAnalysis: string;
  complexityFactor: string;
  validationNote: string;
  validationMethod: string;
}

export function classifyFailureCategory(
  task: VisualTask,
  outcome: EvaluationOutcome,
): FailureCategory {
  if (outcome === 'unparseable' || outcome === 'ambiguous' || outcome === 'invalid_response') {
    return 'Response Parsing Error';
  }
  if (task.perturbationType === 'reduced_resolution' || task.resolution === '800x600' || task.width < 600) {
    if (task.perturbationType === 'reduced_resolution' || task.variation === 'dense_labels') {
      return 'Resolution Sensitivity';
    }
  }
  if (
    task.perturbationType === 'increased_noise' ||
    task.perturbationType === 'gridline_interference' ||
    task.perturbationType === 'visual_clutter' ||
    task.variation === 'noisy_grid' ||
    (task.complexity === 'high' && (task.difficulty === 'hard' || task.difficulty === 'expert'))
  ) {
    return 'Complexity Sensitivity';
  }

  switch (task.reasoningCategory) {
    case 'Numerical reading':
      return 'Numerical Reading Error';
    case 'Chart interpretation':
      return 'Chart Interpretation Error';
    case 'Object counting':
      return 'Object Counting Error';
    case 'Spatial reasoning':
      return 'Spatial Reasoning Error';
    case 'Diagram understanding':
      return 'Diagram Understanding Error';
    case 'Visual comparison':
      return 'Visual Comparison Error';
    default:
      return 'Unclassified Failure';
  }
}

function buildObservedFailureDescription(
  task: VisualTask,
  category: FailureCategory,
  parsed: string,
  expected: string,
): string {
  const perturbNote = task.perturbationType ? ` under "${task.perturbationType}" perturbation` : '';
  return `Observed failure pattern (${category}): model output "${parsed || 'empty'}" did not match verified ground truth "${expected}" on ${task.category.replace('_', ' ')} (${task.resolution}, ${task.complexity} complexity${perturbNote}).`;
}

export function validateResponseAgainstGroundTruth(
  task: VisualTask,
  rawModelResponse: string,
): DeterministicValidation {
  const gt = task.groundTruth;
  const parsedRes = normalizeAndParseModelResponse(task, rawModelResponse);
  const validationMethod = gt.validationMethod || 'Deterministic Benchmark Comparator';

  const complexityFactor =
    task.perturbationType
      ? `Perturbed (${task.perturbationType} · ${task.width}×${task.height})`
      : task.complexity === 'high' || task.variation !== 'standard'
        ? `Elevated (${task.complexity} complexity · ${task.variation} · ${task.resolution})`
        : `Nominal (${task.complexity} complexity · ${task.variation} · ${task.resolution})`;

  if (parsedRes.parseStatus === 'refusal') {
    const fc = classifyFailureCategory(task, 'unable_to_evaluate');
    return {
      outcome: 'unable_to_evaluate',
      parsedAnswer: parsedRes.parsedAnswer,
      score: 0,
      failureCategory: fc,
      failureAnalysis: buildObservedFailureDescription(task, fc, parsedRes.parsedAnswer, gt.answer),
      complexityFactor,
      validationNote: parsedRes.note,
      validationMethod,
    };
  }

  if (
    parsedRes.parseStatus === 'invalid_response' ||
    parsedRes.parseStatus === 'unparseable' ||
    parsedRes.parseStatus === 'ambiguous'
  ) {
    const outcome: EvaluationOutcome = parsedRes.parseStatus;
    const fc = classifyFailureCategory(task, outcome);
    return {
      outcome,
      parsedAnswer: parsedRes.parsedAnswer,
      score: 0,
      failureCategory: fc,
      failureAnalysis: buildObservedFailureDescription(task, fc, parsedRes.parsedAnswer, gt.answer),
      complexityFactor,
      validationNote: parsedRes.note,
      validationMethod,
    };
  }

  // Numeric comparison
  if (gt.answerType === 'numeric' || gt.numericValue !== null) {
    const gtNum = gt.numericValue!;
    const modelNum = Number(parsedRes.parsedAnswer);
    if (!Number.isFinite(modelNum)) {
      const fc = classifyFailureCategory(task, 'unparseable');
      return {
        outcome: 'unparseable',
        parsedAnswer: parsedRes.parsedAnswer,
        score: 0,
        failureCategory: fc,
        failureAnalysis: buildObservedFailureDescription(task, fc, parsedRes.parsedAnswer, gt.answer),
        complexityFactor,
        validationNote: 'Extracted token was not a valid finite number.',
        validationMethod,
      };
    }

    const diff = Math.abs(modelNum - gtNum);
    const relErr = gtNum === 0 ? diff : diff / Math.abs(gtNum);
    const exactTol = Math.max(0.005, (gt.tolerancePct ?? 0) / 100);

    if (diff < 1e-6 || relErr <= exactTol) {
      return {
        outcome: 'correct',
        parsedAnswer: String(modelNum),
        score: 1,
        failureCategory: null,
        failureAnalysis: 'Model output matches the verified numeric ground truth.',
        complexityFactor,
        validationNote: `Exact numeric match (${modelNum} == ${gtNum}).`,
        validationMethod,
      };
    }

    if (relErr <= 0.06) {
      const fc = classifyFailureCategory(task, 'partially_correct');
      return {
        outcome: 'partially_correct',
        parsedAnswer: String(modelNum),
        score: 0.5,
        failureCategory: fc,
        failureAnalysis: `Observed failure pattern (${fc}): model returned ${modelNum}, within 6% of verified ground truth ${gtNum} (${gt.unit ?? 'units'}).`,
        complexityFactor,
        validationNote: `Near-miss numeric match (${modelNum} vs ${gtNum}, ${(relErr * 100).toFixed(1)}% error).`,
        validationMethod,
      };
    }

    const fc = classifyFailureCategory(task, 'incorrect');
    return {
      outcome: 'incorrect',
      parsedAnswer: String(modelNum),
      score: 0,
      failureCategory: fc,
      failureAnalysis: buildObservedFailureDescription(task, fc, String(modelNum), String(gtNum)),
      complexityFactor,
      validationNote: `Numeric mismatch: expected ${gtNum}, received ${modelNum}.`,
      validationMethod,
    };
  }

  // Coordinate / Categorical / Composite comparison
  const normParsed = normalizeText(parsedRes.parsedAnswer);
  const normGt = normalizeText(gt.answer);
  const normAliases = gt.acceptedAliases.map(normalizeText);

  if (normParsed === normGt || normAliases.includes(normParsed)) {
    return {
      outcome: 'correct',
      parsedAnswer: parsedRes.parsedAnswer,
      score: 1,
      failureCategory: null,
      failureAnalysis: 'Normalized model output matches verified ground truth.',
      complexityFactor,
      validationNote: `Exact normalized match ("${gt.answer}").`,
      validationMethod,
    };
  }

  // Ordered rank-list verification: only full exact positional order is correct; >=50% exact positions is partial
  if (gt.answer.includes(',') && task.category === 'charts_graphs') {
    const gtOrder = gt.answer.split(',').map((s) => normalizeText(s)).filter(Boolean);
    const predOrder = parsedRes.parsedAnswer.split(',').map((s) => normalizeText(s)).filter(Boolean);
    if (
      gtOrder.length === predOrder.length &&
      gtOrder.every((item, idx) => item === predOrder[idx])
    ) {
      return {
        outcome: 'correct',
        parsedAnswer: parsedRes.parsedAnswer,
        score: 1,
        failureCategory: null,
        failureAnalysis: 'Normalized rank order matches verified ground truth.',
        complexityFactor,
        validationNote: `Exact rank sequence match ("${gt.answer}").`,
        validationMethod,
      };
    }
    const positionalMatches = gtOrder.filter((item, idx) => predOrder[idx] === item).length;
    if (gtOrder.length >= 3 && positionalMatches >= Math.ceil(gtOrder.length / 2) && positionalMatches < gtOrder.length) {
      const fc: FailureCategory = 'Visual Comparison Error';
      return {
        outcome: 'partially_correct',
        parsedAnswer: parsedRes.parsedAnswer,
        score: 0.5,
        failureCategory: fc,
        failureAnalysis: `Observed failure pattern (${fc}): ranked ${positionalMatches}/${gtOrder.length} positions accurately vs "${gt.answer}".`,
        complexityFactor,
        validationNote: `Partial rank match (${positionalMatches}/${gtOrder.length} positions).`,
        validationMethod,
      };
    }
    const fc = classifyFailureCategory(task, 'incorrect');
    return {
      outcome: 'incorrect',
      parsedAnswer: parsedRes.parsedAnswer,
      score: 0,
      failureCategory: fc,
      failureAnalysis: buildObservedFailureDescription(task, fc, parsedRes.parsedAnswer, gt.answer),
      complexityFactor,
      validationNote: `Rank order mismatch: expected "${gt.answer}", parsed "${parsedRes.parsedAnswer}".`,
      validationMethod,
    };
  }

  // Partial overlap for multi-token composite answers (e.g., "Cyan hexagon")
  const gtTokens = normGt.split(' ').filter((t) => t.length > 1);
  const matchedTokens = gtTokens.filter((t) => normParsed.includes(t));
  if (gtTokens.length >= 2 && matchedTokens.length > 0 && matchedTokens.length < gtTokens.length) {
    const fc: FailureCategory = 'Visual Comparison Error';
    return {
      outcome: 'partially_correct',
      parsedAnswer: parsedRes.parsedAnswer,
      score: 0.5,
      failureCategory: fc,
      failureAnalysis: `Observed failure pattern (${fc}): matched "${matchedTokens.join(' ')}" but missed full specification "${gt.answer}".`,
      complexityFactor,
      validationNote: `Partial attribute match (${matchedTokens.length}/${gtTokens.length} tokens matched).`,
      validationMethod,
    };
  }

  const fc = classifyFailureCategory(task, 'incorrect');
  return {
    outcome: 'incorrect',
    parsedAnswer: parsedRes.parsedAnswer,
    score: 0,
    failureCategory: fc,
    failureAnalysis: buildObservedFailureDescription(task, fc, parsedRes.parsedAnswer, gt.answer),
    complexityFactor,
    validationNote: `Mismatch: expected "${gt.answer}", parsed "${parsedRes.parsedAnswer}".`,
    validationMethod,
  };
}

export async function runModelEvaluation(
  task: VisualTask,
  modelId: string,
  customQuestion?: string,
  options?: {
    fallbackToLocalPolicy?: boolean;
    onUpstreamError?: (errMessage: string) => void;
  },
): Promise<{
  modelProvider: string;
  modelId: string;
  exactModelIdentifier: string;
  modelLabel: string;
  modelConfig: Record<string, unknown>;
  promptVersion: string;
  modelResponse: string;
  parsedAnswer: string;
  modelReasoning: string;
  observedEvidence: string;
  latencyMs: number;
  errorInfo: string | null;
  executionMode: 'live_api' | 'local_rl_policy' | 'local_rl_fallback';
  fallbackTriggered: boolean;
  fallbackReason: string | null;
  rlMetadata: RLDecisionMetadata | null;
  validation: DeterministicValidation;
}> {
  const modelSpec = AVAILABLE_MODELS.find((m) => m.id === modelId) ?? AVAILABLE_MODELS[0];

  // Explicit Local RL / Custom Trained CV Policy execution (no external API required)
  if (modelSpec.id === 'local-rl-visual-policy-v1' || modelSpec.id === 'custom-cv-trained-v1') {
    const { runRLVisualPolicyEvaluation } = await import('./rlPolicy.ts');
    return runRLVisualPolicyEvaluation({ task, customQuestion });
  }

  let ai: GoogleGenAI;
  try {
    ai = getGeminiClient();
  } catch (err) {
    const reason = classifyFallbackReason(err);
    const msg = err instanceof Error ? err.message : String(err);
    if (options?.fallbackToLocalPolicy && reason) {
      options.onUpstreamError?.(msg);
      const { runRLVisualPolicyEvaluation } = await import('./rlPolicy.ts');
      return runRLVisualPolicyEvaluation({
        task,
        customQuestion,
        fallbackReason: reason,
      });
    }
    throw err;
  }

  const pngBuffer = renderSvgToPngBuffer(
    task.svgMarkup,
    task.perturbationType === 'reduced_resolution' ? { mode: 'width', value: task.width } : { mode: 'original' },
  );
  const base64Png = pngBuffer.toString('base64');

  const questionText = (customQuestion && customQuestion.trim()) || task.question;
  const startedAt = Date.now();

  const thinkingLevel =
    modelSpec.id === 'gemini-4-hydrogen-high'
      ? ThinkingLevel.HIGH
      : modelSpec.id === 'gemini-4-hydrogen-low'
        ? ThinkingLevel.LOW
        : modelSpec.id === 'gemini-3.1-flash-lite'
          ? ThinkingLevel.MINIMAL
          : ThinkingLevel.MEDIUM;

  const modelConfig: Record<string, unknown> = {
    thinkingLevel: modelSpec.thinkingLevel,
    responseMimeType: 'application/json',
    resolution: `${task.width}x${task.height}`,
  };

  let response;
  let lastErr: unknown;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      response = await ai.models.generateContent({
        model: modelSpec.providerModel,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: 'image/png',
                data: base64Png,
              },
            },
            {
              text: [
                'You are being benchmarked on precise visual intelligence.',
                'Inspect the provided synthetic image carefully and answer the question accurately.',
                `Question: ${questionText}`,
                'Return ONLY the concise direct answer in the "answer" field (for example, a single number, category name, coordinate "(C, R)", or node ID without extra prose), plus your brief visual reasoning and observed visual evidence.',
              ].join('\n\n'),
            },
          ],
        },
        config: {
          systemInstruction:
            'You are a multimodal vision benchmark subject. Read every axis, table cell, shape, grid coordinate, and edge label strictly from the image pixels. Do not guess.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              answer: {
                type: Type.STRING,
                description: 'The concise, direct final answer only (no full sentences).',
              },
              reasoningSummary: {
                type: Type.STRING,
                description: 'Concise step-by-step explanation of how you read the image.',
              },
              observedEvidence: {
                type: Type.STRING,
                description: 'Specific visual elements, numbers, or coordinates observed in the image.',
              },
            },
            required: ['answer', 'reasoningSummary', 'observedEvidence'],
          },
          thinkingConfig: { thinkingLevel },
        },
      });
      break;
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isQuotaOrKey =
        msg.includes('429') ||
        msg.includes('RESOURCE_EXHAUSTED') ||
        msg.includes('quota') ||
        msg.includes('API_KEY_INVALID');
      const isNonRetryable =
        msg.includes('PERMISSION_DENIED') ||
        msg.includes('API_KEY_INVALID') ||
        msg.includes('NOT_FOUND') ||
        msg.includes('400') ||
        msg.includes('403') ||
        msg.includes('404') ||
        (Boolean(options?.fallbackToLocalPolicy) && isQuotaOrKey);
      if (isNonRetryable || attempt === 2) {
        const reason = classifyFallbackReason(err);
        if (options?.fallbackToLocalPolicy && reason) {
          options.onUpstreamError?.(msg);
          const { runRLVisualPolicyEvaluation } = await import('./rlPolicy.ts');
          return runRLVisualPolicyEvaluation({
            task,
            customQuestion,
            fallbackReason: reason,
          });
        }
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 400 * Math.pow(2, attempt)));
    }
  }
  if (!response) {
    const errToCheck = lastErr instanceof Error ? lastErr : new Error('Gemini evaluation failed');
    const reason = classifyFallbackReason(errToCheck);
    if (options?.fallbackToLocalPolicy && reason) {
      options.onUpstreamError?.(errToCheck.message);
      const { runRLVisualPolicyEvaluation } = await import('./rlPolicy.ts');
      return runRLVisualPolicyEvaluation({
        task,
        customQuestion,
        fallbackReason: reason,
      });
    }
    throw errToCheck;
  }

  const latencyMs = Date.now() - startedAt;
  const rawJson = (response.text ?? '').trim();

  let parsed: { answer?: string; reasoningSummary?: string; observedEvidence?: string } = {};
  let errorInfo: string | null = null;
  try {
    parsed = JSON.parse(rawJson || '{}');
  } catch (err) {
    errorInfo = err instanceof Error ? `JSON parse fallback: ${err.message}` : 'JSON parse fallback';
    parsed = {
      answer: rawJson,
      reasoningSummary: 'Raw model text output (structured JSON parse fallback).',
      observedEvidence: 'Unstructured response.',
    };
  }

  const modelResponse = String(parsed.answer ?? '').trim();
  const modelReasoning = String(parsed.reasoningSummary ?? '').trim();
  const observedEvidence = String(parsed.observedEvidence ?? '').trim();

  const validation = validateResponseAgainstGroundTruth(task, modelResponse);

  return {
    modelProvider: modelSpec.provider,
    modelId: modelSpec.id,
    exactModelIdentifier: modelSpec.providerModel,
    modelLabel: modelSpec.label,
    modelConfig,
    promptVersion: PROMPT_VERSION,
    modelResponse,
    parsedAnswer: validation.parsedAnswer,
    modelReasoning,
    observedEvidence,
    latencyMs,
    errorInfo,
    executionMode: 'live_api',
    fallbackTriggered: false,
    fallbackReason: null,
    rlMetadata: null,
    validation,
  };
}
