import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { createServer as createViteServer } from 'vite';
import crypto from 'node:crypto';
import type {
  AdversarialMutationType,
  AnalyticsScope,
  CandidateQuestionProposal,
  CvAnnotationItem,
  CvApplicationDomain,
  CvConditionTag,
  CvDatasetSplit,
  CvTrainingRegime,
  DatasetVariation,
  DifficultyLevel,
  EvaluationResult,
  GroundTruth,
  ImageResolution,
  ModelComparisonResult,
  OpenVisionCategoryGroup,
  PerturbationType,
  QuestionType,
  RealImageReviewStatus,
  ScenarioTheme,
  TaskConfig,
  VisualCategory,
  VisualComplexity,
  VisualInterpreterOutput,
  VisualTask,
} from './src/types/benchmark.ts';
import {
  computeAnalytics,
  computeCorpusDiversityReport,
  computeRobustnessMetrics,
  ensureSeedBaseline,
  getCvSampleFilePath,
  getLatestCVAnalysisForTask,
  getRLPolicyStatsSummary,
  getRealImageUploadById,
  getRealImageUploadFilePath,
  getTaskById,
  getUploadsDir,
  insertApiErrorLog,
  insertCvDatasetSample,
  insertEvaluation,
  insertRealImageUpload,
  insertRobustnessPair,
  insertTask,
  insertTaskBatch,
  listAdversarialRuns,
  listAgentRuns,
  listCounterfactualPairs,
  listCvDatasetSamples,
  listEvaluations,
  listFailureRecords,
  listPipelineRuns,
  listRealImageUploads,
  listRobustnessPairs,
  listTasksPaginated,
  saveAdversarialTestResult,
  saveAgentRun,
  saveCVAnalysis,
  saveCounterfactualPair,
  savePipelineRun,
  updateRealImageUploadReview,
  updateTaskQuestion,
  updateTaskRegenerated,
} from './server/db.ts';
import { AVAILABLE_MODELS, runModelEvaluation } from './server/evaluator.ts';
import {
  generateSyntheticTask,
  generateValidatedTaskWithRetry,
  renderSvgToPngBuffer,
} from './server/generator.ts';
import { validateVisualGrounding } from './server/integrity.ts';
import { PERTURBATION_CATALOG, applyControlledPerturbation } from './server/perturbation.ts';
import { buildTaskPackage, buildZipBuffer, serializePackagePreview } from './server/taskPackage.ts';
import {
  MAX_UPLOAD_BYTES,
  analyzeTaskWithCV,
  normalizeImageToPng,
} from './server/cvEngine.ts';
import {
  buildSceneGraph,
  buildVisualTruthChain,
  generateCounterfactualTwinDraft,
  runAdversarialMutation,
  runNineCheckValidationGate,
} from './server/forgeEngines.ts';
import {
  PROMPT_REGISTRY,
  runBlindVisionReviewerAgent,
  runCandidateQuestionGeneratorAgent,
  runFailureAnalystAgent,
  runForgeOrchestrator,
  runOpenVisionDetectionAgent,
  runVisualInterpreterAgent,
} from './server/agents.ts';
import {
  recoverFailedTaskOffline,
  trainRLPolicyOfflineBatch,
} from './server/rlPolicy.ts';
import {
  ensureSeedCvDataset,
  exportCvDatasetFormatted,
  generateSyntheticCvScene,
  getOrTrainActiveCvWeights,
  mapCvLabelToGroup,
  runClosedLoopGapRemediation,
  runRealVsSyntheticAblation,
  trainAndEvaluateCvRegime,
} from './server/cvTrainer.ts';

const ADVERSARIAL_MUTATION_CATALOG: Array<{
  type: AdversarialMutationType;
  label: string;
  description: string;
}> = [
  {
    type: 'remove_numerical_label',
    label: 'Remove Numerical Labels',
    description: 'Strips numeric axis/bar values to prove OCR completeness check catches unreadable targets.',
  },
  {
    type: 'remove_axis_title',
    label: 'Strip All Text & Axes',
    description: 'Removes all SVG text nodes to verify grounding + OCR rejection.',
  },
  {
    type: 'inject_ungrounded_question',
    label: 'Inject Ungrounded Entity ("Atlantis-99")',
    description: 'Asks about an entity absent from image pixels to trigger Question Grounding REJECT.',
  },
  {
    type: 'duplicate_category_label',
    label: 'Duplicate Category Label',
    description: 'Creates ambiguous duplicate category labels across visual bars.',
  },
  {
    type: 'collapse_contrast',
    label: 'Collapse Contrast Overlay',
    description: 'Applies near-black opacity mask to trigger CV RMS contrast & blank rejection.',
  },
  {
    type: 'corrupt_answer_mismatch',
    label: 'Corrupt Ground Truth Value',
    description: 'Sets answer to UNSEEN-987654 absent from visual scene to trigger Answer Grounding REJECT.',
  },
];

const VALID_ADVERSARIAL_MUTATIONS = new Set<AdversarialMutationType>(
  ADVERSARIAL_MUTATION_CATALOG.map((m) => m.type),
);

const VALID_CATEGORIES = new Set<VisualCategory>([
  'charts_graphs',
  'tables_documents',
  'geometric_shapes',
  'spatial_reasoning',
  'diagrams_flowcharts',
]);
const VALID_DIFFICULTIES = new Set<DifficultyLevel>(['easy', 'medium', 'hard', 'expert']);
const VALID_QUESTION_TYPES = new Set<QuestionType>([
  'auto',
  'numerical_reading',
  'comparison',
  'counting',
  'spatial_reasoning',
  'diagram_flow',
]);
const VALID_COMPLEXITIES = new Set<VisualComplexity>(['low', 'medium', 'high']);
const VALID_VARIATIONS = new Set<DatasetVariation>([
  'standard',
  'dense_labels',
  'noisy_grid',
  'rotated_occluded',
]);
const VALID_SCENARIOS = new Set<ScenarioTheme>([
  'telemetry',
  'tourism',
  'finance',
  'warehouse',
  'blueprint',
  'math_clevr',
]);
const VALID_RESOLUTIONS = new Set<ImageResolution>(['800x600', '1024x768', '1280x960']);
const VALID_PERTURBATIONS = new Set<PerturbationType>(PERTURBATION_CATALOG.map((p) => p.type));

function parseScope(raw: unknown, fallback: AnalyticsScope = 'live'): AnalyticsScope {
  if (raw === 'live' || raw === 'sample' || raw === 'all') return raw;
  return fallback;
}

function parseTaskConfig(body: Record<string, unknown>): TaskConfig {
  const category = VALID_CATEGORIES.has(body.category as VisualCategory)
    ? (body.category as VisualCategory)
    : 'charts_graphs';
  const scenario = VALID_SCENARIOS.has(body.scenario as ScenarioTheme)
    ? (body.scenario as ScenarioTheme)
    : 'telemetry';
  const difficulty = VALID_DIFFICULTIES.has(body.difficulty as DifficultyLevel)
    ? (body.difficulty as DifficultyLevel)
    : 'medium';
  const questionType = VALID_QUESTION_TYPES.has(body.questionType as QuestionType)
    ? (body.questionType as QuestionType)
    : 'auto';
  const complexity = VALID_COMPLEXITIES.has(body.complexity as VisualComplexity)
    ? (body.complexity as VisualComplexity)
    : 'medium';
  const variation = VALID_VARIATIONS.has(body.variation as DatasetVariation)
    ? (body.variation as DatasetVariation)
    : 'standard';
  const resolution = VALID_RESOLUTIONS.has(body.resolution as ImageResolution)
    ? (body.resolution as ImageResolution)
    : '1024x768';
  const countRaw = Number(body.count ?? 1);
  const count = Number.isFinite(countRaw) ? Math.min(6, Math.max(1, Math.round(countRaw))) : 1;

  return { category, scenario, difficulty, count, questionType, complexity, variation, resolution };
}

function mapModelErrorStatus(msg: string): number {
  if (msg.includes('GEMINI_API_KEY') || msg.includes('UNAVAILABLE') || msg.includes('503')) return 503;
  if (msg.includes('RESOURCE_EXHAUSTED') || msg.includes('429')) return 429;
  if (msg.includes('PERMISSION_DENIED') || msg.includes('API_KEY_INVALID')) return 403;
  return 500;
}

export function createApiApp() {
  ensureSeedBaseline();
  ensureSeedCvDataset();

  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    const geminiConfigured =
      Boolean(process.env.GEMINI_API_KEY) && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY';
    res.json({
      ok: true,
      geminiConfigured,
      offlineRlEngine: 'local-rl-visual-policy-v1',
      timestamp: new Date().toISOString(),
    });
  });

  app.get('/api/models', (_req, res) => {
    res.json({ models: AVAILABLE_MODELS });
  });

  app.get('/api/tasks', (req, res) => {
    const category = typeof req.query.category === 'string' ? req.query.category : undefined;
    const difficulty = typeof req.query.difficulty === 'string' ? req.query.difficulty : undefined;
    const evalStatus = typeof req.query.evalStatus === 'string' ? req.query.evalStatus : undefined;
    const search = typeof req.query.search === 'string' ? req.query.search : undefined;
    const sort = typeof req.query.sort === 'string' ? req.query.sort : undefined;
    const includePerturbed = req.query.includePerturbed !== 'false';
    const page = Number(req.query.page ?? 1);
    const pageSize = Number(req.query.pageSize ?? 50);

    const result = listTasksPaginated({
      category,
      difficulty,
      evalStatus,
      search,
      sort,
      includePerturbed,
      page,
      pageSize,
    });
    res.json(result);
  });

  app.get('/api/tasks/:id', (req, res) => {
    const task = getTaskById(req.params.id);
    if (!task) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    res.json({ task });
  });

  app.get('/api/tasks/:id/image.png', (req, res) => {
    const task = getTaskById(req.params.id);
    if (!task) {
      res.status(404).send('Not found');
      return;
    }
    try {
      const png = renderSvgToPngBuffer(
        task.svgMarkup,
        task.perturbationType === 'reduced_resolution'
          ? { mode: 'width', value: task.width }
          : { mode: 'original' },
      );
      res.setHeader('Content-Type', 'image/png');
      res.setHeader('Cache-Control', 'no-store');
      res.send(png);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to rasterize synthetic PNG',
      });
    }
  });

  app.post('/api/tasks/generate', (req, res) => {
    try {
      const config = parseTaskConfig((req.body ?? {}) as Record<string, unknown>);
      const count = config.count ?? 1;
      const payloads = [];
      for (let i = 0; i < count; i++) {
        payloads.push(generateValidatedTaskWithRetry(config));
      }
      const created = insertTaskBatch(payloads, false);
      res.status(201).json({ tasks: created, primaryTask: created[0] });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to generate synthetic task',
      });
    }
  });

  app.post('/api/tasks/validate-grounding', (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      overrideQuestion?: string;
      overrideAnswer?: string;
      stripSvgText?: boolean;
      category?: VisualCategory;
      structuredData?: Record<string, unknown>;
      question?: string;
      groundTruth?: GroundTruth;
      svgMarkup?: string;
      width?: number;
      height?: number;
    };

    try {
      if (body.taskId) {
        const task = getTaskById(body.taskId);
        if (!task) {
          res.status(404).json({ error: 'Task not found' });
          return;
        }
        const svgMarkup = body.stripSvgText
          ? task.svgMarkup.replace(/<text\b[^>]*>[\s\S]*?<\/text>/gi, '')
          : task.svgMarkup;
        const groundTruth: GroundTruth = body.overrideAnswer !== undefined
          ? { ...task.groundTruth, answer: body.overrideAnswer }
          : task.groundTruth;
        const grounding = validateVisualGrounding({
          category: task.category,
          structuredData: task.structuredData,
          question: body.overrideQuestion ?? task.question,
          groundTruth,
          svgMarkup,
          expectedWidth: task.width,
          expectedHeight: task.height,
        });
        res.json({ valid: grounding.valid, grounding });
        return;
      }

      if (!body.category || !body.question || !body.groundTruth || !body.svgMarkup) {
        res.status(400).json({
          error: 'Provide taskId or { category, structuredData, question, groundTruth, svgMarkup }.',
        });
        return;
      }

      const grounding = validateVisualGrounding({
        category: body.category,
        structuredData: body.structuredData ?? {},
        question: body.question,
        groundTruth: body.groundTruth,
        svgMarkup: body.svgMarkup,
        expectedWidth: Number(body.width ?? 1024),
        expectedHeight: Number(body.height ?? 768),
      });
      res.json({ valid: grounding.valid, grounding });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Visual grounding validation failed',
      });
    }
  });

  app.get('/api/tasks/:id/package', (req, res) => {
    const task = getTaskById(req.params.id);
    if (!task) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    try {
      const evaluations = listEvaluations({ taskId: task.id, scope: 'all' });
      const pkg = buildTaskPackage(task, evaluations);
      res.json(serializePackagePreview(pkg));
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to build Task Package',
      });
    }
  });

  app.get('/api/tasks/:id/package.zip', (req, res) => {
    const task = getTaskById(req.params.id);
    if (!task) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    try {
      const evaluations = listEvaluations({ taskId: task.id, scope: 'all' });
      const pkg = buildTaskPackage(task, evaluations);
      const zipBuffer = buildZipBuffer(
        pkg.files.map((f) => ({
          name: `${pkg.packageName}/${f.path}`,
          data: f.data,
        })),
      );
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="${pkg.packageName}.zip"`,
      );
      res.setHeader('Cache-Control', 'no-store');
      res.send(zipBuffer);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to package task archive',
      });
    }
  });

  app.post('/api/tasks/:id/reproduce', (req, res) => {
    const existing = getTaskById(req.params.id);
    if (!existing) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    try {
      let reproducedHash = '';
      let reproducedAnswer = '';
      let matched = false;

      if (existing.parentTaskId && existing.perturbationType) {
        const parent = getTaskById(existing.parentTaskId);
        if (!parent) {
          res.status(404).json({ error: 'Parent task not found for perturbed reproduction' });
          return;
        }
        const pert = applyControlledPerturbation(parent, existing.perturbationType);
        reproducedHash = pert.integrity.imageHash;
        reproducedAnswer = pert.groundTruth.answer;
        matched =
          reproducedHash === existing.integrity.imageHash &&
          reproducedAnswer === existing.groundTruth.answer;
      } else {
        const config: TaskConfig = {
          category: existing.category,
          scenario: existing.scenario ?? 'telemetry',
          difficulty: existing.difficulty,
          questionType: existing.questionType,
          complexity: existing.complexity,
          variation: existing.variation,
          resolution: existing.resolution,
        };
        for (let offset = 0; offset < 10; offset++) {
          const candidate = generateSyntheticTask(config, existing.seed, offset);
          if (candidate.question === existing.question) {
            reproducedHash = candidate.integrity.imageHash;
            reproducedAnswer = candidate.groundTruth.answer;
            matched =
              reproducedHash === existing.integrity.imageHash &&
              reproducedAnswer === existing.groundTruth.answer;
            break;
          }
        }
        if (!reproducedHash) {
          const fallback = generateSyntheticTask(config, existing.seed, 0);
          reproducedHash = fallback.integrity.imageHash;
          reproducedAnswer = fallback.groundTruth.answer;
        }
      }

      res.json({
        reproducible: matched,
        originalHash: existing.integrity.imageHash,
        reproducedHash,
        originalAnswer: existing.groundTruth.answer,
        reproducedAnswer,
        seed: existing.seed,
        verifiedAt: new Date().toISOString(),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Reproducibility verification failed',
      });
    }
  });

  app.post('/api/tasks/:id/regenerate-image', (req, res) => {
    const existing = getTaskById(req.params.id);
    if (!existing) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    const config = parseTaskConfig({
      category: existing.category,
      scenario: existing.scenario ?? 'telemetry',
      difficulty: existing.difficulty,
      questionType: existing.questionType,
      complexity: existing.complexity,
      variation: existing.variation,
      resolution: existing.resolution,
      ...(typeof req.body === 'object' && req.body !== null ? req.body : {}),
    });
    const payload = generateValidatedTaskWithRetry(config);
    const updated = updateTaskRegenerated(existing.id, payload);
    res.json({ task: updated });
  });

  app.post('/api/tasks/:id/regenerate-question', (req, res) => {
    const existing = getTaskById(req.params.id);
    if (!existing) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    const offset = Number((req.body as { offset?: number } | undefined)?.offset ?? 1);
    const config: TaskConfig = {
      category: existing.category,
      scenario: existing.scenario ?? 'telemetry',
      difficulty: existing.difficulty,
      questionType: existing.questionType,
      complexity: existing.complexity,
      variation: existing.variation,
      resolution: existing.resolution,
    };
    const regenerated = generateSyntheticTask(config, existing.seed, Math.abs(Math.round(offset)));
    const updated = updateTaskQuestion(
      existing.id,
      regenerated.question,
      regenerated.reasoningCategory,
      regenerated.groundTruth,
      regenerated.integrity,
    );
    res.json({ task: updated });
  });

  // Robustness Lab endpoints
  app.get('/api/robustness/catalog', (_req, res) => {
    res.json({ perturbations: PERTURBATION_CATALOG });
  });

  app.post('/api/robustness/perturb', (req, res) => {
    const body = (req.body ?? {}) as { taskId?: string; perturbationType?: PerturbationType };
    if (!body.taskId || !body.perturbationType || !VALID_PERTURBATIONS.has(body.perturbationType)) {
      res.status(400).json({ error: 'Valid taskId and perturbationType are required.' });
      return;
    }
    const original = getTaskById(body.taskId);
    if (!original) {
      res.status(404).json({ error: 'Original task not found.' });
      return;
    }
    try {
      const draft = applyControlledPerturbation(original, body.perturbationType);
      const saved = insertTask(draft, false);
      res.status(201).json({
        task: saved,
        originalTask: original,
        groundTruthPreserved: draft.groundTruthPreserved,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to apply perturbation',
      });
    }
  });

  app.post('/api/robustness/evaluate-pair', async (req, res) => {
    const body = (req.body ?? {}) as {
      originalTaskId?: string;
      perturbedTaskId?: string;
      perturbationType?: PerturbationType;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.originalTaskId || !body.perturbationType || !VALID_PERTURBATIONS.has(body.perturbationType)) {
      res.status(400).json({ error: 'Valid originalTaskId and perturbationType are required.' });
      return;
    }
    const originalTask = getTaskById(body.originalTaskId);
    if (!originalTask) {
      res.status(404).json({ error: 'Original task not found.' });
      return;
    }
    const modelId = typeof body.modelId === 'string' ? body.modelId : AVAILABLE_MODELS[0].id;
    const fallbackToLocalPolicy = Boolean(body.fallbackToLocalPolicy);
    const specLabel = AVAILABLE_MODELS.find((m) => m.id === modelId)?.label ?? modelId;

    try {
      let perturbedTask: VisualTask | null = body.perturbedTaskId
        ? getTaskById(body.perturbedTaskId)
        : null;
      let groundTruthPreserved = true;

      if (!perturbedTask) {
        const draft = applyControlledPerturbation(originalTask, body.perturbationType);
        groundTruthPreserved = draft.groundTruthPreserved;
        perturbedTask = insertTask(draft, false);
      } else {
        groundTruthPreserved =
          perturbedTask.groundTruth.answer === originalTask.groundTruth.answer &&
          JSON.stringify(perturbedTask.structuredData) === JSON.stringify(originalTask.structuredData);
      }

      const [origRes, pertRes] = await Promise.all([
        runModelEvaluation(originalTask, modelId, undefined, {
          fallbackToLocalPolicy,
          onUpstreamError: (errMessage) =>
            insertApiErrorLog({
              taskId: originalTask.id,
              modelId,
              modelLabel: specLabel,
              httpStatus: mapModelErrorStatus(errMessage),
              errorMessage: errMessage,
              isSample: false,
            }),
        }),
        runModelEvaluation(perturbedTask, modelId, undefined, {
          fallbackToLocalPolicy,
          onUpstreamError: (errMessage) =>
            insertApiErrorLog({
              taskId: perturbedTask.id,
              modelId,
              modelLabel: specLabel,
              httpStatus: mapModelErrorStatus(errMessage),
              errorMessage: errMessage,
              isSample: false,
            }),
        }),
      ]);

      const origEval = insertEvaluation({
        taskId: originalTask.id,
        modelProvider: origRes.modelProvider,
        modelId: origRes.modelId,
        exactModelIdentifier: origRes.exactModelIdentifier,
        modelLabel: origRes.modelLabel,
        modelConfig: origRes.modelConfig,
        promptVersion: origRes.promptVersion,
        modelResponse: origRes.modelResponse,
        parsedAnswer: origRes.parsedAnswer,
        modelReasoning: origRes.modelReasoning,
        observedEvidence: origRes.observedEvidence,
        outcome: origRes.validation.outcome,
        score: origRes.validation.score,
        latencyMs: origRes.latencyMs,
        reasoningCategory: originalTask.reasoningCategory,
        validationMethod: origRes.validation.validationMethod,
        failureCategory: origRes.validation.failureCategory,
        failureAnalysis: origRes.validation.failureAnalysis,
        complexityFactor: origRes.validation.complexityFactor,
        validationNote: origRes.validation.validationNote,
        errorInfo: origRes.errorInfo,
        executionMode: origRes.executionMode,
        fallbackReason: origRes.fallbackReason,
        rlMetadata: origRes.rlMetadata,
        isSample: false,
      });

      const pertEval = insertEvaluation({
        taskId: perturbedTask.id,
        modelProvider: pertRes.modelProvider,
        modelId: pertRes.modelId,
        exactModelIdentifier: pertRes.exactModelIdentifier,
        modelLabel: pertRes.modelLabel,
        modelConfig: pertRes.modelConfig,
        promptVersion: pertRes.promptVersion,
        modelResponse: pertRes.modelResponse,
        parsedAnswer: pertRes.parsedAnswer,
        modelReasoning: pertRes.modelReasoning,
        observedEvidence: pertRes.observedEvidence,
        outcome: pertRes.validation.outcome,
        score: pertRes.validation.score,
        latencyMs: pertRes.latencyMs,
        reasoningCategory: perturbedTask.reasoningCategory,
        validationMethod: pertRes.validation.validationMethod,
        failureCategory: pertRes.validation.failureCategory,
        failureAnalysis: pertRes.validation.failureAnalysis,
        complexityFactor: pertRes.validation.complexityFactor,
        validationNote: pertRes.validation.validationNote,
        errorInfo: pertRes.errorInfo,
        executionMode: pertRes.executionMode,
        fallbackReason: pertRes.fallbackReason,
        rlMetadata: pertRes.rlMetadata,
        isSample: false,
      });

      const pair = insertRobustnessPair({
        originalTaskId: originalTask.id,
        perturbedTaskId: perturbedTask.id,
        perturbationType: body.perturbationType,
        modelId: origEval.modelId,
        modelLabel: origEval.modelLabel,
        originalEvaluationId: origEval.id,
        perturbedEvaluationId: pertEval.id,
        originalOutcome: origEval.outcome,
        perturbedOutcome: pertEval.outcome,
        originalScore: origEval.score,
        perturbedScore: pertEval.score,
        groundTruthPreserved,
        accuracyDelta: Number(((pertEval.score - origEval.score) * 100).toFixed(1)),
        isSample: false,
      });
      pair.originalEvaluation = origEval;
      pair.perturbedEvaluation = pertEval;

      res.status(201).json({
        pair,
        originalEvaluation: origEval,
        perturbedEvaluation: pertEval,
        metrics: computeRobustnessMetrics('live'),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Paired robustness evaluation failed';
      const httpStatus = mapModelErrorStatus(msg);
      const spec = AVAILABLE_MODELS.find((m) => m.id === modelId);
      insertApiErrorLog({
        taskId: originalTask.id,
        modelId,
        modelLabel: spec?.label ?? modelId,
        httpStatus,
        errorMessage: msg,
        isSample: false,
      });
      res.status(httpStatus).json({ error: msg });
    }
  });

  app.get('/api/robustness/metrics', (req, res) => {
    const scope = parseScope(req.query.scope, 'live');
    res.json({
      metrics: computeRobustnessMetrics(scope),
      pairs: listRobustnessPairs(scope),
    });
  });

  // Evaluation & Multi-Model Comparison endpoints
  app.get('/api/evaluations', (req, res) => {
    const taskId = typeof req.query.taskId === 'string' ? req.query.taskId : undefined;
    const outcome = typeof req.query.outcome === 'string' ? req.query.outcome : undefined;
    const scope = parseScope(req.query.scope, 'live');
    const evaluations = listEvaluations({ taskId, outcome, scope });
    res.json({ evaluations });
  });

  app.post('/api/evaluations/run', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      modelId?: string;
      customQuestion?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found' });
      return;
    }
    const modelId = typeof body.modelId === 'string' ? body.modelId : AVAILABLE_MODELS[0].id;
    const fallbackToLocalPolicy = Boolean(body.fallbackToLocalPolicy);
    const spec = AVAILABLE_MODELS.find((m) => m.id === modelId);

    try {
      const result = await runModelEvaluation(task, modelId, body.customQuestion, {
        fallbackToLocalPolicy,
        onUpstreamError: (errMessage) =>
          insertApiErrorLog({
            taskId: task.id,
            modelId,
            modelLabel: spec?.label ?? modelId,
            httpStatus: mapModelErrorStatus(errMessage),
            errorMessage: errMessage,
            isSample: false,
          }),
      });
      const saved = insertEvaluation({
        taskId: task.id,
        modelProvider: result.modelProvider,
        modelId: result.modelId,
        exactModelIdentifier: result.exactModelIdentifier,
        modelLabel: result.modelLabel,
        modelConfig: result.modelConfig,
        promptVersion: result.promptVersion,
        modelResponse: result.modelResponse,
        parsedAnswer: result.parsedAnswer,
        modelReasoning: result.modelReasoning,
        observedEvidence: result.observedEvidence,
        outcome: result.validation.outcome,
        score: result.validation.score,
        latencyMs: result.latencyMs,
        reasoningCategory: task.reasoningCategory,
        validationMethod: result.validation.validationMethod,
        failureCategory: result.validation.failureCategory,
        failureAnalysis: result.validation.failureAnalysis,
        complexityFactor: result.validation.complexityFactor,
        validationNote: result.validation.validationNote,
        errorInfo: result.errorInfo,
        executionMode: result.executionMode,
        fallbackReason: result.fallbackReason,
        rlMetadata: result.rlMetadata,
        isSample: false,
      });
      res.status(201).json({
        evaluation: saved,
        analytics: computeAnalytics('live'),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Evaluation failed';
      const httpStatus = mapModelErrorStatus(msg);
      insertApiErrorLog({
        taskId: task.id,
        modelId,
        modelLabel: spec?.label ?? modelId,
        httpStatus,
        errorMessage: msg,
        isSample: false,
      });
      res.status(httpStatus).json({ error: msg });
    }
  });

  app.post('/api/evaluations/compare', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskIds?: string[];
      modelIds?: string[];
      fallbackToLocalPolicy?: boolean;
    };
    const taskIds = Array.isArray(body.taskIds)
      ? Array.from(new Set(body.taskIds.filter((id) => typeof id === 'string'))).slice(0, 6)
      : [];
    const modelIds = Array.isArray(body.modelIds)
      ? Array.from(new Set(body.modelIds.filter((id) => typeof id === 'string'))).slice(0, 4)
      : [];
    const fallbackToLocalPolicy = Boolean(body.fallbackToLocalPolicy);

    if (taskIds.length === 0 || modelIds.length < 2) {
      res.status(400).json({ error: 'Select at least 1 task and at least 2 models to compare.' });
      return;
    }

    const resolvedTasks = taskIds
      .map((id) => getTaskById(id))
      .filter((t): t is VisualTask => t !== null);
    if (resolvedTasks.length === 0) {
      res.status(404).json({ error: 'No matching benchmark tasks found.' });
      return;
    }

    try {
      const evaluations: EvaluationResult[] = [];
      for (const task of resolvedTasks) {
        const perModel = await Promise.all(
          modelIds.map(async (modelId) => {
            const spec = AVAILABLE_MODELS.find((m) => m.id === modelId);
            const resModel = await runModelEvaluation(task, modelId, undefined, {
              fallbackToLocalPolicy,
              onUpstreamError: (errMessage) =>
                insertApiErrorLog({
                  taskId: task.id,
                  modelId,
                  modelLabel: spec?.label ?? modelId,
                  httpStatus: mapModelErrorStatus(errMessage),
                  errorMessage: errMessage,
                  isSample: false,
                }),
            });
            return insertEvaluation({
              taskId: task.id,
              modelProvider: resModel.modelProvider,
              modelId: resModel.modelId,
              exactModelIdentifier: resModel.exactModelIdentifier,
              modelLabel: resModel.modelLabel,
              modelConfig: resModel.modelConfig,
              promptVersion: resModel.promptVersion,
              modelResponse: resModel.modelResponse,
              parsedAnswer: resModel.parsedAnswer,
              modelReasoning: resModel.modelReasoning,
              observedEvidence: resModel.observedEvidence,
              outcome: resModel.validation.outcome,
              score: resModel.validation.score,
              latencyMs: resModel.latencyMs,
              reasoningCategory: task.reasoningCategory,
              validationMethod: resModel.validation.validationMethod,
              failureCategory: resModel.validation.failureCategory,
              failureAnalysis: resModel.validation.failureAnalysis,
              complexityFactor: resModel.validation.complexityFactor,
              validationNote: resModel.validation.validationNote,
              errorInfo: resModel.errorInfo,
              executionMode: resModel.executionMode,
              fallbackReason: resModel.fallbackReason,
              rlMetadata: resModel.rlMetadata,
              isSample: false,
            });
          }),
        );
        evaluations.push(...perModel);
      }

      const summary = modelIds.map((modelId) => {
        const spec = AVAILABLE_MODELS.find((m) => m.id === modelId);
        const rows = evaluations.filter((e) => e.modelId === modelId);
        const scoreSum = rows.reduce((s, r) => s + r.score, 0);
        const failed = rows.filter((r) => r.outcome !== 'correct').length;
        const latSum = rows.reduce((s, r) => s + r.latencyMs, 0);

        const byDifficulty: Record<string, { total: number; accuracy: number }> = {};
        const byCategory: Record<string, { total: number; accuracy: number }> = {};
        for (const r of rows) {
          if (!r.task) continue;
          const d = r.task.difficulty;
          const prevD = byDifficulty[d] ?? { total: 0, accuracy: 0 };
          const dSum = prevD.accuracy * prevD.total + r.score * 100;
          prevD.total += 1;
          prevD.accuracy = Number((dSum / prevD.total).toFixed(1));
          byDifficulty[d] = prevD;

          const c = r.task.category;
          const prevC = byCategory[c] ?? { total: 0, accuracy: 0 };
          const cSum = prevC.accuracy * prevC.total + r.score * 100;
          prevC.total += 1;
          prevC.accuracy = Number((cSum / prevC.total).toFixed(1));
          byCategory[c] = prevC;
        }

        return {
          modelId,
          modelLabel: spec?.label ?? modelId,
          evaluatedCount: rows.length,
          totalSelectedTasks: resolvedTasks.length,
          accuracy: rows.length > 0 ? Number(((scoreSum / rows.length) * 100).toFixed(1)) : 0,
          avgLatencyMs: rows.length > 0 ? Math.round(latSum / rows.length) : 0,
          failureRate: rows.length > 0 ? Number(((failed / rows.length) * 100).toFixed(1)) : 0,
          byDifficulty,
          byCategory,
          robustnessRetention: null,
        };
      });

      const expectedCells = resolvedTasks.length * modelIds.length;
      const comparison: ModelComparisonResult = {
        taskIds: resolvedTasks.map((t) => t.id),
        modelIds,
        isCompleteMatrix: evaluations.length === expectedCells,
        expectedCells,
        completedCells: evaluations.length,
        evaluations,
        summary,
      };

      res.status(201).json({ comparison, analytics: computeAnalytics('live') });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Model comparison failed';
      const httpStatus = mapModelErrorStatus(msg);
      insertApiErrorLog({
        taskId: resolvedTasks[0]?.id ?? null,
        modelId: modelIds.join(','),
        modelLabel: 'Comparison Batch',
        httpStatus,
        errorMessage: msg,
        isSample: false,
      });
      res.status(httpStatus).json({ error: msg });
    }
  });

  app.get('/api/analytics', (req, res) => {
    const scope = parseScope(req.query.scope, 'live');
    res.json({ analytics: computeAnalytics(scope) });
  });

  app.get('/api/analytics/diversity', (req, res) => {
    const scope = parseScope(req.query.scope, 'all');
    res.json({ diversity: computeCorpusDiversityReport(scope) });
  });

  app.get('/api/failures', (req, res) => {
    const scope = parseScope(req.query.scope, 'live');
    const failureCategory =
      typeof req.query.category === 'string' ? req.query.category : undefined;
    const failures = listFailureRecords({ scope, failureCategory });
    res.json({ failures });
  });

  // ============================================================================
  // VisEval Forge (/api/v1/*) Routes
  // ============================================================================

  app.get('/api/v1/domains', (_req, res) => {
    res.json({
      categories: Array.from(VALID_CATEGORIES),
      scenarios: Array.from(VALID_SCENARIOS),
      adversarialMutations: ADVERSARIAL_MUTATION_CATALOG,
      prompts: PROMPT_REGISTRY,
    });
  });

  app.post('/api/v1/cv/analyze', (req, res) => {
    const body = (req.body ?? {}) as { taskId?: string };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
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
      saveCVAnalysis(cvAnalysis);
      res.json({ cvAnalysis });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'CV analysis failed',
      });
    }
  });

  app.get('/api/v1/tasks/:id/forge', (req, res) => {
    const task = getTaskById(req.params.id);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
      let cvAnalysis = getLatestCVAnalysisForTask(task.id);
      if (!cvAnalysis) {
        const pngBuffer = renderSvgToPngBuffer(
          task.svgMarkup,
          task.perturbationType === 'reduced_resolution'
            ? { mode: 'width', value: task.width }
            : { mode: 'original' },
        );
        cvAnalysis = analyzeTaskWithCV({
          taskId: task.id,
          pngBuffer,
          svgMarkup: task.svgMarkup,
          category: task.category,
          expectedWidth: task.width,
          expectedHeight: task.height,
        });
        saveCVAnalysis(cvAnalysis);
      }

      const sceneGraph = buildSceneGraph(task);
      const agentRuns = listAgentRuns(15, task.id);
      const latestBlindRun = agentRuns.find((r) => r.promptId === 'blind_vision_reviewer_v1');
      const blindReview = latestBlindRun
        ? (latestBlindRun.outputJson as unknown as {
            verdict: 'PASS' | 'REVIEW' | 'REJECT';
            blindPredictedAnswer: string;
            agreesWithCandidate: boolean;
            questionClearAndGrounded: boolean;
            answerEvidentFromPixels: boolean;
            issues: string[];
            reasoning: string;
          })
        : null;

      const gateReport = runNineCheckValidationGate(task, cvAnalysis, blindReview);
      const truthChain = buildVisualTruthChain(task, cvAnalysis, sceneGraph, gateReport);

      res.json({
        task,
        cvAnalysis,
        sceneGraph,
        gateReport,
        truthChain,
        agentRuns,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to build Forge inspection view',
      });
    }
  });

  app.post('/api/v1/orchestrator/run', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      includeVlm?: boolean;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
      const { pipelineRun, agentRuns } = await runForgeOrchestrator(task, {
        includeVlm: Boolean(body.includeVlm),
        modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
        fallbackToLocalPolicy: Boolean(body.fallbackToLocalPolicy),
      });
      if (pipelineRun.cvAnalysis) {
        saveCVAnalysis(pipelineRun.cvAnalysis);
      }
      for (const run of agentRuns) {
        saveAgentRun(run);
      }
      savePipelineRun(pipelineRun);
      res.status(201).json({ pipelineRun, agentRuns });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Orchestrator run failed';
      res.status(mapModelErrorStatus(msg)).json({ error: msg });
    }
  });

  app.get('/api/v1/orchestrator/runs', (_req, res) => {
    res.json({
      pipelineRuns: listPipelineRuns(20),
      agentRuns: listAgentRuns(30),
      prompts: PROMPT_REGISTRY,
    });
  });

  app.post('/api/v1/ai/interpret', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      uploadId?: string;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    const fallbackToLocalPolicy = Boolean(body.fallbackToLocalPolicy);
    try {
      if (body.taskId) {
        const task = getTaskById(body.taskId);
        if (!task) {
          res.status(404).json({ error: 'Task not found.' });
          return;
        }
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
        saveCVAnalysis(cvAnalysis);
        const { output, runRecord } = await runVisualInterpreterAgent({
          pngBuffer,
          cvAnalysis,
          taskId: task.id,
          modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
          fallbackToLocalPolicy,
        });
        saveAgentRun(runRecord);
        res.status(201).json({ interpreter: output, runRecord, cvAnalysis });
        return;
      }

      if (body.uploadId) {
        const upload = getRealImageUploadById(body.uploadId);
        const filePath = getRealImageUploadFilePath(body.uploadId);
        if (!upload || !filePath) {
          res.status(404).json({ error: 'Uploaded image not found.' });
          return;
        }
        const pngBuffer = fs.readFileSync(filePath);
        const { output, runRecord } = await runVisualInterpreterAgent({
          pngBuffer,
          cvAnalysis: upload.cvAnalysis,
          uploadId: upload.id,
          modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
          fallbackToLocalPolicy,
        });
        saveAgentRun(runRecord);
        res.status(201).json({ interpreter: output, runRecord });
        return;
      }

      res.status(400).json({ error: 'Provide taskId or uploadId.' });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Visual Interpreter failed';
      res.status(mapModelErrorStatus(msg)).json({ error: msg });
    }
  });

  app.post('/api/v1/ai/review', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
      const pngBuffer = renderSvgToPngBuffer(
        task.svgMarkup,
        task.perturbationType === 'reduced_resolution'
          ? { mode: 'width', value: task.width }
          : { mode: 'original' },
      );
      const cvAnalysis =
        getLatestCVAnalysisForTask(task.id) ??
        saveCVAnalysis(
          analyzeTaskWithCV({
            taskId: task.id,
            pngBuffer,
            svgMarkup: task.svgMarkup,
            category: task.category,
            expectedWidth: task.width,
            expectedHeight: task.height,
          }),
        );
      const { review, runRecord } = await runBlindVisionReviewerAgent({
        pngBuffer,
        question: task.question,
        candidateAnswer: task.groundTruth.answer,
        taskId: task.id,
        modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
        task,
        cvAnalysis,
        fallbackToLocalPolicy: Boolean(body.fallbackToLocalPolicy),
      });
      saveAgentRun(runRecord);
      const sceneGraph = buildSceneGraph(task);
      const gateReport = runNineCheckValidationGate(task, cvAnalysis, review);
      const truthChain = buildVisualTruthChain(task, cvAnalysis, sceneGraph, gateReport);
      res.status(201).json({ review, runRecord, gateReport, truthChain });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Blind Vision Reviewer failed';
      res.status(mapModelErrorStatus(msg)).json({ error: msg });
    }
  });

  app.post('/api/v1/ai/failure-analysis', async (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      modelResponse?: string;
      modelReasoning?: string;
      failureCategory?: string;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
      const { analysis, runRecord } = await runFailureAnalystAgent({
        task,
        modelResponse: String(body.modelResponse ?? ''),
        modelReasoning: String(body.modelReasoning ?? ''),
        failureCategory: String(body.failureCategory ?? 'Unclassified Failure'),
        modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
        fallbackToLocalPolicy: Boolean(body.fallbackToLocalPolicy),
      });
      saveAgentRun(runRecord);
      res.status(201).json({ analysis, runRecord });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failure analyst agent failed';
      res.status(mapModelErrorStatus(msg)).json({ error: msg });
    }
  });

  app.post('/api/v1/counterfactual/generate', (req, res) => {
    const body = (req.body ?? {}) as { taskId?: string };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const parentTask = getTaskById(body.taskId);
    if (!parentTask) {
      res.status(404).json({ error: 'Parent task not found.' });
      return;
    }
    try {
      const { twinDraft, variableChanged, mutationSummary, answerChanged } =
        generateCounterfactualTwinDraft(parentTask);
      const twinTask = insertTask(twinDraft, false);
      const pair = saveCounterfactualPair({
        parentTaskId: parentTask.id,
        twinTaskId: twinTask.id,
        variableChanged,
        mutationSummary,
        parentAnswer: parentTask.groundTruth.answer,
        twinAnswer: twinTask.groundTruth.answer,
        answerChanged,
        predictedShiftValid: answerChanged && twinTask.integrity.taskIntegrityVerified,
      });
      res.status(201).json({ pair, parentTask, twinTask, answerChanged });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Counterfactual generation failed',
      });
    }
  });

  app.post('/api/v1/counterfactual/evaluate', async (req, res) => {
    const body = (req.body ?? {}) as {
      pairId?: string;
      modelId?: string;
      fallbackToLocalPolicy?: boolean;
    };
    if (!body.pairId || typeof body.pairId !== 'string') {
      res.status(400).json({ error: 'pairId is required.' });
      return;
    }
    const pair = listCounterfactualPairs(100).find((p) => p.id === body.pairId);
    if (!pair || !pair.parentTask || !pair.twinTask) {
      res.status(404).json({ error: 'Counterfactual twin pair not found.' });
      return;
    }
    const modelId = typeof body.modelId === 'string' ? body.modelId : AVAILABLE_MODELS[0].id;
    const fallbackToLocalPolicy = Boolean(body.fallbackToLocalPolicy);
    const specLabel = AVAILABLE_MODELS.find((m) => m.id === modelId)?.label ?? modelId;
    const parentTask = pair.parentTask;
    const twinTask = pair.twinTask;
    try {
      const [parentRes, twinRes] = await Promise.all([
        runModelEvaluation(parentTask, modelId, undefined, {
          fallbackToLocalPolicy,
          onUpstreamError: (errMessage) =>
            insertApiErrorLog({
              taskId: parentTask.id,
              modelId,
              modelLabel: specLabel,
              httpStatus: mapModelErrorStatus(errMessage),
              errorMessage: errMessage,
              isSample: false,
            }),
        }),
        runModelEvaluation(twinTask, modelId, undefined, {
          fallbackToLocalPolicy,
          onUpstreamError: (errMessage) =>
            insertApiErrorLog({
              taskId: twinTask.id,
              modelId,
              modelLabel: specLabel,
              httpStatus: mapModelErrorStatus(errMessage),
              errorMessage: errMessage,
              isSample: false,
            }),
        }),
      ]);
      const parentEvaluation = insertEvaluation({
        taskId: parentTask.id,
        modelProvider: parentRes.modelProvider,
        modelId: parentRes.modelId,
        exactModelIdentifier: parentRes.exactModelIdentifier,
        modelLabel: parentRes.modelLabel,
        modelConfig: parentRes.modelConfig,
        promptVersion: parentRes.promptVersion,
        modelResponse: parentRes.modelResponse,
        parsedAnswer: parentRes.parsedAnswer,
        modelReasoning: parentRes.modelReasoning,
        observedEvidence: parentRes.observedEvidence,
        outcome: parentRes.validation.outcome,
        score: parentRes.validation.score,
        latencyMs: parentRes.latencyMs,
        reasoningCategory: parentTask.reasoningCategory,
        validationMethod: parentRes.validation.validationMethod,
        failureCategory: parentRes.validation.failureCategory,
        failureAnalysis: parentRes.validation.failureAnalysis,
        complexityFactor: parentRes.validation.complexityFactor,
        validationNote: parentRes.validation.validationNote,
        errorInfo: parentRes.errorInfo,
        executionMode: parentRes.executionMode,
        fallbackReason: parentRes.fallbackReason,
        rlMetadata: parentRes.rlMetadata,
        isSample: false,
      });
      const twinEvaluation = insertEvaluation({
        taskId: twinTask.id,
        modelProvider: twinRes.modelProvider,
        modelId: twinRes.modelId,
        exactModelIdentifier: twinRes.exactModelIdentifier,
        modelLabel: twinRes.modelLabel,
        modelConfig: twinRes.modelConfig,
        promptVersion: twinRes.promptVersion,
        modelResponse: twinRes.modelResponse,
        parsedAnswer: twinRes.parsedAnswer,
        modelReasoning: twinRes.modelReasoning,
        observedEvidence: twinRes.observedEvidence,
        outcome: twinRes.validation.outcome,
        score: twinRes.validation.score,
        latencyMs: twinRes.latencyMs,
        reasoningCategory: twinTask.reasoningCategory,
        validationMethod: twinRes.validation.validationMethod,
        failureCategory: twinRes.validation.failureCategory,
        failureAnalysis: twinRes.validation.failureAnalysis,
        complexityFactor: twinRes.validation.complexityFactor,
        validationNote: twinRes.validation.validationNote,
        errorInfo: twinRes.errorInfo,
        executionMode: twinRes.executionMode,
        fallbackReason: twinRes.fallbackReason,
        rlMetadata: twinRes.rlMetadata,
        isSample: false,
      });

      const predictionShifted = parentEvaluation.parsedAnswer !== twinEvaluation.parsedAnswer;
      const bothCorrect =
        parentEvaluation.outcome === 'correct' && twinEvaluation.outcome === 'correct';
      res.status(201).json({
        pair,
        parentEvaluation,
        twinEvaluation,
        predictionShifted,
        bothCorrect,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Counterfactual evaluation failed';
      res.status(mapModelErrorStatus(msg)).json({ error: msg });
    }
  });

  app.get('/api/v1/counterfactual/pairs', (_req, res) => {
    res.json({ pairs: listCounterfactualPairs(25) });
  });

  app.post('/api/v1/adversarial/run', (req, res) => {
    const body = (req.body ?? {}) as {
      taskId?: string;
      mutationType?: AdversarialMutationType;
    };
    if (
      !body.taskId ||
      !body.mutationType ||
      !VALID_ADVERSARIAL_MUTATIONS.has(body.mutationType)
    ) {
      res.status(400).json({ error: 'Valid taskId and mutationType are required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Task not found.' });
      return;
    }
    try {
      const result = runAdversarialMutation(task, body.mutationType);
      saveAdversarialTestResult(result);
      res.status(201).json({ result });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Adversarial mutation test failed',
      });
    }
  });

  app.get('/api/v1/adversarial/runs', (_req, res) => {
    res.json({
      runs: listAdversarialRuns(25),
      catalog: ADVERSARIAL_MUTATION_CATALOG,
    });
  });

  app.post(
    '/api/v1/images/upload',
    express.json({ limit: '9mb' }),
    async (req, res) => {
      const body = (req.body ?? {}) as {
        filename?: string;
        imageBase64?: string;
        runVlm?: boolean;
      };
      if (!body.imageBase64 || typeof body.imageBase64 !== 'string') {
        res.status(400).json({ error: 'imageBase64 is required.' });
        return;
      }

      try {
        const cleanedB64 = body.imageBase64
          .trim()
          .replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '');
        const rawBuffer = Buffer.from(cleanedB64, 'base64');
        if (rawBuffer.length === 0 || rawBuffer.length > MAX_UPLOAD_BYTES) {
          res.status(400).json({
            error: `Image payload invalid or exceeds ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB limit.`,
          });
          return;
        }

        const { pngBuffer } = normalizeImageToPng(rawBuffer);
        const uploadId = `UPL-${crypto.randomUUID().slice(0, 10)}`;
        const safeOriginalName = path.basename(String(body.filename || 'uploaded-image.png')).slice(0, 120);
        const storageFilename = `${uploadId}.png`;
        const storagePath = path.join(getUploadsDir(), storageFilename);
        fs.writeFileSync(storagePath, pngBuffer);

        const cvAnalysis = analyzeTaskWithCV({
          uploadId,
          pngBuffer,
        });
        saveCVAnalysis(cvAnalysis);

        let interpreterOutput: VisualInterpreterOutput | null = null;
        let candidateQuestions: CandidateQuestionProposal[] = [];
        const agentRuns = [];

        const hasKey =
          Boolean(process.env.GEMINI_API_KEY) &&
          process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY';

        if (body.runVlm !== false && hasKey && cvAnalysis.quality.qualityStatus !== 'REJECT') {
          try {
            const interp = await runVisualInterpreterAgent({
              pngBuffer,
              cvAnalysis,
              uploadId,
            });
            interpreterOutput = interp.output;
            agentRuns.push(saveAgentRun(interp.runRecord));

            const qgen = await runCandidateQuestionGeneratorAgent({
              pngBuffer,
              interpreter: interp.output,
              uploadId,
            });
            candidateQuestions = qgen.questions;
            agentRuns.push(saveAgentRun(qgen.runRecord));
          } catch {
            // Preserve upload & CV inspection cleanly even if VLM call errors or throttles
          }
        }

        const reviewStatus: RealImageReviewStatus =
          cvAnalysis.quality.qualityStatus === 'REJECT'
            ? 'REJECTED'
            : cvAnalysis.quality.qualityStatus === 'PASS' && candidateQuestions.length > 0
              ? 'CANDIDATE'
              : 'NEEDS_REVIEW';

        const upload = insertRealImageUpload({
          id: uploadId,
          filename: safeOriginalName,
          mimeType: 'image/png',
          storagePath: storageFilename,
          width: cvAnalysis.quality.width,
          height: cvAnalysis.quality.height,
          sha256: cvAnalysis.quality.sha256,
          dhash: cvAnalysis.quality.dhash,
          reviewStatus,
          cvAnalysis,
          interpreterOutput,
          candidateQuestions,
        });

        res.status(201).json({ upload, agentRuns });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Image upload validation failed';
        const isClientErr =
          msg.includes('Unsupported') ||
          msg.includes('exceeds') ||
          msg.includes('empty');
        res.status(isClientErr ? 400 : 500).json({ error: msg });
      }
    },
  );

  app.get('/api/v1/images/:id/file', (req, res) => {
    const filePath = getRealImageUploadFilePath(req.params.id);
    if (!filePath) {
      res.status(404).send('Image not found');
      return;
    }
    res.setHeader('Content-Type', 'image/png');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cache-Control', 'no-store');
    res.sendFile(filePath);
  });

  app.get('/api/v1/reviews/queue', (req, res) => {
    const status = typeof req.query.status === 'string' ? req.query.status : undefined;
    res.json({ items: listRealImageUploads(status, 40) });
  });

  app.post('/api/v1/reviews/:id/approve', (req, res) => {
    const body = (req.body ?? {}) as { status?: string; note?: string };
    const status: RealImageReviewStatus =
      body.status === 'VERIFIED' ? 'VERIFIED' : 'HUMAN_CONFIRMED';
    const note = typeof body.note === 'string' ? body.note.slice(0, 500) : undefined;
    const updated = updateRealImageUploadReview(req.params.id, status, note);
    if (!updated) {
      res.status(404).json({ error: 'Upload record not found.' });
      return;
    }
    res.json({ item: updated });
  });

  app.post('/api/v1/reviews/:id/reject', (req, res) => {
    const body = (req.body ?? {}) as { note?: string };
    const note = typeof body.note === 'string' ? body.note.slice(0, 500) : undefined;
    const updated = updateRealImageUploadReview(req.params.id, 'REJECTED', note);
    if (!updated) {
      res.status(404).json({ error: 'Upload record not found.' });
      return;
    }
    res.json({ item: updated });
  });

  app.post(
    '/api/v1/vision/detect',
    express.json({ limit: '9mb' }),
    async (req, res) => {
      const body = (req.body ?? {}) as {
        imageBase64?: string;
        filename?: string;
        confidenceThreshold?: number;
        iouThreshold?: number;
        targetClasses?: string[];
        referenceWidthMeters?: number | null;
        estimateDimensions?: boolean;
        detectEmptySpaces?: boolean;
        modelId?: string;
        fallbackToLocalPolicy?: boolean;
        saveToReviewQueue?: boolean;
        clientDetections?: Array<{
          label: string;
          confidence: number;
          box_2d: [number, number, number, number];
          categoryGroup?: string;
          estimationBasis?: string;
        }>;
      };

      if (!body.imageBase64 || typeof body.imageBase64 !== 'string') {
        res.status(400).json({ error: 'imageBase64 is required.' });
        return;
      }

      try {
        const cleanedB64 = body.imageBase64
          .trim()
          .replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '');
        const rawBuffer = Buffer.from(cleanedB64, 'base64');
        if (rawBuffer.length === 0 || rawBuffer.length > MAX_UPLOAD_BYTES) {
          res.status(400).json({
            error: `Image payload invalid or exceeds ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB limit.`,
          });
          return;
        }

        const { pngBuffer } = normalizeImageToPng(rawBuffer);
        const safeName = path.basename(String(body.filename || 'open-vision-input.png')).slice(0, 120);
        const cvAnalysis = analyzeTaskWithCV({
          uploadId: `OV-TMP-${crypto.randomUUID().slice(0, 8)}`,
          pngBuffer,
        });

        const { result, runRecord } = await runOpenVisionDetectionAgent({
          pngBuffer,
          cvAnalysis,
          filename: safeName,
          confidenceThreshold: body.confidenceThreshold,
          iouThreshold: body.iouThreshold,
          targetClasses: Array.isArray(body.targetClasses) ? body.targetClasses : undefined,
          referenceWidthMeters: body.referenceWidthMeters ?? null,
          estimateDimensions: body.estimateDimensions !== false,
          detectEmptySpaces: body.detectEmptySpaces !== false,
          modelId: typeof body.modelId === 'string' ? body.modelId : undefined,
          fallbackToLocalPolicy: Boolean(body.fallbackToLocalPolicy),
          clientDetections: Array.isArray(body.clientDetections)
            ? (body.clientDetections as Array<{
                label: string;
                confidence: number;
                box_2d: [number, number, number, number];
                categoryGroup?: OpenVisionCategoryGroup;
                estimationBasis?: string;
              }>)
            : undefined,
        });

        saveAgentRun(runRecord);

        let savedUpload = null;
        if (body.saveToReviewQueue) {
          const uploadId = `UPL-${crypto.randomUUID().slice(0, 10)}`;
          const storageFilename = `${uploadId}.png`;
          fs.writeFileSync(path.join(getUploadsDir(), storageFilename), pngBuffer);
          const candidateQuestions: CandidateQuestionProposal[] = result.groundedQuestions.map(
            (q, idx) => ({
              id: `OVQ-${idx + 1}-${crypto.randomUUID().slice(0, 6)}`,
              question: q.question,
              candidateAnswer: q.answer,
              answerType: 'text',
              reasoningType: q.reasoningType || 'object_detection',
              evidenceSummary: q.evidence,
              confidence: result.detections[0]?.confidence ?? 0.85,
              groundedInObservedFacts: true,
            }),
          );
          savedUpload = insertRealImageUpload({
            id: uploadId,
            filename: safeName,
            mimeType: 'image/png',
            storagePath: storageFilename,
            width: cvAnalysis.quality.width,
            height: cvAnalysis.quality.height,
            sha256: cvAnalysis.quality.sha256,
            dhash: cvAnalysis.quality.dhash,
            reviewStatus: candidateQuestions.length > 0 ? 'CANDIDATE' : 'NEEDS_REVIEW',
            cvAnalysis,
            interpreterOutput: {
              observedFacts: result.detections.map(
                (d) => `${d.label} (${Math.round(d.confidence * 100)}%)`,
              ),
              inferredInformation: [],
              uncertainObservations: [],
              sceneSummary: result.sceneSummary,
            },
            candidateQuestions,
          });
        }

        res.json({ result, savedUpload });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Open Vision object detection failed';
        const isClientErr =
          msg.includes('Unsupported') ||
          msg.includes('exceeds') ||
          msg.includes('corrupted') ||
          msg.includes('Image payload');
        res.status(isClientErr ? 400 : mapModelErrorStatus(msg)).json({ error: msg });
      }
    },
  );

  // Offline Local RL Visual Policy (Q-Learning) Routes
  app.get('/api/v1/rl-policy/stats', (_req, res) => {
    res.json({ stats: getRLPolicyStatsSummary() });
  });

  app.post('/api/v1/rl-policy/train', async (req, res) => {
    const body = (req.body ?? {}) as { rounds?: number };
    try {
      const trainResult = await trainRLPolicyOfflineBatch({
        rounds: typeof body.rounds === 'number' ? body.rounds : 12,
      });
      res.status(201).json({
        ...trainResult,
        analytics: computeAnalytics('live'),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Offline RL policy training failed',
      });
    }
  });

  app.post('/api/v1/rl-policy/recover-failure', async (req, res) => {
    const body = (req.body ?? {}) as { taskId?: string; customQuestion?: string };
    if (!body.taskId || typeof body.taskId !== 'string') {
      res.status(400).json({ error: 'taskId is required.' });
      return;
    }
    const task = getTaskById(body.taskId);
    if (!task) {
      res.status(404).json({ error: 'Benchmark task not found.' });
      return;
    }
    try {
      const result = await recoverFailedTaskOffline({
        task,
        customQuestion: typeof body.customQuestion === 'string' ? body.customQuestion : undefined,
      });
      const saved = insertEvaluation({
        taskId: task.id,
        modelProvider: result.modelProvider,
        modelId: result.modelId,
        exactModelIdentifier: result.exactModelIdentifier,
        modelLabel: result.modelLabel,
        modelConfig: result.modelConfig,
        promptVersion: result.promptVersion,
        modelResponse: result.modelResponse,
        parsedAnswer: result.parsedAnswer,
        modelReasoning: result.modelReasoning,
        observedEvidence: result.observedEvidence,
        outcome: result.validation.outcome,
        score: result.validation.score,
        latencyMs: result.latencyMs,
        reasoningCategory: task.reasoningCategory,
        validationMethod: result.validation.validationMethod,
        failureCategory: result.validation.failureCategory,
        failureAnalysis: result.validation.failureAnalysis,
        complexityFactor: result.validation.complexityFactor,
        validationNote: result.validation.validationNote,
        errorInfo: result.errorInfo,
        executionMode: result.executionMode,
        fallbackReason: result.fallbackReason,
        rlMetadata: result.rlMetadata,
        isSample: false,
      });
      res.status(201).json({
        evaluation: saved,
        stats: getRLPolicyStatsSummary(),
        analytics: computeAnalytics('live'),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Offline RL failure recovery failed',
      });
    }
  });

  // Closed-Loop Computer Vision Development & Real vs Synthetic Training Routes
  const VALID_CV_DOMAINS = new Set<CvApplicationDomain>([
    'warehouse_automation',
    'manufacturing_inspection',
    'robotic_detection',
    'industrial_parts',
  ]);
  const VALID_CV_CONDITIONS = new Set<CvConditionTag>([
    'standard',
    'low_light',
    'partial_occlusion',
    'viewpoint_shift',
    'cluttered_scene',
  ]);
  const VALID_CV_SPLITS = new Set<CvDatasetSplit>(['train', 'held_out_test']);
  const VALID_CV_REGIMES = new Set<CvTrainingRegime>(['real_only', 'synthetic_only', 'combined']);

  app.get('/api/v1/cv-dev/overview', (_req, res) => {
    try {
      const { summary, report } = getOrTrainActiveCvWeights();
      const samples = listCvDatasetSamples();
      const trainSamples = samples.filter((s) => s.split === 'train');
      const heldOutSamples = samples.filter((s) => s.split === 'held_out_test');
      const realTrainCount = trainSamples.filter((s) => s.sourceType === 'real').length;
      const syntheticTrainCount = trainSamples.filter((s) => s.sourceType === 'synthetic').length;

      res.json({
        samples,
        activeModel: summary,
        latestReport: report,
        stats: {
          totalSamples: samples.length,
          trainSamplesCount: trainSamples.length,
          heldOutSamplesCount: heldOutSamples.length,
          realTrainCount,
          syntheticTrainCount,
          totalAnnotations: samples.reduce((acc, s) => acc + s.annotations.length, 0),
        },
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to load CV development overview',
      });
    }
  });

  app.get('/api/v1/cv-dev/samples/:id/image.png', (req, res) => {
    const filePath = getCvSampleFilePath(req.params.id);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: 'CV sample image not found' });
      return;
    }
    res.setHeader('Content-Type', 'image/png');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    res.sendFile(path.resolve(filePath));
  });

  app.post('/api/v1/cv-dev/samples/generate', (req, res) => {
    const body = (req.body ?? {}) as {
      domain?: unknown;
      conditionTag?: unknown;
      split?: unknown;
      count?: unknown;
      targetClasses?: unknown;
      customTitle?: unknown;
    };
    const domain = VALID_CV_DOMAINS.has(body.domain as CvApplicationDomain)
      ? (body.domain as CvApplicationDomain)
      : 'warehouse_automation';
    const conditionTag = VALID_CV_CONDITIONS.has(body.conditionTag as CvConditionTag)
      ? (body.conditionTag as CvConditionTag)
      : 'low_light';
    const split = VALID_CV_SPLITS.has(body.split as CvDatasetSplit)
      ? (body.split as CvDatasetSplit)
      : 'train';
    const countRaw = Number(body.count ?? 2);
    const count = Number.isFinite(countRaw) ? Math.min(6, Math.max(1, Math.round(countRaw))) : 2;
    const targetClasses = Array.isArray(body.targetClasses)
      ? body.targetClasses
          .map((c) => String(c).trim().toLowerCase().replace(/\s+/g, '_'))
          .filter(Boolean)
      : undefined;

    try {
      const createdSamples = [];
      for (let i = 0; i < count; i++) {
        const built = generateSyntheticCvScene({
          domain,
          conditionTag,
          split,
          sourceType: 'synthetic',
          seed: Math.floor(Date.now() % 100000) + i * 47,
          customTitle:
            typeof body.customTitle === 'string' && body.customTitle.trim()
              ? count > 1
                ? `${body.customTitle.trim()} #${i + 1}`
                : body.customTitle.trim()
              : undefined,
          targetClasses,
        });
        createdSamples.push(insertCvDatasetSample(built));
      }
      res.status(201).json({
        createdSamples,
        samples: listCvDatasetSamples(),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to generate synthetic CV scene',
      });
    }
  });

  app.post('/api/v1/cv-dev/samples/ingest-real', express.json({ limit: '9mb' }), (req, res) => {
    const body = (req.body ?? {}) as {
      imageBase64?: unknown;
      title?: unknown;
      domain?: unknown;
      conditionTag?: unknown;
      split?: unknown;
      annotations?: Array<{
        label?: unknown;
        box_2d?: unknown;
        depthMeters?: unknown;
      }>;
    };

    if (typeof body.imageBase64 !== 'string' || !body.imageBase64.trim()) {
      res.status(400).json({ error: 'imageBase64 payload is required.' });
      return;
    }

    try {
      const cleanedB64 = body.imageBase64
        .trim()
        .replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '');
      const rawBuffer = Buffer.from(cleanedB64, 'base64');
      if (rawBuffer.length === 0 || rawBuffer.length > MAX_UPLOAD_BYTES) {
        res.status(400).json({
          error: `Image payload invalid or exceeds ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB limit.`,
        });
        return;
      }

      const { pngBuffer } = normalizeImageToPng(rawBuffer);
      const cvMetrics = analyzeTaskWithCV({
        uploadId: `CV-REAL-${crypto.randomUUID().slice(0, 8)}`,
        pngBuffer,
      });
      const { width, height } = cvMetrics.quality;
      if (cvMetrics.quality.blankRatio > 0.97) {
        res.status(400).json({ error: 'Image is blank or low-information and cannot be ingested.' });
        return;
      }

      const domain = VALID_CV_DOMAINS.has(body.domain as CvApplicationDomain)
        ? (body.domain as CvApplicationDomain)
        : 'warehouse_automation';
      const conditionTag = VALID_CV_CONDITIONS.has(body.conditionTag as CvConditionTag)
        ? (body.conditionTag as CvConditionTag)
        : 'standard';
      const split = VALID_CV_SPLITS.has(body.split as CvDatasetSplit)
        ? (body.split as CvDatasetSplit)
        : 'train';

      const parsedAnnotations: CvAnnotationItem[] = Array.isArray(body.annotations)
        ? body.annotations
            .filter((a) => a && typeof a.label === 'string' && Array.isArray(a.box_2d) && a.box_2d.length === 4)
            .slice(0, 24)
            .map((a, idx) => {
              const rawBox = a.box_2d as number[];
              const ymin = Math.max(0, Math.min(998, Math.round(Number(rawBox[0]) || 0)));
              const xmin = Math.max(0, Math.min(998, Math.round(Number(rawBox[1]) || 0)));
              const ymax = Math.max(ymin + 2, Math.min(1000, Math.round(Number(rawBox[2]) || ymin + 50)));
              const xmax = Math.max(xmin + 2, Math.min(1000, Math.round(Number(rawBox[3]) || xmin + 50)));
              const label = String(a.label).trim().toLowerCase().replace(/\s+/g, '_');
              return {
                id: `REAL-ANN-${idx + 1}-${crypto.randomUUID().slice(0, 6)}`,
                label,
                categoryGroup: mapCvLabelToGroup(label),
                box_2d: [ymin, xmin, ymax, xmax],
                depthMeters:
                  typeof a.depthMeters === 'number' && Number.isFinite(a.depthMeters)
                    ? Number(a.depthMeters.toFixed(1))
                    : undefined,
              };
            })
        : [];

      if (parsedAnnotations.length === 0) {
        res.status(400).json({ error: 'At least one bounding-box annotation is required to ingest a sample.' });
        return;
      }

      const sample = insertCvDatasetSample({
        title:
          typeof body.title === 'string' && body.title.trim()
            ? body.title.trim().slice(0, 120)
            : `Real Capture (${parsedAnnotations.length} boxes)`,
        domain,
        sourceType: 'real',
        split,
        conditionTag,
        pngBuffer,
        width,
        height,
        annotations: parsedAnnotations,
      });

      res.status(201).json({ sample, samples: listCvDatasetSamples() });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to ingest real CV capture';
      const isClientErr =
        msg.includes('Unsupported') ||
        msg.includes('exceeds') ||
        msg.includes('corrupted') ||
        msg.includes('Image payload');
      res.status(isClientErr ? 400 : 500).json({ error: msg });
    }
  });

  app.post('/api/v1/cv-dev/train', (req, res) => {
    const body = (req.body ?? {}) as {
      regime?: unknown;
      epochs?: unknown;
      learningRate?: unknown;
    };
    const regime = VALID_CV_REGIMES.has(body.regime as CvTrainingRegime)
      ? (body.regime as CvTrainingRegime)
      : 'combined';
    const epochs = typeof body.epochs === 'number' ? body.epochs : 50;
    const learningRate = typeof body.learningRate === 'number' ? body.learningRate : 0.35;

    try {
      const trained = trainAndEvaluateCvRegime({
        regime,
        epochs,
        learningRate,
        persistAsActive: true,
      });
      res.status(201).json({
        report: trained.report,
        activeModel: trained.savedModel,
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'CV model training failed',
      });
    }
  });

  app.post('/api/v1/cv-dev/ablation', (req, res) => {
    const body = (req.body ?? {}) as { epochs?: unknown; learningRate?: unknown };
    try {
      const result = runRealVsSyntheticAblation({
        epochs: typeof body.epochs === 'number' ? body.epochs : 50,
        learningRate: typeof body.learningRate === 'number' ? body.learningRate : 0.35,
      });
      res.status(201).json(result);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Real vs. Synthetic ablation failed',
      });
    }
  });

  app.post('/api/v1/cv-dev/remediate-gaps', (req, res) => {
    const body = (req.body ?? {}) as { maxGenerated?: unknown; epochs?: unknown };
    try {
      const result = runClosedLoopGapRemediation({
        maxGenerated: typeof body.maxGenerated === 'number' ? body.maxGenerated : 4,
        epochs: typeof body.epochs === 'number' ? body.epochs : 55,
      });
      res.status(201).json({
        ...result,
        samples: listCvDatasetSamples(),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Closed-loop gap remediation failed',
      });
    }
  });

  app.get('/api/v1/cv-dev/export', (req, res) => {
    const formatRaw = typeof req.query.format === 'string' ? req.query.format.toLowerCase() : 'coco';
    const format: 'coco' | 'yolo' | 'kitti' =
      formatRaw === 'yolo' ? 'yolo' : formatRaw === 'kitti' ? 'kitti' : 'coco';
    try {
      const exported = exportCvDatasetFormatted(format);
      res.setHeader('Content-Type', exported.mimeType);
      res.setHeader('Content-Disposition', `attachment; filename="${exported.filename}"`);
      res.send(exported.content);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Dataset export failed',
      });
    }
  });

  return app;
}

async function startServer() {
  const app = createApiApp();

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*path', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build not found. Run npm run build.');
      }
    });
  }

  const PORT = Number(process.env.PORT) || 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Visual Task Factory server running at http://0.0.0.0:${PORT}`);
  });
}

if (process.env.VTF_NO_LISTEN !== '1') {
  startServer().catch((err) => {
    console.error('Failed to start Visual Task Factory server:', err);
    process.exit(1);
  });
}
