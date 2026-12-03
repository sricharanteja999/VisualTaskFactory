import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type {
  AdversarialTestResult,
  AgentRunRecord,
  AnalyticsScope,
  BenchmarkAnalytics,
  CVAnalysisResult,
  CandidateQuestionProposal,
  ConfidenceInterval,
  CorpusDiversityReport,
  CounterfactualTwinRecord,
  CvAnnotationItem,
  CvApplicationDomain,
  CvConditionTag,
  CvDatasetSampleRecord,
  CvDatasetSource,
  CvDatasetSplit,
  CvTrainedModelSummary,
  CvTrainingRegime,
  DifficultyLevel,
  EvaluationOutcome,
  EvaluationResult,
  FailureCategory,
  FailureRecord,
  OrchestratorPipelineRun,
  PerturbationType,
  QuestionType,
  RLDecisionMetadata,
  RLPolicyEpisode,
  RLPolicyQEntry,
  RLPolicyStats,
  RLVisualAction,
  RealImageReviewStatus,
  RealImageUploadRecord,
  ReasoningCategory,
  RobustnessMetrics,
  RobustnessPair,
  ScenarioTheme,
  TaskConfig,
  TaskIntegrity,
  VisualCategory,
  VisualComplexity,
  VisualInterpreterOutput,
  VisualTask,
} from '../src/types/benchmark.ts';
import {
  AVAILABLE_MODELS,
  PROMPT_VERSION,
  classifyFailureCategory,
  validateResponseAgainstGroundTruth,
} from './evaluator.ts';
import { generateSyntheticTask, renderSvgToPngBuffer } from './generator.ts';
import { GENERATOR_VERSION, runFullTaskIntegrityValidation } from './integrity.ts';
import { PERTURBATION_CATALOG, type PerturbedTaskDraft } from './perturbation.ts';

const DATA_DIR = path.resolve(process.cwd(), 'data');
const DB_PATH = process.env.VTF_DB_PATH
  ? path.resolve(process.env.VTF_DB_PATH)
  : path.join(DATA_DIR, 'vtf.db');

const dbDir = path.dirname(DB_PATH);
if (!fs.existsSync(dbDir)) {
  fs.mkdirSync(dbDir, { recursive: true });
}

export const db = new DatabaseSync(DB_PATH);

function getTableColumns(tableName: string): Set<string> {
  const rows = db.prepare(`PRAGMA table_info(${tableName})`).all() as Array<{ name: string }>;
  return new Set(rows.map((r) => r.name));
}

function addColumnIfMissing(tableName: string, columnDef: string, columnName: string): void {
  const cols = getTableColumns(tableName);
  if (!cols.has(columnName)) {
    db.exec(`ALTER TABLE ${tableName} ADD COLUMN ${columnDef};`);
  }
}

function mapLegacyFailurePattern(pattern: string | null | undefined, rc: ReasoningCategory): FailureCategory {
  if (!pattern) {
    switch (rc) {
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
  const p = pattern.toLowerCase();
  if (p.includes('numerical')) return 'Numerical Reading Error';
  if (p.includes('chart')) return 'Chart Interpretation Error';
  if (p.includes('counting')) return 'Object Counting Error';
  if (p.includes('spatial')) return 'Spatial Reasoning Error';
  if (p.includes('diagram')) return 'Diagram Understanding Error';
  if (p.includes('similar') || p.includes('comparison')) return 'Visual Comparison Error';
  if (p.includes('resolution')) return 'Resolution Sensitivity';
  if (p.includes('complexity')) return 'Complexity Sensitivity';
  if (p.includes('parsing')) return 'Response Parsing Error';
  return 'Unclassified Failure';
}

function runMigrations(): void {
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS sequences (
      name TEXT PRIMARY KEY,
      value INTEGER NOT NULL
    );

    CREATE TABLE IF NOT EXISTS tasks (
      id TEXT PRIMARY KEY,
      display_id TEXT,
      seed INTEGER NOT NULL,
      category TEXT NOT NULL,
      difficulty TEXT NOT NULL,
      question_type TEXT NOT NULL,
      reasoning_category TEXT NOT NULL,
      complexity TEXT NOT NULL,
      variation TEXT NOT NULL,
      resolution TEXT NOT NULL,
      width INTEGER NOT NULL,
      height INTEGER NOT NULL,
      title TEXT NOT NULL,
      question TEXT NOT NULL,
      structured_data TEXT NOT NULL,
      ground_truth TEXT NOT NULL,
      integrity_json TEXT,
      parent_task_id TEXT,
      perturbation_type TEXT,
      perturbation_params TEXT,
      svg_markup TEXT NOT NULL,
      is_sample INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS evaluations (
      id TEXT PRIMARY KEY,
      task_id TEXT NOT NULL,
      model_provider TEXT NOT NULL DEFAULT 'Google Gemini',
      model_id TEXT NOT NULL,
      exact_model_identifier TEXT NOT NULL DEFAULT '',
      model_label TEXT NOT NULL,
      model_config TEXT NOT NULL DEFAULT '{}',
      prompt_version TEXT NOT NULL DEFAULT 'v2.1-strict-visual',
      model_answer TEXT NOT NULL,
      parsed_answer TEXT NOT NULL DEFAULT '',
      model_reasoning TEXT NOT NULL,
      observed_evidence TEXT NOT NULL,
      outcome TEXT NOT NULL,
      score REAL NOT NULL,
      latency_ms INTEGER NOT NULL,
      reasoning_category TEXT NOT NULL,
      validation_method TEXT NOT NULL DEFAULT '',
      failure_pattern TEXT,
      failure_category TEXT,
      failure_analysis TEXT NOT NULL,
      complexity_factor TEXT NOT NULL,
      validation_note TEXT NOT NULL,
      error_info TEXT,
      image_hash TEXT NOT NULL DEFAULT '',
      is_sample INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS api_error_logs (
      id TEXT PRIMARY KEY,
      task_id TEXT,
      model_id TEXT NOT NULL,
      model_label TEXT NOT NULL,
      http_status INTEGER NOT NULL,
      error_message TEXT NOT NULL,
      is_sample INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS failures (
      id TEXT PRIMARY KEY,
      task_id TEXT NOT NULL,
      task_display_id TEXT NOT NULL,
      evaluation_id TEXT NOT NULL UNIQUE,
      model_id TEXT NOT NULL,
      model_label TEXT NOT NULL,
      ground_truth TEXT NOT NULL,
      model_response TEXT NOT NULL,
      parsed_answer TEXT NOT NULL,
      outcome TEXT NOT NULL,
      failure_category TEXT NOT NULL,
      observed_pattern_note TEXT NOT NULL,
      perturbation_type TEXT,
      parent_task_id TEXT,
      difficulty TEXT NOT NULL,
      complexity TEXT NOT NULL,
      reasoning_category TEXT NOT NULL,
      is_sample INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE,
      FOREIGN KEY (evaluation_id) REFERENCES evaluations(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS robustness_pairs (
      id TEXT PRIMARY KEY,
      original_task_id TEXT NOT NULL,
      perturbed_task_id TEXT NOT NULL,
      perturbation_type TEXT NOT NULL,
      model_id TEXT NOT NULL,
      model_label TEXT NOT NULL,
      original_evaluation_id TEXT NOT NULL,
      perturbed_evaluation_id TEXT NOT NULL,
      original_outcome TEXT NOT NULL,
      perturbed_outcome TEXT NOT NULL,
      original_score REAL NOT NULL,
      perturbed_score REAL NOT NULL,
      ground_truth_preserved INTEGER NOT NULL DEFAULT 1,
      accuracy_delta REAL NOT NULL,
      is_sample INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      FOREIGN KEY (original_task_id) REFERENCES tasks(id) ON DELETE CASCADE,
      FOREIGN KEY (perturbed_task_id) REFERENCES tasks(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS cv_analyses (
      id TEXT PRIMARY KEY,
      task_id TEXT,
      upload_id TEXT,
      pipeline_version TEXT NOT NULL,
      quality_json TEXT NOT NULL,
      ocr_tokens_json TEXT NOT NULL,
      regions_json TEXT NOT NULL,
      conflicts_json TEXT NOT NULL,
      visual_summary TEXT NOT NULL,
      analyzed_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS agent_runs (
      id TEXT PRIMARY KEY,
      task_id TEXT,
      upload_id TEXT,
      agent_name TEXT NOT NULL,
      prompt_id TEXT NOT NULL,
      prompt_version TEXT NOT NULL,
      model_id TEXT NOT NULL,
      status TEXT NOT NULL,
      latency_ms INTEGER NOT NULL,
      input_tokens INTEGER,
      output_tokens INTEGER,
      output_json TEXT NOT NULL,
      error_info TEXT,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS pipeline_runs (
      id TEXT PRIMARY KEY,
      task_id TEXT NOT NULL,
      display_id TEXT NOT NULL,
      status TEXT NOT NULL,
      verdict TEXT NOT NULL,
      total_duration_ms INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS counterfactual_pairs (
      id TEXT PRIMARY KEY,
      parent_task_id TEXT NOT NULL,
      twin_task_id TEXT NOT NULL,
      variable_changed TEXT NOT NULL,
      mutation_summary TEXT NOT NULL,
      parent_answer TEXT NOT NULL,
      twin_answer TEXT NOT NULL,
      answer_changed INTEGER NOT NULL,
      predicted_shift_valid INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY (parent_task_id) REFERENCES tasks(id) ON DELETE CASCADE,
      FOREIGN KEY (twin_task_id) REFERENCES tasks(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS adversarial_runs (
      id TEXT PRIMARY KEY,
      source_task_id TEXT NOT NULL,
      source_display_id TEXT NOT NULL,
      mutation_type TEXT NOT NULL,
      mutation_label TEXT NOT NULL,
      verdict TEXT NOT NULL,
      caught_as_invalid INTEGER NOT NULL,
      payload_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS real_image_uploads (
      id TEXT PRIMARY KEY,
      filename TEXT NOT NULL,
      mime_type TEXT NOT NULL,
      storage_path TEXT NOT NULL,
      width INTEGER NOT NULL,
      height INTEGER NOT NULL,
      sha256 TEXT NOT NULL,
      dhash TEXT NOT NULL,
      review_status TEXT NOT NULL,
      reviewer_note TEXT,
      cv_analysis_json TEXT NOT NULL,
      interpreter_json TEXT,
      candidate_questions_json TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS rl_policy_state (
      state_key TEXT NOT NULL,
      action_id TEXT NOT NULL,
      q_value REAL NOT NULL DEFAULT 0,
      visits INTEGER NOT NULL DEFAULT 0,
      wins INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (state_key, action_id)
    );

    CREATE TABLE IF NOT EXISTS rl_episodes (
      id TEXT PRIMARY KEY,
      task_id TEXT NOT NULL,
      state_key TEXT NOT NULL,
      action_id TEXT NOT NULL,
      reward REAL NOT NULL,
      outcome TEXT NOT NULL,
      epsilon REAL NOT NULL,
      q_before REAL NOT NULL,
      q_after REAL NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS cv_dataset_samples (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      domain TEXT NOT NULL,
      source_type TEXT NOT NULL,
      split TEXT NOT NULL,
      condition_tag TEXT NOT NULL,
      storage_path TEXT NOT NULL,
      width INTEGER NOT NULL,
      height INTEGER NOT NULL,
      annotations_json TEXT NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS cv_trained_models (
      id TEXT PRIMARY KEY,
      model_id TEXT NOT NULL,
      model_label TEXT NOT NULL,
      active_regime TEXT NOT NULL,
      epochs INTEGER NOT NULL,
      learning_rate REAL NOT NULL,
      train_loss REAL NOT NULL,
      trained_samples_count INTEGER NOT NULL,
      trained_classes_json TEXT NOT NULL,
      held_out_accuracy_pct REAL NOT NULL,
      mean_iou REAL NOT NULL,
      weights_json TEXT NOT NULL,
      report_json TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
  `);

  // Safe additive column migrations for pre-existing databases
  addColumnIfMissing('tasks', 'display_id TEXT', 'display_id');
  addColumnIfMissing('tasks', 'integrity_json TEXT', 'integrity_json');
  addColumnIfMissing('tasks', 'parent_task_id TEXT', 'parent_task_id');
  addColumnIfMissing('tasks', 'perturbation_type TEXT', 'perturbation_type');
  addColumnIfMissing('tasks', 'perturbation_params TEXT', 'perturbation_params');

  addColumnIfMissing('evaluations', "model_provider TEXT NOT NULL DEFAULT 'Google Gemini'", 'model_provider');
  addColumnIfMissing('evaluations', "exact_model_identifier TEXT NOT NULL DEFAULT ''", 'exact_model_identifier');
  addColumnIfMissing('evaluations', "model_config TEXT NOT NULL DEFAULT '{}'", 'model_config');
  addColumnIfMissing('evaluations', "prompt_version TEXT NOT NULL DEFAULT 'v2.1-strict-visual'", 'prompt_version');
  addColumnIfMissing('evaluations', "parsed_answer TEXT NOT NULL DEFAULT ''", 'parsed_answer');
  addColumnIfMissing('evaluations', "validation_method TEXT NOT NULL DEFAULT ''", 'validation_method');
  addColumnIfMissing('evaluations', 'failure_category TEXT', 'failure_category');
  addColumnIfMissing('evaluations', 'error_info TEXT', 'error_info');
  addColumnIfMissing('evaluations', "image_hash TEXT NOT NULL DEFAULT ''", 'image_hash');
  addColumnIfMissing('evaluations', "execution_mode TEXT NOT NULL DEFAULT 'live_api'", 'execution_mode');
  addColumnIfMissing('evaluations', 'fallback_reason TEXT', 'fallback_reason');
  addColumnIfMissing('evaluations', 'rl_metadata_json TEXT', 'rl_metadata_json');

  db.exec(`
    CREATE INDEX IF NOT EXISTS idx_tasks_category ON tasks(category);
    CREATE INDEX IF NOT EXISTS idx_tasks_difficulty ON tasks(difficulty);
    CREATE INDEX IF NOT EXISTS idx_tasks_parent ON tasks(parent_task_id);
    CREATE UNIQUE INDEX IF NOT EXISTS idx_tasks_display_id ON tasks(display_id);
    CREATE INDEX IF NOT EXISTS idx_evals_task ON evaluations(task_id);
    CREATE INDEX IF NOT EXISTS idx_evals_outcome ON evaluations(outcome);
    CREATE INDEX IF NOT EXISTS idx_evals_sample ON evaluations(is_sample);
    CREATE INDEX IF NOT EXISTS idx_failures_cat ON failures(failure_category);
    CREATE INDEX IF NOT EXISTS idx_failures_sample ON failures(is_sample);
    CREATE INDEX IF NOT EXISTS idx_robust_sample ON robustness_pairs(is_sample);
    CREATE INDEX IF NOT EXISTS idx_robust_type ON robustness_pairs(perturbation_type);
    CREATE INDEX IF NOT EXISTS idx_cv_task ON cv_analyses(task_id);
    CREATE INDEX IF NOT EXISTS idx_agent_task ON agent_runs(task_id);
    CREATE INDEX IF NOT EXISTS idx_pipe_task ON pipeline_runs(task_id);
    CREATE INDEX IF NOT EXISTS idx_cf_parent ON counterfactual_pairs(parent_task_id);
    CREATE INDEX IF NOT EXISTS idx_uploads_status ON real_image_uploads(review_status);
    CREATE INDEX IF NOT EXISTS idx_api_errors_scope ON api_error_logs(is_sample);
    CREATE INDEX IF NOT EXISTS idx_rl_episodes_created ON rl_episodes(created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_cv_samples_split ON cv_dataset_samples(split, source_type);
    CREATE INDEX IF NOT EXISTS idx_cv_samples_cond ON cv_dataset_samples(condition_tag);
  `);

  // Backfill display_id on legacy tasks
  db.exec(`UPDATE tasks SET display_id = id WHERE display_id IS NULL OR display_id = '';`);

  // Seed or advance sequence counter safely above any existing VTF-2050-NNNN code
  const existingIds = db
    .prepare('SELECT id, display_id FROM tasks')
    .all() as Array<{ id: string; display_id: string | null }>;

  let maxNum = 100;
  for (const row of existingIds) {
    for (const candidate of [row.id, row.display_id]) {
      if (!candidate) continue;
      const match = candidate.match(/^VTF-2050-(\d+)$/);
      if (match) {
        const n = Number(match[1]);
        if (Number.isFinite(n) && n > maxNum) maxNum = n;
      }
    }
  }

  const seqRow = db
    .prepare("SELECT value FROM sequences WHERE name = 'task_display'")
    .get() as { value: number } | undefined;

  if (!seqRow) {
    db.prepare("INSERT INTO sequences (name, value) VALUES ('task_display', ?)").run(maxNum);
  } else if (seqRow.value < maxNum) {
    db.prepare("UPDATE sequences SET value = ? WHERE name = 'task_display'").run(maxNum);
  }

  // Backfill integrity_json & upgraded groundTruth metadata for pre-existing tasks
  const tasksMissingIntegrity = db
    .prepare("SELECT * FROM tasks WHERE integrity_json IS NULL OR integrity_json = ''")
    .all() as Array<Record<string, unknown>>;

  for (const row of tasksMissingIntegrity) {
    try {
      const gt = JSON.parse(String(row.ground_truth)) as VisualTask['groundTruth'];
      if (!gt.answerType) {
        gt.answerType = gt.numericValue !== null ? 'numeric' : 'categorical';
      }
      if (gt.tolerancePct === undefined) {
        gt.tolerancePct = 0;
      }
      const structuredData = JSON.parse(String(row.structured_data)) as Record<string, unknown>;
      const svgMarkup = String(row.svg_markup);
      const width = Number(row.width);
      const height = Number(row.height);
      const pngBuffer = renderSvgToPngBuffer(svgMarkup);
      const integrity = runFullTaskIntegrityValidation({
        category: row.category as VisualCategory,
        structuredData,
        question: String(row.question),
        groundTruth: gt,
        svgMarkup,
        pngBuffer,
        expectedWidth: width,
        expectedHeight: height,
        questionTemplateId: 'legacy_migrated_v1',
        generatorVersion: GENERATOR_VERSION,
      });

      db.prepare('UPDATE tasks SET ground_truth = ?, integrity_json = ? WHERE id = ?').run(
        JSON.stringify(gt),
        JSON.stringify(integrity),
        String(row.id),
      );
    } catch {
      // Preserve row even if legacy check encounters unexpected format
    }
  }

  // Backfill failure_category & failures table for pre-existing evaluations
  const legacyEvals = db
    .prepare(
      `SELECT e.*, t.display_id AS t_display_id, t.ground_truth AS t_gt, t.difficulty AS t_diff,
              t.complexity AS t_comp, t.perturbation_type AS t_pert, t.parent_task_id AS t_parent
       FROM evaluations e
       JOIN tasks t ON t.id = e.task_id`,
    )
    .all() as Array<Record<string, unknown>>;

  for (const ev of legacyEvals) {
    const evId = String(ev.id);
    const outcome = String(ev.outcome) as EvaluationOutcome;
    const rc = String(ev.reasoning_category) as ReasoningCategory;
    const existingCat = ev.failure_category ? String(ev.failure_category) : null;

    if (!ev.parsed_answer) {
      db.prepare('UPDATE evaluations SET parsed_answer = ? WHERE id = ?').run(
        String(ev.model_answer ?? ''),
        evId,
      );
    }

    if (outcome !== 'correct') {
      const mappedCat =
        existingCat || mapLegacyFailurePattern(ev.failure_pattern as string | null, rc);
      if (!existingCat) {
        db.prepare('UPDATE evaluations SET failure_category = ? WHERE id = ?').run(mappedCat, evId);
      }
      const hasFailureRow = db
        .prepare('SELECT id FROM failures WHERE evaluation_id = ?')
        .get(evId);
      if (!hasFailureRow) {
        let gtAnswer = '';
        try {
          gtAnswer = String(JSON.parse(String(ev.t_gt)).answer ?? '');
        } catch {
          gtAnswer = '';
        }
        db.prepare(
          `INSERT INTO failures (
            id, task_id, task_display_id, evaluation_id, model_id, model_label,
            ground_truth, model_response, parsed_answer, outcome, failure_category,
            observed_pattern_note, perturbation_type, parent_task_id, difficulty,
            complexity, reasoning_category, is_sample, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        ).run(
          `FAIL-${crypto.randomUUID().slice(0, 8)}`,
          String(ev.task_id),
          String(ev.t_display_id ?? ev.task_id),
          evId,
          String(ev.model_id),
          String(ev.model_label),
          gtAnswer,
          String(ev.model_answer ?? ''),
          String(ev.parsed_answer || ev.model_answer || ''),
          outcome,
          mappedCat,
          String(ev.failure_analysis || `Observed failure pattern (${mappedCat}).`),
          ev.t_pert ? String(ev.t_pert) : null,
          ev.t_parent ? String(ev.t_parent) : null,
          String(ev.t_diff),
          String(ev.t_comp),
          rc,
          Number(ev.is_sample) === 1 ? 1 : 0,
          String(ev.created_at),
        );
      }
    }
  }
}

runMigrations();

function parseSafeJson<T>(raw: unknown, fallback: T): T {
  if (typeof raw !== 'string' || !raw.trim()) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function mapTaskRow(row: Record<string, unknown>): VisualTask {
  const id = String(row.id);
  const displayId = String(row.display_id || id);
  const gt = parseSafeJson<VisualTask['groundTruth']>(row.ground_truth, {
    answer: '',
    numericValue: null,
    answerType: 'categorical',
    tolerancePct: 0,
    acceptedAliases: [],
    explanation: '',
    validationMethod: '',
    verificationStatus: 'verified',
  });
  if (!gt.answerType) gt.answerType = gt.numericValue !== null ? 'numeric' : 'categorical';
  if (gt.tolerancePct === undefined) gt.tolerancePct = 0;

  const defaultIntegrity: TaskIntegrity = {
    sourceDataValidated: true,
    questionValidated: true,
    renderingValidated: true,
    groundTruthValidated: gt.verificationStatus === 'verified',
    taskIntegrityVerified: gt.verificationStatus === 'verified',
    imageHash: '',
    renderedWidth: Number(row.width),
    renderedHeight: Number(row.height),
    generatorVersion: GENERATOR_VERSION,
    questionTemplateId: 'migrated',
    checks: [],
  };

  const structuredData = parseSafeJson<Record<string, unknown>>(row.structured_data, {});
  const scenario =
    (typeof structuredData.scenario === 'string'
      ? (structuredData.scenario as ScenarioTheme)
      : undefined) ?? 'telemetry';

  return {
    id,
    displayId,
    seed: Number(row.seed),
    category: row.category as VisualCategory,
    scenario,
    difficulty: row.difficulty as DifficultyLevel,
    questionType: row.question_type as QuestionType,
    reasoningCategory: row.reasoning_category as ReasoningCategory,
    complexity: row.complexity as VisualComplexity,
    variation: row.variation as VisualTask['variation'],
    resolution: row.resolution as VisualTask['resolution'],
    width: Number(row.width),
    height: Number(row.height),
    title: String(row.title),
    question: String(row.question),
    structuredData,
    groundTruth: gt,
    integrity: parseSafeJson<TaskIntegrity>(row.integrity_json, defaultIntegrity),
    parentTaskId: row.parent_task_id ? String(row.parent_task_id) : null,
    perturbationType: (row.perturbation_type as PerturbationType | null) ?? null,
    perturbationParams: row.perturbation_params
      ? parseSafeJson<Record<string, unknown>>(row.perturbation_params, {})
      : null,
    svgMarkup: String(row.svg_markup),
    imageUrl: `/api/tasks/${encodeURIComponent(id)}/image.png`,
    isSample: Number(row.is_sample) === 1,
    evaluationCount: row.eval_count !== undefined ? Number(row.eval_count) : undefined,
    latestOutcome: (row.latest_outcome as EvaluationOutcome | null) ?? null,
    createdAt: String(row.created_at),
  };
}

function mapEvalRow(row: Record<string, unknown>): EvaluationResult {
  const execMode =
    row.execution_mode === 'local_rl_policy' || row.execution_mode === 'local_rl_fallback'
      ? row.execution_mode
      : 'live_api';
  return {
    id: String(row.id),
    taskId: String(row.task_id),
    taskDisplayId: row.task_display_id ? String(row.task_display_id) : undefined,
    modelProvider: String(row.model_provider || 'Google Gemini'),
    modelId: String(row.model_id),
    exactModelIdentifier: String(row.exact_model_identifier || row.model_id),
    modelLabel: String(row.model_label),
    modelConfig: parseSafeJson<Record<string, unknown>>(row.model_config, {}),
    promptVersion: String(row.prompt_version || PROMPT_VERSION),
    modelResponse: String(row.model_answer),
    parsedAnswer: String(row.parsed_answer || row.model_answer),
    modelReasoning: String(row.model_reasoning),
    observedEvidence: String(row.observed_evidence),
    outcome: row.outcome as EvaluationOutcome,
    score: Number(row.score),
    latencyMs: Number(row.latency_ms),
    reasoningCategory: row.reasoning_category as ReasoningCategory,
    validationMethod: String(row.validation_method || ''),
    failureCategory: (row.failure_category as FailureCategory | null) ?? null,
    failureAnalysis: String(row.failure_analysis),
    complexityFactor: String(row.complexity_factor),
    validationNote: String(row.validation_note),
    errorInfo: row.error_info ? String(row.error_info) : null,
    imageHash: row.image_hash ? String(row.image_hash) : '',
    executionMode: execMode,
    fallbackTriggered: execMode === 'local_rl_fallback' || Boolean(row.fallback_reason),
    fallbackReason: row.fallback_reason ? String(row.fallback_reason) : null,
    rlMetadata: row.rl_metadata_json
      ? parseSafeJson<RLDecisionMetadata | null>(row.rl_metadata_json, null)
      : null,
    isSample: Number(row.is_sample) === 1,
    createdAt: String(row.created_at),
  };
}

function mapFailureRow(row: Record<string, unknown>): FailureRecord {
  return {
    id: String(row.id),
    taskId: String(row.task_id),
    taskDisplayId: String(row.task_display_id),
    evaluationId: String(row.evaluation_id),
    modelId: String(row.model_id),
    modelLabel: String(row.model_label),
    groundTruth: String(row.ground_truth),
    modelResponse: String(row.model_response),
    parsedAnswer: String(row.parsed_answer),
    outcome: row.outcome as EvaluationOutcome,
    failureCategory: row.failure_category as FailureCategory,
    observedPatternNote: String(row.observed_pattern_note),
    perturbationType: (row.perturbation_type as PerturbationType | null) ?? null,
    parentTaskId: row.parent_task_id ? String(row.parent_task_id) : null,
    difficulty: row.difficulty as DifficultyLevel,
    complexity: row.complexity as VisualComplexity,
    reasoningCategory: row.reasoning_category as ReasoningCategory,
    isSample: Number(row.is_sample) === 1,
    createdAt: String(row.created_at),
  };
}

function nextDisplayIdInTx(): string {
  db.prepare("UPDATE sequences SET value = value + 1 WHERE name = 'task_display'").run();
  const row = db.prepare("SELECT value FROM sequences WHERE name = 'task_display'").get() as {
    value: number;
  };
  return `VTF-2050-${String(row.value).padStart(4, '0')}`;
}

function insertTaskRowInternal(
  payload: ReturnType<typeof generateSyntheticTask> | PerturbedTaskDraft,
  isSample: boolean,
  explicitId?: string,
  explicitDisplayId?: string,
): string {
  const id = explicitId ?? crypto.randomUUID();
  const displayId = explicitDisplayId ?? (explicitId?.startsWith('VTF-') ? explicitId : nextDisplayIdInTx());
  const createdAt = new Date().toISOString();

  const parentTaskId = 'parentTaskId' in payload ? payload.parentTaskId : null;
  const perturbationType = 'perturbationType' in payload ? payload.perturbationType : null;
  const perturbationParams =
    'perturbationParams' in payload && payload.perturbationParams
      ? JSON.stringify(payload.perturbationParams)
      : null;

  db.prepare(`
    INSERT INTO tasks (
      id, display_id, seed, category, difficulty, question_type, reasoning_category,
      complexity, variation, resolution, width, height, title, question,
      structured_data, ground_truth, integrity_json, parent_task_id,
      perturbation_type, perturbation_params, svg_markup, is_sample, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    id,
    displayId,
    payload.seed,
    payload.category,
    payload.difficulty,
    payload.questionType,
    payload.reasoningCategory,
    payload.complexity,
    payload.variation,
    payload.resolution,
    payload.width,
    payload.height,
    payload.title,
    payload.question,
    JSON.stringify(payload.structuredData),
    JSON.stringify(payload.groundTruth),
    JSON.stringify(payload.integrity),
    parentTaskId,
    perturbationType,
    perturbationParams,
    payload.svgMarkup,
    isSample ? 1 : 0,
    createdAt,
  );

  return id;
}

export function insertTask(
  payload: ReturnType<typeof generateSyntheticTask> | PerturbedTaskDraft,
  isSample = false,
  explicitId?: string,
  explicitDisplayId?: string,
): VisualTask {
  let insertedId = '';
  db.exec('BEGIN IMMEDIATE;');
  try {
    if (explicitId) {
      const existing = db.prepare('SELECT id FROM tasks WHERE id = ?').get(explicitId);
      if (existing) {
        throw new Error(`Duplicate task ID "${explicitId}" already exists.`);
      }
    }
    insertedId = insertTaskRowInternal(payload, isSample, explicitId, explicitDisplayId);
    db.exec('COMMIT;');
  } catch (err) {
    db.exec('ROLLBACK;');
    throw err;
  }
  return getTaskById(insertedId)!;
}

export function insertTaskBatch(
  payloads: Array<ReturnType<typeof generateSyntheticTask>>,
  isSample = false,
): VisualTask[] {
  const ids: string[] = [];
  db.exec('BEGIN IMMEDIATE;');
  try {
    for (const payload of payloads) {
      ids.push(insertTaskRowInternal(payload, isSample));
    }
    db.exec('COMMIT;');
  } catch (err) {
    db.exec('ROLLBACK;');
    throw err;
  }
  return ids.map((id) => getTaskById(id)!);
}

export function updateTaskQuestion(
  id: string,
  question: string,
  reasoningCategory: ReasoningCategory,
  groundTruth: VisualTask['groundTruth'],
  integrity: TaskIntegrity,
): VisualTask | null {
  db.prepare(`
    UPDATE tasks
    SET question = ?, reasoning_category = ?, ground_truth = ?, integrity_json = ?
    WHERE id = ?
  `).run(question, reasoningCategory, JSON.stringify(groundTruth), JSON.stringify(integrity), id);
  return getTaskById(id);
}

export function updateTaskRegenerated(
  id: string,
  payload: ReturnType<typeof generateSyntheticTask>,
): VisualTask | null {
  db.prepare(`
    UPDATE tasks
    SET seed = ?, reasoning_category = ?, title = ?, question = ?,
        structured_data = ?, ground_truth = ?, integrity_json = ?,
        svg_markup = ?, is_sample = 0
    WHERE id = ?
  `).run(
    payload.seed,
    payload.reasoningCategory,
    payload.title,
    payload.question,
    JSON.stringify(payload.structuredData),
    JSON.stringify(payload.groundTruth),
    JSON.stringify(payload.integrity),
    payload.svgMarkup,
    id,
  );
  return getTaskById(id);
}

export function getTaskById(idOrDisplayId: string): VisualTask | null {
  const row = db
    .prepare(
      `
      SELECT t.*,
        (SELECT COUNT(*) FROM evaluations e WHERE e.task_id = t.id) AS eval_count,
        (SELECT e.outcome FROM evaluations e WHERE e.task_id = t.id ORDER BY e.created_at DESC LIMIT 1) AS latest_outcome
      FROM tasks t
      WHERE t.id = ? OR t.display_id = ?
      LIMIT 1
    `,
    )
    .get(idOrDisplayId, idOrDisplayId) as Record<string, unknown> | undefined;

  return row ? mapTaskRow(row) : null;
}

export interface ListTasksOptions {
  category?: string;
  difficulty?: string;
  evalStatus?: string;
  search?: string;
  sort?: string;
  includePerturbed?: boolean;
  page?: number;
  pageSize?: number;
}

export function listTasksPaginated(filters?: ListTasksOptions): {
  tasks: VisualTask[];
  totalCount: number;
  page: number;
  pageSize: number;
  totalPages: number;
} {
  const conditions: string[] = [];
  const params: Array<string | number> = [];

  if (filters?.includePerturbed === false) {
    conditions.push('t.parent_task_id IS NULL');
  }
  if (filters?.category && filters.category !== 'all') {
    conditions.push('t.category = ?');
    params.push(filters.category);
  }
  if (filters?.difficulty && filters.difficulty !== 'all') {
    conditions.push('t.difficulty = ?');
    params.push(filters.difficulty);
  }
  if (filters?.evalStatus && filters.evalStatus !== 'all') {
    if (filters.evalStatus === 'passed') {
      conditions.push(
        "(SELECT e.outcome FROM evaluations e WHERE e.task_id = t.id ORDER BY e.created_at DESC LIMIT 1) = 'correct'",
      );
    } else if (filters.evalStatus === 'failed') {
      conditions.push(
        "(SELECT e.outcome FROM evaluations e WHERE e.task_id = t.id ORDER BY e.created_at DESC LIMIT 1) IN ('incorrect', 'partially_correct', 'unable_to_evaluate', 'unparseable', 'ambiguous', 'invalid_response')",
      );
    } else if (filters.evalStatus === 'not_evaluated') {
      conditions.push('(SELECT COUNT(*) FROM evaluations e WHERE e.task_id = t.id) = 0');
    } else if (filters.evalStatus === 'perturbed') {
      conditions.push('t.parent_task_id IS NOT NULL');
    }
  }
  if (filters?.search && filters.search.trim()) {
    const q = `%${filters.search.trim().toLowerCase()}%`;
    conditions.push(
      "(LOWER(t.id) LIKE ? OR LOWER(COALESCE(t.display_id, '')) LIKE ? OR LOWER(t.title) LIKE ? OR LOWER(t.question) LIKE ?)",
    );
    params.push(q, q, q, q);
  }

  const whereClause = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const orderBy =
    filters?.sort === 'oldest'
      ? 'ORDER BY t.created_at ASC'
      : filters?.sort === 'difficulty'
        ? `ORDER BY CASE t.difficulty WHEN 'expert' THEN 1 WHEN 'hard' THEN 2 WHEN 'medium' THEN 3 ELSE 4 END, t.created_at DESC`
        : 'ORDER BY t.created_at DESC';

  const countRow = db
    .prepare(`SELECT COUNT(*) AS c FROM tasks t ${whereClause}`)
    .get(...params) as { c: number };
  const totalCount = Number(countRow.c);

  const pageSize = Math.min(48, Math.max(1, Number(filters?.pageSize) || 9));
  const totalPages = Math.max(1, Math.ceil(totalCount / pageSize));
  const page = Math.min(totalPages, Math.max(1, Number(filters?.page) || 1));
  const offset = (page - 1) * pageSize;

  const rows = db
    .prepare(
      `
      SELECT t.*,
        (SELECT COUNT(*) FROM evaluations e WHERE e.task_id = t.id) AS eval_count,
        (SELECT e.outcome FROM evaluations e WHERE e.task_id = t.id ORDER BY e.created_at DESC LIMIT 1) AS latest_outcome
      FROM tasks t
      ${whereClause}
      ${orderBy}
      LIMIT ? OFFSET ?
    `,
    )
    .all(...params, pageSize, offset) as Array<Record<string, unknown>>;

  return {
    tasks: rows.map(mapTaskRow),
    totalCount,
    page,
    pageSize,
    totalPages,
  };
}

export function listTasks(filters?: Omit<ListTasksOptions, 'page' | 'pageSize'>): VisualTask[] {
  return listTasksPaginated({ ...filters, page: 1, pageSize: 500 }).tasks;
}

export function insertEvaluation(
  input: Omit<EvaluationResult, 'id' | 'createdAt' | 'task' | 'taskDisplayId'>,
): EvaluationResult {
  const id = `EVAL-${crypto.randomUUID().slice(0, 12)}`;
  const createdAt = new Date().toISOString();
  const task = getTaskById(input.taskId);
  if (!task) {
    throw new Error(`Cannot record evaluation: task "${input.taskId}" not found.`);
  }

  const resolvedImageHash = input.imageHash || task.integrity?.imageHash || '';

  db.exec('BEGIN IMMEDIATE;');
  try {
    db.prepare(`
      INSERT INTO evaluations (
        id, task_id, model_provider, model_id, exact_model_identifier, model_label,
        model_config, prompt_version, model_answer, parsed_answer, model_reasoning,
        observed_evidence, outcome, score, latency_ms, reasoning_category,
        validation_method, failure_pattern, failure_category, failure_analysis,
        complexity_factor, validation_note, error_info, image_hash,
        execution_mode, fallback_reason, rl_metadata_json, is_sample, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `).run(
      id,
      task.id,
      input.modelProvider,
      input.modelId,
      input.exactModelIdentifier,
      input.modelLabel,
      JSON.stringify(input.modelConfig ?? {}),
      input.promptVersion,
      input.modelResponse,
      input.parsedAnswer,
      input.modelReasoning,
      input.observedEvidence,
      input.outcome,
      input.score,
      input.latencyMs,
      input.reasoningCategory,
      input.validationMethod,
      input.failureCategory,
      input.failureCategory,
      input.failureAnalysis,
      input.complexityFactor,
      input.validationNote,
      input.errorInfo,
      resolvedImageHash,
      input.executionMode ?? 'live_api',
      input.fallbackReason ?? null,
      input.rlMetadata ? JSON.stringify(input.rlMetadata) : null,
      input.isSample ? 1 : 0,
      createdAt,
    );

    if (input.outcome !== 'correct') {
      const failureCategory =
        input.failureCategory ?? classifyFailureCategory(task, input.outcome);
      db.prepare(`
        INSERT INTO failures (
          id, task_id, task_display_id, evaluation_id, model_id, model_label,
          ground_truth, model_response, parsed_answer, outcome, failure_category,
          observed_pattern_note, perturbation_type, parent_task_id, difficulty,
          complexity, reasoning_category, is_sample, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `).run(
        `FAIL-${crypto.randomUUID().slice(0, 10)}`,
        task.id,
        task.displayId,
        id,
        input.modelId,
        input.modelLabel,
        task.groundTruth.answer,
        input.modelResponse,
        input.parsedAnswer,
        input.outcome,
        failureCategory,
        input.failureAnalysis,
        task.perturbationType,
        task.parentTaskId,
        task.difficulty,
        task.complexity,
        task.reasoningCategory,
        input.isSample ? 1 : 0,
        createdAt,
      );
    }

    db.exec('COMMIT;');
  } catch (err) {
    db.exec('ROLLBACK;');
    throw err;
  }

  const row = db
    .prepare(
      `SELECT e.*, t.display_id AS task_display_id
       FROM evaluations e
       JOIN tasks t ON t.id = e.task_id
       WHERE e.id = ?`,
    )
    .get(id) as Record<string, unknown>;
  const mapped = mapEvalRow(row);
  mapped.task = task;
  return mapped;
}

export function listEvaluations(options?: {
  taskId?: string;
  outcome?: string;
  scope?: AnalyticsScope;
}): EvaluationResult[] {
  const conditions: string[] = [];
  const params: Array<string | number> = [];

  if (options?.taskId) {
    conditions.push('e.task_id = ?');
    params.push(options.taskId);
  }
  if (options?.outcome && options.outcome !== 'all') {
    conditions.push('e.outcome = ?');
    params.push(options.outcome);
  }
  if (options?.scope === 'live') {
    conditions.push('e.is_sample = 0');
  } else if (options?.scope === 'sample') {
    conditions.push('e.is_sample = 1');
  }

  const whereClause = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const rows = db
    .prepare(
      `
      SELECT e.*, t.display_id AS task_display_id
      FROM evaluations e
      JOIN tasks t ON t.id = e.task_id
      ${whereClause}
      ORDER BY e.created_at DESC
    `,
    )
    .all(...params) as Array<Record<string, unknown>>;

  return rows.map((row) => {
    const mapped = mapEvalRow(row);
    mapped.task = getTaskById(mapped.taskId) ?? undefined;
    return mapped;
  });
}

export function listFailureRecords(options?: {
  scope?: AnalyticsScope;
  failureCategory?: string;
}): FailureRecord[] {
  const conditions: string[] = [];
  const params: Array<string | number> = [];

  if (options?.scope === 'live') {
    conditions.push('f.is_sample = 0');
  } else if (options?.scope === 'sample') {
    conditions.push('f.is_sample = 1');
  }
  if (options?.failureCategory && options.failureCategory !== 'all') {
    conditions.push('f.failure_category = ?');
    params.push(options.failureCategory);
  }

  const whereClause = conditions.length > 0 ? `WHERE ${conditions.join(' AND ')}` : '';
  const rows = db
    .prepare(
      `
      SELECT f.*
      FROM failures f
      ${whereClause}
      ORDER BY f.created_at DESC
    `,
    )
    .all(...params) as Array<Record<string, unknown>>;

  return rows.map((row) => {
    const rec = mapFailureRow(row);
    rec.task = getTaskById(rec.taskId) ?? undefined;
    rec.parentTask = rec.parentTaskId ? getTaskById(rec.parentTaskId) : null;
    return rec;
  });
}

export function insertRobustnessPair(
  input: Omit<
    RobustnessPair,
    'id' | 'createdAt' | 'originalTask' | 'perturbedTask' | 'originalEvaluation' | 'perturbedEvaluation'
  >,
): RobustnessPair {
  const id = `ROBUST-${crypto.randomUUID().slice(0, 10)}`;
  const createdAt = new Date().toISOString();

  db.prepare(`
    INSERT INTO robustness_pairs (
      id, original_task_id, perturbed_task_id, perturbation_type,
      model_id, model_label, original_evaluation_id, perturbed_evaluation_id,
      original_outcome, perturbed_outcome, original_score, perturbed_score,
      ground_truth_preserved, accuracy_delta, is_sample, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    id,
    input.originalTaskId,
    input.perturbedTaskId,
    input.perturbationType,
    input.modelId,
    input.modelLabel,
    input.originalEvaluationId,
    input.perturbedEvaluationId,
    input.originalOutcome,
    input.perturbedOutcome,
    input.originalScore,
    input.perturbedScore,
    input.groundTruthPreserved ? 1 : 0,
    input.accuracyDelta,
    input.isSample ? 1 : 0,
    createdAt,
  );

  return listRobustnessPairs('all').find((p) => p.id === id)!;
}

export function listRobustnessPairs(scope: AnalyticsScope = 'live'): RobustnessPair[] {
  const where =
    scope === 'live' ? 'WHERE r.is_sample = 0' : scope === 'sample' ? 'WHERE r.is_sample = 1' : '';
  const rows = db
    .prepare(`SELECT r.* FROM robustness_pairs r ${where} ORDER BY r.created_at DESC`)
    .all() as Array<Record<string, unknown>>;

  return rows.map((r) => ({
    id: String(r.id),
    originalTaskId: String(r.original_task_id),
    perturbedTaskId: String(r.perturbed_task_id),
    perturbationType: r.perturbation_type as PerturbationType,
    modelId: String(r.model_id),
    modelLabel: String(r.model_label),
    originalEvaluationId: String(r.original_evaluation_id),
    perturbedEvaluationId: String(r.perturbed_evaluation_id),
    originalOutcome: r.original_outcome as EvaluationOutcome,
    perturbedOutcome: r.perturbed_outcome as EvaluationOutcome,
    originalScore: Number(r.original_score),
    perturbedScore: Number(r.perturbed_score),
    groundTruthPreserved: Number(r.ground_truth_preserved) === 1,
    accuracyDelta: Number(r.accuracy_delta),
    isSample: Number(r.is_sample) === 1,
    createdAt: String(r.created_at),
    originalTask: getTaskById(String(r.original_task_id)) ?? undefined,
    perturbedTask: getTaskById(String(r.perturbed_task_id)) ?? undefined,
  }));
}

export function computeRobustnessMetrics(scope: AnalyticsScope = 'live'): RobustnessMetrics {
  const pairs = listRobustnessPairs(scope);
  const evals = listEvaluations({ scope });

  const totalPairs = pairs.length;
  const origSum = pairs.reduce((s, p) => s + p.originalScore, 0);
  const pertSum = pairs.reduce((s, p) => s + p.perturbedScore, 0);

  const originalAccuracy = totalPairs > 0 ? Number(((origSum / totalPairs) * 100).toFixed(1)) : 0;
  const perturbedAccuracy = totalPairs > 0 ? Number(((pertSum / totalPairs) * 100).toFixed(1)) : 0;
  const accuracyDrop = Number((originalAccuracy - perturbedAccuracy).toFixed(1));
  const robustnessRetention =
    totalPairs > 0 && originalAccuracy > 0
      ? Number(((perturbedAccuracy / originalAccuracy) * 100).toFixed(1))
      : null;

  const byPerturbation = PERTURBATION_CATALOG.map((spec) => {
    const matching = pairs.filter((p) => p.perturbationType === spec.type);
    const n = matching.length;
    const oAcc = n > 0 ? Number(((matching.reduce((s, p) => s + p.originalScore, 0) / n) * 100).toFixed(1)) : 0;
    const pAcc = n > 0 ? Number(((matching.reduce((s, p) => s + p.perturbedScore, 0) / n) * 100).toFixed(1)) : 0;
    const failedCount = matching.filter((p) => p.perturbedOutcome !== 'correct').length;
    return {
      perturbationType: spec.type,
      label: spec.label,
      pairs: n,
      originalAccuracy: oAcc,
      perturbedAccuracy: pAcc,
      failureRate: n > 0 ? Number(((failedCount / n) * 100).toFixed(1)) : 0,
      retention: n > 0 && oAcc > 0 ? Number(((pAcc / oAcc) * 100).toFixed(1)) : null,
    };
  }).filter((item) => item.pairs > 0);

  const resMap = new Map<string, { total: number; scoreSum: number }>();
  const compMap = new Map<VisualComplexity, { total: number; scoreSum: number }>();
  for (const ev of evals) {
    if (!ev.task) continue;
    const resKey = `${ev.task.width}x${ev.task.height}`;
    const rCur = resMap.get(resKey) ?? { total: 0, scoreSum: 0 };
    rCur.total += 1;
    rCur.scoreSum += ev.score;
    resMap.set(resKey, rCur);

    const cCur = compMap.get(ev.task.complexity) ?? { total: 0, scoreSum: 0 };
    cCur.total += 1;
    cCur.scoreSum += ev.score;
    compMap.set(ev.task.complexity, cCur);
  }

  const byResolution = Array.from(resMap.entries()).map(([resolution, st]) => ({
    resolution,
    total: st.total,
    accuracy: Number(((st.scoreSum / st.total) * 100).toFixed(1)),
  }));

  const byComplexity = (['low', 'medium', 'high'] as VisualComplexity[]).map((complexity) => {
    const st = compMap.get(complexity) ?? { total: 0, scoreSum: 0 };
    return {
      complexity,
      total: st.total,
      accuracy: st.total > 0 ? Number(((st.scoreSum / st.total) * 100).toFixed(1)) : 0,
    };
  });

  return {
    scope,
    totalPairs,
    originalAccuracy,
    perturbedAccuracy,
    accuracyDrop,
    robustnessRetention,
    byPerturbation,
    byResolution,
    byComplexity,
  };
}

export function computeWilsonCI(scoreSum: number, n: number, z = 1.96): ConfidenceInterval {
  if (n <= 0) return { low: 0, high: 0 };
  const p = Math.min(1, Math.max(0, scoreSum / n));
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom;
  return {
    low: Number((Math.max(0, center - margin) * 100).toFixed(1)),
    high: Number((Math.min(1, center + margin) * 100).toFixed(1)),
  };
}

const CATEGORY_LABELS: Record<VisualCategory, string> = {
  charts_graphs: 'Charts & Graphs',
  tables_documents: 'Tables & Docs',
  geometric_shapes: 'Geometric Shapes',
  spatial_reasoning: 'Spatial Grid',
  diagrams_flowcharts: 'Flowcharts',
};

const DIFFICULTY_LABELS: Record<DifficultyLevel, string> = {
  easy: 'Easy',
  medium: 'Medium',
  hard: 'Hard',
  expert: 'Expert',
};

const QUESTION_TYPE_LABELS: Record<QuestionType, string> = {
  auto: 'Auto / Mixed',
  numerical_reading: 'Numerical Reading',
  comparison: 'Visual Comparison',
  counting: 'Object Counting',
  spatial_reasoning: 'Spatial Reasoning',
  diagram_flow: 'Diagram Flow',
};

export function computeAnalytics(scope: AnalyticsScope = 'live'): BenchmarkAnalytics {
  const allTasks = listTasks();
  const liveTasks = allTasks.filter((t) => !t.isSample).length;
  const sampleTasks = allTasks.filter((t) => t.isSample).length;
  const perturbedTasks = allTasks.filter((t) => t.parentTaskId !== null).length;
  const verifiedTasks = allTasks.filter((t) => t.integrity?.taskIntegrityVerified).length;

  const allEvalsAllScope = listEvaluations({ scope: 'all' });
  const liveEvaluations = allEvalsAllScope.filter((e) => !e.isSample).length;
  const sampleEvaluations = allEvalsAllScope.filter((e) => e.isSample).length;

  const evals =
    scope === 'live'
      ? allEvalsAllScope.filter((e) => !e.isSample)
      : scope === 'sample'
        ? allEvalsAllScope.filter((e) => e.isSample)
        : allEvalsAllScope;

  const correctCount = evals.filter((e) => e.outcome === 'correct').length;
  const partialCount = evals.filter((e) => e.outcome === 'partially_correct').length;
  const incorrectCount = evals.filter((e) => e.outcome === 'incorrect').length;
  const unparseableCount = evals.filter(
    (e) => e.outcome === 'unparseable' || e.outcome === 'ambiguous' || e.outcome === 'invalid_response',
  ).length;
  const unableCount = evals.filter((e) => e.outcome === 'unable_to_evaluate').length;

  const totalEvaluations = evals.length;
  const totalScore = evals.reduce((sum, e) => sum + e.score, 0);
  const overallAccuracy =
    totalEvaluations > 0 ? Number(((totalScore / totalEvaluations) * 100).toFixed(1)) : 0;
  const overallCI = computeWilsonCI(totalScore, totalEvaluations);
  const isPreliminary = totalEvaluations < 10;
  const avgLatencyMs =
    totalEvaluations > 0
      ? Math.round(evals.reduce((s, e) => s + e.latencyMs, 0) / totalEvaluations)
      : 0;

  const categories: VisualCategory[] = [
    'charts_graphs',
    'tables_documents',
    'geometric_shapes',
    'spatial_reasoning',
    'diagrams_flowcharts',
  ];
  const byCategory = categories.map((cat) => {
    const matching = evals.filter((e) => e.task?.category === cat);
    const corr = matching.filter((e) => e.outcome === 'correct').length;
    const scoreSum = matching.reduce((s, e) => s + e.score, 0);
    return {
      category: cat,
      label: CATEGORY_LABELS[cat],
      total: matching.length,
      correct: corr,
      accuracy: matching.length > 0 ? Number(((scoreSum / matching.length) * 100).toFixed(1)) : 0,
      ci: computeWilsonCI(scoreSum, matching.length),
    };
  });

  const difficulties: DifficultyLevel[] = ['easy', 'medium', 'hard', 'expert'];
  const byDifficulty = difficulties.map((diff) => {
    const matching = evals.filter((e) => e.task?.difficulty === diff);
    const corr = matching.filter((e) => e.outcome === 'correct').length;
    const scoreSum = matching.reduce((s, e) => s + e.score, 0);
    return {
      difficulty: diff,
      label: DIFFICULTY_LABELS[diff],
      total: matching.length,
      correct: corr,
      accuracy: matching.length > 0 ? Number(((scoreSum / matching.length) * 100).toFixed(1)) : 0,
      ci: computeWilsonCI(scoreSum, matching.length),
    };
  });

  const qTypeMap = new Map<QuestionType, { total: number; correct: number; scoreSum: number }>();
  for (const ev of evals) {
    const qt = ev.task?.questionType ?? 'auto';
    const cur = qTypeMap.get(qt) ?? { total: 0, correct: 0, scoreSum: 0 };
    cur.total += 1;
    if (ev.outcome === 'correct') cur.correct += 1;
    cur.scoreSum += ev.score;
    qTypeMap.set(qt, cur);
  }
  const byQuestionType = Array.from(qTypeMap.entries()).map(([questionType, st]) => ({
    questionType,
    label: QUESTION_TYPE_LABELS[questionType] ?? questionType,
    total: st.total,
    correct: st.correct,
    accuracy: st.total > 0 ? Number(((st.scoreSum / st.total) * 100).toFixed(1)) : 0,
  }));

  const modelMap = new Map<
    string,
    { modelLabel: string; total: number; correct: number; failed: number; scoreSum: number; latencySum: number }
  >();
  for (const ev of evals) {
    const cur = modelMap.get(ev.modelId) ?? {
      modelLabel: ev.modelLabel,
      total: 0,
      correct: 0,
      failed: 0,
      scoreSum: 0,
      latencySum: 0,
    };
    cur.total += 1;
    if (ev.outcome === 'correct') cur.correct += 1;
    else cur.failed += 1;
    cur.scoreSum += ev.score;
    cur.latencySum += ev.latencyMs;
    modelMap.set(ev.modelId, cur);
  }

  const byModel = Array.from(modelMap.entries()).map(([modelId, stats]) => ({
    modelId,
    modelLabel: stats.modelLabel,
    total: stats.total,
    correct: stats.correct,
    accuracy: Number(((stats.scoreSum / stats.total) * 100).toFixed(1)),
    ci: computeWilsonCI(stats.scoreSum, stats.total),
    avgLatencyMs: Math.round(stats.latencySum / stats.total),
    failureRate: Number(((stats.failed / stats.total) * 100).toFixed(1)),
  }));

  const failuresInScope = listFailureRecords({ scope });
  const fCatMap = new Map<FailureCategory, number>();
  for (const f of failuresInScope) {
    fCatMap.set(f.failureCategory, (fCatMap.get(f.failureCategory) ?? 0) + 1);
  }
  const failureDistribution = Array.from(fCatMap.entries())
    .map(([category, count]) => ({
      category,
      count,
      percentage:
        failuresInScope.length > 0
          ? Number(((count / failuresInScope.length) * 100).toFixed(1))
          : 0,
    }))
    .sort((a, b) => b.count - a.count);

  const rcMap = new Map<ReasoningCategory, { total: number; failed: number }>();
  for (const ev of evals) {
    const cur = rcMap.get(ev.reasoningCategory) ?? { total: 0, failed: 0 };
    cur.total += 1;
    if (ev.outcome !== 'correct') cur.failed += 1;
    rcMap.set(ev.reasoningCategory, cur);
  }
  const challengingCategories = Array.from(rcMap.entries())
    .map(([reasoningCategory, st]) => ({
      reasoningCategory,
      total: st.total,
      errorRate: st.total > 0 ? Number(((st.failed / st.total) * 100).toFixed(1)) : 0,
    }))
    .sort((a, b) => b.errorRate - a.errorRate);

  const robustness = computeRobustnessMetrics(scope);
  const apiErrorCount = countApiErrorLogs(scope);
  const invalidResponseCount = unparseableCount + unableCount;

  const scopedTasks =
    scope === 'live'
      ? allTasks.filter((t) => !t.isSample)
      : scope === 'sample'
        ? allTasks.filter((t) => t.isSample)
        : allTasks;
  const scopedVerifiedCount = scopedTasks.filter((t) => t.integrity?.taskIntegrityVerified).length;
  const groundTruthIntegrity = {
    verifiedCount: scopedVerifiedCount,
    totalCount: scopedTasks.length,
    verifiedPct:
      scopedTasks.length > 0
        ? Number(((scopedVerifiedCount / scopedTasks.length) * 100).toFixed(1))
        : 0,
  };

  // Shared-task comparison: tasks evaluated by >= 2 distinct models in scope
  const modelsPerTask = new Map<string, Set<string>>();
  for (const ev of evals) {
    const set = modelsPerTask.get(ev.taskId) ?? new Set<string>();
    set.add(ev.modelId);
    modelsPerTask.set(ev.taskId, set);
  }
  const sharedTaskIds = new Set<string>();
  for (const [taskId, modelSet] of modelsPerTask.entries()) {
    if (modelSet.size >= 2) sharedTaskIds.add(taskId);
  }
  const sharedModelMap = new Map<
    string,
    { modelLabel: string; total: number; correct: number; scoreSum: number }
  >();
  if (sharedTaskIds.size > 0) {
    for (const ev of evals) {
      if (!sharedTaskIds.has(ev.taskId)) continue;
      const cur = sharedModelMap.get(ev.modelId) ?? {
        modelLabel: ev.modelLabel,
        total: 0,
        correct: 0,
        scoreSum: 0,
      };
      cur.total += 1;
      if (ev.outcome === 'correct') cur.correct += 1;
      cur.scoreSum += ev.score;
      sharedModelMap.set(ev.modelId, cur);
    }
  }
  const sharedTaskComparison = {
    sharedTaskCount: sharedTaskIds.size,
    models: Array.from(sharedModelMap.entries()).map(([modelId, st]) => ({
      modelId,
      modelLabel: st.modelLabel,
      total: st.total,
      correct: st.correct,
      accuracy: st.total > 0 ? Number(((st.scoreSum / st.total) * 100).toFixed(1)) : 0,
      ci: computeWilsonCI(st.scoreSum, st.total),
    })),
  };

  return {
    scope,
    totalTasks: scope === 'live' ? liveTasks : scope === 'sample' ? sampleTasks : allTasks.length,
    liveTasks,
    sampleTasks,
    perturbedTasks,
    verifiedTasks,
    totalEvaluations,
    liveEvaluations,
    sampleEvaluations,
    overallAccuracy,
    overallCI,
    isPreliminary,
    correctCount,
    partialCount,
    incorrectCount,
    unparseableCount,
    unableCount,
    totalFailures: failuresInScope.length,
    avgLatencyMs,
    robustnessRetention: robustness.robustnessRetention,
    perturbationAccuracy: robustness.totalPairs > 0 ? robustness.perturbedAccuracy : null,
    robustnessPairCount: robustness.totalPairs,
    byCategory,
    byDifficulty,
    byQuestionType,
    byModel,
    failureDistribution,
    challengingCategories,
    apiErrorCount,
    invalidResponseCount,
    groundTruthIntegrity,
    originalPairAccuracy: robustness.totalPairs > 0 ? robustness.originalAccuracy : null,
    robustnessDrop: robustness.totalPairs > 0 ? robustness.accuracyDrop : null,
    sharedTaskComparison,
  };
}

export function insertApiErrorLog(params: {
  taskId?: string | null;
  modelId: string;
  modelLabel?: string;
  httpStatus: number;
  errorMessage: string;
  isSample?: boolean;
}): void {
  const id = `ERR-${crypto.randomUUID().slice(0, 10)}`;
  const createdAt = new Date().toISOString();
  db.prepare(`
    INSERT INTO api_error_logs (
      id, task_id, model_id, model_label, http_status, error_message, is_sample, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    id,
    params.taskId ?? null,
    params.modelId,
    params.modelLabel ?? params.modelId,
    params.httpStatus,
    params.errorMessage,
    params.isSample ? 1 : 0,
    createdAt,
  );
}

export function countApiErrorLogs(scope: AnalyticsScope = 'live'): number {
  const where =
    scope === 'live'
      ? 'WHERE is_sample = 0'
      : scope === 'sample'
        ? 'WHERE is_sample = 1'
        : '';
  const row = db
    .prepare(`SELECT COUNT(*) AS c FROM api_error_logs ${where}`)
    .get() as { c: number };
  return Number(row.c);
}

export function computeCorpusDiversityReport(scope: AnalyticsScope = 'all'): CorpusDiversityReport {
  const allTasks = listTasks();
  const tasks =
    scope === 'live'
      ? allTasks.filter((t) => !t.isSample)
      : scope === 'sample'
        ? allTasks.filter((t) => t.isSample)
        : allTasks;

  const totalTasks = tasks.length;
  const seedSet = new Set(tasks.map((t) => t.seed));
  const hashSeen = new Map<string, string>();
  const qSigSeen = new Map<string, string>();
  const duplicateTasks: CorpusDiversityReport['duplicateTasks'] = [];
  let duplicateImageHashCount = 0;
  let duplicateQuestionCount = 0;
  const uniqueHashes = new Set<string>();

  for (const t of tasks) {
    const h = (t.integrity?.imageHash ?? '').trim();
    if (h) {
      uniqueHashes.add(h);
      const firstDisplay = hashSeen.get(h);
      if (firstDisplay) {
        duplicateImageHashCount += 1;
        duplicateTasks.push({
          displayId: t.displayId,
          reason: 'image_hash',
          detail: `Matches imageHash ${h.slice(0, 12)}… of ${firstDisplay}`,
        });
      } else {
        hashSeen.set(h, t.displayId);
      }
    }
    const qSig = `${t.category}::${t.question.trim().toLowerCase()}`;
    const firstQ = qSigSeen.get(qSig);
    if (firstQ) {
      duplicateQuestionCount += 1;
      duplicateTasks.push({
        displayId: t.displayId,
        reason: 'question_signature',
        detail: `Duplicate normalized question signature matching ${firstQ}`,
      });
    } else {
      qSigSeen.set(qSig, t.displayId);
    }
  }

  const categories: VisualCategory[] = [
    'charts_graphs',
    'tables_documents',
    'geometric_shapes',
    'spatial_reasoning',
    'diagrams_flowcharts',
  ];
  const categoryCoverage = categories.map((category) => {
    const count = tasks.filter((t) => t.category === category).length;
    return {
      category,
      label: CATEGORY_LABELS[category],
      count,
      percentage: totalTasks > 0 ? Number(((count / totalTasks) * 100).toFixed(1)) : 0,
    };
  });

  const difficulties: DifficultyLevel[] = ['easy', 'medium', 'hard', 'expert'];
  const difficultyCoverage = difficulties.map((difficulty) => {
    const count = tasks.filter((t) => t.difficulty === difficulty).length;
    return {
      difficulty,
      label: DIFFICULTY_LABELS[difficulty],
      count,
      percentage: totalTasks > 0 ? Number(((count / totalTasks) * 100).toFixed(1)) : 0,
    };
  });

  const templateMap = new Map<
    string,
    { templateId: string; category: VisualCategory; reasoningCategory: ReasoningCategory; count: number }
  >();
  const rcMap = new Map<ReasoningCategory, number>();
  const scMap = new Map<ScenarioTheme, number>();

  for (const t of tasks) {
    const tid = t.integrity?.questionTemplateId || 'unknown';
    const curT = templateMap.get(tid) ?? {
      templateId: tid,
      category: t.category,
      reasoningCategory: t.reasoningCategory,
      count: 0,
    };
    curT.count += 1;
    templateMap.set(tid, curT);

    rcMap.set(t.reasoningCategory, (rcMap.get(t.reasoningCategory) ?? 0) + 1);
    const sc: ScenarioTheme = t.scenario ?? 'telemetry';
    scMap.set(sc, (scMap.get(sc) ?? 0) + 1);
  }

  const templateCoverage = Array.from(templateMap.values()).sort((a, b) => b.count - a.count);
  const reasoningCoverage = Array.from(rcMap.entries())
    .map(([reasoningCategory, count]) => ({ reasoningCategory, count }))
    .sort((a, b) => b.count - a.count);
  const scenarioCoverage = Array.from(scMap.entries())
    .map(([scenario, count]) => ({ scenario, count }))
    .sort((a, b) => b.count - a.count);

  return {
    scope,
    totalTasks,
    uniqueSeeds: seedSet.size,
    uniqueImageHashes: uniqueHashes.size,
    duplicateImageHashCount,
    duplicateQuestionCount,
    distinctTemplateCount: templateCoverage.length,
    distinctCategoryCount: categoryCoverage.filter((c) => c.count > 0).length,
    distinctDifficultyCount: difficultyCoverage.filter((d) => d.count > 0).length,
    categoryCoverage,
    difficultyCoverage,
    templateCoverage,
    reasoningCoverage,
    scenarioCoverage,
    duplicateTasks: duplicateTasks.slice(0, 20),
  };
}

// Seed initial clearly-labeled Sample Baseline corpus if DB is empty
export function ensureSeedBaseline(): void {
  const existing = db.prepare('SELECT COUNT(*) as c FROM tasks').get() as { c: number };
  if (existing.c > 0) return;

  const seedPlans: Array<{
    id: string;
    seed: number;
    config: TaskConfig;
    qOffset: number;
    sampleEvals: Array<{
      modelId: string;
      modelLabel: string;
      answer: string;
      reasoning: string;
      evidence: string;
      latencyMs: number;
    }>;
  }> = [
    {
      id: 'VTF-2050-0001',
      seed: 410291,
      config: {
        category: 'charts_graphs',
        difficulty: 'medium',
        questionType: 'auto',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      },
      qOffset: 1,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen',
          modelLabel: 'Gemini 4 Hydrogen (Balanced)',
          answer: '',
          reasoning: 'Compared vertical purple bar heights across all five compute nodes.',
          evidence: 'Tallest purple bar aligns with highest y-axis mark.',
          latencyMs: 1120,
        },
      ],
    },
    {
      id: 'VTF-2050-0002',
      seed: 582014,
      config: {
        category: 'charts_graphs',
        difficulty: 'hard',
        questionType: 'numerical_reading',
        complexity: 'high',
        variation: 'noisy_grid',
        resolution: '800x600',
      },
      qOffset: 2,
      sampleEvals: [
        {
          modelId: 'gemini-3.1-flash-lite',
          modelLabel: 'Gemini 3.1 Flash Lite (Fast)',
          answer: '14',
          reasoning: 'Estimated difference between adjacent series points visually without exact grid interpolation.',
          evidence: 'Read approximate y-axis ticks near 60 and 74.',
          latencyMs: 640,
        },
      ],
    },
    {
      id: 'VTF-2050-0003',
      seed: 739104,
      config: {
        category: 'tables_documents',
        difficulty: 'hard',
        questionType: 'numerical_reading',
        complexity: 'medium',
        variation: 'dense_labels',
        resolution: '1024x768',
      },
      qOffset: 2,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen-high',
          modelLabel: 'Gemini 4 Hydrogen (High Reasoning)',
          answer: '',
          reasoning: 'Identified minimum latency row first, then read corresponding accuracy column horizontally.',
          evidence: 'Table row lookup across 6 columns.',
          latencyMs: 1840,
        },
        {
          modelId: 'gemini-3.1-flash-lite',
          modelLabel: 'Gemini 3.1 Flash Lite (Fast)',
          answer: '84.2',
          reasoning: 'Selected accuracy from an adjacent row with similar latency digits.',
          evidence: 'Misaligned row index on dense specification ledger.',
          latencyMs: 590,
        },
      ],
    },
    {
      id: 'VTF-2050-0004',
      seed: 194822,
      config: {
        category: 'geometric_shapes',
        difficulty: 'expert',
        questionType: 'counting',
        complexity: 'high',
        variation: 'rotated_occluded',
        resolution: '1024x768',
      },
      qOffset: 0,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen',
          modelLabel: 'Gemini 4 Hydrogen (Balanced)',
          answer: '2',
          reasoning: 'Counted partially overlapping polygons; missed one rotated shape behind a larger polygon.',
          evidence: 'Clustered overlapping polygons in upper quadrant.',
          latencyMs: 1390,
        },
      ],
    },
    {
      id: 'VTF-2050-0005',
      seed: 663918,
      config: {
        category: 'geometric_shapes',
        difficulty: 'easy',
        questionType: 'counting',
        complexity: 'low',
        variation: 'standard',
        resolution: '1024x768',
      },
      qOffset: 2,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen',
          modelLabel: 'Gemini 4 Hydrogen (Balanced)',
          answer: '',
          reasoning: 'Enumerated all non-overlapping shapes from left to right.',
          evidence: 'All 6 separated primitives clearly bounded.',
          latencyMs: 920,
        },
      ],
    },
    {
      id: 'VTF-2050-0006',
      seed: 882741,
      config: {
        category: 'spatial_reasoning',
        difficulty: 'hard',
        questionType: 'spatial_reasoning',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      },
      qOffset: 0,
      sampleEvals: [
        {
          modelId: 'gemini-3.1-flash-lite',
          modelLabel: 'Gemini 3.1 Flash Lite (Fast)',
          answer: '3',
          reasoning: 'Counted diagonal step rather than Manhattan grid distance across column/row coordinates.',
          evidence: 'Markers A and B separated by blocked cells.',
          latencyMs: 710,
        },
        {
          modelId: 'gemini-4-hydrogen-high',
          modelLabel: 'Gemini 4 Hydrogen (High Reasoning)',
          answer: '',
          reasoning: 'Mapped C/R indices of both markers and computed |dC| + |dR|.',
          evidence: 'Explicit C1..C6 and R1..R6 grid headers.',
          latencyMs: 1710,
        },
      ],
    },
    {
      id: 'VTF-2050-0007',
      seed: 319044,
      config: {
        category: 'diagrams_flowcharts',
        difficulty: 'expert',
        questionType: 'diagram_flow',
        complexity: 'high',
        variation: 'standard',
        resolution: '1280x960',
      },
      qOffset: 1,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen',
          modelLabel: 'Gemini 4 Hydrogen (Balanced)',
          answer: '59',
          reasoning: 'Summed a longer fallback branch instead of the shortest weighted directed path.',
          evidence: 'Traversed Ingest -> Preprocess -> Verify-B -> Commit.',
          latencyMs: 1480,
        },
      ],
    },
    {
      id: 'VTF-2050-0008',
      seed: 940211,
      config: {
        category: 'diagrams_flowcharts',
        difficulty: 'easy',
        questionType: 'diagram_flow',
        complexity: 'low',
        variation: 'standard',
        resolution: '1024x768',
      },
      qOffset: 0,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen',
          modelLabel: 'Gemini 4 Hydrogen (Balanced)',
          answer: '',
          reasoning: 'Followed directional arrow labeled "score < 0.8" from Ingest.',
          evidence: 'Lower branch arrow pointing to OCR-Gate.',
          latencyMs: 880,
        },
      ],
    },
    {
      id: 'VTF-2050-0009',
      seed: 227845,
      config: {
        category: 'tables_documents',
        difficulty: 'easy',
        questionType: 'auto',
        complexity: 'low',
        variation: 'standard',
        resolution: '1024x768',
      },
      qOffset: 1,
      sampleEvals: [
        {
          modelId: 'gemini-3.1-flash-lite',
          modelLabel: 'Gemini 3.1 Flash Lite (Fast)',
          answer: '',
          reasoning: 'Scanned Throughput column and selected maximum integer entry.',
          evidence: 'Highest Throughput (req/s) row value.',
          latencyMs: 530,
        },
      ],
    },
    {
      id: 'VTF-2050-0010',
      seed: 504882,
      config: {
        category: 'spatial_reasoning',
        difficulty: 'medium',
        questionType: 'spatial_reasoning',
        complexity: 'medium',
        variation: 'noisy_grid',
        resolution: '800x600',
      },
      qOffset: 2,
      sampleEvals: [
        {
          modelId: 'gemini-4-hydrogen-high',
          modelLabel: 'Gemini 4 Hydrogen (High Reasoning)',
          answer: '',
          reasoning: 'Compared row and column deltas between markers A and B.',
          evidence: 'Relative grid displacement verified.',
          latencyMs: 1620,
        },
      ],
    },
  ];

  for (const plan of seedPlans) {
    const generated = generateSyntheticTask(plan.config, plan.seed, plan.qOffset);
    const task = insertTask(generated, true, plan.id, plan.id);

    for (const se of plan.sampleEvals) {
      const answerToUse = se.answer || task.groundTruth.answer;
      const validation = validateResponseAgainstGroundTruth(task, answerToUse);
      const spec = AVAILABLE_MODELS.find((m) => m.id === se.modelId) ?? AVAILABLE_MODELS[0];
      insertEvaluation({
        taskId: task.id,
        modelProvider: spec.provider,
        modelId: se.modelId,
        exactModelIdentifier: spec.providerModel,
        modelLabel: se.modelLabel,
        modelConfig: { thinkingLevel: spec.thinkingLevel },
        promptVersion: PROMPT_VERSION,
        modelResponse: answerToUse,
        parsedAnswer: validation.parsedAnswer,
        modelReasoning: se.reasoning,
        observedEvidence: se.evidence,
        outcome: validation.outcome,
        score: validation.score,
        latencyMs: se.latencyMs,
        reasoningCategory: task.reasoningCategory,
        validationMethod: validation.validationMethod,
        failureCategory: validation.failureCategory,
        failureAnalysis: validation.failureAnalysis,
        complexityFactor: validation.complexityFactor,
        validationNote: validation.validationNote,
        errorInfo: null,
        isSample: true,
      });
    }
  }
}

// ============================================================================
// Visual Task Factory Repositories (CV, Agents, Orchestrator, Counterfactuals, Uploads)
// ============================================================================

export function saveCVAnalysis(cv: CVAnalysisResult): CVAnalysisResult {
  db.prepare(`
    INSERT OR REPLACE INTO cv_analyses (
      id, task_id, upload_id, pipeline_version, quality_json, ocr_tokens_json,
      regions_json, conflicts_json, visual_summary, analyzed_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    cv.analysisId,
    cv.taskId ?? null,
    cv.uploadId ?? null,
    cv.pipelineVersion,
    JSON.stringify(cv.quality),
    JSON.stringify(cv.ocrTokens),
    JSON.stringify(cv.detectedRegions),
    JSON.stringify(cv.fusionConflicts),
    cv.visualSummary,
    cv.analyzedAt,
  );
  return cv;
}

export function getLatestCVAnalysisForTask(taskId: string): CVAnalysisResult | null {
  const row = db
    .prepare('SELECT * FROM cv_analyses WHERE task_id = ? ORDER BY analyzed_at DESC LIMIT 1')
    .get(taskId) as Record<string, unknown> | undefined;
  if (!row) return null;
  return {
    analysisId: String(row.id),
    taskId: row.task_id ? String(row.task_id) : undefined,
    uploadId: row.upload_id ? String(row.upload_id) : undefined,
    pipelineVersion: String(row.pipeline_version),
    quality: parseSafeJson(row.quality_json, {} as CVAnalysisResult['quality']),
    ocrTokens: parseSafeJson(row.ocr_tokens_json, []),
    detectedRegions: parseSafeJson(row.regions_json, []),
    fusionConflicts: parseSafeJson(row.conflicts_json, []),
    visualSummary: String(row.visual_summary),
    analyzedAt: String(row.analyzed_at),
  };
}

export function saveAgentRun(run: AgentRunRecord): AgentRunRecord {
  db.prepare(`
    INSERT INTO agent_runs (
      id, task_id, upload_id, agent_name, prompt_id, prompt_version, model_id,
      status, latency_ms, input_tokens, output_tokens, output_json, error_info, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    run.id,
    run.taskId ?? null,
    run.uploadId ?? null,
    run.agentName,
    run.promptId,
    run.promptVersion,
    run.modelId,
    run.status,
    run.latencyMs,
    run.inputTokens ?? null,
    run.outputTokens ?? null,
    JSON.stringify(run.outputJson),
    run.errorInfo ?? null,
    run.createdAt,
  );
  return run;
}

export function listAgentRuns(limit = 30, taskId?: string): AgentRunRecord[] {
  const rows = taskId
    ? (db
        .prepare('SELECT * FROM agent_runs WHERE task_id = ? ORDER BY created_at DESC LIMIT ?')
        .all(taskId, limit) as Array<Record<string, unknown>>)
    : (db
        .prepare('SELECT * FROM agent_runs ORDER BY created_at DESC LIMIT ?')
        .all(limit) as Array<Record<string, unknown>>);

  return rows.map((r) => ({
    id: String(r.id),
    taskId: r.task_id ? String(r.task_id) : null,
    uploadId: r.upload_id ? String(r.upload_id) : null,
    agentName: String(r.agent_name),
    promptId: String(r.prompt_id),
    promptVersion: String(r.prompt_version),
    modelId: String(r.model_id),
    status: r.status === 'failed' ? 'failed' : 'completed',
    latencyMs: Number(r.latency_ms),
    inputTokens: r.input_tokens !== null ? Number(r.input_tokens) : null,
    outputTokens: r.output_tokens !== null ? Number(r.output_tokens) : null,
    outputJson: parseSafeJson(r.output_json, {}),
    errorInfo: r.error_info ? String(r.error_info) : null,
    createdAt: String(r.created_at),
  }));
}

export function savePipelineRun(run: OrchestratorPipelineRun): OrchestratorPipelineRun {
  db.prepare(`
    INSERT INTO pipeline_runs (
      id, task_id, display_id, status, verdict, total_duration_ms, payload_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    run.id,
    run.taskId,
    run.displayId,
    run.status,
    run.verdict,
    run.totalDurationMs,
    JSON.stringify(run),
    run.createdAt,
  );
  return run;
}

export function listPipelineRuns(limit = 20): OrchestratorPipelineRun[] {
  const rows = db
    .prepare('SELECT payload_json FROM pipeline_runs ORDER BY created_at DESC LIMIT ?')
    .all(limit) as Array<{ payload_json: string }>;
  return rows.map((r) => parseSafeJson(r.payload_json, {} as OrchestratorPipelineRun));
}

export function saveCounterfactualPair(
  record: Omit<CounterfactualTwinRecord, 'id' | 'createdAt' | 'parentTask' | 'twinTask'>,
): CounterfactualTwinRecord {
  const id = `CF-${crypto.randomUUID().slice(0, 10)}`;
  const createdAt = new Date().toISOString();
  db.prepare(`
    INSERT INTO counterfactual_pairs (
      id, parent_task_id, twin_task_id, variable_changed, mutation_summary,
      parent_answer, twin_answer, answer_changed, predicted_shift_valid, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    id,
    record.parentTaskId,
    record.twinTaskId,
    record.variableChanged,
    record.mutationSummary,
    record.parentAnswer,
    record.twinAnswer,
    record.answerChanged ? 1 : 0,
    record.predictedShiftValid ? 1 : 0,
    createdAt,
  );

  return {
    id,
    ...record,
    parentTask: getTaskById(record.parentTaskId) ?? undefined,
    twinTask: getTaskById(record.twinTaskId) ?? undefined,
    createdAt,
  };
}

export function listCounterfactualPairs(limit = 25): CounterfactualTwinRecord[] {
  const rows = db
    .prepare('SELECT * FROM counterfactual_pairs ORDER BY created_at DESC LIMIT ?')
    .all(limit) as Array<Record<string, unknown>>;

  return rows.map((r) => ({
    id: String(r.id),
    parentTaskId: String(r.parent_task_id),
    twinTaskId: String(r.twin_task_id),
    variableChanged: String(r.variable_changed),
    mutationSummary: String(r.mutation_summary),
    parentAnswer: String(r.parent_answer),
    twinAnswer: String(r.twin_answer),
    answerChanged: Number(r.answer_changed) === 1,
    predictedShiftValid: Number(r.predicted_shift_valid) === 1,
    parentTask: getTaskById(String(r.parent_task_id)) ?? undefined,
    twinTask: getTaskById(String(r.twin_task_id)) ?? undefined,
    createdAt: String(r.created_at),
  }));
}

export function saveAdversarialTestResult(result: AdversarialTestResult): AdversarialTestResult {
  db.prepare(`
    INSERT INTO adversarial_runs (
      id, source_task_id, source_display_id, mutation_type, mutation_label,
      verdict, caught_as_invalid, payload_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    result.id,
    result.sourceTaskId,
    result.sourceDisplayId,
    result.mutationType,
    result.mutationLabel,
    result.gateReport.verdict,
    result.caughtAsInvalid ? 1 : 0,
    JSON.stringify(result),
    result.createdAt,
  );
  return result;
}

export function listAdversarialRuns(limit = 20): AdversarialTestResult[] {
  const rows = db
    .prepare('SELECT payload_json FROM adversarial_runs ORDER BY created_at DESC LIMIT ?')
    .all(limit) as Array<{ payload_json: string }>;
  return rows.map((r) => parseSafeJson(r.payload_json, {} as AdversarialTestResult));
}

export function getUploadsDir(): string {
  const dir = path.join(path.dirname(DB_PATH), 'uploads');
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  return dir;
}

export function insertRealImageUpload(params: {
  id: string;
  filename: string;
  mimeType: string;
  storagePath: string;
  width: number;
  height: number;
  sha256: string;
  dhash: string;
  reviewStatus: RealImageReviewStatus;
  cvAnalysis: CVAnalysisResult;
  interpreterOutput: VisualInterpreterOutput | null;
  candidateQuestions: CandidateQuestionProposal[];
}): RealImageUploadRecord {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO real_image_uploads (
      id, filename, mime_type, storage_path, width, height, sha256, dhash,
      review_status, reviewer_note, cv_analysis_json, interpreter_json,
      candidate_questions_json, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
  `).run(
    params.id,
    params.filename,
    params.mimeType,
    params.storagePath,
    params.width,
    params.height,
    params.sha256,
    params.dhash,
    params.reviewStatus,
    JSON.stringify(params.cvAnalysis),
    params.interpreterOutput ? JSON.stringify(params.interpreterOutput) : null,
    JSON.stringify(params.candidateQuestions),
    now,
    now,
  );

  return getRealImageUploadById(params.id)!;
}

function mapUploadRow(r: Record<string, unknown>): RealImageUploadRecord {
  const id = String(r.id);
  return {
    id,
    filename: String(r.filename),
    mimeType: String(r.mime_type),
    width: Number(r.width),
    height: Number(r.height),
    sha256: String(r.sha256),
    dhash: String(r.dhash),
    reviewStatus: String(r.review_status) as RealImageReviewStatus,
    reviewerNote: r.reviewer_note ? String(r.reviewer_note) : null,
    imageUrl: `/api/v1/images/${encodeURIComponent(id)}/file`,
    cvAnalysis: parseSafeJson(r.cv_analysis_json, {} as CVAnalysisResult),
    interpreterOutput: r.interpreter_json
      ? parseSafeJson<VisualInterpreterOutput>(r.interpreter_json, {
          observedFacts: [],
          inferredInformation: [],
          uncertainObservations: [],
          sceneSummary: '',
        })
      : null,
    candidateQuestions: parseSafeJson(r.candidate_questions_json, []),
    createdAt: String(r.created_at),
    updatedAt: String(r.updated_at),
  };
}

export function getRealImageUploadById(id: string): RealImageUploadRecord | null {
  const row = db
    .prepare('SELECT * FROM real_image_uploads WHERE id = ?')
    .get(id) as Record<string, unknown> | undefined;
  return row ? mapUploadRow(row) : null;
}

export function getRealImageUploadFilePath(id: string): string | null {
  const row = db
    .prepare('SELECT storage_path FROM real_image_uploads WHERE id = ?')
    .get(id) as { storage_path: string } | undefined;
  if (!row) return null;
  const uploadsRoot = path.resolve(getUploadsDir());
  const resolved = path.resolve(uploadsRoot, path.basename(row.storage_path));
  if (!resolved.startsWith(uploadsRoot + path.sep)) {
    return null;
  }
  return fs.existsSync(resolved) ? resolved : null;
}

export function listRealImageUploads(status?: string, limit = 30): RealImageUploadRecord[] {
  const rows =
    status && status !== 'all'
      ? (db
          .prepare('SELECT * FROM real_image_uploads WHERE review_status = ? ORDER BY created_at DESC LIMIT ?')
          .all(status, limit) as Array<Record<string, unknown>>)
      : (db
          .prepare('SELECT * FROM real_image_uploads ORDER BY created_at DESC LIMIT ?')
          .all(limit) as Array<Record<string, unknown>>);
  return rows.map(mapUploadRow);
}

export function updateRealImageUploadReview(
  id: string,
  reviewStatus: RealImageReviewStatus,
  reviewerNote?: string,
): RealImageUploadRecord | null {
  const now = new Date().toISOString();
  const res = db
    .prepare(
      'UPDATE real_image_uploads SET review_status = ?, reviewer_note = ?, updated_at = ? WHERE id = ?',
    )
    .run(reviewStatus, reviewerNote ?? null, now, id);
  if (res.changes === 0) return null;
  return getRealImageUploadById(id);
}

// ============================================================================
// Persistent RL Q-Learning Policy State & Episodes
// ============================================================================

export function getRLPolicyEpisodeCount(): number {
  const row = db.prepare('SELECT COUNT(*) AS c FROM rl_episodes').get() as { c: number };
  return Number(row.c);
}

export function getRLQTableForState(stateKey: string): Map<RLVisualAction, RLPolicyQEntry> {
  const rows = db
    .prepare('SELECT * FROM rl_policy_state WHERE state_key = ?')
    .all(stateKey) as Array<Record<string, unknown>>;
  const map = new Map<RLVisualAction, RLPolicyQEntry>();
  for (const r of rows) {
    const visits = Number(r.visits);
    const wins = Number(r.wins);
    const actionId = String(r.action_id) as RLVisualAction;
    map.set(actionId, {
      stateKey: String(r.state_key),
      actionId,
      qValue: Number(r.q_value),
      visits,
      wins,
      winRatePct: visits > 0 ? Number(((wins / visits) * 100).toFixed(1)) : 0,
      updatedAt: String(r.updated_at),
    });
  }
  return map;
}

export function recordRLEpisodeUpdate(params: {
  taskId: string;
  stateKey: string;
  actionId: RLVisualAction;
  reward: number;
  outcome: EvaluationOutcome;
  epsilon: number;
  learningRate: number;
  priorQ?: number;
}): {
  episodeId: string;
  qBefore: number;
  qAfter: number;
  totalEpisodes: number;
} {
  const now = new Date().toISOString();
  const episodeId = `RLEP-${crypto.randomUUID().slice(0, 10)}`;
  let qBefore = params.priorQ ?? 0;
  let qAfter = qBefore;
  let totalEpisodes = 0;

  db.exec('BEGIN IMMEDIATE;');
  try {
    const existing = db
      .prepare('SELECT q_value, visits, wins FROM rl_policy_state WHERE state_key = ? AND action_id = ?')
      .get(params.stateKey, params.actionId) as
      | { q_value: number; visits: number; wins: number }
      | undefined;

    qBefore = existing ? Number(existing.q_value) : (params.priorQ ?? 0);
    qAfter = Number((qBefore + params.learningRate * (params.reward - qBefore)).toFixed(4));
    const visits = (existing ? Number(existing.visits) : 0) + 1;
    const wins = (existing ? Number(existing.wins) : 0) + (params.outcome === 'correct' ? 1 : 0);

    db.prepare(`
      INSERT INTO rl_policy_state (state_key, action_id, q_value, visits, wins, updated_at)
      VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT(state_key, action_id) DO UPDATE SET
        q_value = excluded.q_value,
        visits = excluded.visits,
        wins = excluded.wins,
        updated_at = excluded.updated_at
    `).run(params.stateKey, params.actionId, qAfter, visits, wins, now);

    db.prepare(`
      INSERT INTO rl_episodes (
        id, task_id, state_key, action_id, reward, outcome, epsilon, q_before, q_after, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `).run(
      episodeId,
      params.taskId,
      params.stateKey,
      params.actionId,
      params.reward,
      params.outcome,
      params.epsilon,
      qBefore,
      qAfter,
      now,
    );

    const cnt = db.prepare('SELECT COUNT(*) AS c FROM rl_episodes').get() as { c: number };
    totalEpisodes = Number(cnt.c);
    db.exec('COMMIT;');
  } catch (err) {
    db.exec('ROLLBACK;');
    throw err;
  }

  return { episodeId, qBefore, qAfter, totalEpisodes };
}

export function getRLPolicyStatsSummary(): RLPolicyStats {
  const totalEpisodes = getRLPolicyEpisodeCount();
  const currentEpsilon = Number(Math.max(0.08, 0.35 * Math.exp(-totalEpisodes / 40)).toFixed(3));
  const learningRate = 0.25;

  const qRows = db
    .prepare('SELECT * FROM rl_policy_state ORDER BY visits DESC, q_value DESC LIMIT 60')
    .all() as Array<Record<string, unknown>>;

  const qTable: RLPolicyQEntry[] = qRows.map((r) => {
    const visits = Number(r.visits);
    const wins = Number(r.wins);
    return {
      stateKey: String(r.state_key),
      actionId: String(r.action_id) as RLVisualAction,
      qValue: Number(Number(r.q_value).toFixed(3)),
      visits,
      wins,
      winRatePct: visits > 0 ? Number(((wins / visits) * 100).toFixed(1)) : 0,
      updatedAt: String(r.updated_at),
    };
  });

  const actionIds: RLVisualAction[] = [
    'structural_svg_parser',
    'cv_pixel_region_scan',
    'symbolic_path_verifier',
    'noise_robust_consensus',
  ];
  const actionSummary = actionIds.map((actionId) => {
    const matching = qTable.filter((e) => e.actionId === actionId);
    const visits = matching.reduce((s, e) => s + e.visits, 0);
    const wins = matching.reduce((s, e) => s + e.wins, 0);
    const avgQValue =
      matching.length > 0
        ? Number((matching.reduce((s, e) => s + e.qValue, 0) / matching.length).toFixed(3))
        : 0;
    return {
      actionId,
      visits,
      wins,
      winRatePct: visits > 0 ? Number(((wins / visits) * 100).toFixed(1)) : 0,
      avgQValue,
    };
  });

  const aggRow = db
    .prepare(
      `SELECT
         AVG(reward) AS avg_reward,
         SUM(CASE WHEN outcome = 'correct' THEN 1 ELSE 0 END) AS total_wins,
         COUNT(DISTINCT state_key) AS distinct_states
       FROM rl_episodes`,
    )
    .get() as { avg_reward: number | null; total_wins: number | null; distinct_states: number | null };

  const totalWins = Number(aggRow.total_wins ?? 0);
  const avgReward = aggRow.avg_reward !== null ? Number(Number(aggRow.avg_reward).toFixed(3)) : 0;
  const overallWinRatePct =
    totalEpisodes > 0 ? Number(((totalWins / totalEpisodes) * 100).toFixed(1)) : 0;

  const epRows = db
    .prepare('SELECT * FROM rl_episodes ORDER BY created_at DESC LIMIT 15')
    .all() as Array<Record<string, unknown>>;

  const recentEpisodes: RLPolicyEpisode[] = epRows.map((r) => ({
    id: String(r.id),
    taskId: String(r.task_id),
    stateKey: String(r.state_key),
    actionId: String(r.action_id) as RLVisualAction,
    reward: Number(r.reward),
    outcome: String(r.outcome) as EvaluationOutcome,
    epsilon: Number(r.epsilon),
    qBefore: Number(r.q_before),
    qAfter: Number(r.q_after),
    createdAt: String(r.created_at),
  }));

  return {
    policyId: 'local-rl-visual-policy-v1',
    algorithm: 'Tabular Epsilon-Greedy Q-Learning (Contextual Visual Strategy Bandit)',
    totalEpisodes,
    currentEpsilon,
    learningRate,
    avgReward,
    overallWinRatePct,
    distinctStates: Number(aggRow.distinct_states ?? 0),
    qTable,
    actionSummary,
    recentEpisodes,
  };
}

// ============================================================================
// Computer Vision Development Dataset & Trained Classifier Persistence
// ============================================================================

export function getCvSamplesDir(): string {
  const dir = path.join(DATA_DIR, 'cv_samples');
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  return dir;
}

export function getCvSampleFilePath(id: string): string | null {
  const row = db
    .prepare('SELECT storage_path FROM cv_dataset_samples WHERE id = ?')
    .get(id) as { storage_path: string } | undefined;
  if (!row) return null;
  const full = path.join(getCvSamplesDir(), path.basename(row.storage_path));
  return fs.existsSync(full) ? full : null;
}

function mapCvSampleRow(row: Record<string, unknown>): CvDatasetSampleRecord {
  const id = String(row.id);
  return {
    id,
    title: String(row.title),
    domain: String(row.domain) as CvApplicationDomain,
    sourceType: String(row.source_type) as CvDatasetSource,
    split: String(row.split) as CvDatasetSplit,
    conditionTag: String(row.condition_tag) as CvConditionTag,
    imageUrl: `/api/v1/cv-dev/samples/${encodeURIComponent(id)}/image.png`,
    width: Number(row.width),
    height: Number(row.height),
    annotations: JSON.parse(String(row.annotations_json)) as CvAnnotationItem[],
    createdAt: String(row.created_at),
  };
}

export function insertCvDatasetSample(params: {
  id?: string;
  title: string;
  domain: CvApplicationDomain;
  sourceType: CvDatasetSource;
  split: CvDatasetSplit;
  conditionTag: CvConditionTag;
  pngBuffer: Buffer;
  width: number;
  height: number;
  annotations: CvAnnotationItem[];
}): CvDatasetSampleRecord {
  const id = params.id ?? `CVS-${crypto.randomUUID().slice(0, 10)}`;
  const filename = `${id}.png`;
  const targetPath = path.join(getCvSamplesDir(), filename);
  fs.writeFileSync(targetPath, params.pngBuffer);
  const createdAt = new Date().toISOString();

  db.prepare(
    `INSERT OR REPLACE INTO cv_dataset_samples
      (id, title, domain, source_type, split, condition_tag, storage_path, width, height, annotations_json, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    id,
    params.title,
    params.domain,
    params.sourceType,
    params.split,
    params.conditionTag,
    filename,
    params.width,
    params.height,
    JSON.stringify(params.annotations),
    createdAt,
  );

  return {
    id,
    title: params.title,
    domain: params.domain,
    sourceType: params.sourceType,
    split: params.split,
    conditionTag: params.conditionTag,
    imageUrl: `/api/v1/cv-dev/samples/${encodeURIComponent(id)}/image.png`,
    width: params.width,
    height: params.height,
    annotations: params.annotations,
    createdAt,
  };
}

export function listCvDatasetSamples(filters?: {
  split?: CvDatasetSplit | 'all';
  sourceType?: CvDatasetSource | 'all';
  conditionTag?: CvConditionTag | 'all';
  domain?: CvApplicationDomain | 'all';
}): CvDatasetSampleRecord[] {
  const where: string[] = [];
  const args: string[] = [];
  if (filters?.split && filters.split !== 'all') {
    where.push('split = ?');
    args.push(filters.split);
  }
  if (filters?.sourceType && filters.sourceType !== 'all') {
    where.push('source_type = ?');
    args.push(filters.sourceType);
  }
  if (filters?.conditionTag && filters.conditionTag !== 'all') {
    where.push('condition_tag = ?');
    args.push(filters.conditionTag);
  }
  if (filters?.domain && filters.domain !== 'all') {
    where.push('domain = ?');
    args.push(filters.domain);
  }
  const sql =
    where.length > 0
      ? `SELECT * FROM cv_dataset_samples WHERE ${where.join(' AND ')} ORDER BY created_at DESC`
      : 'SELECT * FROM cv_dataset_samples ORDER BY created_at DESC';
  const rows = db.prepare(sql).all(...args) as Array<Record<string, unknown>>;
  return rows.map(mapCvSampleRow);
}

export function getCvSampleCount(): number {
  const row = db.prepare('SELECT COUNT(*) AS c FROM cv_dataset_samples').get() as { c: number };
  return Number(row.c ?? 0);
}

export function saveCvTrainedModelState(params: {
  id?: string;
  modelId: string;
  modelLabel: string;
  activeRegime: CvTrainingRegime;
  epochs: number;
  learningRate: number;
  trainLoss: number;
  trainedSamplesCount: number;
  trainedClasses: string[];
  heldOutAccuracyPct: number;
  meanIoU: number;
  weightsPayload: Record<string, unknown>;
  reportPayload: Record<string, unknown>;
}): CvTrainedModelSummary {
  const id = params.id ?? 'active_custom_cv_model';
  const updatedAt = new Date().toISOString();
  db.prepare(
    `INSERT OR REPLACE INTO cv_trained_models
      (id, model_id, model_label, active_regime, epochs, learning_rate, train_loss, trained_samples_count, trained_classes_json, held_out_accuracy_pct, mean_iou, weights_json, report_json, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    id,
    params.modelId,
    params.modelLabel,
    params.activeRegime,
    params.epochs,
    params.learningRate,
    params.trainLoss,
    params.trainedSamplesCount,
    JSON.stringify(params.trainedClasses),
    params.heldOutAccuracyPct,
    params.meanIoU,
    JSON.stringify(params.weightsPayload),
    JSON.stringify(params.reportPayload),
    updatedAt,
  );

  return {
    id,
    modelId: params.modelId,
    modelLabel: params.modelLabel,
    activeRegime: params.activeRegime,
    epochs: params.epochs,
    learningRate: params.learningRate,
    trainLoss: params.trainLoss,
    trainedSamplesCount: params.trainedSamplesCount,
    trainedClasses: params.trainedClasses,
    heldOutAccuracyPct: params.heldOutAccuracyPct,
    meanIoU: params.meanIoU,
    updatedAt,
  };
}

export function getActiveCvTrainedModelState(): {
  summary: CvTrainedModelSummary;
  weightsPayload: Record<string, unknown>;
  reportPayload: Record<string, unknown>;
} | null {
  const row = db
    .prepare('SELECT * FROM cv_trained_models WHERE id = ?')
    .get('active_custom_cv_model') as Record<string, unknown> | undefined;
  if (!row) return null;
  return {
    summary: {
      id: String(row.id),
      modelId: String(row.model_id),
      modelLabel: String(row.model_label),
      activeRegime: String(row.active_regime) as CvTrainingRegime,
      epochs: Number(row.epochs),
      learningRate: Number(row.learning_rate),
      trainLoss: Number(row.train_loss),
      trainedSamplesCount: Number(row.trained_samples_count),
      trainedClasses: JSON.parse(String(row.trained_classes_json)) as string[],
      heldOutAccuracyPct: Number(row.held_out_accuracy_pct),
      meanIoU: Number(row.mean_iou),
      updatedAt: String(row.updated_at),
    },
    weightsPayload: JSON.parse(String(row.weights_json)) as Record<string, unknown>,
    reportPayload: JSON.parse(String(row.report_json)) as Record<string, unknown>,
  };
}


