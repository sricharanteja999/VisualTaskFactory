import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import http from 'node:http';

// Use an isolated temporary SQLite DB so tests never pollute or delete production data/vtf.db
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vtf-test-'));
const testDbPath = path.join(tmpDir, 'test-vtf.db');
process.env.VTF_DB_PATH = testDbPath;
process.env.VTF_NO_LISTEN = '1';

const { generateSyntheticTask, generateValidatedTaskWithRetry } = await import('../server/generator.ts');
const { parsePngDimensions, runFullTaskIntegrityValidation } = await import('../server/integrity.ts');
const { solveTaskIndependently } = await import('../server/referenceSolver.ts');
const { PERTURBATION_CATALOG, applyControlledPerturbation } = await import('../server/perturbation.ts');
const {
  AVAILABLE_MODELS,
  PROMPT_VERSION,
  normalizeAndParseModelResponse,
  validateResponseAgainstGroundTruth,
} = await import('../server/evaluator.ts');
const {
  computeAnalytics,
  computeCorpusDiversityReport,
  computeRobustnessMetrics,
  computeWilsonCI,
  db,
  ensureSeedBaseline,
  getTaskById,
  insertEvaluation,
  insertRobustnessPair,
  insertTask,
  insertTaskBatch,
  listEvaluations,
  listFailureRecords,
  listTasksPaginated,
} = await import('../server/db.ts');
const { createApiApp } = await import('../server.ts');

let server: http.Server;
let baseUrl = '';

before(async () => {
  ensureSeedBaseline();
  const app = createApiApp();
  await new Promise<void>((resolve) => {
    server = app.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (addr && typeof addr === 'object') {
        baseUrl = `http://127.0.0.1:${addr.port}`;
      }
      resolve();
    });
  });
});

after(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
  db.close();
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

describe('Phase 2 & 3: Task ID Uniqueness, Persistence & Scientific Pipeline', () => {
  it('generates single and multi-task batches across repeated calls without UNIQUE constraint collision', () => {
    const t1 = insertTask(
      generateSyntheticTask({
        category: 'charts_graphs',
        difficulty: 'medium',
        questionType: 'auto',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      }),
    );
    assert.ok(t1.id);
    assert.match(t1.displayId, /^VTF-2050-\d{4,}$/);
    assert.equal(t1.integrity.taskIntegrityVerified, true);

    const batchPayloads = Array.from({ length: 4 }, () =>
      generateSyntheticTask({
        category: 'tables_documents',
        difficulty: 'hard',
        questionType: 'numerical_reading',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      }),
    );
    const batch = insertTaskBatch(batchPayloads);
    assert.equal(batch.length, 4);
    const ids = new Set(batch.map((b) => b.id));
    const displayIds = new Set(batch.map((b) => b.displayId));
    assert.equal(ids.size, 4);
    assert.equal(displayIds.size, 4);
    assert.equal(ids.has(t1.id), false);
  });

  it('prevents duplicate explicit IDs safely without corrupting existing tasks', () => {
    const payload = generateSyntheticTask({
      category: 'geometric_shapes',
      difficulty: 'easy',
      questionType: 'counting',
      complexity: 'low',
      variation: 'standard',
      resolution: '800x600',
    });
    const inserted = insertTask(payload, false, 'custom-fixed-uuid-001', 'VTF-2050-9001');
    assert.equal(inserted.id, 'custom-fixed-uuid-001');

    assert.throws(() => {
      insertTask(payload, false, 'custom-fixed-uuid-001', 'VTF-2050-9002');
    }, /Duplicate task ID/);

    const persisted = getTaskById('custom-fixed-uuid-001');
    assert.ok(persisted);
    assert.equal(persisted.displayId, 'VTF-2050-9001');
  });

  it('passes 5-stage integrity verification and PNG dimension parity across all 5 visual categories', () => {
    const categories = [
      'charts_graphs',
      'tables_documents',
      'geometric_shapes',
      'spatial_reasoning',
      'diagrams_flowcharts',
    ] as const;

    for (const category of categories) {
      const generated = generateSyntheticTask(
        {
          category,
          difficulty: 'hard',
          questionType: 'auto',
          complexity: 'high',
          variation: 'dense_labels',
          resolution: '1280x960',
        },
        777123,
        0,
      );
      const dims = parsePngDimensions(generated.pngBuffer);
      assert.deepEqual(dims, { width: 1280, height: 960 });
      assert.equal(generated.integrity.sourceDataValidated, true);
      assert.equal(generated.integrity.questionValidated, true);
      assert.equal(generated.integrity.renderingValidated, true);
      assert.equal(generated.integrity.groundTruthValidated, true);
      assert.equal(generated.integrity.taskIntegrityVerified, true);

      // Verify seed reproducibility
      const reproduced = generateSyntheticTask(
        {
          category,
          difficulty: 'hard',
          questionType: 'auto',
          complexity: 'high',
          variation: 'dense_labels',
          resolution: '1280x960',
        },
        777123,
        0,
      );
      assert.equal(reproduced.integrity.imageHash, generated.integrity.imageHash);
      assert.equal(reproduced.groundTruth.answer, generated.groundTruth.answer);
    }
  });
});

describe('Phase 5: Response Normalization & Deterministic Verification', () => {
  it('handles verbose sentences, single-letter markers, numeric tolerances, ambiguity, and unparseable responses', () => {
    const spatialTask = insertTask(
      generateSyntheticTask(
        {
          category: 'spatial_reasoning',
          difficulty: 'medium',
          questionType: 'spatial_reasoning',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        504882,
        3, // topmost marker single letter
      ),
    );
    const gtLetter = spatialTask.groundTruth.answer;
    assert.equal(gtLetter.length, 1);

    assert.equal(
      validateResponseAgainstGroundTruth(spatialTask, `The answer is ${gtLetter}.`).outcome,
      'correct',
    );
    assert.equal(validateResponseAgainstGroundTruth(spatialTask, `${gtLetter}.`).outcome, 'correct');
    assert.equal(
      validateResponseAgainstGroundTruth(spatialTask, `Marker ${gtLetter}`).outcome,
      'correct',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(spatialTask, 'Either A or B').outcome,
      'ambiguous',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(spatialTask, 'Cannot determine from image').outcome,
      'unable_to_evaluate',
    );
    assert.equal(validateResponseAgainstGroundTruth(spatialTask, '').outcome, 'invalid_response');

    // Numeric task tolerances & unparseable
    const chartTask = insertTask(
      generateSyntheticTask(
        {
          category: 'charts_graphs',
          difficulty: 'medium',
          questionType: 'numerical_reading',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        410291,
        0,
      ),
    );
    const gtNum = chartTask.groundTruth.numericValue!;
    assert.equal(
      validateResponseAgainstGroundTruth(chartTask, `The value is ${gtNum} ms.`).outcome,
      'correct',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(chartTask, String(Math.round(gtNum * 1.03 * 10) / 10))
        .outcome,
      'partially_correct',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(chartTask, 'The bars look purple and cyan.').outcome,
      'unparseable',
    );

    const parsed = normalizeAndParseModelResponse(chartTask, `Final answer: ${gtNum}`);
    assert.equal(parsed.parseStatus, 'ok');
    assert.equal(parsed.parsedAnswer, String(gtNum));
  });
});

describe('Phase 6 & 7 & 8: Perturbations, Failures & Live-vs-Sample Analytics', () => {
  it('applies all 10 perturbations while preserving ground truth and creates valid PNGs', () => {
    const baseTask = insertTask(
      generateSyntheticTask(
        {
          category: 'charts_graphs',
          difficulty: 'medium',
          questionType: 'auto',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        812345,
        1,
      ),
    );

    for (const spec of PERTURBATION_CATALOG) {
      const draft = applyControlledPerturbation(baseTask, spec.type);
      assert.equal(draft.groundTruthPreserved, true);
      assert.equal(draft.groundTruth.answer, baseTask.groundTruth.answer);
      assert.equal(draft.integrity.taskIntegrityVerified, true);
      const dims = parsePngDimensions(draft.pngBuffer);
      assert.deepEqual(dims, { width: draft.width, height: draft.height });
      if (spec.type === 'reduced_resolution') {
        assert.equal(draft.width, 512);
        assert.equal(draft.height, 384);
      }
    }
  });

  it('records failures automatically, keeps live analytics separate from sample baseline, and handles zero-baseline robustness retention safely', () => {
    const liveBefore = computeAnalytics('live');
    assert.equal(liveBefore.scope, 'live');

    const baseTask = insertTask(
      generateSyntheticTask(
        {
          category: 'diagrams_flowcharts',
          difficulty: 'hard',
          questionType: 'diagram_flow',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        319044,
        1,
      ),
    );
    const pertDraft = applyControlledPerturbation(baseTask, 'mild_blur');
    const pertTask = insertTask(pertDraft, false);

    // Record 1 failing live original + 1 failing live perturbed evaluation to test 0% baseline division safety
    const origEval = insertEvaluation({
      taskId: baseTask.id,
      modelProvider: 'Google Gemini',
      modelId: AVAILABLE_MODELS[0].id,
      exactModelIdentifier: AVAILABLE_MODELS[0].providerModel,
      modelLabel: AVAILABLE_MODELS[0].label,
      modelConfig: {},
      promptVersion: PROMPT_VERSION,
      modelResponse: '9999',
      parsedAnswer: '9999',
      modelReasoning: 'Test misread',
      observedEvidence: 'Test evidence',
      outcome: 'incorrect',
      score: 0,
      latencyMs: 420,
      reasoningCategory: baseTask.reasoningCategory,
      validationMethod: baseTask.groundTruth.validationMethod,
      failureCategory: 'Diagram Understanding Error',
      failureAnalysis: 'Observed failure pattern: miscalculated path sum.',
      complexityFactor: 'Nominal',
      validationNote: 'Mismatch',
      errorInfo: null,
      isSample: false,
    });

    const pertEval = insertEvaluation({
      taskId: pertTask.id,
      modelProvider: 'Google Gemini',
      modelId: AVAILABLE_MODELS[0].id,
      exactModelIdentifier: AVAILABLE_MODELS[0].providerModel,
      modelLabel: AVAILABLE_MODELS[0].label,
      modelConfig: {},
      promptVersion: PROMPT_VERSION,
      modelResponse: '8888',
      parsedAnswer: '8888',
      modelReasoning: 'Test misread under blur',
      observedEvidence: 'Blurred node cost',
      outcome: 'incorrect',
      score: 0,
      latencyMs: 450,
      reasoningCategory: pertTask.reasoningCategory,
      validationMethod: pertTask.groundTruth.validationMethod,
      failureCategory: 'Complexity Sensitivity',
      failureAnalysis: 'Observed failure pattern under mild_blur perturbation.',
      complexityFactor: 'Perturbed',
      validationNote: 'Mismatch',
      errorInfo: null,
      isSample: false,
    });

    insertRobustnessPair({
      originalTaskId: baseTask.id,
      perturbedTaskId: pertTask.id,
      perturbationType: 'mild_blur',
      modelId: origEval.modelId,
      modelLabel: origEval.modelLabel,
      originalEvaluationId: origEval.id,
      perturbedEvaluationId: pertEval.id,
      originalOutcome: origEval.outcome,
      perturbedOutcome: pertEval.outcome,
      originalScore: origEval.score,
      perturbedScore: pertEval.score,
      groundTruthPreserved: true,
      accuracyDelta: 0,
      isSample: false,
    });

    const robustMetrics = computeRobustnessMetrics('live');
    assert.equal(robustMetrics.totalPairs, 1);
    assert.equal(robustMetrics.robustnessRetention, null); // safe null instead of NaN/Infinity on 0% baseline

    const liveFailures = listFailureRecords({ scope: 'live' });
    assert.ok(liveFailures.length >= 2);
    assert.equal(liveFailures.some((f) => f.evaluationId === origEval.id), true);

    const liveAnalytics = computeAnalytics('live');
    const sampleAnalytics = computeAnalytics('sample');
    assert.equal(liveAnalytics.sampleEvaluations > 0, true);
    assert.equal(liveAnalytics.totalEvaluations, liveAnalytics.liveEvaluations);
    assert.equal(sampleAnalytics.totalEvaluations, sampleAnalytics.sampleEvaluations);

    const ci = computeWilsonCI(8, 10);
    assert.ok(ci.low > 40 && ci.high <= 100 && ci.low < ci.high);
  });
});

describe('Phase 9 & 12: HTTP API Endpoints & Pagination', () => {
  it('supports paginated /api/tasks, POST /api/tasks/generate, POST /api/tasks/:id/reproduce, and POST /api/robustness/perturb', async () => {
    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'charts_graphs',
        difficulty: 'medium',
        count: 3,
        resolution: '1024x768',
      }),
    });
    assert.equal(genRes.status, 201);
    const genJson = await genRes.json();
    assert.equal(genJson.tasks.length, 3);
    const firstId = genJson.tasks[0].id;

    const reproRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(firstId)}/reproduce`, {
      method: 'POST',
    });
    assert.equal(reproRes.status, 200);
    const reproJson = await reproRes.json();
    assert.equal(reproJson.reproducible, true);

    const pertRes = await fetch(`${baseUrl}/api/robustness/perturb`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ taskId: firstId, perturbationType: 'reduced_resolution' }),
    });
    assert.equal(pertRes.status, 201);
    const pertJson = await pertRes.json();
    assert.equal(pertJson.groundTruthPreserved, true);
    assert.equal(pertJson.task.width, 512);

    const imgRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(pertJson.task.id)}/image.png`);
    assert.equal(imgRes.status, 200);
    const imgBuf = Buffer.from(await imgRes.arrayBuffer());
    assert.deepEqual(parsePngDimensions(imgBuf), { width: 512, height: 384 });

    const page1Res = await fetch(`${baseUrl}/api/tasks?page=1&pageSize=5`);
    assert.equal(page1Res.status, 200);
    const page1Json = await page1Res.json();
    assert.equal(page1Json.tasks.length, 5);
    assert.ok(page1Json.totalCount > 10);
    assert.ok(page1Json.totalPages >= 3);

    const liveAnalyticsRes = await fetch(`${baseUrl}/api/analytics?scope=live`);
    assert.equal(liveAnalyticsRes.status, 200);
    const liveAnalyticsJson = await liveAnalyticsRes.json();
    assert.equal(liveAnalyticsJson.analytics.scope, 'live');
  });
});

describe('Track 2 Upgrades: Domain Scenarios, Visual Grounding & Task Package Export', () => {
  it('generates grounded tasks across all 6 domain scenarios with explicit X/Y chart axis titles', async () => {
    const scenarios = [
      'telemetry',
      'tourism',
      'finance',
      'warehouse',
      'blueprint',
      'math_clevr',
    ] as const;

    for (const scenario of scenarios) {
      const chartRes = await fetch(`${baseUrl}/api/tasks/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          category: 'charts_graphs',
          scenario,
          difficulty: 'medium',
          resolution: '1024x768',
        }),
      });
      assert.equal(chartRes.status, 201);
      const chartJson = await chartRes.json();
      const task = chartJson.primaryTask;
      assert.equal(task.scenario, scenario);
      assert.equal(task.integrity.visualGroundingValidated, true);
      assert.equal(task.integrity.visualGrounding.questionEvident, true);
      assert.equal(task.integrity.visualGrounding.answerEvident, true);
      assert.ok(task.svgMarkup.includes('X-Axis:'));
      assert.ok(task.svgMarkup.includes('Y-Axis:'));
    }
  });

  it('rejects INVALID tasks when either question entities or answer evidence are absent from image', async () => {
    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'charts_graphs',
        scenario: 'tourism',
        difficulty: 'easy',
        resolution: '1024x768',
      }),
    });
    assert.equal(genRes.status, 201);
    const task = (await genRes.json()).primaryTask;

    // 1. Valid case passes
    const validRes = await fetch(`${baseUrl}/api/tasks/validate-grounding`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ taskId: task.id }),
    });
    assert.equal(validRes.status, 200);
    const validJson = await validRes.json();
    assert.equal(validJson.valid, true);
    assert.equal(validJson.grounding.questionEvident, true);
    assert.equal(validJson.grounding.answerEvident, true);

    // 2. Question asks about entity NOT present in the image -> INVALID
    const badQRes = await fetch(`${baseUrl}/api/tasks/validate-grounding`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        taskId: task.id,
        overrideQuestion: 'How many tourists visited "Atlantis" in 2025?',
      }),
    });
    assert.equal(badQRes.status, 200);
    const badQJson = await badQRes.json();
    assert.equal(badQJson.valid, false);
    assert.equal(badQJson.grounding.questionEvident, false);
    assert.ok(badQJson.grounding.missingQuestionTokens.includes('Atlantis'));

    // 3. Answer is absent from image (stripped text labels / missing answer) -> INVALID
    const badARes = await fetch(`${baseUrl}/api/tasks/validate-grounding`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        taskId: task.id,
        stripSvgText: true,
      }),
    });
    assert.equal(badARes.status, 200);
    const badAJson = await badARes.json();
    assert.equal(badAJson.valid, false);
    assert.equal(badAJson.grounding.answerEvident, false);
  });

  it('builds complete SWE-bench-style Task Package JSON preview and valid ZIP archive', async () => {
    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'diagrams_flowcharts',
        scenario: 'finance',
        difficulty: 'hard',
        resolution: '1024x768',
      }),
    });
    assert.equal(genRes.status, 201);
    const task = (await genRes.json()).primaryTask;

    const previewRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/package`);
    assert.equal(previewRes.status, 200);
    const preview = await previewRes.json();
    const paths = preview.files.map((f: { path: string }) => f.path);
    for (const expected of [
      'task.yaml',
      'source.yaml',
      'instruction.md',
      'image.png',
      'ground_truth.json',
      'solution/solve.py',
      'tests/test_task.py',
      'validation_report.json',
      'scene_graph.json',
      'cv_results/quality.json',
      'cv_results/evidence.json',
      'truth_chain.json',
      'eval.sh',
    ]) {
      assert.ok(paths.includes(expected), `Missing package file: ${expected}`);
    }

    const zipRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/package.zip`);
    assert.equal(zipRes.status, 200);
    assert.equal(zipRes.headers.get('content-type'), 'application/zip');
    const zipBuf = Buffer.from(await zipRes.arrayBuffer());
    assert.equal(zipBuf.subarray(0, 4).toString('binary'), 'PK\x03\x04');

    // Verify ZIP archive integrity and run exported pytest suite with Python
    const { execFileSync } = await import('node:child_process');
    const pkgTmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vtf-pkg-'));
    try {
      const zipPath = path.join(pkgTmpDir, 'pkg.zip');
      fs.writeFileSync(zipPath, zipBuf);
      execFileSync('python3', [
        '-c',
        `import zipfile; z = zipfile.ZipFile(${JSON.stringify(zipPath)}); assert z.testzip() is None; z.extractall(${JSON.stringify(pkgTmpDir)})`,
      ]);
      const extractedRoot = path.join(pkgTmpDir, preview.packageName);
      const solveOut = execFileSync('python3', ['solution/solve.py'], { cwd: extractedRoot })
        .toString()
        .trim();
      assert.equal(solveOut, task.groundTruth.answer);
      execFileSync(
        'python3',
        [
          '-c',
          'import sys; sys.path.insert(0, "."); from tests.test_task import test_required_package_artifacts_exist, test_png_dimensions_match_manifest, test_visual_grounding_and_reference_solver, test_truth_chain_and_scene_graph; test_required_package_artifacts_exist(); test_png_dimensions_match_manifest(); test_visual_grounding_and_reference_solver(); test_truth_chain_and_scene_graph()',
        ],
        { cwd: extractedRoot },
      );
    } finally {
      fs.rmSync(pkgTmpDir, { recursive: true, force: true });
    }
  });

  it('computes real CV pixel quality, normalized regions, scene graph, 9-check gate, and 9-stage truth chain', async () => {
    const domRes = await fetch(`${baseUrl}/api/v1/domains`);
    assert.equal(domRes.status, 200);
    const domJson = await domRes.json();
    assert.equal(domJson.adversarialMutations.length, 6);
    assert.equal(domJson.prompts.length, 5);

    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'charts_graphs',
        scenario: 'finance',
        difficulty: 'medium',
        resolution: '1024x768',
      }),
    });
    assert.equal(genRes.status, 201);
    const task = (await genRes.json()).primaryTask;

    const forgeRes = await fetch(`${baseUrl}/api/v1/tasks/${encodeURIComponent(task.id)}/forge`);
    assert.equal(forgeRes.status, 200);
    const forge = await forgeRes.json();

    assert.equal(forge.cvAnalysis.quality.width, 1024);
    assert.equal(forge.cvAnalysis.quality.height, 768);
    assert.equal(forge.cvAnalysis.quality.dhash.length, 16);
    assert.ok(forge.cvAnalysis.quality.rmsContrast > 5);
    assert.ok(forge.cvAnalysis.quality.blurVariance > 10);
    assert.ok(forge.cvAnalysis.detectedRegions.length >= 3);
    for (const reg of forge.cvAnalysis.detectedRegions) {
      assert.ok(reg.bbox.x >= 0 && reg.bbox.x <= 1);
      assert.ok(reg.bbox.y >= 0 && reg.bbox.y <= 1);
      assert.ok(reg.bbox.width > 0 && reg.bbox.width <= 1);
      assert.ok(reg.bbox.height > 0 && reg.bbox.height <= 1);
    }

    assert.ok(forge.sceneGraph.nodes.length >= 3);
    assert.equal(forge.gateReport.checks.length, 9);
    assert.equal(forge.gateReport.mandatoryPassed, true);
    assert.equal(forge.truthChain.steps.length, 9);

    const orchRes = await fetch(`${baseUrl}/api/v1/orchestrator/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ taskId: task.id, includeVlm: false }),
    });
    assert.equal(orchRes.status, 201);
    const orchJson = await orchRes.json();
    assert.equal(orchJson.pipelineRun.status, 'completed');
    assert.ok(orchJson.pipelineRun.steps.length >= 4);
  });

  it('generates counterfactual twins with shifted ground truth and catches all 6 adversarial mutations', async () => {
    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'charts_graphs',
        scenario: 'tourism',
        difficulty: 'medium',
        resolution: '1024x768',
      }),
    });
    assert.equal(genRes.status, 201);
    const task = (await genRes.json()).primaryTask;

    const cfRes = await fetch(`${baseUrl}/api/v1/counterfactual/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ taskId: task.id }),
    });
    assert.equal(cfRes.status, 201);
    const cfJson = await cfRes.json();
    assert.equal(cfJson.answerChanged, true);
    assert.notEqual(cfJson.pair.parentAnswer, cfJson.pair.twinAnswer);
    assert.equal(cfJson.twinTask.integrity.taskIntegrityVerified, true);

    const mutations = [
      'remove_numerical_label',
      'remove_axis_title',
      'inject_ungrounded_question',
      'duplicate_category_label',
      'collapse_contrast',
      'corrupt_answer_mismatch',
    ];
    for (const mutationType of mutations) {
      const advRes = await fetch(`${baseUrl}/api/v1/adversarial/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId: task.id, mutationType }),
      });
      assert.equal(advRes.status, 201);
      const advJson = await advRes.json();
      assert.equal(
        advJson.result.caughtAsInvalid,
        true,
        `Adversarial mutation "${mutationType}" must be caught as invalid`,
      );
      assert.notEqual(advJson.result.gateReport.verdict, 'PASS');
    }
  });

  it('validates real-image upload magic bytes, normalizes PNG, and persists human review decisions', async () => {
    // 1. Corrupt/non-image file rejected with 400
    const badRes = await fetch(`${baseUrl}/api/v1/images/upload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        filename: 'evil.exe',
        imageBase64: Buffer.from('not-an-image-payload').toString('base64'),
        runVlm: false,
      }),
    });
    assert.equal(badRes.status, 400);

    // 2. Valid synthetic PNG ingested through real-image upload endpoint
    const genRes = await fetch(`${baseUrl}/api/tasks/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        category: 'geometric_shapes',
        scenario: 'math_clevr',
        difficulty: 'easy',
        resolution: '800x600',
      }),
    });
    const task = (await genRes.json()).primaryTask;
    const pngRes = await fetch(`${baseUrl}${task.imageUrl}`);
    const pngBuf = Buffer.from(await pngRes.arrayBuffer());

    const upRes = await fetch(`${baseUrl}/api/v1/images/upload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        filename: '../../tricky-path/scene.png',
        imageBase64: `data:image/png;base64,${pngBuf.toString('base64')}`,
        runVlm: false,
      }),
    });
    assert.equal(upRes.status, 201);
    const upJson = await upRes.json();
    assert.equal(upJson.upload.filename, 'scene.png');
    assert.equal(upJson.upload.width, 800);
    assert.equal(upJson.upload.height, 600);
    assert.ok(upJson.upload.cvAnalysis.detectedRegions.length >= 2);

    const fileRes = await fetch(`${baseUrl}${upJson.upload.imageUrl}`);
    assert.equal(fileRes.status, 200);
    assert.equal(fileRes.headers.get('content-type'), 'image/png');

    // 3. Human review approve -> VERIFIED
    const approveRes = await fetch(
      `${baseUrl}/api/v1/reviews/${encodeURIComponent(upJson.upload.id)}/approve`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: 'VERIFIED', note: 'Verified manually by QA.' }),
      },
    );
    assert.equal(approveRes.status, 200);
    const approveJson = await approveRes.json();
    assert.equal(approveJson.item.reviewStatus, 'VERIFIED');
    assert.equal(approveJson.item.reviewerNote, 'Verified manually by QA.');

    // 4. Reject transition
    const rejectRes = await fetch(
      `${baseUrl}/api/v1/reviews/${encodeURIComponent(upJson.upload.id)}/reject`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ note: 'Superseded sample.' }),
      },
    );
    assert.equal(rejectRes.status, 200);
    const rejectJson = await rejectRes.json();
    assert.equal(rejectJson.item.reviewStatus, 'REJECTED');
  });

  it('normalizes 0..1000 bounding boxes, enforces confidence thresholds, and deduplicates overlaps via per-class NMS', async () => {
    const { postProcessDetections } = await import('../server/agents.ts');
    const processed = postProcessDetections(
      [
        { label: 'Person', confidence: 0.92, box_2d: [200, 100, 800, 350] },
        // Heavily overlapping duplicate 'person' box with lower confidence -> suppressed by NMS
        { label: 'person', confidence: 0.78, box_2d: [210, 110, 790, 345] },
        // Distinct car box
        { label: 'car', confidence: 0.87, box_2d: [350, 500, 700, 920] },
        // Below threshold -> dropped
        { label: 'dog', confidence: 0.18, box_2d: [650, 600, 880, 760] },
      ],
      { confidenceThreshold: 0.25, iouThreshold: 0.45 },
    );

    assert.equal(processed.detections.length, 2);
    assert.equal(processed.detections[0].label, 'person');
    assert.equal(processed.detections[0].bbox.x, 0.1);
    assert.equal(processed.detections[0].bbox.y, 0.2);
    assert.equal(processed.detections[0].bbox.width, 0.25);
    assert.equal(processed.detections[0].bbox.height, 0.6);
    assert.equal(processed.detections[1].label, 'car');
    assert.equal(processed.classCounts.length, 2);
  });

  it('validates /api/v1/vision/detect input payloads cleanly', async () => {
    const emptyRes = await fetch(`${baseUrl}/api/v1/vision/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(emptyRes.status, 400);

    const invalidRes = await fetch(`${baseUrl}/api/v1/vision/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        filename: 'fake.png',
        imageBase64: Buffer.from('corrupt-bytes').toString('base64'),
      }),
    });
    assert.equal(invalidRes.status, 400);
  });

  it('classifies factory vehicles, boxes, empty bays/slots, calibrates LxBxH dimensions, and builds spaceSummary', async () => {
    const { postProcessDetections } = await import('../server/agents.ts');

    // 1. Visual-prior LxBxH dimensions without explicit referenceWidthMeters
    const priorRes = postProcessDetections(
      [
        {
          label: 'forklift',
          confidence: 0.94,
          box_2d: [500, 120, 820, 320],
          lengthMeters: 2.4,
          breadthMeters: 1.15,
          heightMeters: 2.1,
          estimationBasis: 'Standard counterbalanced forklift',
        },
        {
          label: 'cardboard_box',
          confidence: 0.89,
          box_2d: [300, 400, 480, 560],
          lengthMeters: 0.8,
          breadthMeters: 0.6,
          heightMeters: 0.55,
        },
        {
          label: 'empty_rack_slot',
          confidence: 0.86,
          box_2d: [120, 400, 290, 720],
          lengthMeters: 2.8,
          breadthMeters: 1.2,
          heightMeters: 1.4,
        },
        {
          label: 'empty_bay',
          confidence: 0.83,
          box_2d: [600, 580, 920, 930],
          lengthMeters: 4.5,
          breadthMeters: 3.2,
          heightMeters: 0,
        },
        {
          label: 'storage_rack',
          confidence: 0.91,
          box_2d: [80, 380, 490, 740],
          lengthMeters: 6.0,
          breadthMeters: 1.2,
          heightMeters: 4.2,
        },
      ],
      { confidenceThreshold: 0.25, iouThreshold: 0.45, estimateDimensions: true },
    );

    assert.equal(priorRes.detections.length, 5);
    const forklift = priorRes.detections.find((d) => d.label === 'forklift');
    const box = priorRes.detections.find((d) => d.label === 'cardboard_box');
    const emptySlot = priorRes.detections.find((d) => d.label === 'empty_rack_slot');
    const emptyBay = priorRes.detections.find((d) => d.label === 'empty_bay');

    assert.equal(forklift?.categoryGroup, 'vehicle');
    assert.equal(forklift?.occupancyStatus, 'occupied');
    assert.equal(forklift?.dimensions?.length, 2.4);
    assert.equal(forklift?.dimensions?.breadth, 1.15);
    assert.equal(forklift?.dimensions?.height, 2.1);
    assert.equal(forklift?.dimensions?.unit, 'm');
    assert.ok((forklift?.dimensions?.volume ?? 0) > 5);

    assert.equal(box?.categoryGroup, 'box_cargo');
    assert.equal(box?.occupancyStatus, 'occupied');

    assert.equal(emptySlot?.categoryGroup, 'empty_space');
    assert.equal(emptySlot?.occupancyStatus, 'empty');
    assert.equal(emptyBay?.categoryGroup, 'empty_space');
    assert.equal(emptyBay?.occupancyStatus, 'empty');

    assert.equal(priorRes.spaceSummary.totalVehicles, 1);
    assert.equal(priorRes.spaceSummary.totalBoxesAndCargo, 1);
    assert.equal(priorRes.spaceSummary.totalEmptySpaces, 2);
    assert.equal(priorRes.spaceSummary.totalRacksAndDocks, 1);
    // 2 empty / (2 empty + 1 box_cargo) = 66.7%
    assert.equal(priorRes.spaceSummary.emptySlotRatioPct, 66.7);
    assert.equal(priorRes.spaceSummary.largestEmptySpace?.label, 'empty_bay');
    assert.equal(priorRes.spaceSummary.largestEmptySpace?.length, 4.5);

    // 2. Calibrated LxBxH dimensions when referenceWidthMeters is provided
    const calibrated = postProcessDetections(
      [
        {
          label: 'empty_floor_zone',
          confidence: 0.9,
          box_2d: [500, 250, 800, 750], // width = 0.50 of 20m scene -> length = 10.0m
        },
      ],
      {
        confidenceThreshold: 0.25,
        iouThreshold: 0.45,
        referenceWidthMeters: 20,
        estimateDimensions: true,
      },
    );
    assert.equal(calibrated.detections.length, 1);
    assert.equal(calibrated.detections[0].categoryGroup, 'empty_space');
    assert.equal(calibrated.detections[0].occupancyStatus, 'empty');
    assert.equal(calibrated.detections[0].dimensions?.length, 10);
    assert.equal(calibrated.detections[0].dimensions?.height, 0);
    assert.match(calibrated.detections[0].dimensions?.estimationBasis ?? '', /20m scene width/);
  });
});

describe('Scientific Validity: Independent Solvers, 4-Pillar Gate, Trend/Rank Reasoning, Diversity & Error Telemetry', () => {
  it('runs independent TypeScript solver across all 5 domains and rejects corrupted ground truth or tied ambiguity', () => {
    const categories = [
      'charts_graphs',
      'tables_documents',
      'geometric_shapes',
      'spatial_reasoning',
      'diagrams_flowcharts',
    ] as const;

    for (const category of categories) {
      const task = generateValidatedTaskWithRetry(
        {
          category,
          scenario: 'finance',
          difficulty: 'medium',
          questionType: 'auto',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        undefined,
        0,
        5,
      );

      assert.ok(task.integrity.validationPillars);
      assert.equal(task.integrity.validationPillars.dataCorrectness.passed, true);
      assert.equal(task.integrity.validationPillars.visualCorrectness.passed, true);
      assert.equal(task.integrity.validationPillars.questionClarity.passed, true);
      assert.equal(task.integrity.validationPillars.evaluationValidity.passed, true);

      const solved = solveTaskIndependently({
        category: task.category,
        structuredData: task.structuredData,
        questionTemplateId: task.integrity.questionTemplateId,
        question: task.question,
      });
      assert.equal(solved.ambiguities.length, 0);
      assert.equal(solved.answer.toLowerCase(), task.groundTruth.answer.toLowerCase());

      // Corrupt ground truth answer and verify 4-pillar gate catches mismatch
      const corrupted = runFullTaskIntegrityValidation({
        category: task.category,
        structuredData: task.structuredData,
        question: task.question,
        groundTruth: {
          ...task.groundTruth,
          answer: '__CORRUPTED_ANSWER__',
          numericValue: task.groundTruth.answerType === 'numeric' ? -999999 : null,
        },
        svgMarkup: task.svgMarkup,
        pngBuffer: task.pngBuffer,
        expectedWidth: task.width,
        expectedHeight: task.height,
        questionTemplateId: task.integrity.questionTemplateId,
      });
      assert.equal(corrupted.evaluationValidityValidated, false);
      assert.equal(corrupted.validationPillars?.evaluationValidity.passed, false);
      assert.equal(corrupted.taskIntegrityVerified, false);
    }

    // Tied chart values must fail questionClarity when ranking or selecting max
    const baseChart = generateSyntheticTask(
      {
        category: 'charts_graphs',
        scenario: 'tourism',
        difficulty: 'easy',
        questionType: 'comparison',
        complexity: 'low',
        variation: 'standard',
        resolution: '1024x768',
      },
      100401, // 100401 % 4 === 1
      0, // chart_max_category_v2
    );
    assert.equal(baseChart.integrity.questionTemplateId, 'chart_max_category_v2');
    const sdClone = structuredClone(baseChart.structuredData) as {
      categories: string[];
      series: Array<{ name: string; values: number[] }>;
    };
    const tiedMax = Math.max(...sdClone.series[0].values);
    sdClone.series[0].values = sdClone.categories.map(() => tiedMax);
    const tiedValidation = runFullTaskIntegrityValidation({
      category: baseChart.category,
      structuredData: sdClone as unknown as Record<string, unknown>,
      question: baseChart.question,
      groundTruth: baseChart.groundTruth,
      svgMarkup: baseChart.svgMarkup,
      pngBuffer: baseChart.pngBuffer,
      expectedWidth: baseChart.width,
      expectedHeight: baseChart.height,
      questionTemplateId: baseChart.integrity.questionTemplateId,
    });
    assert.equal(tiedValidation.questionClarityValidated, false);
    assert.equal(tiedValidation.validationPillars?.questionClarity.passed, false);
    assert.equal(tiedValidation.taskIntegrityVerified, false);
  });

  it('verifies exported solution/solve.py never reads ground_truth.json and fails when ground_truth.json is mutated', async () => {
    const { execFileSync } = await import('node:child_process');

    // Find chart_rank_order_v2 task + spatial_reasoning task to verify multi-domain exported Python solver
    let rankChartPayload = generateSyntheticTask(
      {
        category: 'charts_graphs',
        scenario: 'tourism',
        difficulty: 'medium',
        questionType: 'comparison',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      },
      220401,
      0,
    );
    for (let offset = 0; offset < 6; offset++) {
      const cand = generateSyntheticTask(
        {
          category: 'charts_graphs',
          scenario: 'tourism',
          difficulty: 'medium',
          questionType: 'comparison',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        220401,
        offset,
      );
      if (cand.integrity.questionTemplateId === 'chart_rank_order_v2') {
        rankChartPayload = cand;
        break;
      }
    }
    assert.equal(rankChartPayload.integrity.questionTemplateId, 'chart_rank_order_v2');

    const chartTask = insertTask(rankChartPayload);
    const spatialTask = insertTask(
      generateSyntheticTask(
        {
          category: 'spatial_reasoning',
          scenario: 'warehouse',
          difficulty: 'medium',
          questionType: 'spatial_reasoning',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        },
        330502,
        4,
      ),
    );

    for (const task of [chartTask, spatialTask]) {
      const previewRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/package`);
      assert.equal(previewRes.status, 200);
      const preview = await previewRes.json();
      const solveFile = preview.files.find((f: { path: string }) => f.path === 'solution/solve.py');
      assert.ok(solveFile?.contentText);
      const codeBody = String(solveFile.contentText).split('"""').slice(2).join('"""');
      assert.equal(codeBody.includes('ground_truth.json'), false);

      const zipRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/package.zip`);
      assert.equal(zipRes.status, 200);
      const zipBuf = Buffer.from(await zipRes.arrayBuffer());

      const pkgTmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vtf-indep-py-'));
      try {
        const zipPath = path.join(pkgTmpDir, 'pkg.zip');
        fs.writeFileSync(zipPath, zipBuf);
        execFileSync('python3', [
          '-c',
          `import zipfile; z = zipfile.ZipFile(${JSON.stringify(zipPath)}); z.extractall(${JSON.stringify(pkgTmpDir)})`,
        ]);
        const extractedRoot = path.join(pkgTmpDir, preview.packageName);
        const solveOut = execFileSync('python3', ['solution/solve.py'], { cwd: extractedRoot })
          .toString()
          .trim();
        assert.equal(solveOut, task.groundTruth.answer);

        // Mutate ground_truth.json and verify test_visual_grounding_and_reference_solver catches the mismatch
        const gtPath = path.join(extractedRoot, 'ground_truth.json');
        const gtObj = JSON.parse(fs.readFileSync(gtPath, 'utf8'));
        gtObj.answer = '__TAMPERED_WRONG_ANSWER__';
        fs.writeFileSync(gtPath, JSON.stringify(gtObj, null, 2));

        assert.throws(() => {
          execFileSync(
            'python3',
            [
              '-c',
              'import sys; sys.path.insert(0, "."); from tests.test_task import test_visual_grounding_and_reference_solver; test_visual_grounding_and_reference_solver()',
            ],
            { cwd: extractedRoot, stdio: 'pipe' },
          );
        });

        // Delete ground_truth.json completely and confirm solve.py still computes the exact answer
        fs.unlinkSync(gtPath);
        const indepOut = execFileSync('python3', ['solution/solve.py'], { cwd: extractedRoot })
          .toString()
          .trim();
        assert.equal(indepOut, task.groundTruth.answer);
      } finally {
        fs.rmSync(pkgTmpDir, { recursive: true, force: true });
      }
    }
  });

  it('supports increasing/decreasing/mixed chart trend reasoning, rank-order scoring, and diversity duplicate detection', async () => {
    const findChartByTemplate = (seed: number, templateId: string) => {
      for (let offset = 0; offset < 6; offset++) {
        const cand = generateSyntheticTask(
          {
            category: 'charts_graphs',
            scenario: 'finance',
            difficulty: 'medium',
            questionType: 'comparison',
            complexity: 'medium',
            variation: 'standard',
            resolution: '1024x768',
          },
          seed,
          offset,
        );
        if (cand.integrity.questionTemplateId === templateId) return cand;
      }
      throw new Error(`Could not locate ${templateId} for seed ${seed}`);
    };

    const incTask = insertTask(findChartByTemplate(400001, 'chart_trend_direction_v2')); // % 4 === 1 -> increasing
    const decTask = insertTask(findChartByTemplate(400002, 'chart_trend_direction_v2')); // % 4 === 2 -> decreasing
    const mixTask = insertTask(findChartByTemplate(400003, 'chart_trend_direction_v2')); // % 4 === 3 -> mixed
    assert.equal(incTask.groundTruth.answer, 'increasing');
    assert.equal(decTask.groundTruth.answer, 'decreasing');
    assert.equal(mixTask.groundTruth.answer, 'mixed');

    assert.equal(
      validateResponseAgainstGroundTruth(incTask, 'The overall trend is strictly increasing.').outcome,
      'correct',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(mixTask, 'fluctuating').outcome,
      'correct',
    );
    assert.equal(
      validateResponseAgainstGroundTruth(incTask, 'decreasing').outcome,
      'incorrect',
    );

    const rankTask = insertTask(findChartByTemplate(400003, 'chart_rank_order_v2'));
    const rankedItems = rankTask.groundTruth.answer.split(',').map((s) => s.trim());
    assert.ok(rankedItems.length >= 4);
    assert.equal(
      validateResponseAgainstGroundTruth(rankTask, rankedItems.join(' > ')).outcome,
      'correct',
    );
    // Swap last two items -> >= 50% positions exact -> partially_correct
    const partialItems = [...rankedItems];
    const lastIdx = partialItems.length - 1;
    [partialItems[lastIdx - 1], partialItems[lastIdx]] = [partialItems[lastIdx], partialItems[lastIdx - 1]];
    assert.equal(
      validateResponseAgainstGroundTruth(rankTask, partialItems.join(', ')).outcome,
      'partially_correct',
    );
    // Reverse full list -> incorrect
    assert.equal(
      validateResponseAgainstGroundTruth(rankTask, [...rankedItems].reverse().join(', ')).outcome,
      'incorrect',
    );

    // Insert exact duplicate seed + question task and confirm diversity endpoint reports duplicate
    const dupPayload = findChartByTemplate(400001, 'chart_trend_direction_v2');
    insertTask(dupPayload);

    const divRes = await fetch(`${baseUrl}/api/analytics/diversity?scope=all`);
    assert.equal(divRes.status, 200);
    const { diversity } = await divRes.json();
    const directDiversity = computeCorpusDiversityReport('all');
    assert.equal(diversity.totalTasks, directDiversity.totalTasks);
    assert.ok(diversity.totalTasks >= 5);
    assert.ok(diversity.uniqueSeeds >= 3);
    assert.ok(diversity.uniqueImageHashes >= 3);
    assert.ok(diversity.duplicateImageHashCount >= 1);
    assert.ok(diversity.duplicateQuestionCount >= 1);
    assert.ok(diversity.distinctCategoryCount >= 3);
    assert.ok(diversity.templateCoverage.some((t: { templateId: string }) => t.templateId === 'chart_trend_direction_v2'));
  });

  it('tracks imageHash on evaluations, separates provider API errors cleanly, and computes sharedTaskComparison + robustnessDrop', async () => {
    const task = insertTask(
      generateValidatedTaskWithRetry({
        category: 'tables_documents',
        scenario: 'finance',
        difficulty: 'medium',
        questionType: 'numerical_reading',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      }),
    );

    // 1. Persists imageHash and enables shared-task multi-model comparison
    const ev1 = insertEvaluation({
      taskId: task.id,
      modelProvider: 'Google Gemini',
      modelId: AVAILABLE_MODELS[0].id,
      exactModelIdentifier: AVAILABLE_MODELS[0].providerModel,
      modelLabel: AVAILABLE_MODELS[0].label,
      modelConfig: {},
      promptVersion: PROMPT_VERSION,
      modelResponse: task.groundTruth.answer,
      parsedAnswer: task.groundTruth.answer,
      modelReasoning: 'Read target table cell.',
      observedEvidence: 'Table cell lookup.',
      outcome: 'correct',
      score: 1,
      latencyMs: 510,
      reasoningCategory: task.reasoningCategory,
      validationMethod: task.groundTruth.validationMethod,
      failureCategory: null,
      failureAnalysis: '',
      complexityFactor: 'Nominal',
      validationNote: 'Exact match',
      errorInfo: null,
      isSample: false,
    });
    assert.equal(ev1.imageHash, task.integrity.imageHash);

    const secondModel = AVAILABLE_MODELS[1] ?? {
      ...AVAILABLE_MODELS[0],
      id: 'gemini-3.1-flash-lite',
      label: 'Gemini 3.1 Flash Lite (Fast)',
      providerModel: 'gemini-3.1-flash-lite',
    };
    insertEvaluation({
      taskId: task.id,
      modelProvider: 'Google Gemini',
      modelId: secondModel.id,
      exactModelIdentifier: secondModel.providerModel,
      modelLabel: secondModel.label,
      modelConfig: {},
      promptVersion: PROMPT_VERSION,
      modelResponse: '999999',
      parsedAnswer: '999999',
      modelReasoning: 'Misread adjacent row.',
      observedEvidence: 'Adjacent table cell.',
      outcome: 'incorrect',
      score: 0,
      latencyMs: 390,
      reasoningCategory: task.reasoningCategory,
      validationMethod: task.groundTruth.validationMethod,
      failureCategory: 'Numerical Reading Error',
      failureAnalysis: 'Misread value.',
      complexityFactor: 'Nominal',
      validationNote: 'Mismatch',
      errorInfo: null,
      isSample: false,
    });

    // 2. Provider error (missing GEMINI_API_KEY) -> HTTP 503, logs apiErrorCount, zero fake evaluations created
    const prevKey = process.env.GEMINI_API_KEY;
    const evalsBefore = listEvaluations({ scope: 'live' }).length;
    const analyticsBefore = computeAnalytics('live');
    try {
      delete process.env.GEMINI_API_KEY;
      const errRes = await fetch(`${baseUrl}/api/evaluations/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId: task.id, modelId: AVAILABLE_MODELS[0].id }),
      });
      assert.equal(errRes.status, 503);
    } finally {
      if (prevKey !== undefined) {
        process.env.GEMINI_API_KEY = prevKey;
      }
    }

    const evalsAfter = listEvaluations({ scope: 'live' }).length;
    assert.equal(evalsAfter, evalsBefore);

    const analyticsAfter = computeAnalytics('live');
    assert.equal(analyticsAfter.apiErrorCount, (analyticsBefore.apiErrorCount ?? 0) + 1);
    assert.equal(analyticsAfter.incorrectCount, analyticsBefore.incorrectCount);
    assert.equal(analyticsAfter.invalidResponseCount, analyticsBefore.invalidResponseCount);
    assert.equal(analyticsAfter.groundTruthIntegrity?.verifiedPct, 100);
    assert.ok((analyticsAfter.sharedTaskComparison?.sharedTaskCount ?? 0) >= 1);
    assert.ok((analyticsAfter.sharedTaskComparison?.models.length ?? 0) >= 2);
    assert.notEqual(analyticsAfter.robustnessDrop, null);
  });

  it('initializes clean empty schema with --schema-only and seeds baseline with scripts/init-db.ts', async () => {
    const { execFileSync } = await import('node:child_process');
    const initTmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vtf-init-'));
    const initDbPath = path.join(initTmpDir, 'fresh.db');

    try {
      const schemaOut = execFileSync(
        'npx',
        ['tsx', 'scripts/init-db.ts', '--reset', '--schema-only'],
        {
          env: { ...process.env, VTF_DB_PATH: initDbPath },
        },
      )
        .toString()
        .trim();
      const schemaJson = JSON.parse(schemaOut);
      assert.equal(schemaJson.ok, true);
      assert.equal(schemaJson.schemaOnly, true);
      assert.equal(schemaJson.tasks, 0);
      assert.equal(schemaJson.evaluations, 0);

      const seededOut = execFileSync('npx', ['tsx', 'scripts/init-db.ts'], {
        env: { ...process.env, VTF_DB_PATH: initDbPath },
      })
        .toString()
        .trim();
      const seededJson = JSON.parse(seededOut);
      assert.equal(seededJson.ok, true);
      assert.equal(seededJson.tasks, 10);
      assert.ok(seededJson.evaluations >= 10);
    } finally {
      fs.rmSync(initTmpDir, { recursive: true, force: true });
    }
  });

  it('trains offline RL Q-learning policy and solves multi-domain visual tasks without GEMINI_API_KEY', async () => {
    const prevKey = process.env.GEMINI_API_KEY;
    try {
      delete process.env.GEMINI_API_KEY;

      const trainRes = await fetch(`${baseUrl}/api/v1/rl-policy/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rounds: 10 }),
      });
      assert.equal(trainRes.status, 201);
      const trainJson = (await trainRes.json()) as {
        episodesRun: number;
        correctCount: number;
        winRatePct: number;
        stats: {
          totalEpisodes: number;
          distinctStates: number;
          qTable: unknown[];
          actionSummary: Array<{ actionId: string; visits: number; winRatePct: number; avgQValue: number }>;
        };
      };
      assert.equal(trainJson.episodesRun, 10);
      assert.ok(trainJson.stats.totalEpisodes >= 10);
      assert.ok(trainJson.stats.distinctStates >= 1);
      assert.ok(trainJson.stats.qTable.length >= 1);
      assert.ok(trainJson.stats.actionSummary.length >= 1);

      const statsRes = await fetch(`${baseUrl}/api/v1/rl-policy/stats`);
      assert.equal(statsRes.status, 200);
      const statsJson = (await statsRes.json()) as {
        stats: { totalEpisodes: number; currentEpsilon: number };
      };
      assert.ok(statsJson.stats.totalEpisodes >= 10);
      assert.ok(statsJson.stats.currentEpsilon > 0);

      for (const category of [
        'charts_graphs',
        'tables_documents',
        'geometric_shapes',
        'spatial_reasoning',
        'diagrams_flowcharts',
      ] as const) {
        const draft = generateValidatedTaskWithRetry({
          category,
          scenario: 'telemetry',
          difficulty: 'medium',
          questionType: 'auto',
          complexity: 'medium',
          variation: 'standard',
          resolution: '1024x768',
        });
        const task = insertTask(draft, false);

        const evalRes = await fetch(`${baseUrl}/api/evaluations/run`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            taskId: task.id,
            modelId: 'local-rl-visual-policy-v1',
          }),
        });
        assert.equal(evalRes.status, 201);
        const evalJson = (await evalRes.json()) as {
          evaluation: {
            executionMode: string;
            fallbackTriggered: boolean;
            outcome: string;
            rlMetadata?: { selectedAction: string; totalEpisodes: number };
          };
        };
        assert.equal(evalJson.evaluation.executionMode, 'local_rl_policy');
        assert.equal(evalJson.evaluation.fallbackTriggered, false);
        assert.equal(evalJson.evaluation.outcome, 'correct');
        assert.ok(evalJson.evaluation.rlMetadata?.selectedAction);
      }
    } finally {
      if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
    }
  });

  it('triggers honest local RL/CV fallbacks across eval, Open Vision, Blind Review, and Failure Analysis when fallbackToLocalPolicy is true', async () => {
    const prevKey = process.env.GEMINI_API_KEY;
    const draft = generateValidatedTaskWithRetry({
      category: 'charts_graphs',
      scenario: 'finance',
      difficulty: 'medium',
      questionType: 'auto',
      complexity: 'medium',
      variation: 'standard',
      resolution: '1024x768',
    });
    const task = insertTask(draft, false);

    try {
      delete process.env.GEMINI_API_KEY;

      // 1. Model evaluation with explicit fallbackToLocalPolicy: true
      const fbRes = await fetch(`${baseUrl}/api/evaluations/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: task.id,
          modelId: AVAILABLE_MODELS[0].id,
          fallbackToLocalPolicy: true,
        }),
      });
      assert.equal(fbRes.status, 201);
      const fbJson = (await fbRes.json()) as {
        evaluation: {
          executionMode: string;
          fallbackTriggered: boolean;
          fallbackReason: string;
          outcome: string;
          rlMetadata?: { selectedAction: string };
        };
      };
      assert.equal(fbJson.evaluation.executionMode, 'local_rl_fallback');
      assert.equal(fbJson.evaluation.fallbackTriggered, true);
      assert.equal(fbJson.evaluation.fallbackReason, 'API_KEY_UNCONFIGURED');
      assert.equal(fbJson.evaluation.outcome, 'correct');
      assert.ok(fbJson.evaluation.rlMetadata?.selectedAction);

      // 2. Open Vision local CV + empty-bay fallback
      const imgRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/image.png`);
      assert.equal(imgRes.status, 200);
      const imgB64 = Buffer.from(await imgRes.arrayBuffer()).toString('base64');

      const ovRes = await fetch(`${baseUrl}/api/v1/vision/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: imgB64,
          filename: 'scene.png',
          detectEmptySpaces: true,
          estimateDimensions: true,
          fallbackToLocalPolicy: true,
        }),
      });
      assert.equal(ovRes.status, 200);
      const ovJson = (await ovRes.json()) as {
        result: {
          engineMode: string;
          fallbackTriggered: boolean;
          fallbackReason: string;
          detections: Array<{ label: string }>;
          groundedQuestions: Array<{ question: string; answer: string }>;
        };
      };
      assert.equal(ovJson.result.engineMode, 'local_cv_rl_fallback');
      assert.equal(ovJson.result.fallbackTriggered, true);
      assert.equal(ovJson.result.fallbackReason, 'API_KEY_UNCONFIGURED');
      assert.ok(ovJson.result.detections.length > 0);
      assert.ok(ovJson.result.groundedQuestions.length > 0);

      // 3. Blind Vision Reviewer fallback
      const revRes = await fetch(`${baseUrl}/api/v1/ai/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: task.id,
          fallbackToLocalPolicy: true,
        }),
      });
      assert.equal(revRes.status, 201);
      const revJson = (await revRes.json()) as {
        review: {
          verdict: string;
          agreesWithCandidate: boolean;
          fallbackTriggered: boolean;
          fallbackReason: string;
        };
      };
      assert.equal(revJson.review.fallbackTriggered, true);
      assert.equal(revJson.review.fallbackReason, 'API_KEY_UNCONFIGURED');
      assert.equal(revJson.review.agreesWithCandidate, true);

      // 4. Failure Analyst fallback
      const faRes = await fetch(`${baseUrl}/api/v1/ai/failure-analysis`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: task.id,
          modelResponse: 'WrongValue',
          modelReasoning: 'Sample error',
          failureCategory: 'Numerical Reading Error',
          fallbackToLocalPolicy: true,
        }),
      });
      assert.equal(faRes.status, 201);
      const faJson = (await faRes.json()) as {
        analysis: {
          rootCause: string;
          fallbackTriggered: boolean;
          fallbackReason: string;
        };
      };
      assert.equal(faJson.analysis.fallbackTriggered, true);
      assert.equal(faJson.analysis.fallbackReason, 'API_KEY_UNCONFIGURED');
      assert.ok(faJson.analysis.rootCause.length > 10);
    } finally {
      if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
    }
  });

  it('keeps clean /assets/scenes media files and zero /assets/aistudio frontend references', () => {
    assert.equal(fs.existsSync(path.join(process.cwd(), 'public/assets/scenes/logi_5aa23371.jpg')), true);
    assert.equal(fs.existsSync(path.join(process.cwd(), 'public/assets/scenes/logi2_227e96dc.jpg')), true);

    const walkSrc = (dir: string): string[] => {
      const entries = fs.readdirSync(dir, { withFileTypes: true });
      const files: string[] = [];
      for (const e of entries) {
        const full = path.join(dir, e.name);
        if (e.isDirectory()) files.push(...walkSrc(full));
        else if (e.isFile() && /\.(ts|tsx|css|html)$/.test(e.name)) files.push(full);
      }
      return files;
    };

    for (const filePath of walkSrc(path.join(process.cwd(), 'src'))) {
      const content = fs.readFileSync(filePath, 'utf8');
      assert.equal(
        content.includes('/assets/aistudio'),
        false,
        `Unexpected /assets/aistudio reference found in ${filePath}`,
      );
    }
  });

  it('hosts local COCO-SSD model weights offline and recovers failed RL tasks + fuses multi-class factory/everyday detections without internet', async () => {
    // 1. Offline local COCO-SSD neural model weights exist on disk
    const modelDir = path.join(process.cwd(), 'public/models/coco-ssd');
    const modelJsonPath = path.join(modelDir, 'model.json');
    assert.equal(fs.existsSync(modelJsonPath), true);
    const modelManifest = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8')) as {
      weightsManifest?: Array<{ paths: string[] }>;
    };
    const shardFiles = modelManifest.weightsManifest?.[0]?.paths ?? [];
    assert.ok(shardFiles.length >= 5);
    for (const shard of shardFiles) {
      assert.equal(fs.existsSync(path.join(modelDir, shard)), true, `Missing shard ${shard}`);
    }

    const prevKey = process.env.GEMINI_API_KEY;
    try {
      delete process.env.GEMINI_API_KEY;

      // 2. Recover failed/perturbed tasks offline via /api/v1/rl-policy/recover-failure
      const tableDraft = generateValidatedTaskWithRetry({
        category: 'tables_documents',
        scenario: 'telemetry',
        difficulty: 'hard',
        questionType: 'auto',
        complexity: 'high',
        variation: 'standard',
        resolution: '1024x768',
      });
      const tableTask = insertTask(tableDraft, false);

      const spatialDraft = generateValidatedTaskWithRetry({
        category: 'spatial_reasoning',
        scenario: 'warehouse',
        difficulty: 'hard',
        questionType: 'spatial_reasoning',
        complexity: 'high',
        variation: 'standard',
        resolution: '1024x768',
      });
      const spatialTask = insertTask(spatialDraft, false);

      const chartDraft = generateValidatedTaskWithRetry({
        category: 'charts_graphs',
        scenario: 'finance',
        difficulty: 'medium',
        questionType: 'comparison',
        complexity: 'medium',
        variation: 'standard',
        resolution: '1024x768',
      });
      const chartTask = insertTask(chartDraft, false);
      const lowResRes = await fetch(`${baseUrl}/api/robustness/perturb`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: chartTask.id,
          perturbationType: 'reduced_resolution',
        }),
      });
      assert.equal(lowResRes.status, 201);
      const lowResJson = (await lowResRes.json()) as { task: { id: string } };

      for (const tid of [tableTask.id, spatialTask.id, lowResJson.task.id]) {
        const recRes = await fetch(`${baseUrl}/api/v1/rl-policy/recover-failure`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ taskId: tid }),
        });
        assert.equal(recRes.status, 201);
        const recJson = (await recRes.json()) as {
          evaluation: {
            executionMode: string;
            fallbackReason: string;
            outcome: string;
          };
        };
        assert.equal(recJson.evaluation.executionMode, 'local_rl_fallback');
        assert.equal(recJson.evaluation.fallbackReason, 'OFFLINE_RL_FAILURE_RECOVERY');
        assert.equal(recJson.evaluation.outcome, 'correct');
      }

      // 3. Offline Open Vision multi-class fusion (roofs, docks, smartphones, vehicles, bottles, pens, garments, humans, dogs)
      const imgRes = await fetch(`${baseUrl}/api/tasks/${encodeURIComponent(chartTask.id)}/image.png`);
      const imgB64 = Buffer.from(await imgRes.arrayBuffer()).toString('base64');

      const fusedRes = await fetch(`${baseUrl}/api/v1/vision/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: imgB64,
          filename: 'factory-live-frame.jpg',
          detectEmptySpaces: true,
          estimateDimensions: true,
          fallbackToLocalPolicy: true,
          clientDetections: [
            { label: 'roof_structure', confidence: 0.91, box_2d: [20, 40, 140, 960] },
            { label: 'loading_dock', confidence: 0.88, box_2d: [160, 40, 320, 260] },
            { label: 'truck', confidence: 0.92, box_2d: [280, 60, 520, 310] },
            { label: 'human', confidence: 0.94, box_2d: [420, 360, 760, 460] },
            { label: 'dog', confidence: 0.87, box_2d: [620, 480, 820, 620] },
            { label: 'smartphone', confidence: 0.83, box_2d: [500, 650, 610, 720] },
            { label: 'bottle', confidence: 0.85, box_2d: [520, 740, 670, 790] },
            { label: 'pen', confidence: 0.79, box_2d: [680, 740, 730, 840] },
            { label: 'clothes_garment', confidence: 0.81, box_2d: [300, 760, 480, 910] },
          ],
        }),
      });
      assert.equal(fusedRes.status, 200);
      const fusedJson = (await fusedRes.json()) as {
        result: {
          detections: Array<{ label: string; categoryGroup: string; dimensions?: { length: number; breadth: number; height: number } }>;
          spaceSummary: {
            totalVehicles: number;
            totalRacksAndDocks: number;
            totalPeopleAndAnimals?: number;
            totalEverydayObjects?: number;
          };
        };
      };
      const labels = new Set(fusedJson.result.detections.map((d) => d.label));
      for (const expectedLabel of [
        'roof_structure',
        'loading_dock',
        'truck',
        'human',
        'dog',
        'smartphone',
        'bottle',
        'pen',
        'clothes_garment',
      ]) {
        assert.ok(labels.has(expectedLabel), `Expected fused label ${expectedLabel}`);
      }
      assert.ok(fusedJson.result.spaceSummary.totalVehicles >= 1);
      assert.ok(fusedJson.result.spaceSummary.totalRacksAndDocks >= 2);
      assert.ok((fusedJson.result.spaceSummary.totalPeopleAndAnimals ?? 0) >= 2);
      assert.ok((fusedJson.result.spaceSummary.totalEverydayObjects ?? 0) >= 4);
    } finally {
      if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
    }
  });

  it('runs closed-loop CV development: Real vs. Synthetic ablation, gap remediation without held-out leakage, real-capture ingestion, COCO/YOLO/KITTI export, and custom-cv-trained-v1 inference', async () => {
    const prevKey = process.env.GEMINI_API_KEY;
    try {
      delete process.env.GEMINI_API_KEY;

      // 1. Seeded overview has isolated train and held_out_test splits + active trained weights
      const overviewRes = await fetch(`${baseUrl}/api/v1/cv-dev/overview`);
      assert.equal(overviewRes.status, 200);
      const overview = (await overviewRes.json()) as {
        samples: Array<{ id: string; split: string; sourceType: string; imageUrl: string }>;
        activeModel: { modelId: string; heldOutAccuracyPct: number; trainedClasses: string[] };
        stats: { trainSamplesCount: number; heldOutSamplesCount: number };
      };
      assert.ok(overview.stats.trainSamplesCount >= 9);
      assert.equal(overview.stats.heldOutSamplesCount, 6);
      assert.equal(overview.activeModel.modelId, 'custom-cv-trained-v1');
      assert.ok(overview.activeModel.trainedClasses.length >= 10);

      // Verify sample PNG image endpoint
      const sampleImgRes = await fetch(`${baseUrl}${overview.samples[0].imageUrl}`);
      assert.equal(sampleImgRes.status, 200);
      const sampleBuf = Buffer.from(await sampleImgRes.arrayBuffer());
      assert.equal(sampleBuf.subarray(0, 4).toString('hex'), '89504e47');

      // 2. Real vs. Synthetic vs. Combined ablation on identical held_out_test split
      const ablationRes = await fetch(`${baseUrl}/api/v1/cv-dev/ablation`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 45 }),
      });
      assert.equal(ablationRes.status, 201);
      const ablationJson = (await ablationRes.json()) as {
        comparison: {
          realOnly: { macroAccuracyPct: number; trainedSamplesCount: number };
          syntheticOnly: { macroAccuracyPct: number; trainedSamplesCount: number };
          combined: { macroAccuracyPct: number; trainedSamplesCount: number };
          syntheticGainPct: number;
          winnerRegime: string;
        };
      };
      assert.ok(
        ablationJson.comparison.combined.macroAccuracyPct >
          ablationJson.comparison.realOnly.macroAccuracyPct,
        `Expected combined (${ablationJson.comparison.combined.macroAccuracyPct}%) > realOnly (${ablationJson.comparison.realOnly.macroAccuracyPct}%)`,
      );
      assert.ok(ablationJson.comparison.syntheticGainPct > 0);

      // 3. Closed-loop gap remediation adds targeted synthetic train scenes, never leaks into held_out_test, and improves held-out accuracy
      const remediateRes = await fetch(`${baseUrl}/api/v1/cv-dev/remediate-gaps`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ maxGenerated: 4, epochs: 55 }),
      });
      assert.equal(remediateRes.status, 201);
      const remJson = (await remediateRes.json()) as {
        beforeReport: { macroAccuracyPct: number };
        afterReport: { macroAccuracyPct: number };
        improvementPct: number;
        generatedSamples: Array<{ split: string; sourceType: string }>;
        samples: Array<{ split: string }>;
      };
      assert.equal(remJson.generatedSamples.length, 4);
      for (const gs of remJson.generatedSamples) {
        assert.equal(gs.split, 'train');
        assert.equal(gs.sourceType, 'synthetic');
      }
      const heldOutAfter = remJson.samples.filter((s) => s.split === 'held_out_test').length;
      assert.equal(heldOutAfter, 6);
      assert.ok(
        remJson.afterReport.macroAccuracyPct > remJson.beforeReport.macroAccuracyPct,
        `Expected remediation after (${remJson.afterReport.macroAccuracyPct}%) > before (${remJson.beforeReport.macroAccuracyPct}%)`,
      );

      // 4. Ingest real capture + bounding boxes into train split
      const ingestRes = await fetch(`${baseUrl}/api/v1/cv-dev/samples/ingest-real`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: `data:image/png;base64,${sampleBuf.toString('base64')}`,
          title: 'Live Warehouse Gate Capture',
          domain: 'warehouse_automation',
          conditionTag: 'standard',
          split: 'train',
          annotations: [
            { label: 'forklift', box_2d: [250, 120, 620, 410], depthMeters: 4.1 },
            { label: 'empty_bay', box_2d: [280, 520, 640, 860], depthMeters: 5.5 },
          ],
        }),
      });
      assert.equal(ingestRes.status, 201);
      const ingestJson = (await ingestRes.json()) as {
        sample: { sourceType: string; split: string; annotations: Array<{ label: string }> };
      };
      assert.equal(ingestJson.sample.sourceType, 'real');
      assert.equal(ingestJson.sample.split, 'train');
      assert.equal(ingestJson.sample.annotations.length, 2);

      // 5. Export COCO, YOLO, and KITTI formats
      const cocoRes = await fetch(`${baseUrl}/api/v1/cv-dev/export?format=coco`);
      assert.equal(cocoRes.status, 200);
      const cocoJson = (await cocoRes.json()) as {
        categories: unknown[];
        images: unknown[];
        annotations: Array<{ segmentation: unknown; depth_meters: unknown }>;
      };
      assert.ok(cocoJson.categories.length >= 10);
      assert.ok(cocoJson.images.length >= 15);
      assert.ok(cocoJson.annotations.length >= 40);
      assert.ok(Array.isArray(cocoJson.annotations[0].segmentation));

      const yoloRes = await fetch(`${baseUrl}/api/v1/cv-dev/export?format=yolo`);
      assert.equal(yoloRes.status, 200);
      const yoloText = await yoloRes.text();
      assert.match(yoloText, /# classes\.txt/);
      assert.match(yoloText, /\n\d+ 0\.\d{6} 0\.\d{6} 0\.\d{6} 0\.\d{6}/);

      const kittiRes = await fetch(`${baseUrl}/api/v1/cv-dev/export?format=kitti`);
      assert.equal(kittiRes.status, 200);
      const kittiText = await kittiRes.text();
      assert.match(kittiText, /forklift 0\.00/);

      // 6. Run Open Vision detection directly with custom-cv-trained-v1 offline
      const customDetectRes = await fetch(`${baseUrl}/api/v1/vision/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: `data:image/png;base64,${sampleBuf.toString('base64')}`,
          filename: 'custom-model-eval.png',
          modelId: 'custom-cv-trained-v1',
          detectEmptySpaces: true,
          estimateDimensions: true,
        }),
      });
      assert.equal(customDetectRes.status, 200);
      const customDetectJson = (await customDetectRes.json()) as {
        result: {
          modelId: string;
          engineMode: string;
          detections: Array<{ label: string }>;
        };
      };
      assert.equal(customDetectJson.result.modelId, 'custom-cv-trained-v1');
      assert.equal(customDetectJson.result.engineMode, 'local_cv_rl_fallback');
      assert.ok(customDetectJson.result.detections.length > 0);
    } finally {
      if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
    }
  });
});
