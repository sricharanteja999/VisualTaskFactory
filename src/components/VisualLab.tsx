import {
  AlertTriangle,
  Box,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Download,
  Eye,
  FileCode2,
  FlaskConical,
  HelpCircle,
  Loader2,
  Package,
  RefreshCw,
  Scan,
  Send,
  ShieldCheck,
  XCircle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import type {
  AgentRunRecord,
  BlindReviewOutput,
  CVAnalysisResult,
  DatasetVariation,
  DifficultyLevel,
  ImageResolution,
  QuestionType,
  ScenarioTheme,
  SceneGraph,
  TaskConfig,
  ValidationGateReport,
  VisualCategory,
  VisualComplexity,
  VisualTask,
  VisualTruthChain,
} from '../types/benchmark';

interface VisualLabProps {
  activeTask: VisualTask | null;
  batchTasks: VisualTask[];
  onSelectTask: (task: VisualTask) => void;
  onTasksGenerated: (tasks: VisualTask[]) => void;
  onTaskUpdated: (task: VisualTask) => void;
  onSendToArena: (task: VisualTask) => void;
}

const CATEGORY_OPTIONS: Array<{ value: VisualCategory; label: string }> = [
  { value: 'charts_graphs', label: 'Charts and graphs' },
  { value: 'tables_documents', label: 'Tables and documents' },
  { value: 'geometric_shapes', label: 'Geometric shapes' },
  { value: 'spatial_reasoning', label: 'Spatial reasoning' },
  { value: 'diagrams_flowcharts', label: 'Diagrams and flowcharts' },
];

const DIFFICULTY_OPTIONS: Array<{ value: DifficultyLevel; label: string }> = [
  { value: 'easy', label: 'Easy' },
  { value: 'medium', label: 'Medium' },
  { value: 'hard', label: 'Hard' },
  { value: 'expert', label: 'Expert' },
];

const QUESTION_TYPE_OPTIONS: Array<{ value: QuestionType; label: string }> = [
  { value: 'auto', label: 'Auto (Category Matched)' },
  { value: 'numerical_reading', label: 'Numerical reading' },
  { value: 'comparison', label: 'Visual comparison' },
  { value: 'counting', label: 'Object counting' },
  { value: 'spatial_reasoning', label: 'Spatial reasoning' },
  { value: 'diagram_flow', label: 'Diagram understanding' },
];

const VARIATION_OPTIONS: Array<{ value: DatasetVariation; label: string }> = [
  { value: 'standard', label: 'Standard clean render' },
  { value: 'dense_labels', label: 'Dense labels' },
  { value: 'noisy_grid', label: 'Noisy calibration grid' },
  { value: 'rotated_occluded', label: 'Rotated / Occluded' },
];

const SCENARIO_OPTIONS: Array<{ value: ScenarioTheme; label: string }> = [
  { value: 'tourism', label: 'Tourism & Countries' },
  { value: 'finance', label: 'Finance & Markets' },
  { value: 'warehouse', label: 'Retail & Warehouse' },
  { value: 'blueprint', label: 'Architectural Blueprint' },
  { value: 'math_clevr', label: 'Mathematics & CLEVR' },
  { value: 'telemetry', label: 'System Telemetry' },
];

const RESOLUTION_OPTIONS: ImageResolution[] = ['800x600', '1024x768', '1280x960'];

interface PackageFilePreview {
  path: string;
  kind: 'text' | 'binary';
  description: string;
  sizeBytes: number;
  contentText?: string;
}

export function VisualLab({
  activeTask,
  batchTasks,
  onSelectTask,
  onTasksGenerated,
  onTaskUpdated,
  onSendToArena,
}: VisualLabProps) {
  const [config, setConfig] = useState<TaskConfig>({
    category: 'charts_graphs',
    scenario: 'tourism',
    difficulty: 'hard',
    count: 1,
    questionType: 'auto',
    complexity: 'medium',
    variation: 'standard',
    resolution: '1024x768',
  });

  const [generating, setGenerating] = useState(false);
  const [regeneratingImg, setRegeneratingImg] = useState(false);
  const [regeneratingQ, setRegeneratingQ] = useState(false);
  const [reproducing, setReproducing] = useState(false);
  const [reproduceResult, setReproduceResult] = useState<{
    taskId: string;
    reproducible: boolean;
    originalHash: string;
    reproducedHash: string;
  } | null>(null);
  const [rightTab, setRightTab] = useState<'audit' | 'cv' | 'package'>('audit');
  const [packageLoading, setPackageLoading] = useState(false);
  const [packageData, setPackageData] = useState<{
    taskId: string;
    packageName: string;
    files: PackageFilePreview[];
  } | null>(null);
  const [selectedPkgPath, setSelectedPkgPath] = useState<string>('task.yaml');
  const [questionOffset, setQuestionOffset] = useState(1);
  const [zoom, setZoom] = useState(100);
  const [inspectCoords, setInspectCoords] = useState<{ x: number; y: number } | null>(null);
  const [crosshairEnabled, setCrosshairEnabled] = useState(true);
  const [showCvOverlay, setShowCvOverlay] = useState(false);
  const [highlightedRegionId, setHighlightedRegionId] = useState<string | null>(null);
  const [selectedTruthStage, setSelectedTruthStage] = useState<number>(9);
  const [showJson, setShowJson] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imgBust, setImgBust] = useState(0);

  // CV, Scene Graph, Validation Gate & Blind VLM Audit state
  const [forgeLoading, setForgeLoading] = useState(false);
  const [cvAnalysis, setCvAnalysis] = useState<CVAnalysisResult | null>(null);
  const [sceneGraph, setSceneGraph] = useState<SceneGraph | null>(null);
  const [gateReport, setGateReport] = useState<ValidationGateReport | null>(null);
  const [truthChain, setTruthChain] = useState<VisualTruthChain | null>(null);
  const [blindReviewResult, setBlindReviewResult] = useState<BlindReviewOutput | null>(null);
  const [blindReviewRunning, setBlindReviewRunning] = useState(false);

  const loadForgeForTask = useCallback(async (taskId: string) => {
    setForgeLoading(true);
    try {
      const res = await fetch(`/api/v1/tasks/${encodeURIComponent(taskId)}/forge`);
      if (!res.ok) return;
      const data = await res.json();
      setCvAnalysis(data.cvAnalysis ?? null);
      setSceneGraph(data.sceneGraph ?? null);
      setGateReport(data.gateReport ?? null);
      setTruthChain(data.truthChain ?? null);
      const runs = (data.agentRuns ?? []) as AgentRunRecord[];
      const latestBlind = runs.find((r) => r.promptId === 'blind_vision_reviewer_v1');
      setBlindReviewResult(
        latestBlind ? (latestBlind.outputJson as unknown as BlindReviewOutput) : null,
      );
    } catch {
      // Non-fatal fallback
    } finally {
      setForgeLoading(false);
    }
  }, []);

  useEffect(() => {
    setHighlightedRegionId(null);
    if (activeTask) {
      loadForgeForTask(activeTask.id);
    } else {
      setCvAnalysis(null);
      setSceneGraph(null);
      setGateReport(null);
      setTruthChain(null);
      setBlindReviewResult(null);
    }
  }, [activeTask, loadForgeForTask]);

  useEffect(() => {
    if (rightTab === 'package' && activeTask) {
      let cancelled = false;
      setPackageLoading(true);
      fetch(`/api/tasks/${encodeURIComponent(activeTask.id)}/package`)
        .then((r) => r.json())
        .then((data) => {
          if (cancelled || !data.files) return;
          setPackageData({
            taskId: activeTask.id,
            packageName: data.packageName,
            files: data.files,
          });
          setSelectedPkgPath((prev) =>
            data.files.some((f: PackageFilePreview) => f.path === prev) ? prev : 'task.yaml',
          );
        })
        .catch(() => {
          if (!cancelled) setPackageData(null);
        })
        .finally(() => {
          if (!cancelled) setPackageLoading(false);
        });
      return () => {
        cancelled = true;
      };
    }
  }, [activeTask, rightTab]);

  const handleGenerate = async () => {
    setGenerating(true);
    setError(null);
    setReproduceResult(null);
    try {
      const res = await fetch('/api/tasks/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to generate synthetic task');
      onTasksGenerated(data.tasks);
      setImgBust((b) => b + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Generation error');
    } finally {
      setGenerating(false);
    }
  };

  const handleRegenerateImage = async () => {
    if (!activeTask) return;
    setRegeneratingImg(true);
    setError(null);
    setReproduceResult(null);
    try {
      const res = await fetch(`/api/tasks/${encodeURIComponent(activeTask.id)}/regenerate-image`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to regenerate image');
      onTaskUpdated(data.task);
      setImgBust((b) => b + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Regeneration error');
    } finally {
      setRegeneratingImg(false);
    }
  };

  const handleRegenerateQuestion = async () => {
    if (!activeTask) return;
    setRegeneratingQ(true);
    setError(null);
    setReproduceResult(null);
    const nextOffset = questionOffset + 1;
    setQuestionOffset(nextOffset);
    try {
      const res = await fetch(
        `/api/tasks/${encodeURIComponent(activeTask.id)}/regenerate-question`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ offset: nextOffset }),
        },
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to generate new question');
      onTaskUpdated(data.task);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Question generation error');
    } finally {
      setRegeneratingQ(false);
    }
  };

  const handleVerifyReproducibility = async () => {
    if (!activeTask) return;
    setReproducing(true);
    setError(null);
    try {
      const res = await fetch(`/api/tasks/${encodeURIComponent(activeTask.id)}/reproduce`, {
        method: 'POST',
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Reproducibility check failed');
      setReproduceResult({
        taskId: activeTask.id,
        reproducible: Boolean(data.reproducible),
        originalHash: String(data.originalHash || ''),
        reproducedHash: String(data.reproducedHash || ''),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Reproducibility error');
    } finally {
      setReproducing(false);
    }
  };

  const handleRunBlindReviewer = async () => {
    if (!activeTask) return;
    setBlindReviewRunning(true);
    setError(null);
    try {
      const res = await fetch('/api/v1/ai/review', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId: activeTask.id, fallbackToLocalPolicy: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Blind Vision Reviewer failed');
      setBlindReviewResult(data.review as BlindReviewOutput);
      if (data.gateReport) setGateReport(data.gateReport);
      if (data.truthChain) setTruthChain(data.truthChain);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Blind Reviewer failed');
    } finally {
      setBlindReviewRunning(false);
    }
  };

  const batchIndex = activeTask
    ? batchTasks.findIndex((t) => t.id === activeTask.id)
    : -1;

  const integrityChecks = activeTask
    ? [
        { label: 'Source Data Validated', ok: activeTask.integrity?.sourceDataValidated },
        { label: 'Question Validated', ok: activeTask.integrity?.questionValidated },
        { label: 'Rendering Validated', ok: activeTask.integrity?.renderingValidated },
        { label: 'Ground Truth Validated', ok: activeTask.integrity?.groundTruthValidated },
        {
          label: 'Visual Grounding (Q + A in Image)',
          ok: activeTask.integrity?.visualGroundingValidated ?? true,
        },
        { label: 'Task Integrity Verified', ok: activeTask.integrity?.taskIntegrityVerified },
      ]
    : [];

  const activePkgFile =
    packageData && activeTask && packageData.taskId === activeTask.id
      ? packageData.files.find((f) => f.path === selectedPkgPath) ?? packageData.files[0]
      : null;

  return (
    <section id="visual-lab" className="border-b border-white/[0.08] bg-[#08090D]/72 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-medium text-[#22D3EE]">
              01. Visual Lab
            </p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Synthetic Visual Task Generator
            </h2>
          </div>
          <p className="max-w-lg text-sm text-[#9298A5]">
            Build deterministic tasks from structured data, check visual grounding, and export
            independent solver packages.
          </p>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-6 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        {/* 3-Panel Laboratory Workspace */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* LEFT PANEL: Task Configuration */}
          <aside className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-3">
            <div className="flex items-center justify-between border-b border-white/[0.08] pb-4">
              <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                Task Configuration
              </h3>
              <FlaskConical className="h-4 w-4 text-[#8B5CF6]" />
            </div>

            <div className="mt-5 space-y-4">
              <div>
                <label
                  htmlFor="lab-category"
                  className="block text-xs font-medium text-[#9298A5]"
                >
                  Visual Category
                </label>
                <select
                  id="lab-category"
                  value={config.category}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, category: e.target.value as VisualCategory }))
                  }
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {CATEGORY_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="lab-scenario"
                  className="block text-xs font-medium text-[#9298A5]"
                >
                  Domain Scenario
                </label>
                <select
                  id="lab-scenario"
                  value={config.scenario ?? 'tourism'}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, scenario: e.target.value as ScenarioTheme }))
                  }
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {SCENARIO_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <span className="block text-xs font-medium text-[#9298A5]">
                  Difficulty Level
                </span>
                <div className="mt-1.5 grid grid-cols-4 gap-1 rounded-lg bg-[#08090D] p-1 border border-white/10">
                  {DIFFICULTY_OPTIONS.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, difficulty: opt.value }))}
                      className={`rounded-md py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                        config.difficulty === opt.value
                          ? 'bg-[#8B5CF6] text-white'
                          : 'text-[#9298A5] hover:text-[#F5F7FA]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="lab-count"
                    className="block text-xs font-medium text-[#9298A5]"
                  >
                    Images (Batch)
                  </label>
                  <input
                    id="lab-count"
                    type="number"
                    min={1}
                    max={6}
                    value={config.count ?? 1}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        count: Math.min(6, Math.max(1, Number(e.target.value) || 1)),
                      }))
                    }
                    className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 font-mono text-sm text-[#F5F7FA] tabular-nums focus:border-[#8B5CF6] focus:outline-none"
                  />
                </div>

                <div>
                  <label
                    htmlFor="lab-resolution"
                    className="block text-xs font-medium text-[#9298A5]"
                  >
                    Resolution
                  </label>
                  <select
                    id="lab-resolution"
                    value={config.resolution}
                    onChange={(e) =>
                      setConfig((c) => ({
                        ...c,
                        resolution: e.target.value as ImageResolution,
                      }))
                    }
                    className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-2.5 py-2 font-mono text-xs text-[#F5F7FA] tabular-nums focus:border-[#8B5CF6] focus:outline-none"
                  >
                    {RESOLUTION_OPTIONS.map((res) => (
                      <option key={res} value={res}>
                        {res}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label
                  htmlFor="lab-qtype"
                  className="block text-xs font-medium text-[#9298A5]"
                >
                  Question Type
                </label>
                <select
                  id="lab-qtype"
                  value={config.questionType}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      questionType: e.target.value as QuestionType,
                    }))
                  }
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {QUESTION_TYPE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <span className="block text-xs font-medium text-[#9298A5]">
                  Visual Complexity
                </span>
                <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-[#08090D] p-1 border border-white/10">
                  {(['low', 'medium', 'high'] as VisualComplexity[]).map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      onClick={() => setConfig((c) => ({ ...c, complexity: lvl }))}
                      className={`rounded-md py-1.5 text-xs font-medium capitalize transition-colors cursor-pointer ${
                        config.complexity === lvl
                          ? 'bg-[#6366F1] text-white'
                          : 'text-[#9298A5] hover:text-[#F5F7FA]'
                      }`}
                    >
                      {lvl}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label
                  htmlFor="lab-variation"
                  className="block text-xs font-medium text-[#9298A5]"
                >
                  Dataset Variation
                </label>
                <select
                  id="lab-variation"
                  value={config.variation}
                  onChange={(e) =>
                    setConfig((c) => ({
                      ...c,
                      variation: e.target.value as DatasetVariation,
                    }))
                  }
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {VARIATION_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <button
                type="button"
                disabled={generating}
                onClick={handleGenerate}
                className="mt-2 flex w-full items-center justify-center gap-2 rounded-lg bg-[#8B5CF6] px-4 py-3 text-sm font-semibold text-white transition-all duration-150 hover:bg-[#7C3AED] disabled:opacity-60 whitespace-nowrap cursor-pointer"
              >
                {generating ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Compiling Task...</span>
                  </>
                ) : (
                  <span>
                    {(config.count ?? 1) > 1
                      ? `Generate ${config.count} Tasks`
                      : 'Generate Task'}
                  </span>
                )}
              </button>
            </div>
          </aside>

          {/* CENTER PANEL: Visual Canvas */}
          <div className="flex flex-col rounded-xl border border-white/[0.1] bg-[#11131A] lg:col-span-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-3.5">
              <div className="min-w-0">
                <p className="truncate font-mono text-xs text-[#22D3EE] tabular-nums">
                  {activeTask
                    ? `${activeTask.displayId} · ${activeTask.width}×${activeTask.height} · Seed #${activeTask.seed}`
                    : 'No active task selected'}
                </p>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  title="Zoom out"
                  onClick={() => setZoom((z) => Math.max(60, z - 20))}
                  className="rounded-md border border-white/10 p-1.5 text-[#9298A5] hover:bg-white/5 hover:text-[#F5F7FA] cursor-pointer"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-11 text-center font-mono text-xs text-[#F5F7FA] tabular-nums">
                  {zoom}%
                </span>
                <button
                  type="button"
                  title="Zoom in"
                  onClick={() => setZoom((z) => Math.min(180, z + 20))}
                  className="rounded-md border border-white/10 p-1.5 text-[#9298A5] hover:bg-white/5 hover:text-[#F5F7FA] cursor-pointer"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Toggle crosshair probe"
                  onClick={() => setCrosshairEnabled((v) => !v)}
                  className={`ml-1 rounded-md border p-1.5 transition-colors cursor-pointer ${
                    crosshairEnabled
                      ? 'border-[#22D3EE]/50 bg-[#22D3EE]/10 text-[#22D3EE]'
                      : 'border-white/10 text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  <Crosshair className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Toggle CV Evidence & OCR Overlay"
                  onClick={() => setShowCvOverlay((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                    showCvOverlay
                      ? 'border-[#8B5CF6]/60 bg-[#8B5CF6]/20 text-[#F5F7FA]'
                      : 'border-white/10 text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  <Scan className="h-3.5 w-3.5 text-[#22D3EE]" />
                  <span>CV Overlay</span>
                </button>
              </div>
            </div>

            <div className="relative flex-1 overflow-auto bg-[#08090D] p-4 min-h-[360px] flex items-center justify-center">
              {activeTask ? (
                <div
                  className={`relative overflow-hidden rounded-lg border border-white/10 transition-transform duration-150 ${
                    crosshairEnabled ? 'cursor-crosshair' : ''
                  }`}
                  style={{ width: `${zoom}%`, maxWidth: '100%' }}
                  onMouseMove={(e) => {
                    if (!crosshairEnabled || !activeTask) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    const x = Math.round(((e.clientX - rect.left) / rect.width) * activeTask.width);
                    const y = Math.round(((e.clientY - rect.top) / rect.height) * activeTask.height);
                    setInspectCoords({ x, y });
                  }}
                  onMouseLeave={() => setInspectCoords(null)}
                >
                  <img
                    src={`${activeTask.imageUrl}?v=${imgBust}`}
                    alt={activeTask.title}
                    referrerPolicy="no-referrer"
                    className="block w-full h-auto"
                  />

                  {showCvOverlay && cvAnalysis && (
                    <div className="pointer-events-none absolute inset-0">
                      {cvAnalysis.detectedRegions.slice(0, 24).map((reg) => {
                        const isHi = highlightedRegionId === reg.id;
                        return (
                          <div
                            key={reg.id}
                            title={`${reg.label} (${reg.source})`}
                            style={{
                              left: `${reg.bbox.x * 100}%`,
                              top: `${reg.bbox.y * 100}%`,
                              width: `${reg.bbox.width * 100}%`,
                              height: `${reg.bbox.height * 100}%`,
                            }}
                            className={`absolute border transition-colors ${
                              isHi
                                ? 'border-amber-300 bg-amber-300/20'
                                : reg.source === 'cv_pixel'
                                  ? 'border-[#22D3EE]/70 bg-[#22D3EE]/5'
                                  : 'border-[#8B5CF6]/65 bg-[#8B5CF6]/5'
                            }`}
                          >
                            {isHi && (
                              <span className="absolute -top-4 left-0 whitespace-nowrap rounded bg-[#08090D]/90 px-1 py-0.5 font-mono text-[9px] text-amber-300">
                                {reg.label}
                              </span>
                            )}
                          </div>
                        );
                      })}
                      {cvAnalysis.ocrTokens.slice(0, 28).map((tok, idx) => (
                        <div
                          key={`${tok.text}-${idx}`}
                          style={{
                            left: `${tok.bbox.x * 100}%`,
                            top: `${tok.bbox.y * 100}%`,
                            width: `${Math.max(0.02, tok.bbox.width) * 100}%`,
                            height: `${Math.max(0.02, tok.bbox.height) * 100}%`,
                          }}
                          className="absolute border border-emerald-400/60 bg-emerald-400/5"
                        />
                      ))}
                    </div>
                  )}

                  {crosshairEnabled && inspectCoords && (
                    <div className="pointer-events-none absolute top-2.5 right-2.5 rounded bg-[#08090D]/90 px-2 py-1 font-mono text-[11px] text-[#22D3EE] border border-white/10 tabular-nums">
                      x: {inspectCoords.x}px, y: {inspectCoords.y}px
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-center text-sm text-[#9298A5]">
                  Select a configuration and click Generate Task.
                </div>
              )}
            </div>

            {batchTasks.length > 1 && activeTask && (
              <div className="flex items-center justify-between border-t border-white/[0.08] bg-[#0D1018] px-5 py-2.5 text-xs">
                <span className="text-[#9298A5] tabular-nums">
                  Batch item {batchIndex >= 0 ? batchIndex + 1 : 1} of {batchTasks.length}
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={batchIndex <= 0}
                    onClick={() => onSelectTask(batchTasks[Math.max(0, batchIndex - 1)])}
                    className="rounded border border-white/10 p-1 text-[#F5F7FA] disabled:opacity-40 cursor-pointer"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={batchIndex < 0 || batchIndex >= batchTasks.length - 1}
                    onClick={() =>
                      onSelectTask(batchTasks[Math.min(batchTasks.length - 1, batchIndex + 1)])
                    }
                    className="rounded border border-white/10 p-1 text-[#F5F7FA] disabled:opacity-40 cursor-pointer"
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] px-5 py-3.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={!activeTask || regeneratingImg}
                  onClick={handleRegenerateImage}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-white/25 disabled:opacity-50 whitespace-nowrap cursor-pointer"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${regeneratingImg ? 'animate-spin' : ''}`} />
                  <span>Regenerate Image</span>
                </button>
                <button
                  type="button"
                  disabled={!activeTask || regeneratingQ}
                  onClick={handleRegenerateQuestion}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-white/25 disabled:opacity-50 whitespace-nowrap cursor-pointer"
                >
                  <HelpCircle className="h-3.5 w-3.5 text-[#22D3EE]" />
                  <span>Generate Question</span>
                </button>
              </div>

              {activeTask && (
                <button
                  type="button"
                  onClick={() => onSendToArena(activeTask)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#22D3EE]/15 border border-[#22D3EE]/40 px-3.5 py-2 text-xs font-semibold text-[#22D3EE] hover:bg-[#22D3EE]/25 whitespace-nowrap cursor-pointer"
                >
                  <Send className="h-3.5 w-3.5" />
                  <span>Test in Eval Arena</span>
                </button>
              )}
            </div>
          </div>

          {/* RIGHT PANEL: Truth Chain, CV & Scene Graph, Task Package */}
          <aside className="flex flex-col rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
              <div className="flex flex-wrap items-center gap-1 rounded-lg border border-white/10 bg-[#08090D] p-1">
                <button
                  type="button"
                  onClick={() => setRightTab('audit')}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                    rightTab === 'audit'
                      ? 'bg-[#8B5CF6] text-white'
                      : 'text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  Truth &amp; Gate
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab('cv')}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                    rightTab === 'cv'
                      ? 'bg-[#22D3EE]/20 text-[#22D3EE]'
                      : 'text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  <Eye className="h-3 w-3" />
                  <span>CV &amp; Scene</span>
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab('package')}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                    rightTab === 'package'
                      ? 'bg-[#22D3EE]/20 text-[#22D3EE]'
                      : 'text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  <Package className="h-3 w-3" />
                  <span>Package</span>
                </button>
              </div>

              {gateReport ? (
                <span
                  className={`inline-flex items-center gap-1 text-[11px] font-mono font-semibold ${
                    gateReport.verdict === 'PASS'
                      ? 'text-emerald-400'
                      : gateReport.verdict === 'REVIEW'
                        ? 'text-amber-300'
                        : 'text-rose-400'
                  }`}
                >
                  {gateReport.verdict === 'PASS' ? (
                    <CheckCircle2 className="h-3.5 w-3.5" />
                  ) : (
                    <AlertTriangle className="h-3.5 w-3.5" />
                  )}
                  <span>Gate: {gateReport.verdict}</span>
                </span>
              ) : activeTask?.integrity?.taskIntegrityVerified ? (
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-400">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span>Verified</span>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-rose-400">
                  <XCircle className="h-3.5 w-3.5" />
                  <span>Unverified</span>
                </span>
              )}
            </div>

            {activeTask ? (
              rightTab === 'audit' ? (
                <div className="mt-4 flex flex-1 flex-col space-y-4">
                  <div>
                    <p className="text-xs text-[#9298A5]">Generated Visual Question</p>
                    <p className="mt-1.5 text-sm font-medium leading-relaxed text-[#F5F7FA]">
                      {activeTask.question}
                    </p>
                  </div>

                  <div className="rounded-lg border border-[#22D3EE]/25 bg-[#08090D] p-3.5">
                    <p className="text-xs text-[#9298A5]">Independently Verified Answer</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
                      {activeTask.groundTruth.answer}
                    </p>
                    {activeTask.groundTruth.acceptedAliases.length > 0 && (
                      <p className="mt-1 text-xs text-[#9298A5]">
                        Accepted equivalents: {activeTask.groundTruth.acceptedAliases.join(', ')}
                      </p>
                    )}
                  </div>

                  {/* Interactive 9-Stage Visual Truth Chain */}
                  {truthChain && (
                    <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-[#F5F7FA]">
                          9-Stage Visual Truth Chain
                        </span>
                        <span className="font-mono text-[11px] text-[#22D3EE] tabular-nums">
                          {truthChain.steps.filter((s) => s.status === 'verified').length}/9 verified
                        </span>
                      </div>
                      <div className="mt-2.5 grid grid-cols-9 gap-1">
                        {truthChain.steps.map((step) => (
                          <button
                            key={step.stage}
                            type="button"
                            onClick={() => setSelectedTruthStage(step.stage)}
                            title={`${step.stage}. ${step.name}`}
                            className={`rounded py-1 font-mono text-[11px] font-semibold transition-colors cursor-pointer ${
                              selectedTruthStage === step.stage
                                ? 'ring-1 ring-[#22D3EE] bg-[#22D3EE]/20 text-[#22D3EE]'
                                : step.status === 'verified'
                                  ? 'bg-emerald-500/15 text-emerald-300'
                                  : step.status === 'warning'
                                    ? 'bg-amber-500/15 text-amber-300'
                                    : 'bg-rose-500/15 text-rose-300'
                            }`}
                          >
                            {step.stage}
                          </button>
                        ))}
                      </div>
                      {(() => {
                        const activeStep =
                          truthChain.steps.find((s) => s.stage === selectedTruthStage) ??
                          truthChain.steps[0];
                        return activeStep ? (
                          <div className="mt-2.5 rounded border border-white/[0.06] bg-[#11131A] p-2.5 text-[11px]">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-[#F5F7FA]">
                                {activeStep.stage}. {activeStep.name}
                              </span>
                              <span className="font-mono text-[#9298A5]">
                                {activeStep.artifactRef}
                              </span>
                            </div>
                            <p className="mt-1 text-[#9298A5] leading-relaxed">
                              {activeStep.summary}
                            </p>
                          </div>
                        ) : null;
                      })()}
                    </div>
                  )}

                  {/* 4-Pillar Final Gate Summary */}
                  {activeTask.integrity?.validationPillars && (
                    <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                      {(
                        [
                          ['Data Schema', activeTask.integrity.validationPillars.dataCorrectness],
                          ['Visual Match', activeTask.integrity.validationPillars.visualCorrectness],
                          ['Question Clarity', activeTask.integrity.validationPillars.questionClarity],
                          ['Eval Parity', activeTask.integrity.validationPillars.evaluationValidity],
                        ] as const
                      ).map(([label, item]) => (
                        <div
                          key={label}
                          title={item.detail}
                          className="flex items-center justify-between rounded border border-white/[0.06] bg-[#08090D] px-2.5 py-1.5"
                        >
                          <span className="text-[#9298A5]">{label}</span>
                          <span
                            className={`font-mono font-semibold ${
                              item.passed ? 'text-emerald-400' : 'text-rose-400'
                            }`}
                          >
                            {item.passed ? 'PASS' : 'FAIL'}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* 9-Check Gate or 6-Stage Integrity */}
                  <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-[#F5F7FA]">
                        {gateReport
                          ? `9-Check Validation Gate (${gateReport.scorePct}%)`
                          : '6-Stage Integrity & Grounding Audit'}
                      </span>
                      <span className="font-mono text-[11px] text-[#9298A5]">
                        v{activeTask.integrity?.generatorVersion ?? '2.2.0'}
                      </span>
                    </div>
                    <ul className="mt-2.5 grid grid-cols-1 gap-1.5 text-xs">
                      {gateReport
                        ? gateReport.checks.map((chk) => (
                            <li
                              key={chk.id}
                              title={chk.detail}
                              className="flex items-center justify-between gap-2"
                            >
                              <span className="truncate text-[#9298A5]">
                                {chk.name}
                                {chk.mandatory ? '' : ' (opt)'}
                              </span>
                              <span
                                className={`inline-flex items-center gap-1 font-mono text-[11px] shrink-0 ${
                                  chk.status === 'PASS'
                                    ? 'text-emerald-400'
                                    : chk.status === 'REVIEW'
                                      ? 'text-amber-300'
                                      : 'text-rose-400'
                                }`}
                              >
                                {chk.status}
                              </span>
                            </li>
                          ))
                        : integrityChecks.map((chk) => (
                            <li key={chk.label} className="flex items-center justify-between">
                              <span className="text-[#9298A5]">{chk.label}</span>
                              <span
                                className={`inline-flex items-center gap-1 font-mono text-[11px] ${
                                  chk.ok ? 'text-emerald-400' : 'text-rose-400'
                                }`}
                              >
                                {chk.ok ? 'PASS' : 'FAIL'}
                              </span>
                            </li>
                          ))}
                    </ul>

                    <div className="mt-3 border-t border-white/[0.06] pt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#9298A5]">
                      <button
                        type="button"
                        disabled={blindReviewRunning}
                        onClick={handleRunBlindReviewer}
                        className="inline-flex items-center gap-1 text-[#A78BFA] hover:underline cursor-pointer disabled:opacity-50"
                      >
                        <Eye className="h-3.5 w-3.5" />
                        <span>{blindReviewRunning ? 'Auditing...' : 'Blind VLM Audit'}</span>
                      </button>
                      <button
                        type="button"
                        disabled={reproducing}
                        onClick={handleVerifyReproducibility}
                        className="inline-flex items-center gap-1 text-[#22D3EE] hover:underline shrink-0 cursor-pointer disabled:opacity-50"
                      >
                        <ShieldCheck className="h-3.5 w-3.5" />
                        <span>{reproducing ? 'Checking...' : 'Verify Reproducibility'}</span>
                      </button>
                    </div>

                    {blindReviewResult && (
                      <div className="mt-2 rounded border border-white/[0.08] bg-[#11131A] p-2.5 text-[11px] space-y-1">
                        <div className="flex items-center justify-between font-mono">
                          <span className="text-[#9298A5]">
                            {blindReviewResult.fallbackTriggered
                              ? `Blind RL Fallback (${blindReviewResult.fallbackReason ?? 'OFFLINE'}):`
                              : 'Blind VLM Answer:'}
                          </span>
                          <span
                            className={`font-bold ${
                              blindReviewResult.verdict === 'PASS'
                                ? 'text-emerald-400'
                                : blindReviewResult.verdict === 'REVIEW'
                                  ? 'text-amber-300'
                                  : 'text-rose-400'
                            }`}
                          >
                            {blindReviewResult.blindPredictedAnswer} ({blindReviewResult.verdict})
                          </span>
                        </div>
                        <p className="text-[#9298A5] leading-relaxed">
                          {blindReviewResult.reasoning}
                        </p>
                      </div>
                    )}

                    {reproduceResult && reproduceResult.taskId === activeTask.id && (
                      <div
                        className={`mt-2 rounded border px-2.5 py-1.5 text-[11px] font-mono ${
                          reproduceResult.reproducible
                            ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                            : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
                        }`}
                      >
                        {reproduceResult.reproducible
                          ? `Reproducible: Seed #${activeTask.seed} matched SHA-256 (${reproduceResult.reproducedHash.slice(0, 12)}…) & Ground Truth`
                          : 'Hash mismatch on deterministic re-render'}
                      </div>
                    )}
                  </div>

                  <div className="mt-auto border-t border-white/[0.08] pt-3">
                    <button
                      type="button"
                      onClick={() => setShowJson((v) => !v)}
                      className="text-xs font-medium text-[#8B5CF6] hover:text-[#A78BFA] cursor-pointer"
                    >
                      {showJson
                        ? 'Hide Underlying Structured Data'
                        : 'Inspect Underlying Structured Data (JSON)'}
                    </button>
                    {showJson && (
                      <pre className="mt-2.5 max-h-40 overflow-auto rounded-lg border border-white/10 bg-[#08090D] p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                        {JSON.stringify(activeTask.structuredData, null, 2)}
                      </pre>
                    )}
                  </div>
                </div>
              ) : rightTab === 'cv' ? (
                <div className="mt-4 flex flex-1 flex-col space-y-3.5">
                  {forgeLoading && !cvAnalysis ? (
                    <div className="flex items-center gap-2 py-8 text-xs text-[#9298A5]">
                      <Loader2 className="h-4 w-4 animate-spin text-[#22D3EE]" />
                      <span>Running Pixel CV &amp; Scene Graph Extraction...</span>
                    </div>
                  ) : cvAnalysis ? (
                    <>
                      <div className="grid grid-cols-3 gap-2">
                        <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-2.5">
                          <p className="text-[10px] text-[#9298A5]">CV Score</p>
                          <p className="mt-0.5 font-mono text-base font-bold text-[#22D3EE] tabular-nums">
                            {cvAnalysis.quality.qualityScore}/100
                          </p>
                        </div>
                        <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-2.5">
                          <p className="text-[10px] text-[#9298A5]">RMS Contrast</p>
                          <p className="mt-0.5 font-mono text-base font-bold text-[#F5F7FA] tabular-nums">
                            {cvAnalysis.quality.rmsContrast}
                          </p>
                        </div>
                        <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-2.5">
                          <p className="text-[10px] text-[#9298A5]">Blur Variance</p>
                          <p className="mt-0.5 font-mono text-base font-bold text-[#F5F7FA] tabular-nums">
                            {cvAnalysis.quality.blurVariance}
                          </p>
                        </div>
                      </div>

                      <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3 text-[11px] font-mono space-y-1">
                        <div className="flex justify-between">
                          <span className="text-[#9298A5]">dhash (64-bit)</span>
                          <span className="text-[#F5F7FA]">{cvAnalysis.quality.dhash}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[#9298A5]">Regions · OCR Tokens</span>
                          <span className="text-[#22D3EE] tabular-nums">
                            {cvAnalysis.detectedRegions.length} · {cvAnalysis.ocrTokens.length}
                          </span>
                        </div>
                      </div>

                      <div>
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-medium text-[#F5F7FA]">
                            Detected CV Evidence Regions
                          </span>
                          <button
                            type="button"
                            onClick={() => setShowCvOverlay(true)}
                            className="font-mono text-[11px] text-[#22D3EE] hover:underline cursor-pointer"
                          >
                            Highlight on Canvas
                          </button>
                        </div>
                        <div className="mt-2 max-h-40 overflow-auto space-y-1 pr-1">
                          {cvAnalysis.detectedRegions.slice(0, 12).map((reg) => (
                            <button
                              key={reg.id}
                              type="button"
                              onMouseEnter={() => {
                                setShowCvOverlay(true);
                                setHighlightedRegionId(reg.id);
                              }}
                              onMouseLeave={() => setHighlightedRegionId(null)}
                              onClick={() => {
                                setShowCvOverlay(true);
                                setHighlightedRegionId(reg.id);
                              }}
                              className="flex w-full items-center justify-between rounded border border-white/[0.06] bg-[#08090D] px-2.5 py-1.5 text-left text-[11px] hover:border-[#22D3EE]/50 cursor-pointer"
                            >
                              <span className="truncate text-[#F5F7FA]">{reg.label}</span>
                              <span className="font-mono text-[10px] text-[#9298A5] shrink-0 tabular-nums">
                                ({reg.bbox.x.toFixed(2)}, {reg.bbox.y.toFixed(2)})
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>

                      {sceneGraph && (
                        <div className="rounded-lg border border-white/[0.08] bg-[#08090D] p-3">
                          <div className="flex items-center justify-between">
                            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F5F7FA]">
                              <Box className="h-3.5 w-3.5 text-[#8B5CF6]" />
                              <span>Scene Graph ({sceneGraph.nodes.length} nodes · {sceneGraph.edges.length} edges)</span>
                            </span>
                          </div>
                          <p className="mt-1 text-[11px] text-[#9298A5]">{sceneGraph.summary}</p>
                          <div className="mt-2 max-h-28 overflow-auto space-y-1 font-mono text-[10px]">
                            {sceneGraph.nodes.slice(0, 8).map((n) => (
                              <div
                                key={n.id}
                                className="flex items-center justify-between text-slate-300"
                              >
                                <span className="truncate">{n.id}: {n.label}</span>
                                <span className="text-[#9298A5] shrink-0">{n.type}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  ) : null}
                </div>
              ) : (
                <div className="mt-4 flex flex-1 flex-col space-y-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <p className="text-xs font-medium text-[#F5F7FA]">
                        Track 2 Reproducible Task Package
                      </p>
                      <p className="font-mono text-[11px] text-[#9298A5]">
                        {activeTask.displayId.toLowerCase()}-task-package.zip
                      </p>
                    </div>
                    <a
                      href={`/api/tasks/${encodeURIComponent(activeTask.id)}/package.zip`}
                      download={`${activeTask.displayId.toLowerCase()}-task-package.zip`}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[#8B5CF6] px-3 py-2 text-xs font-semibold text-white hover:bg-[#7C3AED] whitespace-nowrap"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span>Download .zip</span>
                    </a>
                  </div>

                  {packageLoading ? (
                    <div className="flex items-center gap-2 py-8 text-xs text-[#9298A5]">
                      <Loader2 className="h-4 w-4 animate-spin text-[#22D3EE]" />
                      <span>Assembling package artifacts...</span>
                    </div>
                  ) : packageData && packageData.taskId === activeTask.id ? (
                    <>
                      <div className="grid grid-cols-2 gap-1.5 max-h-44 overflow-auto pr-1">
                        {packageData.files.map((f) => (
                          <button
                            key={f.path}
                            type="button"
                            onClick={() => setSelectedPkgPath(f.path)}
                            className={`flex items-center justify-between gap-1.5 rounded-md border px-2.5 py-1.5 text-left font-mono text-[11px] transition-colors cursor-pointer ${
                              selectedPkgPath === f.path
                                ? 'border-[#22D3EE]/50 bg-[#22D3EE]/10 text-[#22D3EE]'
                                : 'border-white/10 bg-[#08090D] text-[#9298A5] hover:text-[#F5F7FA]'
                            }`}
                          >
                            <span className="inline-flex items-center gap-1 truncate">
                              <FileCode2 className="h-3 w-3 shrink-0" />
                              <span className="truncate">{f.path}</span>
                            </span>
                            <span className="text-[10px] opacity-70 tabular-nums shrink-0">
                              {(f.sizeBytes / 1024).toFixed(1)}k
                            </span>
                          </button>
                        ))}
                      </div>

                      {activePkgFile && (
                        <div className="flex flex-1 flex-col rounded-lg border border-white/10 bg-[#08090D] p-3">
                          <div className="flex items-center justify-between border-b border-white/[0.06] pb-2 text-[11px]">
                            <span className="font-mono font-semibold text-[#F5F7FA]">
                              {activePkgFile.path}
                            </span>
                            <span className="text-[#9298A5] truncate ml-2">
                              {activePkgFile.description}
                            </span>
                          </div>
                          {activePkgFile.kind === 'text' ? (
                            <pre className="mt-2 max-h-60 flex-1 overflow-auto font-mono text-[11px] leading-relaxed text-slate-300">
                              {activePkgFile.contentText}
                            </pre>
                          ) : (
                            <div className="mt-3 flex flex-col items-center gap-2">
                              <img
                                src={`${activeTask.imageUrl}?v=${imgBust}`}
                                alt={activePkgFile.path}
                                referrerPolicy="no-referrer"
                                className="max-h-52 rounded border border-white/10 object-contain"
                              />
                              <span className="font-mono text-[11px] text-[#9298A5]">
                                Binary PNG · {activeTask.width}×{activeTask.height} ·{' '}
                                {activePkgFile.sizeBytes.toLocaleString()} bytes
                              </span>
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="py-6 text-xs text-[#9298A5]">
                      Unable to preview package artifacts.
                    </div>
                  )}
                </div>
              )
            ) : (
              <div className="mt-8 text-sm text-[#9298A5]">
                Generate or select a visual task to inspect its ground-truth proof.
              </div>
            )}
          </aside>
        </div>
      </div>
    </section>
  );
}
