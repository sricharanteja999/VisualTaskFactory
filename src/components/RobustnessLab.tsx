import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Loader2,
  ShieldAlert,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import type {
  AdversarialMutationType,
  AdversarialTestResult,
  CounterfactualTwinRecord,
  EvaluationResult,
  ModelOption,
  PerturbationType,
  RobustnessMetrics,
  RobustnessPair,
  VisualTask,
} from '../types/benchmark';

interface PerturbationSpec {
  type: PerturbationType;
  label: string;
  description: string;
}

interface AdversarialCatalogItem {
  type: AdversarialMutationType;
  label: string;
  description: string;
}

interface RobustnessLabProps {
  tasks: VisualTask[];
  models: ModelOption[];
  metrics: RobustnessMetrics | null;
  pairs: RobustnessPair[];
  onRefresh: () => Promise<void>;
}

const DEFAULT_PERTURBATIONS: PerturbationSpec[] = [
  { type: 'reduced_resolution', label: 'Reduced Resolution', description: '50% downsampled PNG resolution' },
  { type: 'mild_blur', label: 'Mild Gaussian Blur', description: 'Subtle optical defocus' },
  { type: 'increased_noise', label: 'Increased Sensor Noise', description: 'High-frequency pixel grain' },
  { type: 'contrast_shift', label: 'Contrast Compression', description: 'Lower tonal contrast' },
  { type: 'brightness_shift', label: 'Brightness Attenuation', description: 'Dimmed scene exposure' },
  { type: 'color_palette_shift', label: 'Color Palette Shift', description: 'Shifted structural palette' },
  { type: 'font_size_reduction', label: 'Font Size Reduction', description: '24% smaller label typography' },
  { type: 'gridline_interference', label: 'Gridline Interference', description: 'Dense dashed overlay grid' },
  { type: 'visual_clutter', label: 'Visual Clutter', description: 'Peripheral calibration reticles' },
  { type: 'background_variation', label: 'Background Variation', description: 'Slate gradient backdrop' },
];

export function RobustnessLab({
  tasks,
  models,
  metrics,
  pairs,
  onRefresh,
}: RobustnessLabProps) {
  const baseTasks = tasks.filter((t) => !t.parentTaskId);
  const [labMode, setLabMode] = useState<'perturbations' | 'counterfactual'>('perturbations');
  const [selectedTaskId, setSelectedTaskId] = useState<string>(baseTasks[0]?.id ?? '');
  const [perturbationType, setPerturbationType] = useState<PerturbationType>('mild_blur');
  const [modelId, setModelId] = useState<string>(models[0]?.id ?? 'gemini-4-hydrogen');
  const [perturbedTask, setPerturbedTask] = useState<VisualTask | null>(null);
  const [gtPreserved, setGtPreserved] = useState<boolean>(true);
  const [latestPair, setLatestPair] = useState<{
    pair: RobustnessPair;
    origEval?: EvaluationResult;
    pertEval?: EvaluationResult;
  } | null>(null);
  const [generatingPerturb, setGeneratingPerturb] = useState(false);
  const [runningPair, setRunningPair] = useState(false);

  // Counterfactual Twins & Adversarial Gate Proof state
  const [cfPairs, setCfPairs] = useState<CounterfactualTwinRecord[]>([]);
  const [generatingCf, setGeneratingCf] = useState(false);
  const [evaluatingCfId, setEvaluatingCfId] = useState<string | null>(null);
  const [cfEvalResult, setCfEvalResult] = useState<{
    pairId: string;
    parentEvaluation: EvaluationResult;
    twinEvaluation: EvaluationResult;
    predictionShifted: boolean;
    bothCorrect: boolean;
  } | null>(null);

  const [advCatalog, setAdvCatalog] = useState<AdversarialCatalogItem[]>([]);
  const [selectedMutation, setSelectedMutation] =
    useState<AdversarialMutationType>('remove_numerical_label');
  const [advRuns, setAdvRuns] = useState<AdversarialTestResult[]>([]);
  const [runningAdv, setRunningAdv] = useState(false);
  const [autoFallback, setAutoFallback] = useState<boolean>(true);

  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedTaskId && baseTasks.length > 0) {
      setSelectedTaskId(baseTasks[0].id);
    }
  }, [baseTasks, selectedTaskId]);

  useEffect(() => {
    if (models.length > 0 && !models.some((m) => m.id === modelId)) {
      setModelId(models[0].id);
    }
  }, [models, modelId]);

  const loadCounterfactualWorkspace = useCallback(async () => {
    try {
      const [cfRes, advRes] = await Promise.all([
        fetch('/api/v1/counterfactual/pairs'),
        fetch('/api/v1/adversarial/runs'),
      ]);
      if (cfRes.ok) {
        const cfJson = await cfRes.json();
        setCfPairs(cfJson.pairs ?? []);
      }
      if (advRes.ok) {
        const advJson = await advRes.json();
        setAdvRuns(advJson.runs ?? []);
        setAdvCatalog(advJson.catalog ?? []);
      }
    } catch {
      // Non-fatal
    }
  }, []);

  useEffect(() => {
    loadCounterfactualWorkspace();
  }, [loadCounterfactualWorkspace]);

  const originalTask = baseTasks.find((t) => t.id === selectedTaskId) ?? baseTasks[0] ?? null;
  const latestAdv = advRuns[0] ?? null;

  const handleGeneratePerturbed = async () => {
    if (!originalTask) return;
    setGeneratingPerturb(true);
    setError(null);
    setLatestPair(null);
    try {
      const res = await fetch('/api/robustness/perturb', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: originalTask.id,
          perturbationType,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to generate perturbed image');
      setPerturbedTask(data.task);
      setGtPreserved(Boolean(data.groundTruthPreserved));
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Perturbation error');
    } finally {
      setGeneratingPerturb(false);
    }
  };

  const handleEvaluatePair = async () => {
    if (!originalTask) return;
    setRunningPair(true);
    setError(null);
    try {
      const res = await fetch('/api/robustness/evaluate-pair', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          originalTaskId: originalTask.id,
          perturbedTaskId:
            perturbedTask &&
            perturbedTask.parentTaskId === originalTask.id &&
            perturbedTask.perturbationType === perturbationType
              ? perturbedTask.id
              : undefined,
          perturbationType,
          modelId,
          fallbackToLocalPolicy: autoFallback,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Paired evaluation failed');
      if (data.pair?.perturbedTask) {
        setPerturbedTask(data.pair.perturbedTask);
      }
      setLatestPair({
        pair: data.pair,
        origEval: data.originalEvaluation,
        pertEval: data.perturbedEvaluation,
      });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Paired evaluation error');
    } finally {
      setRunningPair(false);
    }
  };

  const handleGenerateCounterfactual = async () => {
    if (!originalTask) return;
    setGeneratingCf(true);
    setError(null);
    try {
      const res = await fetch('/api/v1/counterfactual/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId: originalTask.id }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Counterfactual twin generation failed');
      await Promise.all([loadCounterfactualWorkspace(), onRefresh()]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Counterfactual error');
    } finally {
      setGeneratingCf(false);
    }
  };

  const handleEvaluateCounterfactual = async (pairId: string) => {
    setEvaluatingCfId(pairId);
    setError(null);
    try {
      const res = await fetch('/api/v1/counterfactual/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pairId,
          modelId: modelId || undefined,
          fallbackToLocalPolicy: autoFallback,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Counterfactual evaluation failed');
      setCfEvalResult({
        pairId,
        parentEvaluation: data.parentEvaluation,
        twinEvaluation: data.twinEvaluation,
        predictionShifted: Boolean(data.predictionShifted),
        bothCorrect: Boolean(data.bothCorrect),
      });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Counterfactual evaluation error');
    } finally {
      setEvaluatingCfId(null);
    }
  };

  const handleRunAdversarial = async () => {
    if (!originalTask) return;
    setRunningAdv(true);
    setError(null);
    try {
      const res = await fetch('/api/v1/adversarial/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: originalTask.id,
          mutationType: selectedMutation,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Adversarial mutation failed');
      await loadCounterfactualWorkspace();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Adversarial test error');
    } finally {
      setRunningAdv(false);
    }
  };

  return (
    <section id="robustness" className="border-b border-white/[0.08] bg-[#08090D]/72 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-[#22D3EE]">
              05. Robustness &amp; Adversarial Lab
            </p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Perception Stress Testing &amp; Counterfactual Twins
            </h2>
          </div>

          <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] p-1 self-start lg:self-auto shrink-0">
            <button
              type="button"
              onClick={() => setLabMode('perturbations')}
              className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                labMode === 'perturbations'
                  ? 'bg-[#8B5CF6] text-white'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              Controlled Perturbations
            </button>
            <button
              type="button"
              onClick={() => setLabMode('counterfactual')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                labMode === 'counterfactual'
                  ? 'bg-[#22D3EE] text-[#08090D] font-semibold'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              <GitBranch className="h-3.5 w-3.5" />
              <span>Counterfactual &amp; Gate Proof</span>
            </button>
          </div>
        </div>

        {/* Robustness KPI Summary Strip */}
        <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-5">
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-4">
            <p className="text-xs text-[#9298A5]">Paired Trials (n)</p>
            <p className="mt-1.5 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
              {metrics?.totalPairs ?? 0}
            </p>
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-4">
            <p className="text-xs text-[#9298A5]">Original Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
              {metrics && metrics.totalPairs > 0 ? `${metrics.originalAccuracy}%` : 'N/A'}
            </p>
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-4">
            <p className="text-xs text-[#9298A5]">Perturbed Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl font-bold text-[#8B5CF6] tabular-nums">
              {metrics && metrics.totalPairs > 0 ? `${metrics.perturbedAccuracy}%` : 'N/A'}
            </p>
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-4">
            <p className="text-xs text-[#9298A5]">Accuracy Drop</p>
            <p className="mt-1.5 font-mono text-2xl font-bold text-rose-400 tabular-nums">
              {metrics && metrics.totalPairs > 0 ? `${metrics.accuracyDrop} pts` : 'N/A'}
            </p>
          </div>
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-4 col-span-2 lg:col-span-1">
            <p className="text-xs text-[#9298A5]">Robustness Retention</p>
            <p className="mt-1.5 font-mono text-2xl font-bold text-emerald-400 tabular-nums">
              {metrics?.robustnessRetention !== null && metrics?.robustnessRetention !== undefined
                ? `${metrics.robustnessRetention}%`
                : 'N/A'}
            </p>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-6 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200"
          >
            {error}
          </div>
        )}

        {labMode === 'perturbations' ? (
          <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Controls */}
            <aside className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-4 space-y-4">
              <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Perturbation Controls
                </h3>
                <Sliders className="h-4 w-4 text-[#22D3EE]" />
              </div>

              <div>
                <label htmlFor="robust-task" className="block text-xs font-medium text-[#9298A5]">
                  Original Baseline Task
                </label>
                <select
                  id="robust-task"
                  value={originalTask?.id ?? ''}
                  onChange={(e) => {
                    setSelectedTaskId(e.target.value);
                    setPerturbedTask(null);
                    setLatestPair(null);
                  }}
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {baseTasks.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.displayId} — {t.title} ({t.difficulty})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="robust-type" className="block text-xs font-medium text-[#9298A5]">
                  Controlled Visual Perturbation (10 Modes)
                </label>
                <select
                  id="robust-type"
                  value={perturbationType}
                  onChange={(e) => {
                    setPerturbationType(e.target.value as PerturbationType);
                    setPerturbedTask(null);
                    setLatestPair(null);
                  }}
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {DEFAULT_PERTURBATIONS.map((p) => (
                    <option key={p.type} value={p.type}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <p className="mt-1.5 text-xs text-[#9298A5]">
                  {DEFAULT_PERTURBATIONS.find((p) => p.type === perturbationType)?.description}
                </p>
              </div>

              <div>
                <label htmlFor="robust-model" className="block text-xs font-medium text-[#9298A5]">
                  Model Under Stress Test
                </label>
                <select
                  id="robust-model"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#9298A5] cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoFallback}
                  onChange={(e) => setAutoFallback(e.target.checked)}
                  className="accent-amber-400"
                />
                <span>Auto-fallback to Local RL Policy on API quota/key error</span>
              </label>

              <div className="space-y-2.5 pt-2">
                <button
                  type="button"
                  disabled={!originalTask || generatingPerturb}
                  onClick={handleGeneratePerturbed}
                  className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-4 py-2.5 text-xs font-semibold text-[#22D3EE] hover:bg-[#22D3EE]/20 disabled:opacity-50 cursor-pointer"
                >
                  {generatingPerturb ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>Rendering Perturbation...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="h-3.5 w-3.5" />
                      <span>Generate Perturbed Image</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  disabled={!originalTask || runningPair}
                  onClick={handleEvaluatePair}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#8B5CF6] px-4 py-3 text-xs font-semibold text-white hover:bg-[#7C3AED] disabled:opacity-50 cursor-pointer"
                >
                  {runningPair ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>Running Paired Evaluation...</span>
                    </>
                  ) : (
                    <span>Run Paired Robustness Evaluation</span>
                  )}
                </button>
              </div>
            </aside>

            {/* Side-by-Side Original vs Perturbed Inspector */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-8 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3.5">
                <div>
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Side-by-Side Original vs. Perturbed Comparison
                  </h3>
                  <p className="mt-0.5 text-xs text-[#9298A5]">
                    {originalTask ? originalTask.question : 'Select a baseline task'}
                  </p>
                </div>
                {perturbedTask && (
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono text-emerald-400">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    <span>
                      Ground Truth Preserved: {gtPreserved ? 'YES' : 'NO'} (
                      {originalTask?.groundTruth.answer})
                    </span>
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div className="rounded-lg border border-white/10 bg-[#08090D] p-3">
                  <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-[#9298A5]">
                    <span>ORIGINAL · {originalTask?.displayId ?? '—'}</span>
                    <span>
                      {originalTask ? `${originalTask.width}×${originalTask.height}` : ''}
                    </span>
                  </div>
                  {originalTask ? (
                    <img
                      src={originalTask.imageUrl}
                      alt="Original task image"
                      referrerPolicy="no-referrer"
                      className="w-full h-auto max-h-56 object-contain rounded"
                    />
                  ) : (
                    <div className="h-44 flex items-center justify-center text-xs text-[#9298A5]">
                      No task selected
                    </div>
                  )}
                  {latestPair?.origEval && (
                    <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.08] pt-2 text-xs">
                      <span className="font-mono text-[#F5F7FA]">
                        Parsed: {latestPair.origEval.parsedAnswer || '—'}
                        {latestPair.origEval.fallbackTriggered ? ' · RL Fallback' : ''}
                      </span>
                      <span
                        className={
                          latestPair.origEval.outcome === 'correct'
                            ? 'text-emerald-400 font-semibold'
                            : 'text-rose-400 font-semibold'
                        }
                      >
                        {latestPair.origEval.outcome}
                      </span>
                    </div>
                  )}
                </div>

                <div className="rounded-lg border border-[#8B5CF6]/30 bg-[#08090D] p-3">
                  <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-[#22D3EE]">
                    <span>
                      PERTURBED · {perturbedTask ? perturbedTask.displayId : perturbationType}
                    </span>
                    <span>
                      {perturbedTask ? `${perturbedTask.width}×${perturbedTask.height}` : 'Pending'}
                    </span>
                  </div>
                  {perturbedTask ? (
                    <img
                      src={perturbedTask.imageUrl}
                      alt="Perturbed task image"
                      referrerPolicy="no-referrer"
                      className="w-full h-auto max-h-56 object-contain rounded"
                    />
                  ) : (
                    <div className="h-44 flex items-center justify-center text-center text-xs text-[#9298A5] px-4">
                      Click &ldquo;Generate Perturbed Image&rdquo; or &ldquo;Run Paired Robustness
                      Evaluation&rdquo; to inspect the perturbed variant.
                    </div>
                  )}
                  {latestPair?.pertEval && (
                    <div className="mt-2.5 flex items-center justify-between border-t border-white/[0.08] pt-2 text-xs">
                      <span className="font-mono text-[#F5F7FA]">
                        Parsed: {latestPair.pertEval.parsedAnswer || '—'}
                        {latestPair.pertEval.fallbackTriggered ? ' · RL Fallback' : ''}
                      </span>
                      <span
                        className={
                          latestPair.pertEval.outcome === 'correct'
                            ? 'text-emerald-400 font-semibold'
                            : 'text-rose-400 font-semibold'
                        }
                      >
                        {latestPair.pertEval.outcome}
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {(metrics?.byPerturbation.length ?? 0) > 0 && (
                <div className="border-t border-white/[0.08] pt-4">
                  <p className="text-xs font-medium text-[#9298A5]">
                    Measured Accuracy &amp; Failure Rate by Perturbation Mode
                  </p>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[#9298A5]">
                          <th className="py-2 pr-3 font-medium">Perturbation</th>
                          <th className="py-2 px-3 text-right font-medium">Pairs</th>
                          <th className="py-2 px-3 text-right font-medium">Orig Acc</th>
                          <th className="py-2 px-3 text-right font-medium">Pert Acc</th>
                          <th className="py-2 px-3 text-right font-medium">Retention</th>
                          <th className="py-2 pl-3 text-right font-medium">Fail Rate</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06]">
                        {metrics?.byPerturbation.map((row) => (
                          <tr key={row.perturbationType}>
                            <td className="py-2.5 pr-3 font-medium text-[#F5F7FA]">{row.label}</td>
                            <td className="py-2.5 px-3 text-right font-mono text-[#9298A5] tabular-nums">
                              {row.pairs}
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono text-[#22D3EE] tabular-nums">
                              {row.originalAccuracy}%
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono text-[#8B5CF6] tabular-nums">
                              {row.perturbedAccuracy}%
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono text-emerald-400 tabular-nums">
                              {row.retention !== null ? `${row.retention}%` : 'N/A'}
                            </td>
                            <td className="py-2.5 pl-3 text-right font-mono text-rose-300 tabular-nums">
                              {row.failureRate}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {pairs.length > 0 && (
                <div className="border-t border-white/[0.08] pt-4">
                  <p className="text-xs font-medium text-[#9298A5]">Recent Paired Trials</p>
                  <div className="mt-2.5 space-y-2 max-h-40 overflow-y-auto">
                    {pairs.slice(0, 6).map((pair) => (
                      <div
                        key={pair.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-[#08090D] px-3 py-2 text-xs"
                      >
                        <span className="font-mono text-[#F5F7FA]">
                          {pair.perturbationType} · {pair.modelLabel}
                        </span>
                        <div className="flex items-center gap-3 font-mono tabular-nums">
                          <span className="text-[#9298A5]">
                            {pair.originalOutcome} → {pair.perturbedOutcome}
                          </span>
                          {pair.accuracyDelta < 0 ? (
                            <span className="inline-flex items-center gap-1 text-rose-400">
                              <ShieldAlert className="h-3.5 w-3.5" />
                              {pair.accuracyDelta} pts
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-emerald-400">
                              <CheckCircle2 className="h-3.5 w-3.5" />
                              Stable
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {pairs.length === 0 && !perturbedTask && (
                <div className="flex items-center justify-center rounded-lg border border-white/[0.06] bg-[#08090D] py-6 text-xs text-[#9298A5]">
                  No paired robustness runs recorded in this scope yet. Generate a perturbed variant
                  or run a paired evaluation above.
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Counterfactual Twins Generator & Evaluator */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-7 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3.5">
                <div>
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Counterfactual Twins (Visual Shift Sensitivity)
                  </h3>
                  <p className="mt-0.5 text-xs text-[#9298A5]">
                    Mutates a single visual property (e.g., max bar height or extra node) so ground
                    truth flips and verifies the model adapts instead of memorizing.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-12">
                <select
                  aria-label="Baseline task for counterfactual"
                  value={originalTask?.id ?? ''}
                  onChange={(e) => setSelectedTaskId(e.target.value)}
                  className="sm:col-span-5 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                >
                  {baseTasks.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.displayId} — {t.title}
                    </option>
                  ))}
                </select>
                <select
                  aria-label="Model for counterfactual evaluation"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="sm:col-span-4 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!originalTask || generatingCf}
                  onClick={handleGenerateCounterfactual}
                  className="sm:col-span-3 inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#8B5CF6] px-3 py-2 text-xs font-semibold text-white hover:bg-[#7C3AED] disabled:opacity-50 cursor-pointer"
                >
                  {generatingCf ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <GitBranch className="h-3.5 w-3.5" />
                  )}
                  <span>Generate Twin</span>
                </button>
              </div>

              <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#9298A5] cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoFallback}
                  onChange={(e) => setAutoFallback(e.target.checked)}
                  className="accent-amber-400"
                />
                <span>Auto-fallback to Local RL Policy if API quota/key unavailable</span>
              </label>

              {cfPairs.length === 0 ? (
                <div className="rounded-lg border border-dashed border-white/10 bg-[#08090D] p-8 text-center text-xs text-[#9298A5]">
                  No counterfactual twins generated yet. Select a task above and click &ldquo;Generate
                  Twin&rdquo;.
                </div>
              ) : (
                <div className="space-y-4 max-h-[420px] overflow-auto pr-1">
                  {cfPairs.slice(0, 6).map((pair) => (
                    <div
                      key={pair.id}
                      className="rounded-lg border border-white/[0.08] bg-[#08090D] p-4 space-y-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <span className="font-mono text-[11px] text-[#22D3EE]">
                            {pair.variableChanged} ·{' '}
                            {pair.answerChanged ? 'Ground Truth Shifted' : 'Matched Shift'}
                          </span>
                          <p className="mt-0.5 text-xs text-[#F5F7FA]">{pair.mutationSummary}</p>
                        </div>
                        <button
                          type="button"
                          disabled={evaluatingCfId === pair.id}
                          onClick={() => handleEvaluateCounterfactual(pair.id)}
                          className="rounded-lg border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-3 py-1.5 text-xs font-semibold text-[#22D3EE] hover:bg-[#22D3EE]/20 cursor-pointer"
                        >
                          {evaluatingCfId === pair.id ? 'Evaluating...' : 'Evaluate Pair'}
                        </button>
                      </div>

                      <div className="grid grid-cols-2 gap-3 text-xs">
                        <div>
                          <p className="mb-1 font-mono text-[10px] text-[#9298A5]">
                            PARENT · GT: {pair.parentAnswer}
                          </p>
                          {pair.parentTask && (
                            <img
                              src={pair.parentTask.imageUrl}
                              alt="Parent task"
                              referrerPolicy="no-referrer"
                              className="w-full h-36 object-contain rounded border border-white/10"
                            />
                          )}
                        </div>
                        <div>
                          <p className="mb-1 font-mono text-[10px] text-[#8B5CF6]">
                            TWIN · GT: {pair.twinAnswer}
                          </p>
                          {pair.twinTask && (
                            <img
                              src={pair.twinTask.imageUrl}
                              alt="Counterfactual twin"
                              referrerPolicy="no-referrer"
                              className="w-full h-36 object-contain rounded border border-[#8B5CF6]/40"
                            />
                          )}
                        </div>
                      </div>

                      {cfEvalResult && cfEvalResult.pairId === pair.id && (
                        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-2 text-xs font-mono">
                          <span className="text-[#9298A5]">
                            Parent: {cfEvalResult.parentEvaluation.parsedAnswer} (
                            {cfEvalResult.parentEvaluation.outcome}) · Twin:{' '}
                            {cfEvalResult.twinEvaluation.parsedAnswer} (
                            {cfEvalResult.twinEvaluation.outcome})
                          </span>
                          <span
                            className={
                              cfEvalResult.bothCorrect ? 'text-emerald-400' : 'text-amber-300'
                            }
                          >
                            {cfEvalResult.bothCorrect
                              ? 'BOTH CORRECT'
                              : cfEvalResult.predictionShifted
                                ? 'SHIFT DETECTED'
                                : 'STUBBORN PREDICTION'}
                          </span>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Adversarial Validation Gate Proof */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-5 space-y-4">
              <div className="border-b border-white/[0.08] pb-3.5">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Corrupted Task Rejection Gate Proof
                </h3>
                <p className="mt-0.5 text-xs text-[#9298A5]">
                  Deliberately corrupts image labels, contrast, or question grounding to prove the
                  9-check validation gate catches invalid tasks before evaluation.
                </p>
              </div>

              <div className="space-y-3">
                <select
                  aria-label="Corrupt mutation type"
                  value={selectedMutation}
                  onChange={(e) => setSelectedMutation(e.target.value as AdversarialMutationType)}
                  className="w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                >
                  {advCatalog.map((m) => (
                    <option key={m.type} value={m.type}>
                      {m.label}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-[#9298A5]">
                  {advCatalog.find((m) => m.type === selectedMutation)?.description}
                </p>
                <button
                  type="button"
                  disabled={!originalTask || runningAdv}
                  onClick={handleRunAdversarial}
                  className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-400/10 px-4 py-2.5 text-xs font-semibold text-amber-300 hover:bg-amber-400/20 disabled:opacity-50 cursor-pointer"
                >
                  <AlertTriangle className="h-3.5 w-3.5" />
                  <span>{runningAdv ? 'Mutating & Auditing...' : 'Run Corruption Gate Test'}</span>
                </button>
              </div>

              {latestAdv ? (
                <div className="space-y-3 border-t border-white/[0.08] pt-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-[#F5F7FA]">{latestAdv.mutationLabel}</span>
                    <span
                      className={`font-mono font-bold ${
                        latestAdv.caughtAsInvalid ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {latestAdv.caughtAsInvalid
                        ? `CAUGHT (${latestAdv.gateReport.verdict})`
                        : 'PASSED'}
                    </span>
                  </div>
                  <img
                    src={latestAdv.mutatedImageDataUrl}
                    alt={latestAdv.mutationLabel}
                    referrerPolicy="no-referrer"
                    className="w-full h-40 object-contain rounded border border-white/10 bg-[#08090D]"
                  />
                  <div className="space-y-1 text-[11px] font-mono">
                    {latestAdv.gateReport.checks
                      .filter((c) => c.status !== 'PASS')
                      .map((c) => (
                        <div key={c.id} className="text-rose-300">
                          {c.status}: {c.name} — {c.detail}
                        </div>
                      ))}
                  </div>
                </div>
              ) : (
                <div className="rounded-lg border border-dashed border-white/10 bg-[#08090D] p-6 text-center text-xs text-[#9298A5]">
                  Select a corruption mode above to test automatic dataset gate rejection.
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
