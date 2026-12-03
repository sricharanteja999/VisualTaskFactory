import { AlertTriangle, CheckCircle2, Cpu, Loader2, Sparkles, XCircle } from 'lucide-react';
import { useMemo, useState } from 'react';
import type {
  BenchmarkAnalytics,
  EvaluationResult,
  FailureCategory,
  FailureRecord,
} from '../types/benchmark';

interface FailureAnalysisStudioProps {
  failures: FailureRecord[];
  analytics: BenchmarkAnalytics | null;
  onRetestTask: (taskId: string) => void;
  onRecoveryComplete?: () => void;
}

interface FailureDiagnostic {
  rootCause: string;
  visualBottleneck: string;
  recommendedMitigation: string;
  confidence: number;
  fallbackTriggered?: boolean;
  fallbackReason?: string | null;
}

const ALL_CATEGORIES: FailureCategory[] = [
  'Numerical Reading Error',
  'Chart Interpretation Error',
  'Object Counting Error',
  'Spatial Reasoning Error',
  'Diagram Understanding Error',
  'Visual Comparison Error',
  'Resolution Sensitivity',
  'Complexity Sensitivity',
  'Response Parsing Error',
  'Unclassified Failure',
];

export function FailureAnalysisStudio({
  failures,
  analytics,
  onRetestTask,
  onRecoveryComplete,
}: FailureAnalysisStudioProps) {
  const [selectedCategory, setSelectedCategory] = useState<string>('all');
  const [diagnosingId, setDiagnosingId] = useState<string | null>(null);
  const [diagnostics, setDiagnostics] = useState<Record<string, FailureDiagnostic>>({});
  const [diagErrors, setDiagErrors] = useState<Record<string, string>>({});
  const [recoveringId, setRecoveringId] = useState<string | null>(null);
  const [recoveredEvals, setRecoveredEvals] = useState<Record<string, EvaluationResult>>({});

  const handleDiagnoseFailure = async (rec: FailureRecord) => {
    setDiagnosingId(rec.id);
    setDiagErrors((prev) => {
      const next = { ...prev };
      delete next[rec.id];
      return next;
    });
    try {
      const res = await fetch('/api/v1/ai/failure-analysis', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: rec.taskId,
          modelResponse: rec.parsedAnswer || rec.modelResponse,
          modelReasoning: rec.observedPatternNote,
          failureCategory: rec.failureCategory,
          fallbackToLocalPolicy: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failure analysis failed');
      setDiagnostics((prev) => ({
        ...prev,
        [rec.id]: data.analysis as FailureDiagnostic,
      }));
    } catch (err) {
      setDiagErrors((prev) => ({
        ...prev,
        [rec.id]: err instanceof Error ? err.message : 'Failure analyst error',
      }));
    } finally {
      setDiagnosingId(null);
    }
  };

  const handleRecoverOfflineRL = async (rec: FailureRecord) => {
    setRecoveringId(rec.id);
    setDiagErrors((prev) => {
      const next = { ...prev };
      delete next[rec.id];
      return next;
    });
    try {
      const res = await fetch('/api/v1/rl-policy/recover-failure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ taskId: rec.taskId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Offline RL recovery failed');
      setRecoveredEvals((prev) => ({
        ...prev,
        [rec.id]: data.evaluation as EvaluationResult,
      }));
      onRecoveryComplete?.();
    } catch (err) {
      setDiagErrors((prev) => ({
        ...prev,
        [rec.id]: err instanceof Error ? err.message : 'Offline RL recovery error',
      }));
    } finally {
      setRecoveringId(null);
    }
  };

  const filteredFailures = useMemo(() => {
    if (selectedCategory === 'all') return failures;
    return failures.filter((f) => f.failureCategory === selectedCategory);
  }, [failures, selectedCategory]);

  const categoryStats = useMemo(() => {
    const map = new Map<string, number>();
    for (const c of ALL_CATEGORIES) map.set(c, 0);
    for (const item of analytics?.failureDistribution ?? []) {
      map.set(item.category, item.count);
    }
    return ALL_CATEGORIES.map((category) => ({
      category,
      count: map.get(category) ?? 0,
    }));
  }, [analytics]);

  return (
    <section id="failures" className="bg-[#08090D]/72 py-20">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-rose-400">08. Failure Analysis Studio</p>
            <h2 className="mt-2 font-display text-3xl font-bold tracking-tight text-[#F5F7FA] sm:text-4xl [text-wrap:balance]">
              Diagnose Model &amp; Perception Failures
            </h2>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-[#9298A5]">
              Every non-correct evaluation automatically logs a structured failure record across 10
              perception categories, including side-by-side original vs. perturbed inspection when
              robustness fails.
            </p>
          </div>
          <p className="font-mono text-xs text-[#9298A5] tabular-nums">
            {filteredFailures.length} logged failure record(s)
          </p>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5 lg:col-span-4">
            <h3 className="font-display text-sm font-semibold text-[#F5F7FA]">
              10-Category Failure Taxonomy
            </h3>
            <div className="mt-4 space-y-1.5">
              <button
                type="button"
                onClick={() => setSelectedCategory('all')}
                className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-xs transition-colors cursor-pointer ${
                  selectedCategory === 'all'
                    ? 'bg-[#8B5CF6] text-white font-semibold'
                    : 'text-[#9298A5] hover:bg-white/5 hover:text-[#F5F7FA]'
                }`}
              >
                <span>All Failure Categories</span>
                <span className="font-mono tabular-nums">{failures.length}</span>
              </button>

              {categoryStats.map((st) => (
                <button
                  key={st.category}
                  type="button"
                  onClick={() => setSelectedCategory(st.category)}
                  className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left text-xs transition-colors cursor-pointer ${
                    selectedCategory === st.category
                      ? 'bg-[#8B5CF6] text-white font-semibold'
                      : 'text-[#9298A5] hover:bg-white/5 hover:text-[#F5F7FA]'
                  }`}
                >
                  <span className="truncate">{st.category}</span>
                  <span className="font-mono tabular-nums shrink-0">{st.count}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-4 lg:col-span-8">
            {filteredFailures.length === 0 ? (
              <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-12 text-center">
                <CheckCircle2 className="mx-auto h-7 w-7 text-emerald-400" />
                <p className="mt-3 text-sm font-medium text-[#F5F7FA]">
                  No failure records in this scope or category.
                </p>
                <p className="mt-1 text-xs text-[#9298A5]">
                  Run an evaluation or perturbation test—or switch the analytics scope above to
                  inspect Sample Baseline failure records.
                </p>
              </div>
            ) : (
              filteredFailures.map((rec) => {
                const diag = diagnostics[rec.id];
                const diagErr = diagErrors[rec.id];
                const isDiagRunning = diagnosingId === rec.id;
                const isRecovering = recoveringId === rec.id;
                const recoveredEval = recoveredEvals[rec.id];

                return (
                  <article
                    key={rec.id}
                    className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#11131A]"
                  >
                    <div className="grid grid-cols-1 md:grid-cols-12">
                      {/* Thumbnail (or side-by-side Original vs Perturbed if perturbed) */}
                      <div className="border-b border-white/[0.08] bg-[#08090D] p-3 md:col-span-4 md:border-r md:border-b-0 flex flex-col items-center justify-center gap-2">
                        {rec.parentTask && rec.task ? (
                          <div className="grid grid-cols-2 gap-2 w-full">
                            <div>
                              <p className="mb-1 text-center font-mono text-[10px] text-[#9298A5]">
                                Original
                              </p>
                              <img
                                src={rec.parentTask.imageUrl}
                                alt="Original task"
                                referrerPolicy="no-referrer"
                                className="w-full h-28 object-contain rounded border border-white/10"
                              />
                            </div>
                            <div>
                              <p className="mb-1 text-center font-mono text-[10px] text-[#22D3EE]">
                                {rec.perturbationType}
                              </p>
                              <img
                                src={rec.task.imageUrl}
                                alt="Perturbed task"
                                referrerPolicy="no-referrer"
                                className="w-full h-28 object-contain rounded border border-[#8B5CF6]/40"
                              />
                            </div>
                          </div>
                        ) : rec.task ? (
                          <img
                            src={rec.task.imageUrl}
                            alt={rec.task.title}
                            referrerPolicy="no-referrer"
                            className="max-h-48 w-full object-contain rounded"
                          />
                        ) : (
                          <div className="text-xs text-[#9298A5]">Preview unavailable</div>
                        )}
                      </div>

                      {/* Diagnostic Content */}
                      <div className="flex flex-col justify-between p-5 md:col-span-8">
                        <div>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-400">
                              {rec.outcome === 'partially_correct' ? (
                                <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                              ) : (
                                <XCircle className="h-3.5 w-3.5" />
                              )}
                              <span>{rec.failureCategory}</span>
                            </span>
                            <span className="font-mono text-[11px] text-[#9298A5] tabular-nums">
                              {rec.taskDisplayId} · {rec.modelLabel} ·{' '}
                              {rec.isSample ? 'Sample Baseline' : 'Live Run'}
                            </span>
                          </div>

                          <p className="mt-2.5 text-sm font-medium text-[#F5F7FA]">
                            {rec.task?.question}
                          </p>

                          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
                            <div className="rounded-lg border border-rose-500/25 bg-[#08090D] px-3.5 py-2.5">
                              <p className="text-[11px] text-[#9298A5]">
                                Model Parsed Answer ({rec.outcome})
                              </p>
                              <p className="mt-1 font-mono text-base font-bold text-rose-300 tabular-nums">
                                {rec.parsedAnswer || rec.modelResponse || 'No output'}
                              </p>
                            </div>

                            <div className="rounded-lg border border-emerald-500/25 bg-[#08090D] px-3.5 py-2.5">
                              <p className="text-[11px] text-[#9298A5]">Verified Ground Truth</p>
                              <p className="mt-1 font-mono text-base font-bold text-emerald-300 tabular-nums">
                                {rec.groundTruth || '—'}
                              </p>
                            </div>
                          </div>

                          <p className="mt-3.5 text-xs leading-relaxed text-[#9298A5]">
                            {rec.observedPatternNote}
                          </p>

                          {diagErr && (
                            <p className="mt-2.5 rounded border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                              {diagErr}
                            </p>
                          )}

                          {diag && (
                            <div className="mt-3 rounded-lg border border-[#8B5CF6]/30 bg-[#08090D] p-3 text-xs space-y-1.5">
                              <div className="flex items-center justify-between">
                                <span className="font-mono text-[11px] text-[#22D3EE]">
                                  {diag.fallbackTriggered
                                    ? `Local CV + RL Failure Fallback (${diag.fallbackReason ?? 'OFFLINE'})`
                                    : 'Failure Diagnosis'}
                                </span>
                                <span className="font-mono text-[11px] text-[#9298A5] tabular-nums">
                                  Confidence {Math.round((diag.confidence ?? 0) * 100)}%
                                </span>
                              </div>
                              <p className="text-[#F5F7FA]">
                                <span className="text-[#9298A5]">Root Cause: </span>
                                {diag.rootCause}
                              </p>
                              <p className="text-[#F5F7FA]/85">
                                <span className="text-[#9298A5]">Visual Bottleneck: </span>
                                {diag.visualBottleneck}
                              </p>
                              <p className="text-emerald-300/90">
                                <span className="text-[#9298A5]">Mitigation: </span>
                                {diag.recommendedMitigation}
                              </p>
                            </div>
                          )}
                          {recoveredEval && (
                            <div className="mt-3 rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs space-y-1">
                              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                                <span className="font-semibold text-emerald-300">
                                  Offline Multi-Branch RL Recovery · {recoveredEval.outcome}
                                </span>
                                <span className="text-[#22D3EE] tabular-nums">
                                  Answer: {recoveredEval.parsedAnswer || recoveredEval.modelResponse}
                                </span>
                              </div>
                              <p className="text-[#F5F7FA]/85 leading-relaxed">
                                {recoveredEval.modelReasoning}
                              </p>
                            </div>
                          )}
                        </div>

                        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-3 text-xs">
                          <span className="font-mono text-[11px] text-[#9298A5]">
                            {rec.reasoningCategory} · {rec.difficulty} · {rec.complexity} complexity
                          </span>
                          <div className="flex flex-wrap items-center gap-4">
                            <button
                              type="button"
                              disabled={isRecovering}
                              onClick={() => handleRecoverOfflineRL(rec)}
                              className="inline-flex items-center gap-1.5 font-medium text-emerald-400 hover:text-emerald-300 hover:underline cursor-pointer disabled:opacity-50"
                            >
                              {isRecovering ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Sparkles className="h-3.5 w-3.5" />
                              )}
                              <span>
                                {isRecovering ? 'Recovering...' : 'Answer Offline (Local RL)'}
                              </span>
                            </button>
                            <button
                              type="button"
                              disabled={isDiagRunning}
                              onClick={() => handleDiagnoseFailure(rec)}
                              className="inline-flex items-center gap-1.5 font-medium text-[#8B5CF6] hover:text-[#A78BFA] hover:underline cursor-pointer disabled:opacity-50"
                            >
                              {isDiagRunning ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Cpu className="h-3.5 w-3.5" />
                              )}
                              <span>
                                {isDiagRunning ? 'Diagnosing...' : 'Diagnose Failure'}
                              </span>
                            </button>
                            <button
                              type="button"
                              onClick={() => onRetestTask(rec.taskId)}
                              className="font-medium text-[#22D3EE] hover:underline cursor-pointer"
                            >
                              Re-test in Eval Arena
                            </button>
                          </div>
                        </div>
                      </div>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
