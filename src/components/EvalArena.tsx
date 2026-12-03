import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  GitCompare,
  HelpCircle,
  Loader2,
  Play,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import type {
  EvaluationOutcome,
  EvaluationResult,
  ModelComparisonResult,
  ModelOption,
  RLPolicyStats,
  VisualTask,
} from '../types/benchmark';

interface EvalArenaProps {
  tasks: VisualTask[];
  models: ModelOption[];
  selectedTaskId: string;
  onSelectTaskId: (id: string) => void;
  onEvaluationComplete: (evaluation?: EvaluationResult) => void;
  recentEvaluations: EvaluationResult[];
  rlStats?: RLPolicyStats | null;
  onTrainRl?: () => Promise<void>;
}

export function OutcomeDisplay({ outcome }: { outcome: EvaluationOutcome }) {
  switch (outcome) {
    case 'correct':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-400">
          <CheckCircle2 className="h-4 w-4" />
          <span>Correct</span>
        </span>
      );
    case 'partially_correct':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-amber-400">
          <AlertTriangle className="h-4 w-4" />
          <span>Partially correct</span>
        </span>
      );
    case 'incorrect':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-rose-400">
          <XCircle className="h-4 w-4" />
          <span>Incorrect</span>
        </span>
      );
    case 'unparseable':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-orange-400">
          <AlertTriangle className="h-4 w-4" />
          <span>Unparseable</span>
        </span>
      );
    case 'ambiguous':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-amber-300">
          <HelpCircle className="h-4 w-4" />
          <span>Ambiguous</span>
        </span>
      );
    case 'invalid_response':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-rose-300">
          <XCircle className="h-4 w-4" />
          <span>Invalid response</span>
        </span>
      );
    case 'unable_to_evaluate':
      return (
        <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-400">
          <HelpCircle className="h-4 w-4" />
          <span>Unable to evaluate</span>
        </span>
      );
  }
}

export function EvalArena({
  tasks,
  models,
  selectedTaskId,
  onSelectTaskId,
  onEvaluationComplete,
  recentEvaluations,
  rlStats,
  onTrainRl,
}: EvalArenaProps) {
  const [mode, setMode] = useState<'single' | 'compare'>('single');
  const [selectedModelId, setSelectedModelId] = useState<string>(
    models[0]?.id ?? 'gemini-4-hydrogen',
  );
  const [customQuestion, setCustomQuestion] = useState<string>('');
  const [autoFallback, setAutoFallback] = useState<boolean>(true);
  const [running, setRunning] = useState(false);
  const [recoveringOffline, setRecoveringOffline] = useState(false);
  const [trainingRl, setTrainingRl] = useState(false);
  const [localRlStats, setLocalRlStats] = useState<RLPolicyStats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [latestResult, setLatestResult] = useState<EvaluationResult | null>(null);

  // Multi-model comparison state
  const [compareModels, setCompareModels] = useState<string[]>([
    'gemini-4-hydrogen',
    'local-rl-visual-policy-v1',
  ]);
  const [compareTasks, setCompareTasks] = useState<string[]>([]);
  const [comparisonResult, setComparisonResult] = useState<ModelComparisonResult | null>(null);

  const selectedTask = tasks.find((t) => t.id === selectedTaskId) ?? tasks[0] ?? null;
  const activeRlStats = rlStats ?? localRlStats;

  const fetchRlStats = useCallback(async () => {
    try {
      const res = await fetch('/api/v1/rl-policy/stats');
      if (res.ok) {
        const data = await res.json();
        setLocalRlStats((data.stats as RLPolicyStats) ?? null);
      }
    } catch {
      // Non-fatal
    }
  }, []);

  useEffect(() => {
    if (!rlStats) {
      void fetchRlStats();
    }
  }, [rlStats, fetchRlStats]);

  useEffect(() => {
    if (models.length > 0 && !models.some((m) => m.id === selectedModelId)) {
      setSelectedModelId(models[0].id);
    }
  }, [models, selectedModelId]);

  useEffect(() => {
    if (selectedTask) {
      setCustomQuestion(selectedTask.question);
      setCompareTasks((prev) =>
        prev.length === 0 ? [selectedTask.id] : prev.filter((id) => tasks.some((t) => t.id === id)),
      );
    }
  }, [selectedTask?.id, selectedTask?.question, tasks]);

  const handleTrainRlOffline = async () => {
    setTrainingRl(true);
    setError(null);
    try {
      if (onTrainRl) {
        await onTrainRl();
      } else {
        const res = await fetch('/api/v1/rl-policy/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rounds: 12 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'RL training failed');
        if (data.stats) setLocalRlStats(data.stats as RLPolicyStats);
        onEvaluationComplete();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Offline RL training failed');
    } finally {
      setTrainingRl(false);
    }
  };

  const handleRunEvaluation = async () => {
    if (!selectedTask) return;
    setRunning(true);
    setError(null);
    try {
      const res = await fetch('/api/evaluations/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId: selectedTask.id,
          modelId: selectedModelId,
          fallbackToLocalPolicy: autoFallback,
          customQuestion:
            customQuestion.trim() !== selectedTask.question.trim()
              ? customQuestion.trim()
              : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Evaluation failed');
      }
      setLatestResult(data.evaluation);
      await fetchRlStats();
      onEvaluationComplete(data.evaluation);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to execute evaluation');
    } finally {
      setRunning(false);
    }
  };

  const handleRecoverOffline = async (taskId: string) => {
    setRecoveringOffline(true);
    setError(null);
    try {
      const res = await fetch('/api/v1/rl-policy/recover-failure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskId,
          customQuestion:
            selectedTask && customQuestion.trim() !== selectedTask.question.trim()
              ? customQuestion.trim()
              : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Offline RL recovery failed');
      setLatestResult(data.evaluation);
      if (data.stats) setLocalRlStats(data.stats as RLPolicyStats);
      onEvaluationComplete(data.evaluation);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Offline RL recovery failed');
    } finally {
      setRecoveringOffline(false);
    }
  };

  const handleRunComparison = async () => {
    if (compareModels.length < 2 || compareTasks.length === 0) return;
    setRunning(true);
    setError(null);
    try {
      const res = await fetch('/api/evaluations/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          taskIds: compareTasks,
          modelIds: compareModels,
          fallbackToLocalPolicy: autoFallback,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Comparison failed');
      }
      setComparisonResult(data.comparison);
      await fetchRlStats();
      onEvaluationComplete();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run model comparison');
    } finally {
      setRunning(false);
    }
  };

  const toggleCompareModel = (id: string) => {
    setCompareModels((prev) =>
      prev.includes(id) ? prev.filter((m) => m !== id) : prev.length < 4 ? [...prev, id] : prev,
    );
  };

  const toggleCompareTask = (id: string) => {
    setCompareTasks((prev) =>
      prev.includes(id) ? prev.filter((t) => t !== id) : prev.length < 5 ? [...prev, id] : prev,
    );
  };

  const displayedEvaluation =
    latestResult && latestResult.taskId === selectedTask?.id
      ? latestResult
      : recentEvaluations.find((e) => e.taskId === selectedTask?.id) ?? latestResult;

  return (
    <section id="eval-arena" className="border-b border-white/[0.08] bg-[#0B0D14]/76 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-[#8B5CF6]">04. Model Evaluation Arena</p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Test &amp; Compare Vision Models
            </h2>
          </div>

          <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] p-1 self-start lg:self-auto shrink-0">
            <button
              type="button"
              onClick={() => setMode('single')}
              className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                mode === 'single'
                  ? 'bg-[#8B5CF6] text-white'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              Single Evaluation
            </button>
            <button
              type="button"
              onClick={() => setMode('compare')}
              className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                mode === 'compare'
                  ? 'bg-[#22D3EE] text-[#08090D] font-semibold'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              <GitCompare className="h-3.5 w-3.5" />
              <span>Multi-Model Comparison</span>
            </button>
          </div>
        </div>

        {/* Offline Local RL Visual Policy (Q-Learning) Status & Training Strip */}
        <div className="mt-6 flex flex-col justify-between gap-4 rounded-xl border border-[#22D3EE]/25 bg-[#11131A] px-5 py-4 lg:flex-row lg:items-center">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-mono font-semibold text-[#22D3EE]">
                LOCAL RL VISUAL POLICY (ZERO-API Q-LEARNING)
              </span>
              <span className="font-mono text-[#9298A5]">
                · Operates offline &amp; auto-recovers on API quota/key exhaustion
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-[#F5F7FA] tabular-nums">
              <span>Episodes: {activeRlStats?.totalEpisodes ?? 0}</span>
              <span>Win Rate: {activeRlStats?.overallWinRatePct ?? 0}%</span>
              <span>Avg Reward: {activeRlStats?.avgReward ?? 0}</span>
              <span>ε={activeRlStats?.currentEpsilon ?? 0.35}</span>
              <span>States: {activeRlStats?.distinctStates ?? 0}</span>
            </div>
          </div>

          <button
            type="button"
            disabled={trainingRl}
            onClick={handleTrainRlOffline}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-4 py-2 text-xs font-semibold text-[#22D3EE] hover:bg-[#22D3EE]/20 disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            {trainingRl ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Training Q-Policy...</span>
              </>
            ) : (
              <>
                <Sparkles className="h-3.5 w-3.5" />
                <span>Train RL Policy (+12 Episodes Offline)</span>
              </>
            )}
          </button>
        </div>

        {mode === 'single' ? (
          <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Left: Model & Task Selection */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-5">
              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="arena-model"
                    className="block text-xs font-medium text-[#9298A5]"
                  >
                    Target Vision-Language Model
                  </label>
                  <select
                    id="arena-model"
                    value={selectedModelId}
                    onChange={(e) => setSelectedModelId(e.target.value)}
                    className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                  >
                    {models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                  {models.find((m) => m.id === selectedModelId) && (
                    <p className="mt-1.5 text-xs text-[#9298A5]">
                      {models.find((m) => m.id === selectedModelId)?.description}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="arena-task"
                    className="block text-xs font-medium text-[#9298A5]"
                  >
                    Benchmark Visual Task
                  </label>
                  <select
                    id="arena-task"
                    value={selectedTask?.id ?? ''}
                    onChange={(e) => onSelectTaskId(e.target.value)}
                    className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                  >
                    {tasks.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.displayId} — {t.title} ({t.difficulty})
                      </option>
                    ))}
                  </select>
                </div>

                {selectedTask && (
                  <div className="overflow-hidden rounded-lg border border-white/10 bg-[#08090D]">
                    <img
                      src={selectedTask.imageUrl}
                      alt={selectedTask.title}
                      referrerPolicy="no-referrer"
                      className="w-full h-auto max-h-60 object-contain"
                    />
                    <div className="border-t border-white/[0.08] px-3.5 py-2 font-mono text-[11px] text-[#9298A5] tabular-nums">
                      {selectedTask.displayId} · {selectedTask.reasoningCategory} ·{' '}
                      {selectedTask.resolution}
                    </div>
                  </div>
                )}

                <div>
                  <label
                    htmlFor="arena-question"
                    className="block text-xs font-medium text-[#9298A5]"
                  >
                    Evaluation Prompt Question
                  </label>
                  <textarea
                    id="arena-question"
                    rows={2}
                    value={customQuestion}
                    onChange={(e) => setCustomQuestion(e.target.value)}
                    className="mt-1.5 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
                  />
                </div>

                <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#9298A5] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoFallback}
                    onChange={(e) => setAutoFallback(e.target.checked)}
                    className="accent-amber-400"
                  />
                  <span>Auto-fallback to Local RL Visual Policy on API quota/key error</span>
                </label>

                {error && (
                  <div
                    role="alert"
                    className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
                  >
                    {error}
                  </div>
                )}

                <button
                  type="button"
                  disabled={!selectedTask || running}
                  onClick={handleRunEvaluation}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#8B5CF6] px-4 py-3 text-sm font-semibold text-white transition-all duration-150 hover:bg-[#7C3AED] disabled:opacity-60 whitespace-nowrap cursor-pointer"
                >
                  {running ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      <span>Running Multimodal Inference...</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" />
                      <span>Run Evaluation</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Right: Model Response vs. Ground Truth Comparison */}
            <div className="flex flex-col rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.08] pb-4">
                <div>
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Model Response vs. Ground Truth
                  </h3>
                  <p className="mt-0.5 text-xs text-[#9298A5]">
                    Normalized answer verification independent of the evaluated model
                  </p>
                </div>
                {displayedEvaluation && <OutcomeDisplay outcome={displayedEvaluation.outcome} />}
              </div>

              {running ? (
                <div className="flex flex-1 flex-col items-center justify-center py-16 text-center">
                  <Loader2 className="h-8 w-8 animate-spin text-[#22D3EE]" />
                  <p className="mt-4 text-sm font-medium text-[#F5F7FA]">
                    Dispatching PNG frame and normalizing model response...
                  </p>
                </div>
              ) : displayedEvaluation ? (
                <div className="mt-6 flex flex-1 flex-col space-y-5">
                  {(displayedEvaluation.fallbackTriggered || displayedEvaluation.rlMetadata) && (
                    <div className="rounded-lg border border-amber-400/35 bg-amber-500/10 px-4 py-3 text-xs space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                        <span className="font-semibold text-amber-200">
                          {displayedEvaluation.fallbackTriggered
                            ? `Fallback Active (${displayedEvaluation.fallbackReason ?? 'QUOTA_OR_KEY'}) -> Local RL Visual Policy`
                            : 'Local RL Visual Policy (Offline Q-Learning)'}
                        </span>
                        {displayedEvaluation.rlMetadata && (
                          <span className="text-[#22D3EE] tabular-nums">
                            Action: {displayedEvaluation.rlMetadata.selectedAction}
                          </span>
                        )}
                      </div>
                      {displayedEvaluation.rlMetadata && (
                        <p className="font-mono text-[11px] text-[#9298A5] tabular-nums">
                          State: {displayedEvaluation.rlMetadata.stateKey} · Q:{' '}
                          {displayedEvaluation.rlMetadata.qValueBefore.toFixed(3)} →{' '}
                          {displayedEvaluation.rlMetadata.qValueAfter.toFixed(3)} · Reward:{' '}
                          {displayedEvaluation.rlMetadata.reward >= 0
                            ? `+${displayedEvaluation.rlMetadata.reward}`
                            : displayedEvaluation.rlMetadata.reward}{' '}
                          · ε={displayedEvaluation.rlMetadata.epsilon} (Ep #
                          {displayedEvaluation.rlMetadata.totalEpisodes})
                        </p>
                      )}
                    </div>
                  )}

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div className="rounded-lg border border-white/10 bg-[#08090D] p-4">
                      <p className="text-xs text-[#9298A5]">
                        Parsed Answer ({displayedEvaluation.modelLabel})
                      </p>
                      <p className="mt-2 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
                        {displayedEvaluation.parsedAnswer || displayedEvaluation.modelResponse || '—'}
                      </p>
                      {displayedEvaluation.modelResponse &&
                        displayedEvaluation.parsedAnswer !== displayedEvaluation.modelResponse && (
                          <p className="mt-1 font-mono text-[11px] text-[#9298A5]">
                            Raw: &ldquo;{displayedEvaluation.modelResponse}&rdquo;
                          </p>
                        )}
                      <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-[#9298A5] tabular-nums">
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3.5 w-3.5" />
                          {displayedEvaluation.latencyMs} ms
                        </span>
                        <span>·</span>
                        <span>{displayedEvaluation.promptVersion}</span>
                        <span>·</span>
                        <span>{displayedEvaluation.isSample ? 'Sample Baseline' : 'Live Run'}</span>
                      </div>
                    </div>

                    <div className="rounded-lg border border-[#22D3EE]/30 bg-[#08090D] p-4">
                      <p className="text-xs text-[#22D3EE]">Verified Ground Truth</p>
                      <p className="mt-2 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
                        {selectedTask?.id === displayedEvaluation.taskId
                          ? selectedTask.groundTruth.answer
                          : displayedEvaluation.task?.groundTruth.answer ?? '—'}
                      </p>
                      <p className="mt-3 text-xs text-[#9298A5]">
                        {displayedEvaluation.validationNote}
                      </p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-5 sm:grid-cols-2">
                    <div>
                      <p className="text-xs font-medium text-[#9298A5]">Model Visual Reasoning</p>
                      <p className="mt-1.5 text-xs leading-relaxed text-[#F5F7FA]/90">
                        {displayedEvaluation.modelReasoning}
                      </p>
                    </div>
                    <div>
                      <p className="text-xs font-medium text-[#9298A5]">Observed Visual Evidence</p>
                      <p className="mt-1.5 text-xs leading-relaxed text-[#F5F7FA]/90">
                        {displayedEvaluation.observedEvidence}
                      </p>
                    </div>
                  </div>

                  <div className="mt-auto rounded-lg border border-white/[0.08] bg-[#08090D] p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-medium text-[#F5F7FA]">
                        {displayedEvaluation.failureCategory
                          ? `Failure Category: ${displayedEvaluation.failureCategory}`
                          : 'Verification Passed'}
                      </span>
                      <span className="font-mono text-[#9298A5]">
                        {displayedEvaluation.exactModelIdentifier} · {displayedEvaluation.complexityFactor}
                      </span>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-[#9298A5]">
                      {displayedEvaluation.failureAnalysis}
                    </p>
                    {displayedEvaluation.outcome !== 'correct' && (
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
                        <span className="text-[11px] text-[#9298A5]">
                          Need an offline verified answer without internet or API quota?
                        </span>
                        <button
                          type="button"
                          disabled={recoveringOffline}
                          onClick={() => void handleRecoverOffline(displayedEvaluation.taskId)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50 cursor-pointer"
                        >
                          {recoveringOffline ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Sparkles className="h-3.5 w-3.5" />
                          )}
                          <span>
                            {recoveringOffline
                              ? 'Recovering Offline...'
                              : 'Answer / Recover Offline (Local Multi-Branch RL)'}
                          </span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="flex flex-1 flex-col items-center justify-center py-16 text-center">
                  <p className="text-sm text-[#9298A5]">
                    Select a task and click Run Evaluation to test a vision-language model.
                  </p>
                </div>
              )}
            </div>
          </div>
        ) : (
          /* MULTI-MODEL COMPARISON RESEARCH MODE */
          <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-5 space-y-5">
              <div>
                <p className="text-xs font-medium text-[#9298A5]">
                  Select 2–4 Models (Identical Task Matrix)
                </p>
                <div className="mt-2.5 space-y-2">
                  {models.map((m) => {
                    const checked = compareModels.includes(m.id);
                    return (
                      <label
                        key={m.id}
                        className={`flex items-start gap-3 rounded-lg border p-3 text-xs cursor-pointer transition-colors ${
                          checked
                            ? 'border-[#8B5CF6]/60 bg-[#8B5CF6]/10'
                            : 'border-white/10 bg-[#08090D] hover:border-white/20'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleCompareModel(m.id)}
                          className="mt-0.5 accent-[#8B5CF6]"
                        />
                        <div>
                          <p className="font-semibold text-[#F5F7FA]">{m.label}</p>
                          <p className="mt-0.5 text-[#9298A5]">
                            {m.providerModel} · Thinking: {m.thinkingLevel}
                          </p>
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>

              <div>
                <p className="text-xs font-medium text-[#9298A5]">
                  Select 1–5 Identical Benchmark Tasks ({compareTasks.length} selected)
                </p>
                <div className="mt-2.5 max-h-56 overflow-y-auto space-y-1.5 pr-1">
                  {tasks.slice(0, 20).map((t) => {
                    const checked = compareTasks.includes(t.id);
                    return (
                      <label
                        key={t.id}
                        className={`flex items-center justify-between gap-3 rounded-lg border px-3 py-2 text-xs cursor-pointer ${
                          checked
                            ? 'border-[#22D3EE]/50 bg-[#22D3EE]/10'
                            : 'border-white/10 bg-[#08090D]'
                        }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleCompareTask(t.id)}
                            className="accent-[#22D3EE]"
                          />
                          <span className="truncate text-[#F5F7FA]">
                            {t.displayId} · {t.title}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-[#9298A5] capitalize shrink-0">
                          {t.difficulty}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>

              <label className="flex items-center gap-2 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#9298A5] cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoFallback}
                  onChange={(e) => setAutoFallback(e.target.checked)}
                  className="accent-amber-400"
                />
                <span>Auto-fallback to Local RL Policy if Gemini key/quota exhausted</span>
              </label>

              {error && (
                <div
                  role="alert"
                  className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
                >
                  {error}
                </div>
              )}

              <button
                type="button"
                disabled={running || compareModels.length < 2 || compareTasks.length === 0}
                onClick={handleRunComparison}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#22D3EE] px-4 py-3 text-sm font-semibold text-[#08090D] transition-all hover:bg-[#06B6D4] disabled:opacity-50 cursor-pointer"
              >
                {running ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>
                      Evaluating {compareModels.length} Models × {compareTasks.length} Tasks...
                    </span>
                  </>
                ) : (
                  <>
                    <GitCompare className="h-4 w-4" />
                    <span>
                      Compare {compareModels.length} Models on {compareTasks.length} Task(s)
                    </span>
                  </>
                )}
              </button>
            </div>

            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-7">
              <div className="flex items-center justify-between border-b border-white/[0.08] pb-4">
                <div>
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Controlled Multi-Model Matrix
                  </h3>
                  <p className="mt-0.5 text-xs text-[#9298A5]">
                    Identical images, prompts, and ground truth across every evaluated model
                  </p>
                </div>
                {comparisonResult && (
                  <span className="font-mono text-xs text-[#22D3EE] tabular-nums">
                    {comparisonResult.isCompleteMatrix ? 'Complete Matrix' : 'Partial Matrix'} (
                    {comparisonResult.completedCells}/{comparisonResult.expectedCells} cells)
                  </span>
                )}
              </div>

              {comparisonResult ? (
                <div className="mt-5 space-y-6">
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[#9298A5]">
                          <th className="py-2.5 pr-4 font-medium">Model</th>
                          <th className="py-2.5 px-3 text-right font-medium">Tasks (n)</th>
                          <th className="py-2.5 px-3 text-right font-medium">Accuracy</th>
                          <th className="py-2.5 px-3 text-right font-medium">Failure Rate</th>
                          <th className="py-2.5 pl-3 text-right font-medium">Avg Latency</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06]">
                        {comparisonResult.summary.map((row) => (
                          <tr key={row.modelId}>
                            <td className="py-3 pr-4 font-semibold text-[#F5F7FA]">
                              {row.modelLabel}
                            </td>
                            <td className="py-3 px-3 text-right font-mono text-[#9298A5] tabular-nums">
                              {row.evaluatedCount}/{row.totalSelectedTasks}
                            </td>
                            <td className="py-3 px-3 text-right font-mono font-bold text-[#22D3EE] tabular-nums">
                              {row.accuracy}%
                            </td>
                            <td className="py-3 px-3 text-right font-mono text-rose-300 tabular-nums">
                              {row.failureRate}%
                            </td>
                            <td className="py-3 pl-3 text-right font-mono text-[#9298A5] tabular-nums">
                              {row.avgLatencyMs} ms
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="space-y-2.5 border-t border-white/[0.08] pt-4">
                    <p className="text-xs font-medium text-[#9298A5]">Per-Task Evaluation Cells</p>
                    {comparisonResult.evaluations.map((ev) => (
                      <div
                        key={ev.id}
                        className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-white/[0.08] bg-[#08090D] px-3.5 py-2.5 text-xs"
                      >
                        <div className="min-w-0">
                          <span className="font-mono text-[#22D3EE]">
                            {ev.taskDisplayId ?? ev.taskId}
                          </span>{' '}
                          <span className="text-[#F5F7FA]">· {ev.modelLabel}</span>
                          <p className="mt-0.5 text-[11px] text-[#9298A5]">
                            Parsed: &ldquo;{ev.parsedAnswer || ev.modelResponse || '—'}&rdquo; vs
                            GT: &ldquo;{ev.task?.groundTruth.answer}&rdquo;
                          </p>
                        </div>
                        <OutcomeDisplay outcome={ev.outcome} />
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="flex h-64 items-center justify-center text-center text-sm text-[#9298A5]">
                  Select 2 or more models and at least 1 visual task to run a controlled comparison.
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
