import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  AnalyticsScope,
  BenchmarkAnalytics,
  CorpusDiversityReport,
  FailureRecord,
  RLPolicyStats,
} from '../types/benchmark';

interface BenchmarkDashboardProps {
  analytics: BenchmarkAnalytics | null;
  diversity: CorpusDiversityReport | null;
  failures: FailureRecord[];
  scope: AnalyticsScope;
  onScopeChange: (scope: AnalyticsScope) => void;
  onInspectFailureTask?: (taskId: string) => void;
  rlStats?: RLPolicyStats | null;
  onTrainRl?: () => Promise<void>;
}

export function BenchmarkDashboard({
  analytics,
  diversity,
  failures,
  scope,
  onScopeChange,
  onInspectFailureTask,
  rlStats,
  onTrainRl,
}: BenchmarkDashboardProps) {
  const [trainingRl, setTrainingRl] = useState(false);
  const [rlError, setRlError] = useState<string | null>(null);

  const handleTrainClick = async () => {
    setTrainingRl(true);
    setRlError(null);
    try {
      if (onTrainRl) {
        await onTrainRl();
      } else {
        const res = await fetch('/api/v1/rl-policy/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rounds: 12 }),
        });
        if (!res.ok) throw new Error('Failed to run RL training batch');
      }
    } catch (err) {
      setRlError(err instanceof Error ? err.message : 'RL training failed');
    } finally {
      setTrainingRl(false);
    }
  };
  const hasEvals = (analytics?.totalEvaluations ?? 0) > 0;
  const gtIntegrity = analytics?.groundTruthIntegrity;
  const sharedComparison = analytics?.sharedTaskComparison;
  const hasRobustPairs = (analytics?.robustnessPairCount ?? 0) > 0;

  return (
    <section id="analytics" className="border-b border-white/[0.08] bg-[#08090D]/72 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-[#22D3EE]">
              06. Benchmark Analytics
            </p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Accuracy &amp; Confidence Analytics
            </h2>
            <p className="mt-1.5 text-sm text-[#9298A5]">
              Metrics calculated directly from SQLite records with Wilson 95% confidence intervals.
              {scope === 'live'
                ? ' Strictly live evaluations only (sample baseline excluded).'
                : scope === 'sample'
                  ? ' Clearly labeled sample baseline runs only.'
                  : ' Combined live evaluations and sample baseline runs.'}
            </p>
          </div>

          {/* 3-Way Scope Segmented Switcher */}
          <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] p-1 self-start lg:self-auto shrink-0">
            <button
              type="button"
              onClick={() => onScopeChange('live')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                scope === 'live'
                  ? 'bg-[#22D3EE] text-[#08090D] font-semibold'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              Live Evaluations
            </button>
            <button
              type="button"
              onClick={() => onScopeChange('sample')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                scope === 'sample'
                  ? 'bg-[#6366F1] text-white font-semibold'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              Sample Baseline
            </button>
            <button
              type="button"
              onClick={() => onScopeChange('all')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                scope === 'all'
                  ? 'bg-[#8B5CF6] text-white'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              All Results
            </button>
          </div>
        </div>

        {/* Top Verified KPI Grid */}
        <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-5">
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5">
            <p className="text-xs text-[#9298A5]">Overall Accuracy</p>
            <p className="mt-2 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
              {hasEvals ? `${analytics?.overallAccuracy ?? 0}%` : 'N/A'}
            </p>
            <p className="mt-1 text-[11px] font-mono text-[#9298A5] tabular-nums">
              {hasEvals && analytics
                ? `95% CI [${analytics.overallCI.low}%, ${analytics.overallCI.high}%]`
                : 'No runs in scope'}
            </p>
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5">
            <p className="text-xs text-[#9298A5]">Evaluated Runs (n)</p>
            <p className="mt-2 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
              {analytics?.totalEvaluations ?? 0}
            </p>
            <p className="mt-1 text-[11px] font-mono text-[#9298A5] tabular-nums">
              {analytics?.totalTasks ?? 0} tasks · {analytics?.liveTasks ?? 0} live
            </p>
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5">
            <p className="text-xs text-[#9298A5]">Robustness Retention</p>
            <p className="mt-2 font-mono text-2xl font-bold text-emerald-400 tabular-nums">
              {analytics?.robustnessRetention !== null && analytics?.robustnessRetention !== undefined
                ? `${analytics.robustnessRetention}%`
                : 'N/A'}
            </p>
            <p className="mt-1 text-[11px] font-mono text-[#9298A5] tabular-nums">
              {hasRobustPairs &&
              analytics?.originalPairAccuracy !== null &&
              analytics?.originalPairAccuracy !== undefined &&
              analytics?.perturbationAccuracy !== null &&
              analytics?.perturbationAccuracy !== undefined
                ? `${analytics.originalPairAccuracy}% → ${analytics.perturbationAccuracy}% (Δ ${(analytics.robustnessDrop ?? 0) > 0 ? `-${analytics.robustnessDrop}` : `+${Math.abs(analytics.robustnessDrop ?? 0)}`}%)`
                : `${analytics?.robustnessPairCount ?? 0} paired trials`}
            </p>
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5">
            <p className="text-xs text-[#9298A5]">Ground-Truth Integrity</p>
            <p className="mt-2 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
              {gtIntegrity ? `${gtIntegrity.verifiedPct}%` : 'N/A'}
            </p>
            <p className="mt-1 text-[11px] font-mono text-[#9298A5] tabular-nums">
              {gtIntegrity
                ? `${gtIntegrity.verifiedCount}/${gtIntegrity.totalCount} solver-verified`
                : `${analytics?.verifiedTasks ?? 0} verified`}
            </p>
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-5 col-span-2 lg:col-span-1">
            <p className="text-xs text-[#9298A5]">Errors &amp; Reliability</p>
            <p className="mt-2 font-mono text-2xl font-bold text-rose-400 tabular-nums">
              {analytics?.incorrectCount ?? 0} visual
            </p>
            <p className="mt-1 text-[11px] font-mono text-[#9298A5] tabular-nums">
              {analytics?.invalidResponseCount ?? 0} invalid · {analytics?.apiErrorCount ?? 0} API err ·{' '}
              {analytics?.avgLatencyMs ?? 0}ms
            </p>
          </div>
        </div>

        {!hasEvals ? (
          <div className="mt-8 rounded-xl border border-white/[0.08] bg-[#11131A] p-10 text-center">
            <p className="text-sm font-medium text-[#F5F7FA]">
              No {scope === 'live' ? 'live' : scope === 'sample' ? 'sample' : ''} evaluations
              recorded yet.
            </p>
            <p className="mt-1.5 text-xs text-[#9298A5]">
              Run an evaluation in the Model Evaluation Arena above or switch to &ldquo;Sample
              Baseline&rdquo; / &ldquo;All Results&rdquo; to inspect reference baseline data.
            </p>
          </div>
        ) : (
          <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Accuracy by Visual Category */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Accuracy by Visual Category
                </h3>
                <span className="font-mono text-xs text-[#9298A5] tabular-nums">
                  n={analytics?.totalEvaluations} · % verified
                </span>
              </div>
              <div className="mt-5 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={analytics?.byCategory ?? []}
                    margin={{ top: 8, right: 12, left: -16, bottom: 8 }}
                  >
                    <CartesianGrid stroke="#23283B" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: '#9298A5', fontSize: 11 }}
                      axisLine={{ stroke: '#23283B' }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: '#9298A5', fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                      contentStyle={{
                        backgroundColor: '#08090D',
                        borderColor: 'rgba(255,255,255,0.12)',
                        borderRadius: '8px',
                        color: '#F5F7FA',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="accuracy" name="Accuracy (%)" radius={[4, 4, 0, 0]} fill="#8B5CF6" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Accuracy by Difficulty */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Accuracy Degradation by Difficulty
                </h3>
                <span className="font-mono text-xs text-[#9298A5]">Easy → Expert</span>
              </div>
              <div className="mt-5 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={analytics?.byDifficulty ?? []}
                    margin={{ top: 8, right: 12, left: -16, bottom: 8 }}
                  >
                    <CartesianGrid stroke="#23283B" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: '#9298A5', fontSize: 12 }}
                      axisLine={{ stroke: '#23283B' }}
                      tickLine={false}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fill: '#9298A5', fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                      contentStyle={{
                        backgroundColor: '#08090D',
                        borderColor: 'rgba(255,255,255,0.12)',
                        borderRadius: '8px',
                        color: '#F5F7FA',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="accuracy" name="Accuracy (%)" radius={[4, 4, 0, 0]}>
                      {(analytics?.byDifficulty ?? []).map((entry, idx) => (
                        <Cell
                          key={entry.difficulty}
                          fill={
                            idx === 0
                              ? '#22D3EE'
                              : idx === 1
                                ? '#6366F1'
                                : idx === 2
                                  ? '#8B5CF6'
                                  : '#F43F5E'
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Model Comparison Matrix + Shared-Task Parity */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-7 space-y-5">
              <div className="flex items-center justify-between">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Model Comparison Matrix
                </h3>
                <span className="font-mono text-xs text-[#9298A5]">Wilson 95% CI</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.08] text-[#9298A5]">
                      <th className="py-2.5 pr-4 font-medium">Model</th>
                      <th className="py-2.5 px-3 font-medium text-right">n</th>
                      <th className="py-2.5 px-3 font-medium text-right">Accuracy</th>
                      <th className="py-2.5 px-3 font-medium text-right">95% CI</th>
                      <th className="py-2.5 px-3 font-medium text-right">Fail Rate</th>
                      <th className="py-2.5 pl-3 font-medium text-right">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {(analytics?.byModel ?? []).map((m) => (
                      <tr key={m.modelId} className="hover:bg-white/[0.02]">
                        <td className="py-3 pr-4 font-medium text-[#F5F7FA]">{m.modelLabel}</td>
                        <td className="py-3 px-3 text-right font-mono text-[#9298A5] tabular-nums">
                          {m.total}
                        </td>
                        <td className="py-3 px-3 text-right font-mono font-semibold text-[#22D3EE] tabular-nums">
                          {m.accuracy}%
                        </td>
                        <td className="py-3 px-3 text-right font-mono text-[#9298A5] tabular-nums">
                          [{m.ci.low}%, {m.ci.high}%]
                        </td>
                        <td className="py-3 px-3 text-right font-mono text-rose-300 tabular-nums">
                          {m.failureRate}%
                        </td>
                        <td className="py-3 pl-3 text-right font-mono text-[#9298A5] tabular-nums">
                          {m.avgLatencyMs} ms
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Shared-Task Apples-to-Apples Subset */}
              <div className="border-t border-white/[0.08] pt-4">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#F5F7FA]">
                    Shared-Task Controlled Comparison
                  </span>
                  <span className="font-mono text-[#9298A5] tabular-nums">
                    {sharedComparison?.sharedTaskCount ?? 0} shared task(s)
                  </span>
                </div>
                {sharedComparison && sharedComparison.sharedTaskCount > 0 ? (
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {sharedComparison.models.map((sm) => (
                      <div
                        key={sm.modelId}
                        className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-[#08090D] px-3 py-2 text-xs"
                      >
                        <span className="truncate pr-2 text-[#F5F7FA]">{sm.modelLabel}</span>
                        <span className="font-mono text-[#22D3EE] shrink-0 tabular-nums">
                          {sm.accuracy}% ({sm.correct}/{sm.total})
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="mt-1.5 text-xs text-[#9298A5]">
                    Compare 2+ models on the same task set in Model Evaluation Arena to populate
                    apples-to-apples shared-task parity.
                  </p>
                )}
              </div>
            </div>

            {/* Robustness Before-vs-After & Reasoning Error Profile */}
            <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-5 space-y-5">
              <div>
                <div className="flex items-center justify-between">
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Robustness: Original vs Perturbed
                  </h3>
                  <span className="font-mono text-xs text-[#9298A5] tabular-nums">
                    {analytics?.robustnessPairCount ?? 0} pairs
                  </span>
                </div>
                {hasRobustPairs ? (
                  <div className="mt-3 space-y-2.5 rounded-lg border border-white/[0.06] bg-[#08090D] p-3.5 text-xs">
                    <div>
                      <div className="flex justify-between">
                        <span className="text-[#9298A5]">Clean Original Baseline</span>
                        <span className="font-mono text-[#22D3EE] tabular-nums">
                          {analytics?.originalPairAccuracy ?? 0}%
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#11131A]">
                        <div
                          className="h-full rounded-full bg-[#22D3EE]"
                          style={{ width: `${analytics?.originalPairAccuracy ?? 0}%` }}
                        />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between">
                        <span className="text-[#9298A5]">Under Visual Perturbation</span>
                        <span className="font-mono text-[#8B5CF6] tabular-nums">
                          {analytics?.perturbationAccuracy ?? 0}%
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#11131A]">
                        <div
                          className="h-full rounded-full bg-[#8B5CF6]"
                          style={{ width: `${analytics?.perturbationAccuracy ?? 0}%` }}
                        />
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-[#9298A5]">
                    Run paired evaluations in Robustness Lab to measure clean-vs-perturbed retention.
                  </p>
                )}
              </div>

              <div className="border-t border-white/[0.08] pt-4">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Outcome Breakdown
                </h3>
                <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Visual Incorrect</p>
                    <p className="mt-1 text-sm font-semibold text-rose-400">
                      {analytics?.incorrectCount ?? 0}
                    </p>
                  </div>
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Invalid / Refusal</p>
                    <p className="mt-1 text-sm font-semibold text-amber-300">
                      {analytics?.invalidResponseCount ?? 0}
                    </p>
                  </div>
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Provider API Err</p>
                    <p className="mt-1 text-sm font-semibold text-[#9298A5]">
                      {analytics?.apiErrorCount ?? 0}
                    </p>
                  </div>
                </div>
              </div>

              <div className="border-t border-white/[0.08] pt-4">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Most Challenging Reasoning Types
                </h3>
                <div className="mt-3 space-y-2.5">
                  {(analytics?.challengingCategories ?? []).slice(0, 4).map((item) => (
                    <div key={item.reasoningCategory}>
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-[#F5F7FA]">{item.reasoningCategory}</span>
                        <span className="font-mono text-[#9298A5] tabular-nums">
                          {item.errorRate}% error (n={item.total})
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[#08090D]">
                        <div
                          className="h-full rounded-full bg-[#8B5CF6]"
                          style={{ width: `${Math.min(100, item.errorRate)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Task Diversity Coverage & Recent Failure Examples */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                Task Diversity &amp; Dedup Coverage
              </h3>
              <span className="font-mono text-xs text-[#22D3EE] tabular-nums">
                {diversity?.distinctTemplateCount ?? 0} templates · {diversity?.uniqueSeeds ?? 0} seeds
              </span>
            </div>

            {diversity ? (
              <div className="mt-4 space-y-4">
                <div className="grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Unique Images</p>
                    <p className="mt-1 text-sm font-semibold text-[#F5F7FA]">
                      {diversity.uniqueImageHashes}/{diversity.totalTasks}
                    </p>
                  </div>
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Dup Image Hashes</p>
                    <p
                      className={`mt-1 text-sm font-semibold ${
                        diversity.duplicateImageHashCount === 0
                          ? 'text-emerald-400'
                          : 'text-amber-300'
                      }`}
                    >
                      {diversity.duplicateImageHashCount}
                    </p>
                  </div>
                  <div className="rounded border border-white/[0.06] bg-[#08090D] p-2.5">
                    <p className="text-[11px] text-[#9298A5]">Dup Questions</p>
                    <p
                      className={`mt-1 text-sm font-semibold ${
                        diversity.duplicateQuestionCount === 0
                          ? 'text-emerald-400'
                          : 'text-amber-300'
                      }`}
                    >
                      {diversity.duplicateQuestionCount}
                    </p>
                  </div>
                </div>

                <div className="space-y-2">
                  <p className="text-xs font-medium text-[#9298A5]">Category Distribution</p>
                  {diversity.categoryCoverage.map((cat) => (
                    <div key={cat.category}>
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-[#F5F7FA]">{cat.label}</span>
                        <span className="font-mono text-[#9298A5] tabular-nums">
                          {cat.count} ({cat.percentage}%)
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[#08090D]">
                        <div
                          className="h-full rounded-full bg-[#22D3EE]"
                          style={{ width: `${Math.min(100, cat.percentage)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {diversity.templateCoverage.length > 0 && (
                  <div className="border-t border-white/[0.08] pt-3">
                    <p className="text-xs font-medium text-[#9298A5]">
                      Active Reasoning Templates (Top 6)
                    </p>
                    <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2 text-xs">
                      {diversity.templateCoverage.slice(0, 6).map((tpl) => (
                        <div
                          key={tpl.templateId}
                          className="flex items-center justify-between rounded border border-white/[0.06] bg-[#08090D] px-2.5 py-1.5 font-mono"
                        >
                          <span className="truncate pr-2 text-[#F5F7FA]">{tpl.templateId}</span>
                          <span className="text-[#22D3EE] tabular-nums shrink-0">{tpl.count}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <p className="mt-4 text-xs text-[#9298A5]">Loading diversity telemetry...</p>
            )}
          </div>

          <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                Recent Failure Examples
              </h3>
              <a
                href="#failures"
                className="font-mono text-xs text-[#22D3EE] hover:underline"
              >
                Open Failure Studio →
              </a>
            </div>

            {failures.length === 0 ? (
              <div className="mt-6 rounded-lg border border-white/[0.06] bg-[#08090D] p-8 text-center">
                <p className="text-xs text-[#9298A5]">
                  No failure records in the selected scope.
                </p>
              </div>
            ) : (
              <div className="mt-4 space-y-3">
                {failures.slice(0, 3).map((f) => (
                  <div
                    key={f.id}
                    className="flex flex-col gap-3 rounded-lg border border-white/[0.06] bg-[#08090D] p-3 sm:flex-row sm:items-center"
                  >
                    <img
                      src={`/api/tasks/${encodeURIComponent(f.taskId)}/image.png`}
                      alt={f.taskDisplayId}
                      className="h-16 w-24 shrink-0 rounded border border-white/10 object-cover bg-[#11131A]"
                    />
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-mono font-semibold text-[#F5F7FA]">
                          {f.taskDisplayId}
                        </span>
                        <span className="font-mono text-[11px] text-rose-400">
                          {f.failureCategory}
                        </span>
                      </div>
                      <p className="truncate text-xs text-[#9298A5]">
                        {f.task?.question ?? f.observedPatternNote}
                      </p>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                        <span className="text-[#9298A5]">
                          GT: <strong className="text-emerald-400">{f.groundTruth}</strong> · Pred:{' '}
                          <strong className="text-rose-300">{f.parsedAnswer || 'empty'}</strong>
                        </span>
                        {onInspectFailureTask && (
                          <button
                            type="button"
                            onClick={() => onInspectFailureTask(f.taskId)}
                            className="text-[#22D3EE] hover:underline cursor-pointer"
                          >
                            Retest →
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Offline RL Visual Policy & Validation Evidence */}
        <div className="mt-8 rounded-xl border border-white/[0.08] bg-[#11131A] p-6">
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                  Offline RL Visual Policy &amp; Validation Evidence
                </h3>
                <span className="font-mono text-[11px] text-[#22D3EE]">
                  local-rl-visual-policy-v1 · zero-API CV + Q-learning
                </span>
              </div>
              <p className="mt-1 text-xs text-[#9298A5]">
                Tabular Q-learning policy selecting pure-visual SVG/pixel perception strategies without
                external API keys or quota usage, paired with deterministic ground-truth parity evidence.
              </p>
            </div>

            <button
              type="button"
              onClick={handleTrainClick}
              disabled={trainingRl}
              className="inline-flex items-center justify-center rounded-lg border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-4 py-2 text-xs font-semibold text-[#22D3EE] transition-colors hover:bg-[#22D3EE]/20 disabled:opacity-50 cursor-pointer shrink-0"
            >
              {trainingRl ? 'Training RL Policy...' : 'Train RL Policy (+12 Episodes)'}
            </button>
          </div>

          {rlError && (
            <p className="mt-3 text-xs text-rose-300">{rlError}</p>
          )}

          <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-5 font-mono tabular-nums">
            <div className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3">
              <p className="text-[11px] text-[#9298A5]">RL Episodes</p>
              <p className="mt-1 text-lg font-bold text-[#F5F7FA]">
                {rlStats?.totalEpisodes ?? 0}
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3">
              <p className="text-[11px] text-[#9298A5]">Policy Win Rate</p>
              <p className="mt-1 text-lg font-bold text-emerald-400">
                {rlStats && rlStats.totalEpisodes > 0 ? `${rlStats.overallWinRatePct}%` : 'N/A'}
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3">
              <p className="text-[11px] text-[#9298A5]">Mean Reward</p>
              <p className="mt-1 text-lg font-bold text-[#22D3EE]">
                {rlStats && rlStats.totalEpisodes > 0 ? rlStats.avgReward.toFixed(2) : '0.00'}
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3">
              <p className="text-[11px] text-[#9298A5]">Epsilon (ε)</p>
              <p className="mt-1 text-lg font-bold text-[#8B5CF6]">
                {rlStats ? rlStats.currentEpsilon.toFixed(3) : '0.250'}
              </p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3 col-span-2 sm:col-span-1">
              <p className="text-[11px] text-[#9298A5]">Learned States</p>
              <p className="mt-1 text-lg font-bold text-[#F5F7FA]">
                {rlStats?.distinctStates ?? 0}
              </p>
            </div>
          </div>

          {rlStats && rlStats.actionSummary.length > 0 ? (
            <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {rlStats.actionSummary.map((act) => (
                <div
                  key={act.actionId}
                  className="rounded-lg border border-white/[0.06] bg-[#08090D] p-3 text-xs"
                >
                  <p className="font-mono text-[11px] font-semibold text-[#F5F7FA] truncate">
                    {act.actionId}
                  </p>
                  <div className="mt-1.5 flex items-center justify-between font-mono text-[11px] tabular-nums">
                    <span className="text-emerald-400">{act.winRatePct}% win</span>
                    <span className="text-[#9298A5]">
                      {act.visits} ep · Q={act.avgQValue.toFixed(2)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="mt-4 text-xs text-[#9298A5]">
              Click &ldquo;Train RL Policy (+12 Episodes)&rdquo; or run an offline RL evaluation in Eval
              Arena to populate per-strategy Q-values and convergence metrics.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
