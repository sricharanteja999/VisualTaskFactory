import { ArrowRight, BookOpen, Box, Compass } from 'lucide-react';
import type { BenchmarkAnalytics } from '../types/benchmark';

interface HeroSectionProps {
  analytics: BenchmarkAnalytics | null;
  onLaunchLab: () => void;
  onOpenVision: () => void;
  onExploreBenchmark: () => void;
  showGuide: boolean;
  onToggleGuide: () => void;
  enable3D: boolean;
  onToggle3D: () => void;
}

export function HeroSection({
  analytics,
  onLaunchLab,
  onOpenVision,
  onExploreBenchmark,
  showGuide,
  onToggleGuide,
  enable3D,
  onToggle3D,
}: HeroSectionProps) {
  const totalCorpusTasks = analytics ? analytics.liveTasks + analytics.sampleTasks : 0;
  const integrityPct =
    analytics && totalCorpusTasks > 0
      ? ((analytics.verifiedTasks / totalCorpusTasks) * 100).toFixed(1)
      : '—';

  return (
    <section
      id="hero"
      className="border-b border-white/[0.08] bg-gradient-to-b from-[#08090D]/45 via-[#08090D]/30 to-[#08090D]/75"
    >
      <div className="mx-auto max-w-[1400px] px-6 py-12 lg:py-16">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div>
            <p className="font-mono text-xs tracking-wider text-[#22D3EE]">
              SYNTHETIC VISUAL EXAMS · OPEN VISION DETECTION · MULTIMODAL EVALUATION
            </p>
            <h1 className="mt-2 font-display text-3xl font-bold tracking-tight text-[#F5F7FA] sm:text-4xl">
              Visual Task Factory
            </h1>
            <p className="mt-1.5 text-sm text-[#9298A5]">
              Generate deterministic visual tasks, detect real-world objects with bounding boxes, and measure multimodal reasoning accuracy.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onLaunchLab}
              className="inline-flex items-center gap-2 rounded-lg bg-[#8B5CF6] px-5 py-2.5 text-sm font-semibold text-white transition-colors duration-150 hover:bg-[#7C3AED] active:scale-[0.98] whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE]"
            >
              <span>Visual Lab</span>
              <ArrowRight className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={onOpenVision}
              className="inline-flex items-center gap-2 rounded-lg border border-[#22D3EE]/35 bg-[#22D3EE]/10 px-5 py-2.5 text-sm font-semibold text-[#22D3EE] transition-colors duration-150 hover:bg-[#22D3EE]/20 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE]"
            >
              <span>Open Vision</span>
            </button>

            <button
              type="button"
              onClick={onExploreBenchmark}
              className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-[#11131A] px-5 py-2.5 text-sm font-semibold text-[#F5F7FA] transition-colors duration-150 hover:border-[#22D3EE]/50 hover:bg-white/[0.06] whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE]"
            >
              <Compass className="h-4 w-4 text-[#22D3EE]" />
              <span>Analytics</span>
            </button>

            <button
              type="button"
              onClick={onToggleGuide}
              className={`inline-flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-semibold transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE] ${
                showGuide
                  ? 'border-[#22D3EE]/60 bg-[#22D3EE]/15 text-[#22D3EE]'
                  : 'border-white/15 bg-[#11131A]/90 text-[#9298A5] hover:border-[#22D3EE]/40 hover:text-[#F5F7FA]'
              }`}
            >
              <BookOpen className="h-4 w-4" />
              <span>{showGuide ? 'Hide Guide' : 'Site Guide'}</span>
            </button>

            <button
              type="button"
              onClick={onToggle3D}
              className={`inline-flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-semibold transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE] ${
                enable3D
                  ? 'border-[#8B5CF6]/60 bg-[#8B5CF6]/15 text-[#F5F7FA]'
                  : 'border-white/15 bg-[#11131A]/90 text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              <Box className="h-4 w-4 text-[#22D3EE]" />
              <span>{enable3D ? '3D On' : '3D Off'}</span>
            </button>
          </div>
        </div>

        {/* 4-Column Full-Width Live Snapshot Strip */}
        <div className="mt-10 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.08] md:grid-cols-4">
          <div className="bg-[#11131A]/90 px-6 py-5">
            <p className="text-xs text-[#9298A5]">Benchmark Corpus Tasks</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold text-[#F5F7FA] tabular-nums">
              {analytics ? totalCorpusTasks : '—'}
            </p>
            <p className="mt-1 text-xs text-[#9298A5] tabular-nums">
              {analytics
                ? `${analytics.liveTasks} live · ${analytics.sampleTasks} baseline · ${analytics.perturbedTasks} perturbed`
                : 'Loading corpus'}
            </p>
          </div>

          <div className="bg-[#11131A]/90 px-6 py-5">
            <p className="text-xs text-[#9298A5]">Evaluations ({analytics?.scope ?? 'live'})</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold text-[#F5F7FA] tabular-nums">
              {analytics ? analytics.totalEvaluations : '—'}
            </p>
            <p className="mt-1 text-xs text-[#9298A5] tabular-nums">
              {analytics
                ? `${analytics.liveEvaluations} live runs · ${analytics.sampleEvaluations} sample`
                : 'Loading runs'}
            </p>
          </div>

          <div className="bg-[#11131A]/90 px-6 py-5">
            <p className="text-xs text-[#9298A5]">Measured Accuracy</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold text-[#22D3EE] tabular-nums">
              {analytics
                ? analytics.totalEvaluations > 0
                  ? `${analytics.overallAccuracy}%`
                  : 'N/A'
                : '—'}
            </p>
            <p className="mt-1 text-xs text-[#9298A5] tabular-nums">
              {analytics
                ? analytics.totalEvaluations > 0
                  ? `n=${analytics.totalEvaluations} · 95% CI [${analytics.overallCI.low}%, ${analytics.overallCI.high}%]`
                  : 'Run a live eval in Arena'
                : 'Calculated from DB'}
            </p>
          </div>

          <div className="bg-[#11131A]/90 px-6 py-5">
            <p className="text-xs text-[#9298A5]">Task Integrity Verified</p>
            <p className="mt-1.5 font-mono text-2xl font-semibold text-[#8B5CF6] tabular-nums">
              {integrityPct === '—' ? '—' : `${integrityPct}%`}
            </p>
            <p className="mt-1 text-xs text-[#9298A5] tabular-nums">
              {analytics
                ? `${analytics.verifiedTasks} of ${totalCorpusTasks} passed 5-stage audit`
                : 'Auditing corpus'}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
