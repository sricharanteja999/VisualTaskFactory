import { ArrowRight, BookOpen, ChevronLeft, ChevronRight, X } from 'lucide-react';
import { useState } from 'react';

interface GuideSectionItem {
  number: string;
  sectionId: string;
  shortLabel: string;
  title: string;
  whatItDoes: string;
  tryFirst: string;
}

const GUIDE_SECTIONS: GuideSectionItem[] = [
  {
    number: '01',
    sectionId: 'visual-lab',
    shortLabel: 'Visual Lab',
    title: '01. Visual Lab — Create Synthetic Visual Tasks',
    whatItDoes:
      'Generates charts, tables, geometric shapes, spatial grids, and flowcharts with guaranteed-visible questions, exact ground-truth answers, and independent Python solver ZIP exports.',
    tryFirst: 'Pick a category & scenario (e.g. Tourism Bar Chart), click Generate, and inspect the 4-pillar grounding audit.',
  },
  {
    number: '02',
    sectionId: 'open-vision',
    shortLabel: 'Open Vision',
    title: '02. Open Vision Studio — Detect Objects, Empty Bays & L×B×H',
    whatItDoes:
      'Detects factory equipment, vehicles, boxes, empty bays/slots, roofs, docks, humans, dogs, phones, bottles, pens, and garments with calibrated physical Length × Breadth × Height—from photos or Live Camera, even offline.',
    tryFirst: 'Select a sample scene or start Live Camera, click Identify Everything & Measure, then click Save Frame + Boxes to CV Training Set.',
  },
  {
    number: '03',
    sectionId: 'cv-training',
    shortLabel: 'CV Training',
    title: '03. CV Development & Training — Real vs. Synthetic Loop',
    whatItDoes:
      'Evaluates custom detector weights on an isolated held-out test split, benchmarks Real-Only vs. Synthetic-Only vs. Combined training, fills weak conditions (low light, occlusion, clutter), and exports COCO/YOLO/KITTI.',
    tryFirst: 'Click Run Real vs. Synthetic Ablation, then click Auto-Fill Gaps & Retrain to watch held-out accuracy improve.',
  },
  {
    number: '04',
    sectionId: 'eval-arena',
    shortLabel: 'Eval Arena',
    title: '04. Evaluation Arena — Test Models & Offline RL Policy',
    whatItDoes:
      'Runs Gemini models, your Custom Trained CV Model, or the offline Local RL Visual Policy on any benchmark task, parses their answer, and scores correctness against ground truth.',
    tryFirst: 'Select any task and run an evaluation, or click Train RL Batch to update the offline Q-learning policy.',
  },
  {
    number: '05',
    sectionId: 'robustness',
    shortLabel: 'Robustness',
    title: '05. Robustness Lab — Stress-Test & Adversarial Mutations',
    whatItDoes:
      'Applies controlled visual perturbations (blur, noise, low resolution, contrast shifts, clutter) and adversarial mutations to measure accuracy retention under degradation.',
    tryFirst: 'Pick a task and apply a perturbation such as Reduced Resolution or Mild Blur, then compare accuracy before vs. after.',
  },
  {
    number: '06',
    sectionId: 'analytics',
    shortLabel: 'Analytics',
    title: '06. Benchmark Analytics — Accuracy, Diversity & RL Metrics',
    whatItDoes:
      'Aggregates live vs. baseline evaluation accuracy with 95% confidence intervals, shared-task model comparison, corpus uniqueness checks, and offline RL policy performance.',
    tryFirst: 'Switch between Live Evaluations and Baseline Sample scopes to inspect verified ground-truth and diversity metrics.',
  },
  {
    number: '07',
    sectionId: 'dataset',
    shortLabel: 'Dataset',
    title: '07. Dataset Explorer — Browse & Reuse Saved Tasks',
    whatItDoes:
      'Search, filter, and paginate every synthetic and perturbed visual task stored in SQLite, reopen any task in Visual Lab, or send it to Eval Arena.',
    tryFirst: 'Filter by category or difficulty and click Load in Lab or Test in Arena on any saved task.',
  },
  {
    number: '08',
    sectionId: 'failures',
    shortLabel: 'Failures',
    title: '08. Failure Analysis — Diagnose & Recover Offline',
    whatItDoes:
      'Lists model errors categorized by failure mode (numerical reading, counting, spatial, parsing), lets you run failure diagnostics, and recovers missed tasks using the offline Local RL policy.',
    tryFirst: 'Inspect any failed task card and click Recover Offline (Local RL) to solve it without an API key.',
  },
];

interface SiteGuideBarProps {
  visible: boolean;
  onSkip: () => void;
  onJumpToSection: (sectionId: string) => void;
}

export function SiteGuideBar({ visible, onSkip, onJumpToSection }: SiteGuideBarProps) {
  const [stepIndex, setStepIndex] = useState(0);

  if (!visible) return null;

  const current = GUIDE_SECTIONS[stepIndex];
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === GUIDE_SECTIONS.length - 1;

  return (
    <section
      aria-label="Website Guide"
      className="border-b border-white/[0.08] bg-[#0B0D14]/76"
    >
      <div className="mx-auto max-w-[1400px] px-6 py-6">
        <div className="animate-guide-enter rounded-xl border border-[#22D3EE]/30 bg-[#11131A] p-5 sm:p-6">
          {/* Header row with Skip button */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-4">
            <div className="flex items-center gap-2.5">
              <BookOpen className="h-4 w-4 text-[#22D3EE] shrink-0" />
              <span className="font-display text-sm font-semibold text-[#F5F7FA]">
                Website Guide — What Is What
              </span>
              <span className="font-mono text-xs text-[#9298A5] tabular-nums">
                · Step {stepIndex + 1} of {GUIDE_SECTIONS.length}
              </span>
            </div>

            <button
              type="button"
              onClick={onSkip}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#08090D] px-3 py-1.5 text-xs font-medium text-[#9298A5] hover:border-white/30 hover:text-[#F5F7FA] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
              <span>Skip Guide</span>
            </button>
          </div>

          {/* Clickable 8-section step selector */}
          <div className="mt-4 flex flex-wrap gap-1.5">
            {GUIDE_SECTIONS.map((item, idx) => {
              const active = idx === stepIndex;
              return (
                <button
                  key={item.sectionId}
                  type="button"
                  onClick={() => setStepIndex(idx)}
                  className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-[#22D3EE] bg-[#22D3EE]/15 text-[#22D3EE]'
                      : 'border-white/10 bg-[#08090D] text-[#9298A5] hover:text-[#F5F7FA]'
                  }`}
                >
                  <span className="font-mono tabular-nums mr-1.5">{item.number}</span>
                  <span>{item.shortLabel}</span>
                </button>
              );
            })}
          </div>

          {/* Active section explanation */}
          <div className="mt-5 flex flex-col justify-between gap-5 lg:flex-row lg:items-end">
            <div key={current.sectionId} className="animate-step-enter space-y-1.5 max-w-3xl">
              <h2 className="font-display text-lg font-semibold text-[#F5F7FA]">
                {current.title}
              </h2>
              <p className="text-sm text-[#9298A5] leading-relaxed">{current.whatItDoes}</p>
              <p className="text-xs text-[#22D3EE] pt-1">
                <span className="font-semibold text-[#F5F7FA]">Try first: </span>
                {current.tryFirst}
              </p>
            </div>

            {/* Navigation + Jump + Skip actions */}
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                disabled={isFirst}
                onClick={() => setStepIndex((i) => Math.max(0, i - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-white/25 disabled:opacity-40 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                <span>Back</span>
              </button>

              <button
                type="button"
                onClick={() => onJumpToSection(current.sectionId)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#8B5CF6] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#7C3AED] whitespace-nowrap shrink-0 cursor-pointer"
              >
                <span>Go to {current.shortLabel}</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>

              {!isLast ? (
                <button
                  type="button"
                  onClick={() => setStepIndex((i) => Math.min(GUIDE_SECTIONS.length - 1, i + 1))}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#22D3EE] px-3.5 py-2 text-xs font-semibold text-[#08090D] hover:bg-[#06B6D4] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>Next</span>
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onSkip}
                  className="inline-flex items-center gap-1 rounded-lg bg-emerald-400 px-3.5 py-2 text-xs font-semibold text-[#08090D] hover:bg-emerald-300 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>Finish &amp; Hide</span>
                </button>
              )}

              <button
                type="button"
                onClick={onSkip}
                className="rounded-lg border border-white/10 px-3 py-2 text-xs font-medium text-[#9298A5] hover:text-[#F5F7FA] whitespace-nowrap shrink-0 cursor-pointer"
              >
                Skip
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
