import {
  ArrowRight,
  CheckCircle2,
  Download,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Target,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import type {
  CvAblationComparisonResult,
  CvApplicationDomain,
  CvConditionTag,
  CvDatasetSampleRecord,
  CvDatasetSplit,
  CvEvaluationReport,
  CvTrainedModelSummary,
  CvTrainingRegime,
} from '../types/benchmark';

interface CvDevelopmentStudioProps {
  id?: string;
  refreshSignal?: number;
  onModelUpdated?: () => Promise<void> | void;
}

interface OverviewPayload {
  samples: CvDatasetSampleRecord[];
  activeModel: CvTrainedModelSummary;
  latestReport: CvEvaluationReport;
  stats: {
    totalSamples: number;
    trainSamplesCount: number;
    heldOutSamplesCount: number;
    realTrainCount: number;
    syntheticTrainCount: number;
    totalAnnotations: number;
  };
}

interface RemediationSummary {
  beforeAcc: number;
  afterAcc: number;
  improvementPct: number;
  generatedCount: number;
}

const DOMAIN_OPTIONS: Array<{ id: CvApplicationDomain; label: string }> = [
  { id: 'warehouse_automation', label: 'Warehouse Automation' },
  { id: 'manufacturing_inspection', label: 'Manufacturing Inspection' },
  { id: 'robotic_detection', label: 'Robotic Object Detection' },
  { id: 'industrial_parts', label: 'Industrial Parts & Yard' },
];

const CONDITION_OPTIONS: Array<{ id: CvConditionTag; label: string }> = [
  { id: 'low_light', label: 'Low Light / Night Shift' },
  { id: 'partial_occlusion', label: 'Partial Occlusion' },
  { id: 'viewpoint_shift', label: 'Viewpoint Shift' },
  { id: 'cluttered_scene', label: 'Cluttered Scene' },
  { id: 'standard', label: 'Standard Illumination' },
];

const ALL_CLASS_OPTIONS = [
  'roof_structure',
  'loading_dock',
  'forklift',
  'truck',
  'cardboard_box',
  'pallet_stack',
  'storage_rack',
  'empty_bay',
  'human',
  'dog',
  'smartphone',
  'bottle',
  'pen',
  'clothes_garment',
];

const WORKFLOW_STEPS = [
  { num: '1', title: 'Evaluate', detail: 'Held-out split' },
  { num: '2', title: 'Find Gaps', detail: 'Weak conditions' },
  { num: '3', title: 'Generate', detail: 'Targeted synthetic' },
  { num: '4', title: 'Retrain', detail: 'Update weights' },
  { num: '5', title: 'Validate', detail: 'Re-test held-out' },
];

function formatRegimeLabel(regime: CvTrainingRegime): string {
  if (regime === 'real_only') return 'Real-Only Baseline';
  if (regime === 'synthetic_only') return 'Synthetic-Only';
  return 'Combined (Real + Synthetic)';
}

function formatConditionLabel(cond: CvConditionTag): string {
  return cond.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

function boxColorForGroup(group: string): string {
  if (group === 'empty_space') return '#10B981';
  if (group === 'vehicle') return '#8B5CF6';
  if (group === 'box_cargo') return '#F59E0B';
  if (group === 'rack_structure') return '#22D3EE';
  if (group === 'person') return '#F43F5E';
  if (group === 'animal') return '#EC4899';
  return '#3B82F6';
}

export function CvDevelopmentStudio({
  id = 'cv-training',
  refreshSignal = 0,
  onModelUpdated,
}: CvDevelopmentStudioProps) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [samples, setSamples] = useState<CvDatasetSampleRecord[]>([]);
  const [activeModel, setActiveModel] = useState<CvTrainedModelSummary | null>(null);
  const [latestReport, setLatestReport] = useState<CvEvaluationReport | null>(null);
  const [ablation, setAblation] = useState<CvAblationComparisonResult | null>(null);
  const [remediationNote, setRemediationNote] = useState<RemediationSummary | null>(null);

  // Action states
  const [runningTrain, setRunningTrain] = useState(false);
  const [runningAblation, setRunningAblation] = useState(false);
  const [runningRemediation, setRunningRemediation] = useState(false);
  const [runningGenerate, setRunningGenerate] = useState(false);

  // Controls
  const [trainRegime, setTrainRegime] = useState<CvTrainingRegime>('combined');
  const [genDomain, setGenDomain] = useState<CvApplicationDomain>('warehouse_automation');
  const [genCondition, setGenCondition] = useState<CvConditionTag>('low_light');
  const [genSplit, setGenSplit] = useState<CvDatasetSplit>('train');
  const [genCount, setGenCount] = useState<number>(2);
  const [selectedClasses, setSelectedClasses] = useState<string[]>([
    'roof_structure',
    'loading_dock',
    'forklift',
    'empty_bay',
  ]);

  // Inspector state
  const [sampleFilter, setSampleFilter] = useState<
    'all' | 'train' | 'held_out_test' | 'real' | 'synthetic'
  >('all');
  const [selectedSampleId, setSelectedSampleId] = useState<string>('');
  const [showPolygons, setShowPolygons] = useState<boolean>(true);
  const [activeStepIndex, setActiveStepIndex] = useState<number>(0);

  const loadOverview = useCallback(async () => {
    try {
      const res = await fetch('/api/v1/cv-dev/overview');
      if (!res.ok) throw new Error('Unable to load CV development workspace');
      const data = (await res.json()) as OverviewPayload;
      setSamples(data.samples ?? []);
      setActiveModel(data.activeModel ?? null);
      setLatestReport(data.latestReport ?? null);
      setSelectedSampleId((prev) =>
        prev && (data.samples ?? []).some((s) => s.id === prev)
          ? prev
          : data.samples?.[0]?.id ?? '',
      );
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch CV overview');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview, refreshSignal]);

  const handleTrainRegime = async () => {
    setRunningTrain(true);
    setActiveStepIndex(3);
    setError(null);
    try {
      const res = await fetch('/api/v1/cv-dev/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ regime: trainRegime, epochs: 50 }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || 'Training failed');
      setLatestReport(json.report as CvEvaluationReport);
      setActiveModel(json.activeModel as CvTrainedModelSummary);
      setActiveStepIndex(4);
      if (onModelUpdated) await onModelUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model training failed');
    } finally {
      setRunningTrain(false);
    }
  };

  const handleRunAblation = async () => {
    setRunningAblation(true);
    setActiveStepIndex(0);
    setError(null);
    try {
      const res = await fetch('/api/v1/cv-dev/ablation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 50 }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || 'Ablation comparison failed');
      const comp = json.comparison as CvAblationComparisonResult;
      setAblation(comp);
      setLatestReport(comp.combined);
      if (json.activeModel) setActiveModel(json.activeModel as CvTrainedModelSummary);
      setActiveStepIndex(1);
      if (onModelUpdated) await onModelUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Real vs. Synthetic ablation failed');
    } finally {
      setRunningAblation(false);
    }
  };

  const handleAutoRemediateGaps = async () => {
    setRunningRemediation(true);
    setActiveStepIndex(2);
    setError(null);
    try {
      const res = await fetch('/api/v1/cv-dev/remediate-gaps', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ maxGenerated: 4, epochs: 55 }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || 'Closed-loop remediation failed');
      setLatestReport(json.afterReport as CvEvaluationReport);
      if (json.activeModel) setActiveModel(json.activeModel as CvTrainedModelSummary);
      if (Array.isArray(json.samples)) {
        setSamples(json.samples as CvDatasetSampleRecord[]);
      }
      if (Array.isArray(json.generatedSamples) && json.generatedSamples.length > 0) {
        setSelectedSampleId(json.generatedSamples[0].id);
      }
      setRemediationNote({
        beforeAcc: json.beforeReport.macroAccuracyPct,
        afterAcc: json.afterReport.macroAccuracyPct,
        improvementPct: json.improvementPct,
        generatedCount: (json.generatedSamples ?? []).length,
      });
      setActiveStepIndex(4);
      if (onModelUpdated) await onModelUpdated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Gap remediation failed');
    } finally {
      setRunningRemediation(false);
    }
  };

  const handleGenerateTargetedSamples = async () => {
    setRunningGenerate(true);
    setActiveStepIndex(2);
    setError(null);
    try {
      const res = await fetch('/api/v1/cv-dev/samples/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain: genDomain,
          conditionTag: genCondition,
          split: genSplit,
          count: genCount,
          targetClasses: selectedClasses,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || 'Scene generation failed');
      if (Array.isArray(json.samples)) {
        setSamples(json.samples as CvDatasetSampleRecord[]);
      }
      if (Array.isArray(json.createdSamples) && json.createdSamples.length > 0) {
        setSelectedSampleId(json.createdSamples[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate targeted scenes');
    } finally {
      setRunningGenerate(false);
    }
  };

  const toggleClassChip = (cls: string) => {
    setSelectedClasses((prev) =>
      prev.includes(cls)
        ? prev.length > 1
          ? prev.filter((item) => item !== cls)
          : prev
        : [...prev.slice(-4), cls],
    );
  };

  const filteredSamples = useMemo(() => {
    return samples.filter((s) => {
      if (sampleFilter === 'train') return s.split === 'train';
      if (sampleFilter === 'held_out_test') return s.split === 'held_out_test';
      if (sampleFilter === 'real') return s.sourceType === 'real';
      if (sampleFilter === 'synthetic') return s.sourceType === 'synthetic';
      return true;
    });
  }, [samples, sampleFilter]);

  const activeSample =
    filteredSamples.find((s) => s.id === selectedSampleId) ??
    samples.find((s) => s.id === selectedSampleId) ??
    filteredSamples[0] ??
    null;

  const splitSummary = useMemo(() => {
    const train = samples.filter((s) => s.split === 'train');
    const heldOut = samples.filter((s) => s.split === 'held_out_test');
    return {
      trainTotal: train.length,
      trainReal: train.filter((s) => s.sourceType === 'real').length,
      trainSynth: train.filter((s) => s.sourceType === 'synthetic').length,
      heldOutTotal: heldOut.length,
    };
  }, [samples]);

  return (
    <section id={id} className="border-b border-white/[0.08] bg-[#08090D]/72 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        {/* Section Header */}
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div>
            <p className="text-xs font-medium text-[#22D3EE]">
              03. Computer Vision Development &amp; Training
            </p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl max-w-2xl">
              Find the Gap. Generate Better Data. Test Again.
            </h2>
            <p className="mt-1.5 max-w-2xl text-sm text-[#9298A5]">
              Closed-loop training pipeline combining sparse real captures with targeted synthetic
              scenes across lighting, occlusion, viewpoint, and clutter—validated against an isolated
              held-out test split before updating custom offline detection weights.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <a
              href="/api/v1/cv-dev/export?format=coco"
              download="cv_dataset_coco.json"
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#11131A] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-[#22D3EE]/50 transition-colors whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5 text-[#22D3EE]" />
              <span>Export COCO</span>
            </a>
            <a
              href="/api/v1/cv-dev/export?format=yolo"
              download="cv_dataset_yolo.txt"
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#11131A] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-[#22D3EE]/50 transition-colors whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5 text-[#A78BFA]" />
              <span>Export YOLO</span>
            </a>
            <a
              href="/api/v1/cv-dev/export?format=kitti"
              download="cv_dataset_kitti.txt"
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#11131A] px-3 py-2 text-xs font-medium text-[#F5F7FA] hover:border-[#22D3EE]/50 transition-colors whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              <span>Export KITTI</span>
            </a>
          </div>
        </div>

        {/* 5-Step Closed-Loop Workflow Bar */}
        <div className="mt-8 grid grid-cols-2 gap-3 sm:grid-cols-5">
          {WORKFLOW_STEPS.map((step, idx) => {
            const isCurrent = idx === activeStepIndex;
            return (
              <div
                key={step.num}
                className={`rounded-lg border px-4 py-3 transition-colors ${
                  isCurrent
                    ? 'border-[#22D3EE]/50 bg-[#11131A]'
                    : 'border-white/[0.08] bg-[#11131A]/70'
                }`}
              >
                <div className="flex items-center justify-between text-xs text-[#9298A5]">
                  <span className="font-mono tabular-nums">Step {step.num}</span>
                  {idx < WORKFLOW_STEPS.length - 1 && (
                    <ArrowRight className="h-3.5 w-3.5 text-[#9298A5]/50 hidden sm:block" />
                  )}
                </div>
                <p className="mt-1 font-display text-sm font-semibold text-[#F5F7FA]">
                  {step.title}
                </p>
                <p className="text-xs text-[#9298A5]">{step.detail}</p>
              </div>
            );
          })}
        </div>

        {error && (
          <div
            role="alert"
            className="mt-6 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        {remediationNote && (
          <div className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
            <div className="flex items-center gap-2.5">
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
              <span>
                Closed-loop update complete: generated{' '}
                <strong className="font-mono tabular-nums">{remediationNote.generatedCount}</strong>{' '}
                targeted training scenes and retrained weights offline.
              </span>
            </div>
            <div className="font-mono text-xs tabular-nums">
              Held-Out Accuracy: {remediationNote.beforeAcc}% →{' '}
              <strong className="text-emerald-300">{remediationNote.afterAcc}%</strong> (
              {remediationNote.improvementPct >= 0 ? '+' : ''}
              {remediationNote.improvementPct}%)
            </div>
          </div>
        )}

        {loading ? (
          <div className="mt-8 h-80 animate-pulse rounded-xl border border-white/[0.08] bg-[#11131A]" />
        ) : (
          <>
            {/* Active Custom Model Telemetry & Primary Loop Actions */}
            <div className="mt-6 rounded-xl border border-white/[0.08] bg-[#11131A] p-6">
              <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-center">
                <div className="grid grid-cols-2 gap-6 sm:grid-cols-5 flex-1">
                  <div>
                    <p className="text-xs text-[#9298A5]">Held-Out Accuracy</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
                      {activeModel ? `${activeModel.heldOutAccuracyPct}%` : '—'}
                    </p>
                    <p className="mt-0.5 text-xs text-[#9298A5]">
                      {activeModel ? formatRegimeLabel(activeModel.activeRegime) : '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-[#9298A5]">Mean IoU</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
                      {activeModel ? activeModel.meanIoU.toFixed(2) : '—'}
                    </p>
                    <p className="mt-0.5 text-xs text-[#9298A5]">Tight box fit</p>
                  </div>
                  <div>
                    <p className="text-xs text-[#9298A5]">Training Loss</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
                      {activeModel ? activeModel.trainLoss.toFixed(3) : '—'}
                    </p>
                    <p className="mt-0.5 text-xs text-[#9298A5] font-mono tabular-nums">
                      {activeModel ? `${activeModel.epochs} epochs` : '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-[#9298A5]">Train Corpus</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-[#F5F7FA] tabular-nums">
                      {splitSummary.trainTotal}
                    </p>
                    <p className="mt-0.5 text-xs text-[#9298A5] tabular-nums">
                      {splitSummary.trainReal} real · {splitSummary.trainSynth} synth
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-[#9298A5]">Held-Out Split</p>
                    <p className="mt-1 font-mono text-2xl font-bold text-emerald-400 tabular-nums">
                      {splitSummary.heldOutTotal}
                    </p>
                    <p className="mt-0.5 text-xs text-[#9298A5]">
                      {activeModel?.trainedClasses.length ?? 0} classes tracked
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                  <select
                    aria-label="Training regime"
                    value={trainRegime}
                    onChange={(e) => setTrainRegime(e.target.value as CvTrainingRegime)}
                    className="rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                  >
                    <option value="combined">Combined (Real + Synth)</option>
                    <option value="real_only">Real-Only</option>
                    <option value="synthetic_only">Synthetic-Only</option>
                  </select>

                  <button
                    type="button"
                    disabled={runningTrain}
                    onClick={handleTrainRegime}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-[#08090D] px-3.5 py-2 text-xs font-semibold text-[#F5F7FA] hover:border-[#22D3EE]/60 disabled:opacity-60 whitespace-nowrap cursor-pointer"
                  >
                    {runningTrain ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-[#22D3EE]" />
                    ) : (
                      <Play className="h-3.5 w-3.5 text-[#22D3EE]" />
                    )}
                    <span>Train Model</span>
                  </button>

                  <button
                    type="button"
                    disabled={runningAblation}
                    onClick={handleRunAblation}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#8B5CF6]/50 bg-[#8B5CF6]/15 px-3.5 py-2 text-xs font-semibold text-[#F5F7FA] hover:bg-[#8B5CF6]/25 disabled:opacity-60 whitespace-nowrap cursor-pointer"
                  >
                    {runningAblation ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Layers className="h-3.5 w-3.5 text-[#A78BFA]" />
                    )}
                    <span>Run Real vs. Synthetic Ablation</span>
                  </button>

                  <button
                    type="button"
                    disabled={runningRemediation}
                    onClick={handleAutoRemediateGaps}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#22D3EE] px-4 py-2 text-xs font-semibold text-[#08090D] hover:bg-[#06B6D4] disabled:opacity-60 whitespace-nowrap cursor-pointer"
                  >
                    {runningRemediation ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-3.5 w-3.5" />
                    )}
                    <span>Auto-Fill Gaps &amp; Retrain</span>
                  </button>
                </div>
              </div>
            </div>

            {/* Real vs Synthetic Ablation + Per-Condition Diagnostics */}
            <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Left: Ablation Comparison & Per-Condition Gaps */}
              <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6 space-y-6">
                <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
                  <div>
                    <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                      Real vs. Synthetic Performance Matrix
                    </h3>
                    <p className="text-xs text-[#9298A5]">
                      Evaluated on identical isolated held-out test images
                    </p>
                  </div>
                  {ablation && (
                    <span className="font-mono text-xs font-semibold text-emerald-400 tabular-nums">
                      {ablation.syntheticGainPct >= 0 ? '+' : ''}
                      {ablation.syntheticGainPct}% Synthetic Gain
                    </span>
                  )}
                </div>

                {ablation ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-white/[0.08] text-[#9298A5]">
                          <th className="py-2 pr-3 font-medium">Training Regime</th>
                          <th className="px-2 py-2 text-right font-medium">Images</th>
                          <th className="px-2 py-2 text-right font-medium">Loss</th>
                          <th className="px-2 py-2 text-right font-medium">Mean IoU</th>
                          <th className="pl-2 py-2 text-right font-medium">Held-Out Acc</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.06] font-mono tabular-nums">
                        {[ablation.realOnly, ablation.syntheticOnly, ablation.combined].map(
                          (rep) => {
                            const isWinner = rep.regime === ablation.winnerRegime;
                            return (
                              <tr key={rep.regime}>
                                <td className="py-2.5 pr-3 font-sans font-medium text-[#F5F7FA]">
                                  {formatRegimeLabel(rep.regime)}
                                  {isWinner && (
                                    <span className="ml-2 text-[11px] font-mono text-emerald-400">
                                      Best
                                    </span>
                                  )}
                                </td>
                                <td className="px-2 py-2.5 text-right text-[#9298A5]">
                                  {rep.trainedSamplesCount}
                                </td>
                                <td className="px-2 py-2.5 text-right text-[#9298A5]">
                                  {rep.trainLoss.toFixed(3)}
                                </td>
                                <td className="px-2 py-2.5 text-right text-[#F5F7FA]">
                                  {rep.meanIoU.toFixed(2)}
                                </td>
                                <td
                                  className={`pl-2 py-2.5 text-right font-semibold ${
                                    isWinner ? 'text-[#22D3EE]' : 'text-[#F5F7FA]'
                                  }`}
                                >
                                  {rep.macroAccuracyPct}%
                                </td>
                              </tr>
                            );
                          },
                        )}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center justify-between gap-3 py-3 text-xs text-[#9298A5]">
                    <span>
                      Run Real vs. Synthetic Ablation to benchmark real-only vs. synthetic-only vs.
                      combined training on the same held-out test set.
                    </span>
                    <button
                      type="button"
                      onClick={handleRunAblation}
                      disabled={runningAblation}
                      className="text-xs font-semibold text-[#22D3EE] hover:underline cursor-pointer"
                    >
                      Run Comparison
                    </button>
                  </div>
                )}

                {/* Per-Condition Accuracy Bars */}
                {latestReport && (
                  <div className="border-t border-white/[0.08] pt-5 space-y-3">
                    <div className="flex items-center justify-between">
                      <h4 className="text-xs font-semibold text-[#F5F7FA]">
                        Per-Condition Diagnostic ({formatRegimeLabel(latestReport.regime)})
                      </h4>
                      <span className="font-mono text-[11px] text-[#9298A5] tabular-nums">
                        {latestReport.gapConditions.length} gap condition
                        {latestReport.gapConditions.length === 1 ? '' : 's'} &lt; 80%
                      </span>
                    </div>

                    <div className="space-y-2.5">
                      {latestReport.perCondition.map((row) => {
                        const isGap = row.accuracyPct < 80;
                        return (
                          <div key={row.condition} className="space-y-1">
                            <div className="flex items-center justify-between text-xs">
                              <span className="text-[#F5F7FA]">
                                {formatConditionLabel(row.condition)}
                                {isGap && (
                                  <span className="ml-2 text-[11px] text-amber-300">
                                    Priority Gap
                                  </span>
                                )}
                              </span>
                              <span className="font-mono text-[#9298A5] tabular-nums">
                                {row.matchedObjects}/{row.totalObjects} ·{' '}
                                <span
                                  className={
                                    row.accuracyPct >= 85
                                      ? 'text-emerald-400 font-semibold'
                                      : row.accuracyPct >= 65
                                        ? 'text-[#22D3EE] font-semibold'
                                        : 'text-amber-300 font-semibold'
                                  }
                                >
                                  {row.accuracyPct}%
                                </span>
                              </span>
                            </div>
                            <div className="h-2 w-full overflow-hidden rounded-full bg-[#08090D]">
                              <div
                                className={`h-full transition-all duration-300 ${
                                  row.accuracyPct >= 85
                                    ? 'bg-emerald-400'
                                    : row.accuracyPct >= 65
                                      ? 'bg-[#22D3EE]'
                                      : 'bg-amber-400'
                                }`}
                                style={{ width: `${Math.max(4, row.accuracyPct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              {/* Right: Targeted Synthetic Scene Generator & Per-Class Recall */}
              <div className="rounded-xl border border-white/[0.08] bg-[#11131A] p-6 lg:col-span-6 space-y-5">
                <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
                  <div>
                    <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                      Targeted Synthetic Scene Generator
                    </h3>
                    <p className="text-xs text-[#9298A5]">
                      Synthesize annotated scenes with boxes, polygon masks &amp; depth for gap conditions
                    </p>
                  </div>
                  <Target className="h-4 w-4 text-[#22D3EE]" />
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="cv-gen-domain" className="block text-xs text-[#9298A5]">
                      Application Domain
                    </label>
                    <select
                      id="cv-gen-domain"
                      value={genDomain}
                      onChange={(e) => setGenDomain(e.target.value as CvApplicationDomain)}
                      className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                    >
                      {DOMAIN_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label htmlFor="cv-gen-condition" className="block text-xs text-[#9298A5]">
                      Target Stress Condition
                    </label>
                    <select
                      id="cv-gen-condition"
                      value={genCondition}
                      onChange={(e) => setGenCondition(e.target.value as CvConditionTag)}
                      className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                    >
                      {CONDITION_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label htmlFor="cv-gen-split" className="block text-xs text-[#9298A5]">
                      Dataset Split
                    </label>
                    <select
                      id="cv-gen-split"
                      value={genSplit}
                      onChange={(e) => setGenSplit(e.target.value as CvDatasetSplit)}
                      className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 text-xs text-[#F5F7FA] focus:border-[#22D3EE] focus:outline-none"
                    >
                      <option value="train">Train Split (Updates Model)</option>
                      <option value="held_out_test">Held-Out Test Split</option>
                    </select>
                  </div>

                  <div>
                    <label htmlFor="cv-gen-count" className="block text-xs text-[#9298A5]">
                      Batch Size
                    </label>
                    <select
                      id="cv-gen-count"
                      value={genCount}
                      onChange={(e) => setGenCount(Number(e.target.value))}
                      className="mt-1 w-full rounded-lg border border-white/10 bg-[#08090D] px-3 py-2 font-mono text-xs text-[#F5F7FA] tabular-nums focus:border-[#22D3EE] focus:outline-none"
                    >
                      {[1, 2, 3, 4].map((n) => (
                        <option key={n} value={n}>
                          {n} synthetic scene{n > 1 ? 's' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div>
                  <p className="text-xs text-[#9298A5]">
                    Target Object Classes (1–5 per scene · {selectedClasses.length} selected)
                  </p>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {ALL_CLASS_OPTIONS.map((cls) => {
                      const active = selectedClasses.includes(cls);
                      return (
                        <button
                          key={cls}
                          type="button"
                          onClick={() => toggleClassChip(cls)}
                          className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap cursor-pointer ${
                            active
                              ? 'border-[#22D3EE] bg-[#22D3EE]/15 text-[#22D3EE]'
                              : 'border-white/10 bg-[#08090D] text-[#9298A5] hover:text-[#F5F7FA]'
                          }`}
                        >
                          {cls.replace(/_/g, ' ')}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <button
                  type="button"
                  disabled={runningGenerate}
                  onClick={handleGenerateTargetedSamples}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#8B5CF6] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#7C3AED] disabled:opacity-60 whitespace-nowrap cursor-pointer"
                >
                  {runningGenerate ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>Generating Annotated Synthetic Scenes...</span>
                    </>
                  ) : (
                    <>
                      <Plus className="h-3.5 w-3.5" />
                      <span>Generate Targeted Synthetic Scenes</span>
                    </>
                  )}
                </button>

                {/* Per-Class Held-Out Recall Summary */}
                {latestReport && latestReport.perClass.length > 0 && (
                  <div className="border-t border-white/[0.08] pt-4">
                    <p className="text-xs font-semibold text-[#F5F7FA]">
                      Held-Out Recall by Object Class
                    </p>
                    <div className="mt-2.5 grid grid-cols-2 gap-x-6 gap-y-1.5 text-xs sm:grid-cols-3">
                      {latestReport.perClass.map((cls) => (
                        <div
                          key={cls.label}
                          className="flex items-center justify-between border-b border-white/[0.05] py-1"
                        >
                          <span className="truncate text-[#9298A5] pr-2">
                            {cls.label.replace(/_/g, ' ')}
                          </span>
                          <span
                            className={`font-mono tabular-nums ${
                              cls.recallPct >= 80
                                ? 'text-emerald-400'
                                : cls.recallPct >= 50
                                  ? 'text-[#22D3EE]'
                                  : 'text-amber-300'
                            }`}
                          >
                            {cls.recallPct}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Dataset Inspector: Boxes + Segmentation Polygons + Depth */}
            <div className="mt-6 rounded-xl border border-white/[0.08] bg-[#11131A] p-6">
              <div className="flex flex-col justify-between gap-3 border-b border-white/[0.08] pb-4 sm:flex-row sm:items-center">
                <div>
                  <h3 className="font-display text-base font-semibold text-[#F5F7FA]">
                    Dataset Split &amp; Annotation Inspector ({filteredSamples.length})
                  </h3>
                  <p className="text-xs text-[#9298A5]">
                    Inspect bounding boxes, segmentation polygons, and scene depth layers across real
                    and synthetic splits
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#08090D] p-1">
                    {(
                      [
                        { id: 'all', label: 'All' },
                        { id: 'train', label: 'Train' },
                        { id: 'held_out_test', label: 'Held-Out' },
                        { id: 'real', label: 'Real' },
                        { id: 'synthetic', label: 'Synthetic' },
                      ] as const
                    ).map((tab) => (
                      <button
                        key={tab.id}
                        type="button"
                        onClick={() => setSampleFilter(tab.id)}
                        className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                          sampleFilter === tab.id
                            ? 'bg-[#8B5CF6] text-white'
                            : 'text-[#9298A5] hover:text-[#F5F7FA]'
                        }`}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    onClick={() => setShowPolygons((v) => !v)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                      showPolygons
                        ? 'border-[#22D3EE]/50 bg-[#22D3EE]/15 text-[#22D3EE]'
                        : 'border-white/10 bg-[#08090D] text-[#9298A5]'
                    }`}
                  >
                    {showPolygons ? 'Hide Polygon Masks' : 'Show Polygon Masks'}
                  </button>
                </div>
              </div>

              {filteredSamples.length === 0 ? (
                <p className="mt-4 text-xs text-[#9298A5]">
                  No dataset samples match this filter yet.
                </p>
              ) : (
                <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
                  {/* Sample List */}
                  <div className="max-h-80 space-y-2 overflow-y-auto pr-1 lg:col-span-5">
                    {filteredSamples.map((s) => {
                      const selected = activeSample?.id === s.id;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => setSelectedSampleId(s.id)}
                          className={`w-full rounded-lg border px-3.5 py-2.5 text-left transition-colors cursor-pointer ${
                            selected
                              ? 'border-[#22D3EE] bg-[#22D3EE]/10'
                              : 'border-white/[0.08] bg-[#08090D] hover:border-white/25'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate text-xs font-semibold text-[#F5F7FA]">
                              {s.title}
                            </span>
                            <span
                              className={`font-mono text-[11px] shrink-0 ${
                                s.split === 'held_out_test' ? 'text-emerald-400' : 'text-[#22D3EE]'
                              }`}
                            >
                              {s.split === 'held_out_test' ? 'Held-Out' : 'Train'}
                            </span>
                          </div>
                          <div className="mt-1 flex items-center gap-2 text-[11px] text-[#9298A5] tabular-nums">
                            <span>{s.sourceType === 'real' ? 'Real Capture' : 'Synthetic'}</span>
                            <span aria-hidden="true">·</span>
                            <span>{formatConditionLabel(s.conditionTag)}</span>
                            <span aria-hidden="true">·</span>
                            <span className="font-mono">{s.annotations.length} boxes</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {/* Annotated Viewport */}
                  {activeSample && (
                    <div className="lg:col-span-7 space-y-3">
                      <div className="relative overflow-hidden rounded-lg border border-white/10 bg-[#08090D]">
                        <img
                          src={activeSample.imageUrl}
                          alt={activeSample.title}
                          referrerPolicy="no-referrer"
                          className="block w-full h-auto"
                        />
                        <svg
                          viewBox="0 0 1000 1000"
                          preserveAspectRatio="none"
                          className="pointer-events-none absolute inset-0 h-full w-full"
                        >
                          {activeSample.annotations.map((ann) => {
                            const [ymin, xmin, ymax, xmax] = ann.box_2d;
                            const stroke = boxColorForGroup(ann.categoryGroup);
                            const polyPts =
                              showPolygons && ann.polygon && ann.polygon.length >= 3
                                ? ann.polygon.map(([px, py]) => `${px},${py}`).join(' ')
                                : null;

                            return (
                              <g key={ann.id}>
                                {polyPts && (
                                  <polygon
                                    points={polyPts}
                                    fill={stroke}
                                    fillOpacity={0.18}
                                    stroke={stroke}
                                    strokeWidth={2.5}
                                    strokeDasharray="6 4"
                                  />
                                )}
                                <rect
                                  x={xmin}
                                  y={ymin}
                                  width={Math.max(4, xmax - xmin)}
                                  height={Math.max(4, ymax - ymin)}
                                  fill="none"
                                  stroke={stroke}
                                  strokeWidth={3}
                                />
                              </g>
                            );
                          })}
                        </svg>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#9298A5]">
                        <span>
                          {activeSample.title} ·{' '}
                          <span className="font-mono tabular-nums">
                            {activeSample.width}×{activeSample.height}
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-[#22D3EE]">
                          {activeSample.annotations
                            .map(
                              (a) =>
                                `${a.label}${a.depthMeters !== undefined ? ` (${a.depthMeters}m)` : ''}`,
                            )
                            .join(' · ')}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
