import { useCallback, useEffect, useRef, useState } from 'react';
import { BenchmarkDashboard } from './components/BenchmarkDashboard';
import { CvDevelopmentStudio } from './components/CvDevelopmentStudio';
import { DatasetExplorer } from './components/DatasetExplorer';
import { EvalArena } from './components/EvalArena';
import { FailureAnalysisStudio } from './components/FailureAnalysisStudio';
import { HeroSection } from './components/HeroSection';
import { OpenVisionStudio } from './components/OpenVisionStudio';
import { RobustnessLab } from './components/RobustnessLab';
import { SectionTransition } from './components/SectionTransition';
import { SiteGuideBar } from './components/SiteGuideBar';
import { SpatialScene3D } from './components/SpatialScene3D';
import { TopNav } from './components/TopNav';
import { VisualLab } from './components/VisualLab';
import type {
  AnalyticsScope,
  BenchmarkAnalytics,
  CorpusDiversityReport,
  EvaluationResult,
  FailureRecord,
  ModelOption,
  RLPolicyStats,
  RobustnessMetrics,
  RobustnessPair,
  VisualTask,
} from './types/benchmark';

export default function App() {
  const [tasks, setTasks] = useState<VisualTask[]>([]);
  const [models, setModels] = useState<ModelOption[]>([]);
  const [evaluations, setEvaluations] = useState<EvaluationResult[]>([]);
  const [failures, setFailures] = useState<FailureRecord[]>([]);
  const [analytics, setAnalytics] = useState<BenchmarkAnalytics | null>(null);
  const [diversity, setDiversity] = useState<CorpusDiversityReport | null>(null);
  const [robustnessMetrics, setRobustnessMetrics] = useState<RobustnessMetrics | null>(null);
  const [robustnessPairs, setRobustnessPairs] = useState<RobustnessPair[]>([]);
  const [rlStats, setRlStats] = useState<RLPolicyStats | null>(null);
  const [analyticsScope, setAnalyticsScope] = useState<AnalyticsScope>('live');
  const [corpusVersion, setCorpusVersion] = useState(0);
  const [cvRefreshSignal, setCvRefreshSignal] = useState(0);

  const [activeLabTask, setActiveLabTask] = useState<VisualTask | null>(null);
  const [batchTasks, setBatchTasks] = useState<VisualTask[]>([]);
  const [arenaTaskId, setArenaTaskId] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [showGuide, setShowGuide] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem('vtf_guide_skipped') !== '1';
    } catch {
      return true;
    }
  });
  const [activeSection, setActiveSection] = useState<string>('');
  const [arrivingSectionId, setArrivingSectionId] = useState<string>('');
  const [arrivalCounter, setArrivalCounter] = useState<number>(0);
  const [scrollProgress, setScrollProgress] = useState<number>(0);
  const [enable3D, setEnable3D] = useState<boolean>(true);
  const arrivalTimerRef = useRef<number | null>(null);

  const refreshAnalyticsAndLists = useCallback(async (scope: AnalyticsScope) => {
    const [tasksRes, evalsRes, analyticsRes, diversityRes, failuresRes, robustRes, rlRes] = await Promise.all([
      fetch('/api/tasks?page=1&pageSize=100'),
      fetch(`/api/evaluations?scope=${scope}`),
      fetch(`/api/analytics?scope=${scope}`),
      fetch(`/api/analytics/diversity?scope=${scope === 'live' ? 'live' : scope === 'sample' ? 'sample' : 'all'}`),
      fetch(`/api/failures?scope=${scope}`),
      fetch(`/api/robustness/metrics?scope=${scope}`),
      fetch('/api/v1/rl-policy/stats'),
    ]);

    if (!tasksRes.ok || !analyticsRes.ok) {
      throw new Error('Failed to load benchmark workspace data');
    }

    const [tasksJson, evalsJson, analyticsJson, diversityJson, failuresJson, robustJson, rlJson] = await Promise.all([
      tasksRes.json(),
      evalsRes.json(),
      analyticsRes.json(),
      diversityRes.ok ? diversityRes.json() : Promise.resolve({ diversity: null }),
      failuresRes.json(),
      robustRes.json(),
      rlRes.ok ? rlRes.json() : Promise.resolve({ stats: null }),
    ]);

    setTasks(tasksJson.tasks ?? []);
    setEvaluations(evalsJson.evaluations ?? []);
    setAnalytics(analyticsJson.analytics ?? null);
    setDiversity(diversityJson.diversity ?? null);
    setFailures(failuresJson.failures ?? []);
    setRobustnessMetrics(robustJson.metrics ?? null);
    setRobustnessPairs(robustJson.pairs ?? []);
    setRlStats(rlJson?.stats ?? null);
    setCorpusVersion((v) => v + 1);

    return (tasksJson.tasks ?? []) as VisualTask[];
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [modelsRes, loadedTasks] = await Promise.all([
          fetch('/api/models'),
          refreshAnalyticsAndLists(analyticsScope),
        ]);
        if (!active) return;
        const modelsJson = await modelsRes.json();
        setModels(modelsJson.models ?? []);
        if (loadedTasks.length > 0) {
          setActiveLabTask((prev) => prev ?? loadedTasks[0]);
          setArenaTaskId((prev) => prev || loadedTasks[0].id);
        }
      } catch (err) {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : 'Unable to connect to server');
      } finally {
        if (active) setLoading(false);
      }
    })();

    return () => {
      active = false;
    };
  }, [analyticsScope, refreshAnalyticsAndLists]);

  useEffect(() => {
    let rafId = 0;
    const updateProgress = () => {
      rafId = 0;
      const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
      const maxScroll = Math.max(
        1,
        document.documentElement.scrollHeight - window.innerHeight,
      );
      setScrollProgress(Math.max(0, Math.min(1, scrollTop / maxScroll)));
    };
    const onScroll = () => {
      if (!rafId) rafId = window.requestAnimationFrame(updateProgress);
    };
    updateProgress();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (arrivalTimerRef.current) window.clearTimeout(arrivalTimerRef.current);
    };
  }, []);

  const scrollToSection = (sectionId: string) => {
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setActiveSection(sectionId);
      setArrivingSectionId(sectionId);
      setArrivalCounter((c) => c + 1);
      if (arrivalTimerRef.current) window.clearTimeout(arrivalTimerRef.current);
      arrivalTimerRef.current = window.setTimeout(() => {
        setArrivingSectionId('');
      }, 900);
    }
  };

  const handleSkipGuide = () => {
    setShowGuide(false);
    try {
      window.localStorage.setItem('vtf_guide_skipped', '1');
    } catch {
      // Ignore storage errors
    }
  };

  const handleToggleGuide = () => {
    setShowGuide((prev) => {
      const next = !prev;
      try {
        if (next) window.localStorage.removeItem('vtf_guide_skipped');
        else window.localStorage.setItem('vtf_guide_skipped', '1');
      } catch {
        // Ignore storage errors
      }
      return next;
    });
  };

  const handleTasksGenerated = async (newTasks: VisualTask[]) => {
    if (newTasks.length > 0) {
      setBatchTasks(newTasks);
      setActiveLabTask(newTasks[0]);
      setArenaTaskId(newTasks[0].id);
    }
    await refreshAnalyticsAndLists(analyticsScope);
  };

  const handleTaskUpdated = async (updated: VisualTask) => {
    setActiveLabTask(updated);
    setBatchTasks((prev) => prev.map((t) => (t.id === updated.id ? updated : t)));
    await refreshAnalyticsAndLists(analyticsScope);
  };

  const handleEvaluationComplete = async (_evaluation?: EvaluationResult) => {
    await refreshAnalyticsAndLists(analyticsScope);
  };

  const handleTrainRlPolicy = async () => {
    const res = await fetch('/api/v1/rl-policy/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ rounds: 12 }),
    });
    if (!res.ok) {
      throw new Error('Failed to train offline RL visual policy');
    }
    await refreshAnalyticsAndLists(analyticsScope);
  };

  const handleSendToArena = (task: VisualTask) => {
    setArenaTaskId(task.id);
    scrollToSection('eval-arena');
  };

  const handleLoadInLab = (task: VisualTask) => {
    setActiveLabTask(task);
    setBatchTasks([task]);
    scrollToSection('visual-lab');
  };

  const handleRetestTask = (taskId: string) => {
    setArenaTaskId(taskId);
    scrollToSection('eval-arena');
  };

  return (
    <div className="relative min-h-screen bg-[#08090D] text-[#F5F7FA] overflow-x-clip">
      <SpatialScene3D scrollProgress={scrollProgress} enabled={enable3D} />

      <TopNav
        onNavigate={scrollToSection}
        activeSection={activeSection}
        scrollProgress={scrollProgress}
      />

      {loadError && (
        <div role="alert" className="relative z-10 mx-auto mt-4 max-w-[1400px] px-6">
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {loadError}
          </div>
        </div>
      )}

      <main className="relative z-10">
        <HeroSection
          analytics={analytics}
          onLaunchLab={() => scrollToSection('visual-lab')}
          onOpenVision={() => scrollToSection('open-vision')}
          onExploreBenchmark={() => scrollToSection('analytics')}
          showGuide={showGuide}
          onToggleGuide={handleToggleGuide}
          enable3D={enable3D}
          onToggle3D={() => setEnable3D((v) => !v)}
        />

        <SiteGuideBar
          visible={showGuide}
          onSkip={handleSkipGuide}
          onJumpToSection={scrollToSection}
        />

        {loading ? (
          <section className="border-b border-white/[0.08] py-20">
            <div className="mx-auto max-w-[1400px] px-6">
              <div className="h-96 animate-pulse rounded-xl border border-white/[0.08] bg-[#11131A]/90" />
            </div>
          </section>
        ) : (
          <>
            <SectionTransition
              sectionId="visual-lab"
              isArriving={arrivingSectionId === 'visual-lab'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <VisualLab
                activeTask={activeLabTask}
                batchTasks={batchTasks}
                onSelectTask={(t) => setActiveLabTask(t)}
                onTasksGenerated={handleTasksGenerated}
                onTaskUpdated={handleTaskUpdated}
                onSendToArena={handleSendToArena}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="open-vision"
              isArriving={arrivingSectionId === 'open-vision'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <OpenVisionStudio
                tasks={tasks}
                models={models}
                onRefreshCorpus={async () => {
                  await refreshAnalyticsAndLists(analyticsScope);
                }}
                onCvDatasetUpdated={() => setCvRefreshSignal((n) => n + 1)}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="cv-training"
              isArriving={arrivingSectionId === 'cv-training'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <CvDevelopmentStudio
                id="cv-training"
                refreshSignal={cvRefreshSignal}
                onModelUpdated={async () => {
                  await refreshAnalyticsAndLists(analyticsScope);
                }}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="eval-arena"
              isArriving={arrivingSectionId === 'eval-arena'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <EvalArena
                tasks={tasks}
                models={models}
                selectedTaskId={arenaTaskId}
                onSelectTaskId={(id) => setArenaTaskId(id)}
                onEvaluationComplete={handleEvaluationComplete}
                recentEvaluations={evaluations}
                rlStats={rlStats}
                onTrainRl={handleTrainRlPolicy}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="robustness"
              isArriving={arrivingSectionId === 'robustness'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <RobustnessLab
                tasks={tasks}
                models={models}
                metrics={robustnessMetrics}
                pairs={robustnessPairs}
                onRefresh={async () => {
                  await refreshAnalyticsAndLists(analyticsScope);
                }}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="analytics"
              isArriving={arrivingSectionId === 'analytics'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <BenchmarkDashboard
                analytics={analytics}
                diversity={diversity}
                failures={failures}
                scope={analyticsScope}
                onScopeChange={setAnalyticsScope}
                onInspectFailureTask={handleRetestTask}
                rlStats={rlStats}
                onTrainRl={handleTrainRlPolicy}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="dataset"
              isArriving={arrivingSectionId === 'dataset'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <DatasetExplorer
                corpusVersion={corpusVersion}
                onLoadInLab={handleLoadInLab}
                onTestInArena={handleSendToArena}
              />
            </SectionTransition>

            <SectionTransition
              sectionId="failures"
              isArriving={arrivingSectionId === 'failures'}
              arrivalKey={arrivalCounter}
              enable3D={enable3D}
              onBecomeActive={setActiveSection}
            >
              <FailureAnalysisStudio
                failures={failures}
                analytics={analytics}
                onRetestTask={handleRetestTask}
                onRecoveryComplete={() => {
                  void refreshAnalyticsAndLists(analyticsScope);
                }}
              />
            </SectionTransition>
          </>
        )}
      </main>

      <footer className="relative z-10 border-t border-white/[0.08] bg-[#08090D]/85 py-12">
        <div className="mx-auto flex max-w-[1400px] flex-col justify-between gap-6 px-6 md:flex-row md:items-center">
          <div>
            <p className="font-display text-base font-semibold text-[#F5F7FA]">
              Visual Task Factory
            </p>
            <p className="mt-1 text-xs text-[#9298A5]">
              Deterministic synthetic visual exams &amp; Open Vision object detection benchmark.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-xs text-[#9298A5]">
            <button
              type="button"
              onClick={() => scrollToSection('visual-lab')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Visual Lab
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('open-vision')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Open Vision
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('cv-training')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              CV Training
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('eval-arena')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Eval Arena
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('robustness')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Robustness Lab
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('analytics')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Analytics
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('dataset')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Dataset Explorer
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('failures')}
              className="hover:text-[#F5F7FA] cursor-pointer"
            >
              Failure Analysis
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
