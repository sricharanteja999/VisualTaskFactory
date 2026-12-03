import { CheckCircle2, ChevronLeft, ChevronRight, Eye, Search, ShieldCheck, X, XCircle } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { PaginatedTasksResponse, VisualCategory, VisualTask } from '../types/benchmark';

interface DatasetExplorerProps {
  corpusVersion: number;
  onLoadInLab: (task: VisualTask) => void;
  onTestInArena: (task: VisualTask) => void;
}

const CATEGORY_LABELS: Record<VisualCategory, string> = {
  charts_graphs: 'Charts & Graphs',
  tables_documents: 'Tables & Docs',
  geometric_shapes: 'Geometric Shapes',
  spatial_reasoning: 'Spatial Grid',
  diagrams_flowcharts: 'Flowcharts',
};

export function DatasetExplorer({
  corpusVersion,
  onLoadInLab,
  onTestInArena,
}: DatasetExplorerProps) {
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [difficultyFilter, setDifficultyFilter] = useState<string>('all');
  const [evalStatusFilter, setEvalStatusFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<'newest' | 'oldest' | 'difficulty'>('newest');
  const [page, setPage] = useState(1);
  const pageSize = 6;

  const [data, setData] = useState<PaginatedTasksResponse>({
    tasks: [],
    totalCount: 0,
    page: 1,
    pageSize,
    totalPages: 1,
  });
  const [loading, setLoading] = useState(false);
  const [inspectedTask, setInspectedTask] = useState<VisualTask | null>(null);

  useEffect(() => {
    setPage(1);
  }, [search, categoryFilter, difficultyFilter, evalStatusFilter, sortBy]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    const params = new URLSearchParams({
      page: String(page),
      pageSize: String(pageSize),
      category: categoryFilter,
      difficulty: difficultyFilter,
      evalStatus: evalStatusFilter,
      sort: sortBy,
      search,
    });
    fetch(`/api/tasks?${params.toString()}`)
      .then((res) => res.json())
      .then((json: PaginatedTasksResponse) => {
        if (!active) return;
        setData({
          tasks: json.tasks ?? [],
          totalCount: json.totalCount ?? 0,
          page: json.page ?? 1,
          pageSize: json.pageSize ?? pageSize,
          totalPages: json.totalPages ?? 1,
        });
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [page, categoryFilter, difficultyFilter, evalStatusFilter, sortBy, search, corpusVersion]);

  return (
    <section id="dataset" className="border-b border-white/[0.08] bg-[#0B0D14]/76 py-16">
      <div className="mx-auto max-w-[1400px] px-6">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
          <div>
            <p className="text-xs font-medium text-[#8B5CF6]">07. Dataset Explorer</p>
            <h2 className="mt-2 font-display text-2xl font-bold tracking-tight text-[#F5F7FA] sm:text-3xl">
              Generated Benchmark Corpus
            </h2>
          </div>
          <p className="text-xs font-mono text-[#9298A5] tabular-nums">
            Showing {data.tasks.length} of {data.totalCount} synthetic tasks · Page {data.page} of{' '}
            {data.totalPages}
          </p>
        </div>

        {/* Search, Filters & Sort Controls */}
        <div className="mt-8 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-12">
          <div className="relative lg:col-span-4">
            <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#9298A5]" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search by Display ID, UUID, title, or question..."
              className="w-full rounded-lg border border-white/10 bg-[#11131A] py-2.5 pr-4 pl-10 text-sm text-[#F5F7FA] placeholder:text-[#9298A5] focus:border-[#8B5CF6] focus:outline-none"
            />
          </div>

          <div className="lg:col-span-2">
            <select
              aria-label="Filter by category"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-[#11131A] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
            >
              <option value="all">All categories</option>
              {Object.entries(CATEGORY_LABELS).map(([k, label]) => (
                <option key={k} value={k}>
                  {label}
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <select
              aria-label="Filter by difficulty"
              value={difficultyFilter}
              onChange={(e) => setDifficultyFilter(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-[#11131A] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
            >
              <option value="all">All difficulties</option>
              <option value="easy">Easy</option>
              <option value="medium">Medium</option>
              <option value="hard">Hard</option>
              <option value="expert">Expert</option>
            </select>
          </div>

          <div className="lg:col-span-2">
            <select
              aria-label="Filter by evaluation status"
              value={evalStatusFilter}
              onChange={(e) => setEvalStatusFilter(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-[#11131A] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
            >
              <option value="all">All eval statuses</option>
              <option value="passed">Passed</option>
              <option value="failed">Failed / Partial</option>
              <option value="not_evaluated">Not evaluated</option>
              <option value="perturbed">Perturbed variants</option>
            </select>
          </div>

          <div className="lg:col-span-2">
            <select
              aria-label="Sort tasks"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as 'newest' | 'oldest' | 'difficulty')}
              className="w-full rounded-lg border border-white/10 bg-[#11131A] px-3 py-2.5 text-sm text-[#F5F7FA] focus:border-[#8B5CF6] focus:outline-none"
            >
              <option value="newest">Sort: Newest</option>
              <option value="oldest">Sort: Oldest</option>
              <option value="difficulty">Sort: Hardest first</option>
            </select>
          </div>
        </div>

        {/* Paginated Dataset Grid */}
        {loading && data.tasks.length === 0 ? (
          <div className="mt-8 h-64 animate-pulse rounded-xl border border-white/[0.08] bg-[#11131A]" />
        ) : data.tasks.length === 0 ? (
          <div className="mt-8 rounded-xl border border-white/[0.08] bg-[#11131A] p-12 text-center">
            <p className="text-sm text-[#9298A5]">
              No synthetic tasks match your active search or filters.
            </p>
          </div>
        ) : (
          <div className="mt-8 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {data.tasks.map((task) => (
              <article
                key={task.id}
                onClick={() => setInspectedTask(task)}
                className="group flex flex-col overflow-hidden rounded-xl border border-white/[0.08] bg-[#11131A] transition-colors duration-150 hover:border-[#8B5CF6]/50 cursor-pointer"
              >
                <div className="relative aspect-[4/3] overflow-hidden border-b border-white/[0.08] bg-[#08090D]">
                  <img
                    src={task.imageUrl}
                    alt={task.title}
                    referrerPolicy="no-referrer"
                    className="h-full w-full object-contain transition-transform duration-200 group-hover:scale-[1.02]"
                  />
                </div>

                <div className="flex flex-1 flex-col p-5">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-[#9298A5] tabular-nums">
                    <span className="text-[#22D3EE]">{task.displayId}</span>
                    <span aria-hidden="true">·</span>
                    <span>{CATEGORY_LABELS[task.category]}</span>
                    <span aria-hidden="true">·</span>
                    <span className="capitalize">{task.difficulty}</span>
                    {task.perturbationType && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-[#8B5CF6]">{task.perturbationType}</span>
                      </>
                    )}
                  </div>

                  <h3 className="mt-2 font-display text-base font-semibold text-[#F5F7FA] line-clamp-1">
                    {task.title}
                  </h3>

                  <p className="mt-1.5 text-xs leading-relaxed text-[#9298A5] line-clamp-2">
                    {task.question}
                  </p>

                  <div className="mt-auto flex items-center justify-between border-t border-white/[0.06] pt-3.5 mt-4 text-xs">
                    <span className="inline-flex items-center gap-1.5 font-mono text-[#F5F7FA] tabular-nums truncate max-w-[58%]">
                      {task.integrity?.taskIntegrityVerified && (
                        <ShieldCheck className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                      )}
                      <span className="truncate">GT: {task.groundTruth.answer}</span>
                    </span>

                    {task.latestOutcome === 'correct' ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        <span>Passed</span>
                      </span>
                    ) : task.latestOutcome ? (
                      <span className="inline-flex items-center gap-1 text-rose-400">
                        <XCircle className="h-3.5 w-3.5" />
                        <span>Failed</span>
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-[#9298A5]">
                        <Eye className="h-3.5 w-3.5" />
                        <span>Inspect</span>
                      </span>
                    )}
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}

        {/* Pagination Controls */}
        {data.totalPages > 1 && (
          <div className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-6">
            <span className="font-mono text-xs text-[#9298A5] tabular-nums">
              Page {data.page} of {data.totalPages} ({data.totalCount} total tasks)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={data.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] px-3 py-1.5 text-xs font-medium text-[#F5F7FA] hover:border-white/25 disabled:opacity-40 cursor-pointer"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                <span>Previous</span>
              </button>
              <button
                type="button"
                disabled={data.page >= data.totalPages}
                onClick={() => setPage((p) => Math.min(data.totalPages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-[#11131A] px-3 py-1.5 text-xs font-medium text-[#F5F7FA] hover:border-white/25 disabled:opacity-40 cursor-pointer"
              >
                <span>Next</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Task Inspection Modal */}
      {inspectedTask && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Inspect task ${inspectedTask.displayId}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => setInspectedTask(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-4xl overflow-y-auto rounded-xl border border-white/15 bg-[#11131A] p-6 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-4">
              <div>
                <p className="font-mono text-xs text-[#22D3EE] tabular-nums">
                  {inspectedTask.displayId} · {CATEGORY_LABELS[inspectedTask.category]} ·{' '}
                  {inspectedTask.width}×{inspectedTask.height} ·{' '}
                  {inspectedTask.isSample ? 'Sample Baseline' : 'Live Task'}
                </p>
                <h3 className="mt-1 font-display text-xl font-bold text-[#F5F7FA]">
                  {inspectedTask.title}
                </h3>
                <p className="mt-0.5 font-mono text-[11px] text-[#9298A5]">
                  UUID: {inspectedTask.id}
                </p>
              </div>
              <button
                type="button"
                aria-label="Close modal"
                onClick={() => setInspectedTask(null)}
                className="rounded-lg border border-white/10 p-2 text-[#9298A5] hover:bg-white/5 hover:text-[#F5F7FA] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="overflow-hidden rounded-lg border border-white/10 bg-[#08090D] lg:col-span-7">
                <img
                  src={inspectedTask.imageUrl}
                  alt={inspectedTask.title}
                  referrerPolicy="no-referrer"
                  className="w-full h-auto"
                />
              </div>

              <div className="space-y-4 lg:col-span-5">
                <div>
                  <p className="text-xs text-[#9298A5]">Visual Question</p>
                  <p className="mt-1 text-sm font-medium text-[#F5F7FA]">
                    {inspectedTask.question}
                  </p>
                </div>

                <div className="rounded-lg border border-[#22D3EE]/30 bg-[#08090D] p-3.5">
                  <p className="text-xs text-[#9298A5]">Verified Ground Truth</p>
                  <p className="mt-1 font-mono text-xl font-bold text-[#22D3EE] tabular-nums">
                    {inspectedTask.groundTruth.answer}
                  </p>
                  <p className="mt-1.5 text-xs text-[#9298A5]">
                    {inspectedTask.groundTruth.explanation}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-[#9298A5]">Structured JSON Source</p>
                  <pre className="mt-1.5 max-h-44 overflow-auto rounded-lg border border-white/10 bg-[#08090D] p-3 font-mono text-[11px] text-slate-300">
                    {JSON.stringify(inspectedTask.structuredData, null, 2)}
                  </pre>
                </div>

                <div className="flex flex-wrap gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      onLoadInLab(inspectedTask);
                      setInspectedTask(null);
                    }}
                    className="flex-1 rounded-lg border border-white/15 bg-[#08090D] px-3 py-2.5 text-xs font-semibold text-[#F5F7FA] hover:bg-white/5 whitespace-nowrap cursor-pointer"
                  >
                    Open in Visual Lab
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onTestInArena(inspectedTask);
                      setInspectedTask(null);
                    }}
                    className="flex-1 rounded-lg bg-[#8B5CF6] px-3 py-2.5 text-xs font-semibold text-white hover:bg-[#7C3AED] whitespace-nowrap cursor-pointer"
                  >
                    Test in Eval Arena
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
