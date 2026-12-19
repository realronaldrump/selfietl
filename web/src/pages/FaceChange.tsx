import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  ArrowLeftRight,
  Check,
  CircleGauge,
  Download,
  GitCompareArrows,
  Info,
  ScanFace,
  Sparkles,
} from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  apiUrl,
  preferredChange,
  type FaceShapeChange,
  type FaceShapeComparePeriod,
  type FaceShapeComparison,
  type FaceShapePeriod,
  type FaceShapePoint,
  type FaceShapeTrend,
  type Project,
} from "@/api/client";
import { Badge, Button, PageFrame, Panel, cn } from "@/components/ui";

type Range = "6m" | "1y" | "all";
type CompareMode = "wipe" | "side" | "outline";
type ActiveMarker = "a" | "b";

export function FaceChange({ project }: { project?: Project | null }) {
  const projectsQuery = useQuery({ queryKey: ["projects"], queryFn: api.projects, enabled: project === undefined });
  const activeProject = project === undefined ? projectsQuery.data?.[0] ?? null : project;
  const queryClient = useQueryClient();
  const recomputeAttempt = useRef<string | null>(null);
  const [range, setRange] = useState<Range>("1y");
  const [showDaily, setShowDaily] = useState(false);
  const [reversed, setReversed] = useState(false);
  const [preset, setPreset] = useState<number | "custom" | null>(null);
  const [activeMarker, setActiveMarker] = useState<ActiveMarker>("b");
  const [aDate, setADate] = useState<string | null>(null);
  const [bDate, setBDate] = useState<string | null>(null);

  const trendQuery = useQuery({
    queryKey: ["face-shape", activeProject?.id],
    queryFn: () => api.faceShape(activeProject!.id),
    enabled: Boolean(activeProject),
    refetchOnWindowFocus: true,
  });
  const recomputeMutation = useMutation({
    mutationFn: async () => {
      const { job_id } = await api.recomputeFaceShape(activeProject!.id);
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const job = await api.job(job_id);
        if (job.status === "done") return;
        if (job.status === "failed" || job.status === "cancelled") {
          throw new Error(job.error ?? job.message ?? "Analysis stopped. Try again.");
        }
      }
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["face-shape", activeProject?.id] }),
  });

  useEffect(() => {
    const trend = trendQuery.data;
    if (!activeProject || !trend || !["not_ready", "stale"].includes(trend.status)) return;
    const key = `${activeProject.id}:${trend.source_revision ?? trend.analysis_revision ?? trend.status}`;
    if (recomputeAttempt.current === key || recomputeMutation.isPending) return;
    recomputeAttempt.current = key;
    recomputeMutation.mutate();
  }, [activeProject, recomputeMutation, trendQuery.data]);

  const preferred = preferredChange(trendQuery.data?.summary);
  const chosen = preset == null ? preferred : trendQuery.data?.summary?.recent?.find((item) => item.days === preset);
  const current = useMemo(() => chosen && reversed ? { ...chosen, a: chosen.b, b: chosen.a } : chosen, [chosen, reversed]);
  const selectable = useMemo(
    () => (trendQuery.data?.points ?? []).filter((point) => point.trend_index != null && point.representative),
    [trendQuery.data?.points],
  );

  useEffect(() => {
    if (!selectable.length) return;
    if (current) {
      setADate(nearestPoint(selectable.filter((item) => item.date >= current.a.start && item.date <= current.a.end), current.a.end)?.date ?? null);
      setBDate(nearestPoint(selectable.filter((item) => item.date >= current.b.start && item.date <= current.b.end), current.b.end)?.date ?? null);
      return;
    }
    const latest = selectable[selectable.length - 1];
    setBDate((current) => current && selectable.some((point) => point.date === current) ? current : latest.date);
    setADate((current) => {
      if (current && selectable.some((point) => point.date === current)) return current;
      const target = shiftDate(latest.date, -180);
      return nearestPoint(selectable, target)?.date ?? selectable[0].date;
    });
  }, [selectable, current]);

  const filteredPoints = useMemo(() => filterRange(trendQuery.data?.points ?? [], range), [range, trendQuery.data?.points]);
  const selectedA = selectable.find((point) => point.date === aDate) ?? null;
  const selectedB = selectable.find((point) => point.date === bDate) ?? null;
  const a = current ? { start: current.a.start, end: current.a.end } : periodForPoint(selectedA);
  const b = current ? { start: current.b.start, end: current.b.end } : periodForPoint(selectedB);
  const compareQuery = useQuery({
    queryKey: ["face-shape-compare", activeProject?.id, trendQuery.data?.analysis_revision, trendQuery.data?.generated_at, a, b],
    queryFn: () => api.compareFaceShape(activeProject!.id, { a: a!, b: b! }),
    enabled: Boolean(activeProject && a && b && trendQuery.data?.status === "ready"),
  });

  if (!activeProject) return <NoProject />;
  if (trendQuery.isLoading) return <ShapeLoading />;
  if (trendQuery.isError) return <ShapeError message={trendQuery.error.message} onRetry={() => trendQuery.refetch()} />;

  const trend = trendQuery.data;
  if (!trend || trend.status === "not_ready" || trend.status === "stale") {
    if (recomputeMutation.error) return <ShapeError message={recomputeMutation.error.message} onRetry={() => recomputeMutation.mutate()} />;
    return <ShapePreparing pending={recomputeMutation.isPending} />;
  }
  if (trend.status === "insufficient") {
    return <InsufficientShape count={trend.coverage.eligible_days ?? trend.coverage.measured_photos ?? trend.coverage.landmark_photos ?? 0} required={trend.coverage.required ?? 6} />;
  }

  const summary = trend.summary;
  return (
    <PageFrame size="wide" className="space-y-5">
      <section className="overflow-hidden rounded-xl border border-ink/10 bg-ink text-paper shadow-line">
        <div className="relative grid gap-6 overflow-hidden p-5 md:grid-cols-[1fr_auto] md:items-end md:p-7">
          <div className="pointer-events-none absolute -right-16 -top-20 h-64 w-64 rounded-full border-[2.5rem] border-teal/20" />
          <div className="relative">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded bg-teal/40 px-2 py-1 text-xs font-bold text-paper">Personal baseline · 0</span>
              <span className="text-xs font-bold text-paper/90">{summary?.confidence === "unavailable" ? "Building trend" : capitalize(summary?.confidence ?? "low") + " reliability"}</span>
              {summary?.latest_date ? <span className="text-xs font-bold text-paper/80">{formatFullDate(summary.latest_date)}</span> : null}
            </div>
            <div className="mt-5 flex items-baseline gap-3">
              <span className="font-mono text-6xl font-black tracking-[-0.08em] md:text-7xl">{formatIndex(summary?.latest_index)}</span>
              <span className="text-sm font-black uppercase tracking-[0.16em] text-paper/75">shape index</span>
            </div>
            {summary?.latest_lower != null && summary.latest_upper != null && (
              <p className="mt-2 text-xs font-bold text-paper/75">Estimated range {formatIndex(summary.latest_lower)} to {formatIndex(summary.latest_upper)} · {summary.latest_days} nearby days</p>
            )}
            <h1 className="mt-4 text-2xl font-black tracking-tight md:text-3xl">{summarySentence(preferred?.direction ?? summary?.direction_90d, preferred?.days ?? 90)}</h1>
            <p className="mt-2 max-w-2xl text-sm font-semibold leading-6 text-paper/80">
              {summary?.latest_index == null ? "The latest capture setup needs more comparable days." : "Higher values mean a fuller-looking lower face relative to your baseline. Lower values mean a leaner outline."} This index measures appearance in photos.
            </p>
          </div>
          <div className="relative grid grid-cols-2 gap-2 md:w-72">
            <HeroMetric label={(preferred?.days ?? 90) + "-day change"} value={formatSigned(preferred?.change ?? summary?.change_90d)} />
            <HeroMetric label="Clear days" value={String(trend.coverage.eligible_days ?? 0)} />
          </div>
        </div>
        <div className="h-2 bg-[linear-gradient(90deg,#1F7A75_0%,#E7E0CF_50%,#C94F31_100%)]" />
      </section>

      {summary?.recent?.length ? (
        <RecentChanges changes={summary.recent} selected={current?.days} select={(days) => { setReversed(false); setPreset(days); }} />
      ) : null}

      <Panel className="overflow-hidden p-0">
        <div className="flex flex-col gap-3 border-b border-ink/10 px-4 py-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-teal" />
              <h2 className="font-black text-ink">Face-shape trend</h2>
            </div>
            <p className="mt-1 text-sm font-semibold text-ink/55">The line shows the smoothed index. Shading shows its estimated range. The colored bands mark the comparison windows.</p>
          </div>
          <div className="grid grid-cols-3 rounded-md border border-ink/10 bg-bone p-1">
            {(["6m", "1y", "all"] as Range[]).map((item) => (
              <button
                type="button"
                key={item}
                onClick={() => setRange(item)}
                className={cn("min-h-11 rounded px-3 text-xs font-black uppercase tracking-[0.12em]", range === item ? "bg-ink text-paper" : "text-ink/55")}
              >
                {item === "all" ? "All" : item.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="px-1 pb-2 pt-4 md:px-4">
          <div className="h-[19rem] w-full md:h-[23rem]" aria-label="Interactive face-shape trend chart">
            <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={304} initialDimension={{ width: 800, height: 304 }}>
              <ComposedChart
                data={filteredPoints.map((point) => ({ ...point, time: dayTime(point.date), range: point.lower != null && point.upper != null ? [point.lower, point.upper] : null }))}
                margin={{ top: 14, right: 12, bottom: 8, left: 0 }}
                onClick={(state) => {
                  if (state?.activeLabel == null || !Number.isFinite(Number(state.activeLabel))) return;
                  const point = nearestPoint(selectable, new Date(Number(state.activeLabel)).toISOString().slice(0, 10));
                  if (!point) return;
                  setPreset("custom");
                  if (activeMarker === "a") setADate(point.date);
                  else setBDate(point.date);
                }}
              >
                <CartesianGrid stroke="#11141218" vertical={false} />
                <XAxis type="number" dataKey="time" scale="time" domain={["dataMin", "dataMax"]} minTickGap={34} tickFormatter={compactDate} tick={{ fontSize: 11, fill: "#11141288" }} />
                <YAxis width={42} tick={{ fontSize: 11, fill: "#11141288" }} tickFormatter={(value) => Number(value).toFixed(1)} />
                <Tooltip content={<ShapeTooltip />} />
                {a ? <ReferenceArea x1={dayTime(a.start)} x2={dayTime(a.end)} fill="#1F7A75" fillOpacity={0.10} /> : null}
                {b ? <ReferenceArea x1={dayTime(b.start)} x2={dayTime(b.end)} fill="#C94F31" fillOpacity={0.10} /> : null}
                <ReferenceLine y={0} stroke="#C59A2D" strokeDasharray="5 5" label={{ value: "baseline", fill: "#8B6D23", fontSize: 10 }} />
                {aDate ? <ReferenceLine x={dayTime(aDate)} stroke="#1F7A75" strokeWidth={2} label={{ value: "A", fill: "#1F7A75", fontWeight: 900 }} /> : null}
                {bDate ? <ReferenceLine x={dayTime(bDate)} stroke="#C94F31" strokeWidth={2} label={{ value: "B", fill: "#C94F31", fontWeight: 900 }} /> : null}
                <Area type="linear" dataKey="range" fill="#1F7A7522" stroke="none" connectNulls={false} isAnimationActive={false} />
                <Line type="linear" dataKey="trend_index" stroke="#202522" strokeWidth={3} dot={false} connectNulls={false} isAnimationActive={false} />
                {showDaily ? <Scatter dataKey="raw_index" fill="#1F7A75" fillOpacity={0.3} isAnimationActive={false} /> : null}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <label className="mx-3 flex min-h-11 cursor-pointer items-center gap-2 text-sm font-semibold text-ink/70">
            <input type="checkbox" className="h-4 w-4 accent-teal" checked={showDaily} onChange={(event) => setShowDaily(event.target.checked)} />
            Show daily readings
          </label>
        </div>

        <div className="grid gap-3 border-t border-ink/10 bg-bone/60 p-4 md:grid-cols-[1fr_1fr_auto] md:items-end">
          <MarkerSelect marker="A" tone="teal" active={activeMarker === "a"} value={aDate} points={selectable} onActivate={() => setActiveMarker("a")} onChange={(value) => { setPreset("custom"); setADate(value); }} />
          <MarkerSelect marker="B" tone="coral" active={activeMarker === "b"} value={bDate} points={selectable} onActivate={() => setActiveMarker("b")} onChange={(value) => { setPreset("custom"); setBDate(value); }} />
          <Button
            variant="secondary"
            className="min-h-11"
            onClick={() => {
              if (current) {
                setReversed(!reversed);
                return;
              }
              setADate(bDate);
              setBDate(aDate);
            }}
          >
            <ArrowLeftRight className="h-4 w-4" />
            Swap
          </Button>
        </div>
      </Panel>

      {trend.events.length ? (
        <details className="text-sm font-bold text-ink/60">
          <summary className="cursor-pointer py-2">Capture changes and gaps ({trend.events.length})</summary>
          <EventStrip events={trend.events} />
        </details>
      ) : null}

      {trend.insights?.length ? <InsightsPanel insights={trend.insights} /> : null}

      <CompareStage comparison={compareQuery.data} loading={compareQuery.isLoading} error={compareQuery.error?.message} />

      <div className="grid gap-4 lg:grid-cols-[1.15fr_0.85fr]">
        <CalibrationPanel projectId={activeProject.id} trend={trend} />
        <MethodPanel projectId={activeProject.id} trend={trend} />
      </div>
    </PageFrame>
  );
}

function RecentChanges({ changes, selected, select }: { changes: FaceShapeChange[]; selected?: number; select: (days: number) => void }) {
  const missing = new Map<string, string[]>();
  for (const item of changes) {
    if (item.change != null) continue;
    const reason = item.reason ?? "Too few comparable dates.";
    missing.set(reason, [...(missing.get(reason) ?? []), item.days === 365 ? "1 year" : item.days + " days"]);
  }
  const supported = changes.filter((item) => item.change != null);
  const note = supported.find((item) => item.days === selected)?.match_note;
  return (
    <Panel>
      <h2 className="font-black text-ink">Changes over time</h2>
      <p className="mt-1 text-sm font-semibold text-ink/60">Each change compares two 21-day medians. When image formats differ, only days with similar poses and framing count.</p>
      <div className="mt-4 grid gap-3 sm:grid-flow-col sm:auto-cols-fr">
        {supported.map((item) => (
          <button key={item.days} type="button" aria-pressed={item.days === selected}
            onClick={() => select(item.days)}
            className={cn("flex flex-col rounded-lg border p-3 text-left", item.days === selected ? "border-teal bg-teal/5 ring-1 ring-teal" : "border-ink/10 bg-bone")}>
            <span className="text-xs font-black uppercase tracking-wide text-ink/65">{item.days === 365 ? "1 year" : item.days + " days"}</span>
            <span className="mt-1 font-mono text-2xl font-black text-ink">{formatSigned(item.change)}</span>
            <span className="text-sm font-bold text-teal">{item.direction === "steady" ? (item.matched_days && Math.abs(item.change ?? 0) > 0.2 ? "Direction uncertain" : "No clear change") : capitalize(item.direction) + "-looking"}</span>
            <span className="mt-2 text-xs font-semibold text-ink/60">Range {formatSigned(item.lower)} to {formatSigned(item.upper)}</span>
            <span className="mt-1 text-xs font-semibold text-ink/70">
              {item.matched_days ? item.matched_days + " matched pairs" : (item.a.used_days ?? item.a.days) + " vs " + (item.b.used_days ?? item.b.days) + " clear days"} · {item.confidence} reliability
            </span>
          </button>
        ))}
      </div>
      {note ? (
        <p className="mt-3 text-xs font-semibold leading-5 text-ink/65">{note}</p>
      ) : null}
      {[...missing].map(([reason, labels]) => (
        <div key={reason} className="mt-3 text-xs font-semibold leading-5 text-ink/65">
          <strong className="block text-ink">{labels.join(" and ")} unavailable</strong>
          {reason}
        </div>
      ))}
    </Panel>
  );
}

function CompareStage({ comparison, loading, error }: { comparison?: FaceShapeComparison; loading: boolean; error?: string }) {
  const [mode, setMode] = useState<CompareMode>("wipe");
  const [wipe, setWipe] = useState(50);
  return (
    <Panel className="overflow-hidden p-0">
      <div className="flex flex-col gap-3 border-b border-ink/10 px-4 py-4 md:flex-row md:items-center md:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <GitCompareArrows className="h-4 w-4 text-coral" />
            <h2 className="font-black text-ink">A / B comparison</h2>
          </div>
          <p className="mt-1 text-sm font-semibold text-ink/55">Each photo is close to its window’s median index. Outline view compares median contours at the same scale.</p>
        </div>
        <div className="grid grid-cols-3 rounded-md border border-ink/10 bg-bone p-1">
          {(["wipe", "side", "outline"] as CompareMode[]).map((item) => (
            <button key={item} type="button" onClick={() => setMode(item)} className={cn("min-h-11 rounded px-3 text-xs font-black capitalize", mode === item ? "bg-ink text-paper" : "text-ink/55")}>
              {item}
            </button>
          ))}
        </div>
      </div>
      {loading ? <div className="h-[28rem] animate-pulse bg-ink/8" /> : error ? <div className="p-6 text-sm font-semibold text-coral">{error}</div> : comparison ? (
        <div>
          <div className="grid bg-ink lg:grid-cols-[minmax(0,1fr)_21rem]">
            <div className="relative min-h-[24rem] overflow-hidden md:min-h-[34rem]">
              {mode === "side" ? <SideBySide comparison={comparison} /> : mode === "outline" ? <ContourStage a={comparison.a} b={comparison.b} /> : <WipeStage comparison={comparison} wipe={wipe} />}
              {mode === "wipe" ? (
                <label className="absolute inset-x-4 bottom-4 rounded-md bg-paper/95 p-3 shadow-lg backdrop-blur">
                  <span className="sr-only">Move before and after divider</span>
                  <input aria-label="Move before and after divider" type="range" min="0" max="100" value={wipe} onChange={(event) => setWipe(Number(event.target.value))} className="w-full accent-coral" />
                </label>
              ) : null}
            </div>
            <div className="bg-paper p-5">
              <Badge tone={comparison.confidence === "high" ? "good" : comparison.confidence === "low" ? "warn" : "default"}>{capitalize(comparison.confidence)} reliability</Badge>
              {!comparison.limitations?.length && (
                <>
                  <div className="mt-4 text-4xl font-black tracking-tight text-ink">{formatSigned(comparison.delta)}</div>
                  <div className="mt-1 text-xs font-black uppercase tracking-[0.16em] text-ink/45">index change · A to B</div>
                  {comparison.change_lower != null && comparison.change_upper != null && (
                    <div className="mt-2 text-sm text-ink/65">Estimated range {formatSigned(comparison.change_lower)} to {formatSigned(comparison.change_upper)}</div>
                  )}
                </>
              )}
              <p className="mt-4 text-lg font-black leading-7 text-ink">{comparisonSentence(comparison)}</p>
              {comparison.match_note ? <p className="mt-2 text-sm leading-5 text-ink/70">{comparison.match_note}</p> : null}
              <div className="mt-5 space-y-2">
                {!comparison.limitations?.length && comparison.contributions.slice(0, 3).map((item) => (
                  <div key={item.feature} className="border-b border-ink/8 pb-2 text-sm">
                    <span className="font-semibold text-ink/60">{capitalize(item.region)}</span>
                    <span className="mt-0.5 block font-black text-ink">{item.observation ?? "Looks different"}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
          <div className="grid gap-2 border-t border-ink/10 bg-bone p-4 sm:grid-cols-2">
            <PeriodLabel marker="A" period={comparison.a} tone="teal" />
            <PeriodLabel marker="B" period={comparison.b} tone="coral" />
          </div>
        </div>
      ) : <div className="p-6 text-sm font-semibold text-ink/55">Choose two periods to compare.</div>}
    </Panel>
  );
}

function WipeStage({ comparison, wipe }: { comparison: FaceShapeComparison; wipe: number }) {
  return (
    <div className="absolute inset-0 bg-ink">
      <FaceImage period={comparison.a} label="A" />
      <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${wipe}%)` }}><FaceImage period={comparison.b} label="B" /></div>
      <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-paper shadow-[0_0_0_1px_rgba(0,0,0,.25)]" style={{ left: `${wipe}%` }} />
    </div>
  );
}

function SideBySide({ comparison }: { comparison: FaceShapeComparison }) {
  return <div className="absolute inset-0 grid grid-cols-2"><div className="relative border-r border-paper/30"><FaceImage period={comparison.a} label="A" /></div><div className="relative"><FaceImage period={comparison.b} label="B" /></div></div>;
}

function FaceImage({ period, label }: { period: FaceShapeComparePeriod; label: string }) {
  return (
    <>
      <img src={apiUrl(period.representative.aligned_url)} alt={`${label} representative aligned selfie`} className="absolute inset-0 h-full w-full object-cover" onError={(event) => { event.currentTarget.src = apiUrl(period.representative.image_url); }} />
      <span className="absolute left-3 top-3 grid h-10 w-10 place-items-center rounded-full bg-paper text-sm font-black text-ink shadow-lg">{label}</span>
    </>
  );
}

function ContourStage({ a, b }: { a: FaceShapeComparePeriod; b: FaceShapeComparePeriod }) {
  return <div className="absolute inset-0 grid place-items-center bg-[radial-gradient(circle_at_center,#2c3430_0%,#111412_70%)] p-8"><svg viewBox="0 0 100 100" className="h-full w-full max-w-xl" role="img" aria-label="Overlaid face contours for periods A and B"><path d={contourPath(a.contour, a.contour, b.contour)} fill="#1F7A7520" stroke="#57B8B0" strokeWidth="1.2" /><path d={contourPath(b.contour, a.contour, b.contour)} fill="#C94F3118" stroke="#F08062" strokeWidth="1.2" strokeDasharray="2 1" /></svg></div>;
}

function CalibrationPanel({ projectId, trend }: { projectId: number; trend: FaceShapeTrend }) {
  const queryClient = useQueryClient();
  const calibration = trend.calibration;
  const [open, setOpen] = useState(false);
  const [lighter, setLighter] = useState<FaceShapePeriod>({ start: calibration?.lighter?.start ?? "", end: calibration?.lighter?.end ?? "" });
  const [fuller, setFuller] = useState<FaceShapePeriod>({ start: calibration?.fuller?.start ?? "", end: calibration?.fuller?.end ?? "" });
  const mutation = useMutation({
    mutationFn: (payload: { lighter?: FaceShapePeriod | null; fuller?: FaceShapePeriod | null }) => api.updateFaceShapeProfile(projectId, payload),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["face-shape", projectId] });
      setOpen(false);
    },
  });
  return (
    <Panel>
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2"><Sparkles className="h-4 w-4 text-amber" /><h2 className="font-black text-ink">Personal calibration</h2></div>
          <p className="mt-2 text-sm font-semibold leading-6 text-ink/55">Mark one known lighter period and one known fuller period. No weight value is stored.</p>
        </div>
        <Badge tone={calibration?.status === "calibrated" ? "good" : "default"}>{calibration?.status === "calibrated" ? "Calibrated" : "Automatic"}</Badge>
      </div>
      {!open ? <Button variant="secondary" className="mt-4" onClick={() => setOpen(true)}>{calibration?.status === "calibrated" ? "Edit anchor periods" : "Choose anchor periods"}</Button> : (
        <div className="mt-4 space-y-4 border-t border-ink/10 pt-4">
          <PeriodInputs label="Known lighter" value={lighter} onChange={setLighter} />
          <PeriodInputs label="Known fuller" value={fuller} onChange={setFuller} />
          {mutation.error ? <div className="rounded-md border border-coral/25 bg-coral/10 p-3 text-xs font-semibold text-coral">{mutation.error.message}</div> : null}
          <div className="flex flex-wrap gap-2">
            <Button disabled={!lighter.start || !lighter.end || !fuller.start || !fuller.end || mutation.isPending} onClick={() => mutation.mutate({ lighter, fuller })}><Check className="h-4 w-4" />Save calibration</Button>
            <Button variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
            {calibration?.status === "calibrated" ? <Button variant="ghost" onClick={() => mutation.mutate({ lighter: null, fuller: null })}>Use automatic model</Button> : null}
          </div>
        </div>
      )}
    </Panel>
  );
}

function InsightsPanel({ insights }: { insights: NonNullable<FaceShapeTrend["insights"]> }) {
  return (
    <Panel>
      <div className="flex items-center gap-2"><Sparkles className="h-4 w-4 text-amber" /><h2 className="font-black text-ink">What stands out</h2></div>
      <div className="mt-3 grid gap-2 md:grid-cols-3">
        {insights.map((insight) => (
          <div key={`${insight.kind}-${insight.title}`} className="rounded-md border border-ink/10 bg-bone p-3">
            <h3 className="text-sm font-black text-ink">{insight.title}</h3>
            <p className="mt-1 text-sm font-semibold leading-5 text-ink/55">{insight.detail}</p>
          </div>
        ))}
      </div>
    </Panel>
  );
}

function MethodPanel({ projectId, trend }: { projectId: number; trend: FaceShapeTrend }) {
  return (
    <Panel>
      <details>
        <summary className="flex min-h-11 cursor-pointer list-none items-center justify-between gap-3 font-black text-ink">
          <span className="flex items-center gap-2"><Info className="h-4 w-4 text-teal" />How this was calculated</span>
          <CircleGauge className="h-4 w-4 text-ink/35" />
        </summary>
        <div className="mt-3 space-y-3 text-sm font-semibold leading-6 text-ink/60">
          <p>The index combines six lower-face measurements after aligning the eyes and correcting for image proportions. It excludes the forehead and hair silhouette. Temple balance and symmetry are separate observations.</p>
          <p>Each day has one vote. {trend.quality_checks?.nuisance_correction === "validated_adjacent_days"
            ? "The model checked pose and framing corrections on " + trend.quality_checks.adjacent_pairs + " pairs of consecutive days with matching capture settings."
            : trend.quality_checks?.nuisance_correction === "within_day" ? "Pose corrections use retakes from the same day and capture setup." : "Capture quality filters are active."} Estimated ranges account for variation in nearby days. Lighting, beards and camera distance can still affect the result.</p>
          <p>The baseline is frozen across {trend.baseline?.observation_count ?? 0} eligible selfies from {formatDateRange(trend.baseline?.start, trend.baseline?.end)}.</p>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <EvidenceStat label="Used" value={trend.coverage.eligible_photos ?? 0} />
            <EvidenceStat label="Excluded" value={trend.coverage.excluded_photos ?? 0} />
          </div>
          <p className="rounded-md bg-amber/10 p-3 text-xs leading-5 text-ink/65">For consistent readings, use the same camera, crop and distance. Keep your head level and relax your expression. The index cannot measure weight or diagnose a condition.</p>
          <div className="border-t border-ink/10 pt-3">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-[0.12em] text-ink/45"><Download className="h-4 w-4" />Export</div>
            <div className="mt-2 flex flex-wrap gap-2">
              <a href={apiUrl(`/api/projects/${projectId}/face-shape/export?format=csv`)} download className="inline-flex min-h-11 items-center rounded-md bg-ink px-3 text-sm font-bold text-paper hover:bg-graphite">Spreadsheet</a>
              <a href={apiUrl(`/api/projects/${projectId}/face-shape/export?format=json`)} download className="inline-flex min-h-11 items-center rounded-md bg-bone px-3 text-sm font-bold text-ink hover:bg-ink/10">Full analysis</a>
            </div>
          </div>
        </div>
      </details>
    </Panel>
  );
}

function PeriodInputs({ label, value, onChange }: { label: string; value: FaceShapePeriod; onChange: (value: FaceShapePeriod) => void }) {
  return <fieldset><legend className="text-xs font-black uppercase tracking-[0.14em] text-ink/55">{label}</legend><div className="mt-2 grid grid-cols-2 gap-2"><input aria-label={`${label} start`} type="date" value={value.start} onChange={(event) => onChange({ ...value, start: event.target.value })} className="min-h-11 rounded-md border border-ink/15 bg-paper px-3 text-sm font-bold text-ink" /><input aria-label={`${label} end`} type="date" value={value.end} onChange={(event) => onChange({ ...value, end: event.target.value })} className="min-h-11 rounded-md border border-ink/15 bg-paper px-3 text-sm font-bold text-ink" /></div></fieldset>;
}

function MarkerSelect({ marker, tone, active, value, points, onActivate, onChange }: { marker: string; tone: "teal" | "coral"; active: boolean; value: string | null; points: FaceShapePoint[]; onActivate: () => void; onChange: (value: string) => void }) {
  return <label className={cn("rounded-md border bg-paper p-3", active ? tone === "teal" ? "border-teal ring-2 ring-teal/15" : "border-coral ring-2 ring-coral/15" : "border-ink/10")}><span className="flex items-center gap-2 text-xs font-black uppercase tracking-[0.14em] text-ink/55"><button type="button" onClick={onActivate} aria-pressed={active} className={cn("grid h-11 w-11 place-items-center rounded-full text-paper", tone === "teal" ? "bg-teal" : "bg-coral")}>{marker}</button>{active ? "Chart selects this marker" : "Select marker"}</span><input aria-label={`Period ${marker}`} type="date" min={points[0]?.date} max={points[points.length - 1]?.date} value={value ?? ""} onFocus={onActivate} onChange={(event) => { const point = nearestPoint(points, event.target.value); if (point) onChange(point.date); }} className="mt-2 min-h-11 w-full rounded-md border border-ink/10 bg-bone px-3 text-sm font-black text-ink" /><span className="mt-1 block text-xs font-semibold text-ink/45">{formatIndex(points.find((point) => point.date === value)?.trend_index)} index · snaps to a clear selfie</span></label>;
}

function EventStrip({ events }: { events: Array<{ date: string; type: string; label: string }> }) {
  return (
    <Panel>
      <div className="flex items-center gap-2 text-sm font-black text-ink">
        <Info className="h-4 w-4 text-teal" />Capture history
      </div>
      <div className="mt-2 space-y-2 text-xs font-semibold text-ink/70">
        {[...events].reverse().map((event, index) => (
          <div key={event.date + index}>
            <strong className="block text-ink">{formatFullDate(event.date)}</strong>
            {event.label}{["archive_gap", "capture_profile_change"].includes(event.type) ? " · New trend segment" : ""}
          </div>
        ))}
      </div>
    </Panel>
  );
}

function PeriodLabel({ marker, period, tone }: { marker: string; period: FaceShapeComparePeriod; tone: "teal" | "coral" }) {
  return <div className="flex items-center gap-3 rounded-md border border-ink/10 bg-paper p-3"><span className={cn("grid h-10 w-10 shrink-0 place-items-center rounded-full font-black text-paper", tone === "teal" ? "bg-teal" : "bg-coral")}>{marker}</span><div className="min-w-0"><div className="truncate text-sm font-black text-ink">{formatDateRange(period.start, period.end)}</div><div className="mt-0.5 text-xs font-semibold text-ink/55">{period.distinct_days} days · Index {formatIndex(period.index)}</div></div></div>;
}

function HeroMetric({ label, value }: { label: string; value: string }) { return <div className="rounded-md border border-paper/10 bg-paper/8 p-3"><div className="text-[0.62rem] font-black uppercase tracking-[0.14em] text-paper/75">{label}</div><div className="mt-1 font-mono text-2xl font-black text-paper">{value}</div></div>; }
function EvidenceStat({ label, value }: { label: string; value: number }) { return <div className="rounded-md border border-ink/10 bg-bone p-3"><div className="font-black uppercase tracking-[0.12em] text-ink/45">{label}</div><div className="mt-1 text-xl font-black text-ink">{value.toLocaleString()}</div></div>; }

function ShapeTooltip({ active, payload }: { active?: boolean; payload?: Array<{ payload: FaceShapePoint }>; label?: string }) {
  const point = payload?.[0]?.payload;
  if (!active || !point || point.is_break) return null;
  return <div className="rounded-md border border-ink/10 bg-paper p-3 shadow-xl"><div className="text-xs font-black text-ink">{formatFullDate(point.date)}</div><div className="mt-1 font-mono text-lg font-black text-ink">{formatIndex(point.trend_index)}</div><div className="text-xs font-semibold text-ink/55">Daily {formatIndex(point.raw_index)} · {point.sample_count ?? 0} nearby days{point.context_only ? " · Excluded from fit" : ""}</div></div>;
}

function NoProject() { return <PageFrame size="narrow"><Panel><ScanFace className="h-7 w-7 text-teal" /><h1 className="mt-3 text-2xl font-black text-ink">Face Change</h1><p className="mt-2 text-sm font-semibold text-ink/55">Create a project and add selfies before building a personal face-shape trend.</p></Panel></PageFrame>; }
function ShapeLoading() { return <PageFrame size="wide"><div className="space-y-4"><div className="h-48 animate-pulse rounded-xl bg-ink/10" /><div className="h-96 animate-pulse rounded-xl bg-ink/8" /></div></PageFrame>; }
function ShapePreparing({ pending, error }: { pending: boolean; error?: string }) { return <PageFrame size="narrow"><Panel className="text-center"><ScanFace className="mx-auto h-10 w-10 text-teal" /><h1 className="mt-4 text-2xl font-black text-ink">Building your face-shape baseline</h1><p className="mt-2 text-sm font-semibold leading-6 text-ink/55">Existing landmarks are being measured locally. Your photos are not uploaded or changed.</p>{pending ? <div className="mt-4 text-xs font-black uppercase tracking-[0.14em] text-teal">Analysis started</div> : null}{error ? <div className="mt-4 text-xs font-semibold text-coral">{error}</div> : null}</Panel></PageFrame>; }
function ShapeError({ message, onRetry }: { message: string; onRetry: () => void }) { return <PageFrame size="narrow"><Panel className="border border-coral/25 bg-coral/10"><h1 className="text-xl font-black text-ink">Face Change unavailable</h1><p className="mt-2 text-sm font-semibold text-ink/60">{message}</p><Button className="mt-4" onClick={onRetry}>Try again</Button></Panel></PageFrame>; }
function InsufficientShape({ count, required }: { count: number; required: number }) { return <PageFrame size="narrow"><Panel><ScanFace className="h-8 w-8 text-teal" /><h1 className="mt-3 text-2xl font-black text-ink">A few more clear selfies</h1><p className="mt-2 text-sm font-semibold leading-6 text-ink/55">A reliable personal baseline needs at least {required} distinct days with clear, front-facing selfies. {count} are ready now.</p></Panel></PageFrame>; }

function dayTime(day: string) { return Date.parse(day + "T00:00:00Z"); }
function filterRange(points: FaceShapePoint[], range: Range) {
  if (range === "all" || !points.length) return points;
  const start = shiftDate(points[points.length - 1].date, range === "6m" ? -183 : -365);
  return points.filter((point) => point.date >= start);
}

function nearestPoint(points: FaceShapePoint[], target: string) {
  const time = dayTime(target);
  if (!Number.isFinite(time)) return null;
  return points.reduce<FaceShapePoint | null>((best, point) =>
    !best || Math.abs(dayTime(point.date) - time) < Math.abs(dayTime(best.date) - time) ? point : best, null);
}
function periodForPoint(point: FaceShapePoint | null): FaceShapePeriod | null { return point ? { start: point.window_start ?? point.date, end: point.window_end ?? point.date } : null; }
function shiftDate(value: string, days: number) { return new Date(dayTime(value) + days * 86400000).toISOString().slice(0, 10); }
function formatIndex(value: number | null | undefined) { if (value == null) return "—"; return (value >= .005 ? "+" : "") + (Math.abs(value) < .005 ? 0 : value).toFixed(2); }
function formatSigned(value: number | null | undefined) { return formatIndex(value); }
function compactDate(value: number) { return new Date(value).toLocaleDateString(undefined, { timeZone: "UTC", month: "short", year: "2-digit" }); }
function formatFullDate(value: string) { const parsed = new Date(`${value}T12:00:00`); return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }); }
function formatDateRange(start?: string | null, end?: string | null) { if (!start || !end) return "unknown dates"; return start === end ? formatFullDate(start) : `${formatFullDate(start)} – ${formatFullDate(end)}`; }
function capitalize(value: string) { return value ? value[0].toUpperCase() + value.slice(1) : value; }
function summarySentence(direction: string | undefined, days: number) {
  if (direction === "fuller" || direction === "leaner") return capitalize(direction) + "-looking over " + days + " days";
  if (direction === "steady") return "No clear change over " + days + " days";
  return "Your face-shape trend";
}
function comparisonSentence(comparison: FaceShapeComparison) {
  if (comparison.limitations?.length) return comparison.explanation ?? "These periods differ in capture conditions or have too few days for a reliable shape-change conclusion.";
  if (comparison.matched_days && comparison.conclusion === "no_clear_change") {
    return "The estimate is " + (comparison.delta < 0 ? "lower" : comparison.delta > 0 ? "higher" : "unchanged") + ", but the evidence is too uncertain to establish a sustained change.";
  }
  if (comparison.conclusion === "no_clear_change") return "No clear shape change rises above the normal variation in these periods.";
  return "Period B looks " + comparison.conclusion + " than period A.";
}

export function contourPath(points: Array<[number, number]>, a: Array<[number, number]>, b: Array<[number, number]>) {
  const all = [...a, ...b];
  const xs = all.map(([x]) => x);
  const ys = all.map(([, y]) => y);
  const centerX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const centerY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const scale = 84 / Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), .001);
  return points.map(([x, y], i) => (i ? "L" : "M") + (50 + (x - centerX) * scale) + "," + (50 + (y - centerY) * scale)).join(" ") + " Z";
}
