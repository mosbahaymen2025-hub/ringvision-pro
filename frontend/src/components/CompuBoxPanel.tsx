import { useEffect, useMemo, useRef, useState } from 'react';
import { ShieldCheck, Zap } from 'lucide-react';
import { FighterMeta, PunchEvent, PunchType, RangeState } from '../types';

interface CompuBoxPanelProps {
  fightersMeta: Record<'A' | 'B', FighterMeta>;
  events: PunchEvent[];
  currentTime: number;
  liveMode: boolean;
  onToggleLiveMode: () => void;
  roundsCount?: number;
  selectedRound?: number; // 0 = Full Match, 1..N = specific round
  onSelectRound?: (r: number) => void;
  rangeState: RangeState;
  distanceM: number;
  swapsPrevented: number;
  occlusionRecoveries: number;
}

export function CompuBoxPanel({
  fightersMeta,
  events,
  currentTime,
  liveMode,
  onToggleLiveMode,
  roundsCount = 1,
  selectedRound = 0,
  onSelectRound,
  rangeState,
  distanceM,
  swapsPrevented,
  occlusionRecoveries,
}: CompuBoxPanelProps) {
  // Quantize playhead to 50ms buckets for zero-lag memoized updates while staying visually instant
  const tBucket = liveMode ? Math.floor(currentTime * 20) / 20 : 1e9;

  const { a, b } = useMemo(() => {
    const filtered = events.filter(
      (e) =>
        !e.deleted &&
        (selectedRound === 0 || e.round === selectedRound) &&
        (!liveMode || e.timestamp <= tBucket)
    );

    const calc = (fid: 'A' | 'B') => {
      const mine = filtered.filter((e) => e.fighter_id === fid);
      const isBlocked = (e: PunchEvent) => Boolean(e.blocked || e.outcome === 'blocked');
      const isLanded = (e: PunchEvent) => !isBlocked(e) && Boolean(e.outcome ? e.outcome === 'landed' : e.landed);
      const landed = mine.filter(isLanded);
      const blocked = mine.filter(isBlocked);
      const head = mine.filter((e) => e.target_zone === 'head');
      const body = mine.filter((e) => e.target_zone === 'body');
      const byType = (t: PunchType) => {
        const m = mine.filter((e) => e.punch_type === t);
        return { thrown: m.length, landed: m.filter(isLanded).length, blocked: m.filter(isBlocked).length };
      };
      return {
        thrown: mine.length,
        landed: landed.length,
        blocked: blocked.length,
        acc: mine.length ? Math.round((landed.length / mine.length) * 100) : 0,
        headThrown: head.length,
        headLanded: head.filter(isLanded).length,
        bodyThrown: body.length,
        bodyLanded: body.filter(isLanded).length,
        jab: byType('jab'),
        cross: byType('cross'),
        hook: byType('hook'),
        uppercut: byType('uppercut'),
      };
    };

    return { a: calc('A'), b: calc('B') };
  }, [events, selectedRound, liveMode, tBucket]);

  // Brief green pulse/flash the exact instant a fighter's Landed count ticks up +1
  const prevLandedRef = useRef<{ a: number; b: number; round: number; live: boolean }>({
    a: a.landed,
    b: b.landed,
    round: selectedRound,
    live: liveMode,
  });
  const [flashA, setFlashA] = useState(false);
  const [flashB, setFlashB] = useState(false);

  useEffect(() => {
    const prev = prevLandedRef.current;
    // Don't flash when switching rounds or toggling modes
    if (prev.round === selectedRound && prev.live === liveMode && liveMode) {
      if (a.landed > prev.a) {
        setFlashA(true);
        const id = window.setTimeout(() => setFlashA(false), 520);
        prevLandedRef.current = { a: a.landed, b: b.landed, round: selectedRound, live: liveMode };
        return () => window.clearTimeout(id);
      }
      if (b.landed > prev.b) {
        setFlashB(true);
        const id = window.setTimeout(() => setFlashB(false), 520);
        prevLandedRef.current = { a: a.landed, b: b.landed, round: selectedRound, live: liveMode };
        return () => window.clearTimeout(id);
      }
    }
    prevLandedRef.current = { a: a.landed, b: b.landed, round: selectedRound, live: liveMode };
  }, [a.landed, b.landed, selectedRound, liveMode]);

  const rows: { label: string; a: string; b: string; aPct: number; bPct: number }[] = [
    { label: 'JAB', a: `${a.jab.landed}/${a.jab.thrown}`, b: `${b.jab.landed}/${b.jab.thrown}`, aPct: a.jab.landed, bPct: b.jab.landed },
    { label: 'CROSS', a: `${a.cross.landed}/${a.cross.thrown}`, b: `${b.cross.landed}/${b.cross.thrown}`, aPct: a.cross.landed, bPct: b.cross.landed },
    { label: 'HOOK', a: `${a.hook.landed}/${a.hook.thrown}`, b: `${b.hook.landed}/${b.hook.thrown}`, aPct: a.hook.landed, bPct: b.hook.landed },
    { label: 'UPPERCUT', a: `${a.uppercut.landed}/${a.uppercut.thrown}`, b: `${b.uppercut.landed}/${b.uppercut.thrown}`, aPct: a.uppercut.landed, bPct: b.uppercut.landed },
  ];

  const stateBadge =
    rangeState === 'clinch'
      ? 'border-clinch/60 bg-clinch/15 text-clinch'
      : rangeState === 'in_range'
        ? 'border-landed/50 bg-landed/10 text-landed'
        : 'border-slate-600 bg-slate-800/50 text-slate-300';

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-slateborder bg-slatecard p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <Zap className={`h-4 w-4 ${liveMode ? 'text-landed animate-pulse' : 'text-landed'}`} />
          <h3 className="text-xs font-bold uppercase tracking-wider text-white">CompuBox</h3>
        </div>
        <div className="flex items-center gap-1.5">
          {roundsCount > 1 && onSelectRound && (
            <select
              value={selectedRound}
              onChange={(e) => onSelectRound(Number(e.target.value))}
              className="rounded border border-slateborder bg-obsidian px-2 py-0.5 font-mono text-[10px] font-semibold text-white"
              title="Filter CompuBox & Timeline by round"
            >
              <option value={0}>Full Match</option>
              {Array.from({ length: roundsCount }, (_, idx) => (
                <option key={idx + 1} value={idx + 1}>
                  Round {idx + 1}
                </option>
              ))}
            </select>
          )}
          <button
            onClick={onToggleLiveMode}
            className={`rounded border px-2 py-0.5 font-mono text-[10px] font-bold transition ${
              liveMode
                ? 'border-landed bg-landed/15 text-landed shadow-[0_0_10px_rgba(0,230,118,0.2)]'
                : 'border-slateborder bg-obsidian text-slate-300 hover:border-slate-500'
            }`}
            title="Toggle real-time +1 counter up to playhead vs full round total"
          >
            {liveMode ? '● LIVE PLAYBACK' : 'ROUND TOTAL'}
          </button>
        </div>
      </div>

      {/* Live spatial range badge */}
      <div className={`flex items-center justify-between rounded-lg border px-3 py-1.5 font-mono text-[11px] font-bold ${stateBadge}`}>
        <span>{rangeState.replace('_', ' ').toUpperCase()}</span>
        <span className="tabular">{distanceM.toFixed(2)}m SEP</span>
      </div>

      {/* Main score comparison with real-time +1 green flash */}
      <div className="grid grid-cols-3 items-center gap-2 rounded-lg border border-slateborder bg-obsidian p-2.5 text-center">
        <div
          className={`relative rounded-lg px-2 py-1.5 transition-all duration-300 ${
            flashA ? 'bg-landed/20 ring-2 ring-landed shadow-[0_0_16px_rgba(0,230,118,0.45)]' : ''
          }`}
        >
          {flashA && (
            <span className="absolute -top-2 right-1 rounded bg-landed px-1 font-mono text-[9px] font-extrabold text-obsidian">
              +1
            </span>
          )}
          <div className="truncate text-[11px] font-bold text-redcorner">{fightersMeta.A.name}</div>
          <div className={`font-mono text-2xl font-extrabold tabular ${flashA ? 'text-landed' : 'text-white'}`}>
            {a.landed}
          </div>
          <div className="font-mono text-[10px] text-slate-400 tabular">/{a.thrown} ({a.acc}%)</div>
          <div className="mt-0.5 font-mono text-[9px] font-semibold text-clinch tabular">{a.blocked} BLK</div>
        </div>
        <div className="flex flex-col items-center gap-1">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-500">Landed</span>
          <div className="h-px w-full bg-slateborder" />
          <span className="text-[10px] text-slate-500">
            {liveMode ? (selectedRound > 0 ? `R${selectedRound} LIVE` : 'LIVE') : (selectedRound > 0 ? `R${selectedRound} TOT` : 'TOTAL')}
          </span>
        </div>
        <div
          className={`relative rounded-lg px-2 py-1.5 transition-all duration-300 ${
            flashB ? 'bg-landed/20 ring-2 ring-landed shadow-[0_0_16px_rgba(0,230,118,0.45)]' : ''
          }`}
        >
          {flashB && (
            <span className="absolute -top-2 left-1 rounded bg-landed px-1 font-mono text-[9px] font-extrabold text-obsidian">
              +1
            </span>
          )}
          <div className="truncate text-[11px] font-bold text-bluecorner">{fightersMeta.B.name}</div>
          <div className={`font-mono text-2xl font-extrabold tabular ${flashB ? 'text-landed' : 'text-white'}`}>
            {b.landed}
          </div>
          <div className="font-mono text-[10px] text-slate-400 tabular">/{b.thrown} ({b.acc}%)</div>
          <div className="mt-0.5 font-mono text-[9px] font-semibold text-clinch tabular">{b.blocked} BLK</div>
        </div>
      </div>

      {/* Head vs Body breakdown */}
      <div className="grid grid-cols-2 gap-2 text-center font-mono text-[11px]">
        <div className="rounded-lg border border-slateborder bg-obsidian/70 p-2">
          <div className="text-[10px] uppercase text-slate-400">Head Shots</div>
          <div className="mt-1 flex justify-around font-bold tabular">
            <span className="text-redcorner">{a.headLanded}/{a.headThrown}</span>
            <span className="text-bluecorner">{b.headLanded}/{b.headThrown}</span>
          </div>
        </div>
        <div className="rounded-lg border border-slateborder bg-obsidian/70 p-2">
          <div className="text-[10px] uppercase text-slate-400">Body Shots</div>
          <div className="mt-1 flex justify-around font-bold tabular">
            <span className="text-redcorner">{a.bodyLanded}/{a.bodyThrown}</span>
            <span className="text-bluecorner">{b.bodyLanded}/{b.bodyThrown}</span>
          </div>
        </div>
      </div>

      {/* Punch Type matrix */}
      <div className="space-y-2 pt-1">
        {rows.map((r) => {
          const total = Math.max(1, r.aPct + r.bPct);
          return (
            <div key={r.label}>
              <div className="mb-0.5 flex items-center justify-between font-mono text-[11px] tabular">
                <span className="text-redcorner">{r.a}</span>
                <span className="text-[10px] font-semibold tracking-wider text-slate-400">{r.label}</span>
                <span className="text-bluecorner">{r.b}</span>
              </div>
              <div className="flex h-1.5 overflow-hidden rounded-full bg-slate-800">
                <div className="bg-redcorner transition-all duration-200" style={{ width: `${(r.aPct / total) * 100}%` }} />
                <div className="bg-bluecorner transition-all duration-200" style={{ width: `${(r.bPct / total) * 100}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Pipeline Safeguard Telemetry */}
      <div className="mt-1 flex items-center justify-between rounded-lg border border-slateborder bg-obsidian/60 px-2.5 py-2 text-[10px] text-slate-400">
        <span className="flex items-center gap-1">
          <ShieldCheck className="h-3.5 w-3.5 text-landed" />
          Swaps Blocked: <strong className="text-slate-200 tabular">{swapsPrevented}</strong>
        </span>
        <span>
          Occlusion Fixes: <strong className="text-clinch tabular">{occlusionRecoveries}</strong>
        </span>
      </div>
    </div>
  );
}
