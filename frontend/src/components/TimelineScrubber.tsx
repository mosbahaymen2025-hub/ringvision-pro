import { useState } from 'react';
import { ClinchWindow, PunchEvent } from '../types';

interface TimelineScrubberProps {
  duration: number;
  rangeStart?: number;
  rangeEnd?: number;
  currentTime: number;
  events: PunchEvent[];
  clinchWindows: ClinchWindow[];
  restWindows?: { start: number; end: number; duration: number; reason?: string }[];
  selectedEventId: string | null;
  onSeek: (t: number) => void;
  onSelectEvent: (ev: PunchEvent) => void;
}

export function TimelineScrubber({
  duration,
  rangeStart = 0,
  rangeEnd,
  currentTime,
  events,
  clinchWindows,
  restWindows = [],
  selectedEventId,
  onSeek,
  onSelectEvent,
}: TimelineScrubberProps) {
  const [hovered, setHovered] = useState<PunchEvent | null>(null);
  const winStart = rangeStart;
  const winEnd = rangeEnd && rangeEnd > winStart ? rangeEnd : Math.max(1, duration);
  const span = Math.max(1, winEnd - winStart);
  const activeEvents = events.filter((e) => !e.deleted && e.timestamp >= winStart && e.timestamp <= winEnd);
  const visClinch = clinchWindows.filter((c) => c.end >= winStart && c.start <= winEnd);
  const visRest = restWindows.filter((r) => r.end >= winStart && r.start <= winEnd);
  const toPct = (t: number) => Math.min(100, Math.max(0, ((t - winStart) / span) * 100));
  const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

  return (
    <div className="rounded-xl border border-slateborder bg-slatecard p-3">
      <div className="mb-2 flex items-center justify-between text-[11px]">
        <div className="flex items-center gap-3">
          <span className="font-semibold uppercase tracking-wider text-slate-300">Synchronized Event Timeline</span>
          <span className="flex items-center gap-1 text-slate-400">
            <span className="h-2 w-2 rounded-full bg-redcorner" /> Boxer A
          </span>
          <span className="flex items-center gap-1 text-slate-400">
            <span className="h-2 w-2 rounded-full bg-bluecorner" /> Boxer B
          </span>
          <span className="flex items-center gap-1 text-slate-400">
            <span className="h-2 w-3 rounded-sm bg-clinch/35 border border-clinch/70" /> Clinch
          </span>
          {visRest.length > 0 && (
            <span className="flex items-center gap-1 text-slate-400">
              <span className="h-2 w-3 rounded-sm bg-slate-600/50 border border-slate-500" /> Rest
            </span>
          )}
        </div>
        <div className="font-mono text-slate-300 tabular">
          {fmt(currentTime)} / {fmt(winEnd)} ({activeEvents.length} shots)
        </div>
      </div>

      {/* Main dual-lane track */}
      <div
        className="relative h-14 w-full cursor-pointer select-none overflow-visible rounded-lg border border-slateborder bg-obsidian"
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
          onSeek(winStart + frac * span);
        }}
      >
        {/* Center divider */}
        <div className="absolute left-0 right-0 top-1/2 h-px bg-slateborder/80" />

        {/* Rest break bands */}
        {visRest.map((rw, i) => (
          <div
            key={`r-${i}`}
            style={{ left: `${toPct(rw.start)}%`, width: `${Math.max(0.8, toPct(rw.end) - toPct(rw.start))}%` }}
            title={`Rest Break ${fmt(rw.start)}–${fmt(rw.end)}`}
            className="absolute bottom-0 top-0 border-x border-slate-500/50 bg-slate-700/35"
          />
        ))}

        {/* Clinch windows */}
        {visClinch.map((cw, i) => (
          <div
            key={i}
            style={{ left: `${toPct(cw.start)}%`, width: `${Math.max(0.4, toPct(cw.end) - toPct(cw.start))}%` }}
            title={`Clinch ${cw.start.toFixed(1)}s–${cw.end.toFixed(1)}s (${cw.duration}s)`}
            className="absolute bottom-0 top-0 border-x border-clinch/50 bg-clinch/15"
          />
        ))}

        {/* Punch event markers (Red top lane, Blue bottom lane) */}
        {activeEvents.map((ev) => {
          const pct = toPct(ev.timestamp);
          const isA = ev.fighter_id === 'A';
          const selected = ev.id === selectedEventId;
          return (
            <button
              key={ev.id}
              onClick={(e) => {
                e.stopPropagation();
                onSelectEvent(ev);
              }}
              onMouseEnter={() => setHovered(ev)}
              onMouseLeave={() => setHovered(null)}
              style={{ left: `${pct}%` }}
              className={`absolute -translate-x-1/2 rounded-full transition hover:scale-150 ${
                isA ? 'top-[18%]' : 'bottom-[18%]'
              } ${
                ev.outcome === 'blocked' || ev.blocked
                  ? isA
                    ? 'h-2.5 w-2.5 bg-clinch/80 ring-1 ring-redcorner'
                    : 'h-2.5 w-2.5 bg-clinch/80 ring-1 ring-bluecorner'
                  : ev.landed
                    ? isA
                      ? 'h-3 w-3 bg-redcorner ring-1 ring-landed'
                      : 'h-3 w-3 bg-bluecorner ring-1 ring-landed'
                    : isA
                      ? 'h-2 w-2 border border-redcorner/60 bg-obsidian'
                      : 'h-2 w-2 border border-bluecorner/60 bg-obsidian'
              } ${selected ? 'z-20 scale-150 ring-2 ring-white' : 'z-10'}`}
            />
          );
        })}

        {/* Playhead */}
        {currentTime >= winStart && currentTime <= winEnd && (
          <div
            style={{ left: `${toPct(currentTime)}%` }}
            className="pointer-events-none absolute bottom-0 top-0 z-30 w-0.5 bg-white shadow-[0_0_8px_#fff]"
          />
        )}

        {/* Hover telemetry tooltip */}
        {hovered && (
          <div
            style={{ left: `${Math.min(84, Math.max(12, toPct(hovered.timestamp)))}%` }}
            className="pointer-events-none absolute -top-16 z-40 w-52 -translate-x-1/2 rounded-lg border border-slate-600 bg-obsidian/95 px-2.5 py-1.5 font-mono text-[10px] shadow-xl"
          >
            <div className="flex items-center justify-between">
              <span className={hovered.fighter_id === 'A' ? 'font-bold text-redcorner' : 'font-bold text-bluecorner'}>
                {hovered.fighter_id === 'A' ? 'RED' : 'BLUE'} {hovered.punch_type.toUpperCase()} · R{hovered.round}
              </span>
              <span className={hovered.outcome === 'blocked' || hovered.blocked ? 'font-bold text-clinch' : hovered.landed ? 'font-bold text-landed' : 'text-slate-400'}>
                {hovered.outcome === 'blocked' || hovered.blocked ? 'BLOCKED' : hovered.landed ? 'LANDED' : 'MISS'}
              </span>
            </div>
            <div className="mt-0.5 text-slate-300">
              {fmt(hovered.timestamp)} · {hovered.target_zone.toUpperCase()} · {hovered.peak_velocity} t/s
            </div>
            <div className="text-slate-500">
              view:{hovered.view_source} · phys:{hovered.physics.physics_score}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
