import { useCallback, useEffect, useState } from 'react';
import { Activity, AlertTriangle, Check, CheckCircle2, Sparkles, Trash2, Volume2 } from 'lucide-react';
import { api } from '../api';
import { CalibrateReport, FeedbackStatus, OverlayToggles, PunchEvent, PunchOutcome, PunchType, SessionResults, TargetZone } from '../types';
import { DualVideoPlayer } from './DualVideoPlayer';
import { TimelineScrubber } from './TimelineScrubber';

interface ReviewViewProps {
  results: SessionResults;
  isRealVideo: boolean;
  currentTime: number;
  playing: boolean;
  playbackRate: number;
  selectedEventId: string | null;
  overlays: OverlayToggles;
  onToggleOverlay: (key: keyof OverlayToggles) => void;
  onTogglePlay: () => void;
  onSeek: (t: number) => void;
  onRateChange: (rate: number) => void;
  onJumpPunch: (dir: -1 | 1) => void;
  onSelectEvent: (ev: PunchEvent) => void;
  onQuickLog: (fid: 'A' | 'B') => void;
  onUpdateEvent: (id: string, patch: Partial<Pick<PunchEvent, 'punch_type' | 'target_zone' | 'outcome' | 'blocked' | 'landed' | 'verified' | 'fighter_id'>>) => void;
  onDeleteEvent: (id: string) => void;
}

type FilterMode = 'all' | 'landed' | 'blocked' | 'flagged' | 'unverified' | 'A' | 'B';

function getOutcome(ev: PunchEvent): PunchOutcome {
  if (ev.outcome) return ev.outcome;
  if (ev.blocked) return 'blocked';
  return ev.landed ? 'landed' : 'missed';
}

export function ReviewView({
  results,
  isRealVideo,
  currentTime,
  playing,
  playbackRate,
  selectedEventId,
  overlays,
  onToggleOverlay,
  onTogglePlay,
  onSeek,
  onRateChange,
  onJumpPunch,
  onSelectEvent,
  onQuickLog,
  onUpdateEvent,
  onDeleteEvent,
}: ReviewViewProps) {
  const [filter, setFilter] = useState<FilterMode>('all');
  const [fbStatus, setFbStatus] = useState<FeedbackStatus | null>(null);
  const [tuneReport, setTuneReport] = useState<CalibrateReport | null>(null);
  const [tuneError, setTuneError] = useState<string | null>(null);
  const [tuning, setTuning] = useState(false);

  const refreshFeedback = useCallback(() => {
    api.feedbackStatus().then((st) => {
      setFbStatus(st);
      if (st.learned_thresholds && st.learned_thresholds.confusion_matrix) {
        setTuneReport(st.learned_thresholds);
      }
    }).catch(() => {});
  }, []);

  useEffect(() => {
    refreshFeedback();
  }, [refreshFeedback, results.summary.verified_count, results.summary.total_events]);

  const handleTune = async () => {
    setTuning(true);
    setTuneError(null);
    try {
      const r = await api.calibrateFromFeedback();
      setTuneReport(r);
      refreshFeedback();
    } catch (e) {
      setTuneError(String(e));
    } finally {
      setTuning(false);
    }
  };

  const activeEvents = results.events.filter((e) => !e.deleted);
  const filtered = activeEvents.filter((e) => {
    const out = getOutcome(e);
    if (filter === 'flagged') return e.flagged;
    if (filter === 'unverified') return !e.verified;
    if (filter === 'A' || filter === 'B') return e.fighter_id === filter;
    if (filter === 'landed') return out === 'landed';
    if (filter === 'blocked') return out === 'blocked';
    return true;
  });

  const selected = activeEvents.find((e) => e.id === selectedEventId) || filtered[0] || null;
  const selOutcome = selected ? getOutcome(selected) : 'missed';

  // Per-round player wiring: QA Review must stream the clip of the round that contains currentTime.
  const activeRoundPair = results.multi_round_mode && results.round_pairs?.length
    ? results.round_pairs.find((rp) => currentTime >= (rp.start_s ?? 0) && currentTime < (rp.end_s ?? Infinity)) || results.round_pairs[0]
    : null;
  const playerRoundId = activeRoundPair?.round_id;
  const playerRoundStartOffset = activeRoundPair?.start_s ?? 0;
  const playerSyncOffsetMs = activeRoundPair?.sync?.offset_ms ?? results.sync.offset_ms;
  const playerManualOffsetMs = activeRoundPair?.manual_offset_ms ?? results.manual_offset_ms;

  return (
    <div className="space-y-4">
      {/* Top QA confidence & feedback calibration banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slateborder bg-slatecard px-4 py-3">
        <div>
          <div className="text-xs font-bold uppercase tracking-wider text-white">Human-in-the-Loop QA Layer (manual review)</div>
          <div className="mt-0.5 text-[11px] text-slate-400">
            Shortcuts: <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">Space</kbd> Play ·{' '}
            <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">A</kbd> Red Punch ·{' '}
            <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">B</kbd> Blue Punch ·{' '}
            <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">V</kbd> Verify ·{' '}
            <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">D</kbd> Delete FP
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {fbStatus?.model_label && (
            <div
              className="rounded-md border border-landed/40 bg-landed/10 px-2.5 py-1.5 font-mono text-[10px] font-bold text-landed"
              title={fbStatus.model_info?.trained_at ? `Trained ${fbStatus.model_info.trained_at}` : 'Active ML classifier'}
            >
              MODEL {fbStatus.model_label}
              {typeof fbStatus.model_info?.cv_accuracy_pct === 'number' ? ` · CV ${fbStatus.model_info.cv_accuracy_pct}%` : ''}
            </div>
          )}
          {fbStatus?.class_counts && (
            <div
              className="flex items-center gap-2 rounded-md border border-slateborder bg-obsidian px-2.5 py-1.5 font-mono text-[10px]"
              title="Saved feedback labels (all rows; auto geometry labels and placeholders are excluded from training)"
            >
              <span className="text-landed font-bold">Landed: {fbStatus.class_counts.landed}</span>
              <span className="text-slate-600">|</span>
              <span className="text-clinch font-bold">Blocked: {fbStatus.class_counts.blocked}</span>
              <span className="text-slate-600">|</span>
              <span className="text-slate-300 font-bold">Miss: {fbStatus.class_counts.missed}</span>
            </div>
          )}

          <button
            onClick={handleTune}
            disabled={tuning || !fbStatus?.ready_to_tune}
            className={`flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-bold transition ${
              fbStatus?.ready_to_tune
                ? 'border-landed bg-landed/15 text-landed hover:bg-landed/25'
                : 'border-slateborder bg-obsidian text-slate-400 cursor-not-allowed'
            }`}
            title="Train the 4-class ML classifier (landed / blocked / missed / not_punch) from human-measured QA labels only. Auto geometry labels and placeholder rows are not used."
          >
            <Sparkles className="h-3.5 w-3.5" />
            {tuning
              ? 'Training ML…'
              : fbStatus
                ? fbStatus.ready_to_tune
                  ? `Tune from QA Labels (${fbStatus.trainable_labels ?? fbStatus.total_labels} usable)`
                  : `Tune from QA Labels (${fbStatus.trainable_labels ?? fbStatus.total_labels}/${fbStatus.min_required} needed)`
                : 'Tune from QA Labels'}
          </button>

          <div className="text-right">
            <div className="text-[10px] uppercase text-slate-400">Human Verified</div>
            <div className="font-mono text-sm font-bold text-white tabular">
              {results.summary.verified_count} / {results.summary.total_events} ({results.summary.human_qa_pct}%)
            </div>
          </div>
          <div className="h-8 w-px bg-slateborder" />
          <button
            onClick={() => onRateChange(0.25)}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-bold ${
              playbackRate === 0.25 ? 'border-landed bg-landed/20 text-landed' : 'border-slateborder bg-obsidian text-slate-300'
            }`}
          >
            0.25x Slow-Mo
          </button>
        </div>
      </div>

      {tuneError && (
        <div className="rounded-lg border border-redcorner/40 bg-redcorner/10 px-4 py-2 font-mono text-xs text-redcorner">
          {tuneError}
        </div>
      )}

      {tuneReport && tuneReport.confusion_matrix && (
        <div className="grid grid-cols-1 gap-3 rounded-xl border border-landed/30 bg-slatecard p-3.5 md:grid-cols-12">
          <div className="md:col-span-5 space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="font-mono text-xs font-bold text-white uppercase">ML Classifier (4 classes)</span>
              {tuneReport.model_label && (
                <span className="rounded bg-landed/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-landed">{tuneReport.model_label}</span>
              )}
              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">{tuneReport.engine}</span>
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
              <span title="Cross-validation accuracy on punch rows only (landed / blocked / missed). The not_punch class is not counted.">Punch CV Acc: <strong className="text-landed tabular">{tuneReport.overall_accuracy_pct}%</strong></span>
              {typeof tuneReport.macro_f1_pct === 'number' && (
                <>
                  <span className="text-slate-600">|</span>
                  <span>Macro-F1: <strong className="text-slate-200 tabular">{tuneReport.macro_f1_pct}%</strong></span>
                </>
              )}
              <span className="text-slate-600">|</span>
              <span>Train: <strong className="text-slate-200 tabular">{tuneReport.train_accuracy_pct}%</strong></span>
              <span className="text-slate-600">|</span>
              <span>{tuneReport.cv_folds}-fold ({tuneReport.total_labels} labels)</span>
            </div>
            <div className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[10px] font-bold ${
              tuneReport.ready_for_rerun
                ? 'border-landed/60 bg-landed/15 text-landed'
                : 'border-clinch/60 bg-clinch/15 text-clinch'
            }`}>
              {tuneReport.ready_for_rerun ? '✓ READY FOR FULL VIDEO RE-RUN' : '⚠ ADD MORE QA LABELS (<70% CV)'}
            </div>
            <div className="flex flex-wrap gap-3 pt-1 font-mono text-[10px] text-slate-400">
              {(['landed', 'blocked', 'missed'] as PunchOutcome[]).map((cls) => {
                const m = tuneReport.per_class?.[cls];
                if (!m) return null;
                return (
                  <span key={cls}>
                    <strong className={cls === 'landed' ? 'text-landed' : cls === 'blocked' ? 'text-clinch' : 'text-slate-200'}>
                      {cls.toUpperCase()}
                    </strong>{' '}
                    P:{m.precision}% R:{m.recall}%
                  </span>
                );
              })}
            </div>
          </div>

          <div className="md:col-span-7 overflow-x-auto">
            <div className="mb-1 font-mono text-[10px] uppercase text-slate-400">Confusion Matrix, all 4 classes (rows = human, cols = predicted)</div>
            <table className="w-full max-w-md border-collapse font-mono text-[11px] text-center">
              <thead>
                <tr className="text-slate-400">
                  <th className="border border-slateborder bg-obsidian px-2 py-1 text-left">Actual \ Pred</th>
                  {tuneReport.labels.map((lbl) => (
                    <th key={lbl} className="border border-slateborder bg-obsidian px-2 py-1 uppercase">{lbl}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tuneReport.confusion_matrix.map((row, ri) => (
                  <tr key={ri}>
                    <td className="border border-slateborder bg-obsidian px-2 py-1 text-left font-bold uppercase text-slate-300">
                      {tuneReport.labels[ri]}
                    </td>
                    {row.map((val, ci) => (
                      <td
                        key={ci}
                        className={`border border-slateborder px-2 py-1 tabular font-bold ${
                          ri === ci ? 'bg-landed/15 text-landed' : val > 0 ? 'bg-clinch/10 text-clinch' : 'text-slate-500'
                        }`}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Left: Player + Scrubber + Physics Inspector */}
        <div className="space-y-4 xl:col-span-7">
          <DualVideoPlayer
            sessionId={results.session_id}
            roundId={playerRoundId}
            roundStartOffsetS={playerRoundStartOffset}
            isRealVideo={isRealVideo}
            fps={activeRoundPair?.fps || results.fps}
            duration={results.duration_s}
            currentTime={currentTime}
            playing={playing}
            playbackRate={playbackRate}
            manualOffsetMs={playerManualOffsetMs}
            syncOffsetMs={playerSyncOffsetMs}
            positions={results.ring_positions}
            events={results.events}
            fightersMeta={results.fighters_meta}
            overlays={overlays}
            onToggleOverlay={onToggleOverlay}
            onTogglePlay={onTogglePlay}
            onSeek={onSeek}
            onRateChange={onRateChange}
            onJumpPunch={onJumpPunch}
            onQuickLog={onQuickLog}
          />
          <TimelineScrubber
            duration={results.duration_s}
            currentTime={currentTime}
            events={results.events}
            clinchWindows={results.clinch_windows}
            restWindows={results.rest_windows}
            selectedEventId={selected?.id || null}
            onSeek={onSeek}
            onSelectEvent={(ev) => {
              onSelectEvent(ev);
              onSeek(Math.max(0, ev.timestamp - 0.35));
            }}
          />

          {/* Selected Punch Impact Physics Inspector */}
          {selected && (
            <div className="rounded-xl border border-slateborder bg-slatecard p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-[11px] font-bold ${
                      selected.fighter_id === 'A' ? 'bg-redcorner/20 text-redcorner' : 'bg-bluecorner/20 text-bluecorner'
                    }`}
                  >
                    {selected.fighter_id === 'A' ? 'RED CORNER' : 'BLUE CORNER'} · {selected.id}
                  </span>
                  <span className="font-mono text-xs text-slate-300 tabular">@ {selected.timestamp.toFixed(2)}s (R{selected.round})</span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => onUpdateEvent(selected.id, { verified: !selected.verified })}
                    className={`flex items-center gap-1 rounded-md px-3 py-1 text-xs font-bold transition ${
                      selected.verified
                        ? 'bg-landed text-obsidian'
                        : 'border border-landed/60 bg-landed/10 text-landed hover:bg-landed/20'
                    }`}
                  >
                    <Check className="h-3.5 w-3.5" /> {selected.verified ? 'Verified' : 'Verify Shot'}
                  </button>
                  <button
                    onClick={() => onDeleteEvent(selected.id)}
                    className="flex items-center gap-1 rounded-md border border-redcorner/50 bg-redcorner/10 px-3 py-1 text-xs font-bold text-redcorner hover:bg-redcorner/20"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> False Positive
                  </button>
                </div>
              </div>

              {/* Editable classification + 3-Way Outcome selector */}
              <div className="mb-3 grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
                <div>
                  <label className="mb-1 block text-[10px] uppercase text-slate-400">Punch Type</label>
                  <select
                    value={selected.punch_type}
                    onChange={(e) => onUpdateEvent(selected.id, { punch_type: e.target.value as PunchType })}
                    className="w-full rounded border border-slateborder bg-obsidian px-2 py-1.5 text-xs text-white"
                  >
                    <option value="jab">Jab</option>
                    <option value="cross">Cross</option>
                    <option value="hook">Hook</option>
                    <option value="uppercut">Uppercut</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[10px] uppercase text-slate-400">Target Zone</label>
                  <select
                    value={selected.target_zone}
                    onChange={(e) => onUpdateEvent(selected.id, { target_zone: e.target.value as TargetZone })}
                    className="w-full rounded border border-slateborder bg-obsidian px-2 py-1.5 text-xs text-white"
                  >
                    <option value="head">Head</option>
                    <option value="body">Body</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[10px] uppercase text-slate-400">Outcome (3-Way)</label>
                  <div className="grid grid-cols-3 gap-1">
                    {(['landed', 'blocked', 'missed'] as PunchOutcome[]).map((opt) => (
                      <button
                        key={opt}
                        onClick={() =>
                          onUpdateEvent(selected.id, {
                            outcome: opt,
                            landed: opt === 'landed',
                            blocked: opt === 'blocked',
                          })
                        }
                        className={`rounded border py-1.5 font-mono text-[10px] font-bold uppercase transition ${
                          selOutcome === opt
                            ? opt === 'landed'
                              ? 'border-landed bg-landed/20 text-landed'
                              : opt === 'blocked'
                                ? 'border-clinch bg-clinch/20 text-clinch'
                                : 'border-slate-400 bg-slate-700 text-white'
                            : 'border-slateborder bg-obsidian text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {opt === 'missed' ? 'Miss' : opt}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Impact Physics + View Confidence bars */}
              <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
                <div className="rounded-lg border border-slateborder bg-obsidian p-2.5">
                  <div className="flex items-center gap-1 text-[10px] text-slate-400"><Activity className="h-3 w-3" /> Recoil Decel</div>
                  <div className={`mt-1 font-mono text-sm font-bold tabular ${selected.physics.decel_confirmed ? 'text-landed' : 'text-slate-300'}`}>
                    {selected.physics.deceleration}
                  </div>
                </div>
                <div className="rounded-lg border border-slateborder bg-obsidian p-2.5">
                  <div className="text-[10px] text-slate-400">Head-Snap Accel</div>
                  <div className={`mt-1 font-mono text-sm font-bold tabular ${selected.physics.head_snap_confirmed ? 'text-landed' : 'text-slate-300'}`}>
                    {selected.physics.head_snap_accel}
                  </div>
                </div>
                <div className="rounded-lg border border-slateborder bg-obsidian p-2.5">
                  <div className="flex items-center gap-1 text-[10px] text-slate-400"><Volume2 className="h-3 w-3" /> Audio Pop (z)</div>
                  <div className={`mt-1 font-mono text-sm font-bold tabular ${selected.physics.audio_confirmed ? 'text-landed' : 'text-slate-300'}`}>
                    {selected.physics.audio_peak_z}σ
                  </div>
                </div>
                <div className="rounded-lg border border-slateborder bg-obsidian p-2.5">
                  <div className="text-[10px] text-slate-400">Cam A / Cam B</div>
                  <div className="mt-1 font-mono text-xs font-bold tabular text-slate-200">
                    {Math.round(selected.front_conf * 100)}% / {Math.round(selected.back_conf * 100)}%
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right: Event QA Ledger */}
        <div className="flex flex-col rounded-xl border border-slateborder bg-slatecard xl:col-span-5" style={{ maxHeight: '760px' }}>
          <div className="border-b border-slateborder p-3">
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-white">Event Review Ledger</h3>
              <span className="font-mono text-[10px] text-slate-400">{filtered.length} shown</span>
            </div>
            <div className="flex flex-wrap gap-1">
              {(['all', 'landed', 'blocked', 'flagged', 'unverified', 'A', 'B'] as FilterMode[]).map((f) => (
                <button
                  key={f}
                  onClick={() => setFilter(f)}
                  className={`rounded border px-2 py-0.5 text-[10px] font-semibold uppercase ${
                    filter === f
                      ? f === 'blocked'
                        ? 'border-clinch bg-clinch/20 text-clinch'
                        : 'border-slate-400 bg-slate-700 text-white'
                      : 'border-slateborder bg-obsidian text-slate-400'
                  }`}
                >
                  {f === 'A' ? 'Red' : f === 'B' ? 'Blue' : f}
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-slateborder/60">
            {filtered.map((ev) => {
              const isSel = selected?.id === ev.id;
              const out = getOutcome(ev);
              return (
                <div
                  key={ev.id}
                  onClick={() => {
                    onSelectEvent(ev);
                    onSeek(Math.max(0, ev.timestamp - 0.35));
                  }}
                  className={`flex cursor-pointer items-center justify-between gap-2 px-3 py-2.5 transition ${
                    isSel ? 'bg-slate-800/80 ring-1 ring-inset ring-slate-600' : 'hover:bg-slate-900/70'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${ev.fighter_id === 'A' ? 'bg-redcorner' : 'bg-bluecorner'}`} />
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-xs font-bold text-white tabular">{ev.timestamp.toFixed(2)}s</span>
                        <span className="text-[11px] font-semibold uppercase text-slate-200">{ev.punch_type}</span>
                        <span className="text-[10px] uppercase text-slate-400">{ev.target_zone}</span>
                        {out === 'blocked' && (
                          <span className="rounded border border-clinch/60 bg-clinch/20 px-1.5 py-0 font-mono text-[9px] font-bold text-clinch">
                            BLOCKED
                          </span>
                        )}
                        {out === 'landed' && (
                          <span className="rounded border border-landed/50 bg-landed/15 px-1.5 py-0 font-mono text-[9px] font-bold text-landed">
                            LANDED
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2 font-mono text-[10px] text-slate-500">
                        <span>{out.toUpperCase()}</span>
                        <span>vel {ev.peak_velocity}</span>
                        <span>snap {ev.physics.head_snap_accel}</span>
                        <span>aud {ev.physics.audio_peak_z}σ</span>
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {ev.flagged && !ev.verified && <AlertTriangle className="h-3.5 w-3.5 text-clinch" />}
                    {ev.verified && <CheckCircle2 className="h-3.5 w-3.5 text-landed" />}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onUpdateEvent(ev.id, { verified: !ev.verified });
                      }}
                      className="rounded border border-slateborder bg-obsidian px-1.5 py-1 text-[10px] text-slate-300 hover:border-landed hover:text-landed"
                    >
                      <Check className="h-3 w-3" />
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteEvent(ev.id);
                      }}
                      className="rounded border border-slateborder bg-obsidian px-1.5 py-1 text-[10px] text-slate-400 hover:border-redcorner hover:text-redcorner"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
