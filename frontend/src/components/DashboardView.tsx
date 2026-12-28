import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { OverlayToggles, PunchEvent, SessionResults } from '../types';
import { CompuBoxPanel } from './CompuBoxPanel';
import { DualVideoPlayer } from './DualVideoPlayer';
import { RingRadar } from './RingRadar';
import { TimelineScrubber } from './TimelineScrubber';

interface DashboardViewProps {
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
}

export function DashboardView({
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
}: DashboardViewProps) {
  const [liveCompuBox, setLiveCompuBox] = useState(true); // Default LIVE PLAYBACK (+1 ticks as video plays)
  const [selectedRound, setSelectedRound] = useState(0); // 0 = Full Match
  const curPos = results.ring_positions.find((p) => p.t >= currentTime) || results.ring_positions[results.ring_positions.length - 1];

  const activeRoundWindow =
    selectedRound > 0 && results.round_windows && results.round_windows[selectedRound - 1]
      ? results.round_windows[selectedRound - 1]
      : null;
  const rangeStart = activeRoundWindow ? activeRoundWindow[0] : 0;
  const rangeEnd = activeRoundWindow ? activeRoundWindow[1] : results.duration_s;

  const activeRoundPair = results.multi_round_mode && results.round_pairs?.length
    ? (selectedRound > 0
        ? results.round_pairs[selectedRound - 1]
        : results.round_pairs.find((rp) => currentTime >= (rp.start_s ?? 0) && currentTime < (rp.end_s ?? Infinity)) || results.round_pairs[0])
    : null;
  const playerRoundId = activeRoundPair?.round_id;
  const playerRoundStartOffset = activeRoundPair?.start_s ?? 0;
  const playerSyncOffsetMs = activeRoundPair?.sync?.offset_ms ?? results.sync.offset_ms;
  const playerManualOffsetMs = activeRoundPair?.manual_offset_ms ?? results.manual_offset_ms;

  const filteredBins = activeRoundWindow
    ? results.summary.output_bins.filter((b) => b.t >= rangeStart && b.t <= rangeEnd)
    : results.summary.output_bins;

  const handleSelectRound = (r: number) => {
    setSelectedRound(r);
    if (r > 0 && results.round_windows && results.round_windows[r - 1]) {
      onSeek(results.round_windows[r - 1][0]);
    } else if (r === 0) {
      onSeek(0);
    }
  };

  return (
    <div className="space-y-4">
      {results.notice && (
        <div className="rounded-lg border border-clinch/40 bg-clinch/10 px-4 py-2 text-xs text-amber-200">
          {results.notice}
        </div>
      )}

      {/* Top main grid: Dual video player + Real-time CompuBox */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="space-y-4 xl:col-span-8">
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
            rangeStart={rangeStart}
            rangeEnd={rangeEnd}
            currentTime={currentTime}
            events={results.events}
            clinchWindows={results.clinch_windows}
            restWindows={results.rest_windows}
            selectedEventId={selectedEventId}
            onSeek={onSeek}
            onSelectEvent={onSelectEvent}
          />
        </div>

        <div className="space-y-4 xl:col-span-4">
          <CompuBoxPanel
            fightersMeta={results.fighters_meta}
            events={results.events}
            currentTime={currentTime}
            liveMode={liveCompuBox}
            onToggleLiveMode={() => setLiveCompuBox((v) => !v)}
            roundsCount={results.rounds_count}
            selectedRound={selectedRound}
            onSelectRound={handleSelectRound}
            rangeState={curPos?.state || 'in_range'}
            distanceM={curPos?.distance_m || 1.1}
            swapsPrevented={results.summary.swaps_prevented}
            occlusionRecoveries={results.summary.occlusion_recoveries}
          />
        </div>
      </div>

      {/* Bottom analytics row: Punch Output Chart + Live Ring Control Radar */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-slateborder bg-slatecard p-4 lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-white">
              Punch Output Timeline {selectedRound > 0 ? `(Round ${selectedRound})` : '(Full Match)'}
            </h3>
            <span className="font-mono text-[10px] text-slate-400">
              {results.summary.total_events} total shots · Clinch {results.summary.clinch_pct}%
            </span>
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={filteredBins}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} stroke="#334155" allowDecimals={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#06090f', borderColor: '#334155', fontSize: 12 }}
                />
                <Bar dataKey="a_landed" name={`${results.fighters_meta.A.name} Landed`} fill="#ff3b4f" radius={[3, 3, 0, 0]} />
                <Bar dataKey="b_landed" name={`${results.fighters_meta.B.name} Landed`} fill="#3b82f6" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="flex flex-col items-center justify-between rounded-xl border border-slateborder bg-slatecard p-4 lg:col-span-4">
          <div className="mb-2 flex w-full items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-white">Live Ring Control Radar</h3>
            <span className="font-mono text-[10px] text-landed">HOMOGRAPHY</span>
          </div>
          <RingRadar
            positions={results.ring_positions}
            currentTime={currentTime}
            size={212}
            centerA={results.summary.fighters.A.center_control_pct}
            centerB={results.summary.fighters.B.center_control_pct}
          />
        </div>
      </div>
    </div>
  );
}
