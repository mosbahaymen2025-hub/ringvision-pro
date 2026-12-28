import { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  SkipBack,
  SkipForward,
} from 'lucide-react';
import { api } from '../api';
import { FighterMeta, OverlayToggles, PunchEvent, RingPosition } from '../types';
import { renderCameraView } from '../utils/canvasRenderer';

interface DualVideoPlayerProps {
  sessionId: string;
  roundId?: string;
  roundStartOffsetS?: number;
  isRealVideo: boolean;
  fps?: number;
  duration: number;
  currentTime: number;
  playing: boolean;
  playbackRate: number;
  manualOffsetMs: number;
  syncOffsetMs: number;
  positions: RingPosition[];
  events: PunchEvent[];
  fightersMeta: Record<'A' | 'B', FighterMeta>;
  overlays: OverlayToggles;
  onToggleOverlay: (key: keyof OverlayToggles) => void;
  onTogglePlay: () => void;
  onSeek: (t: number) => void;
  onRateChange: (rate: number) => void;
  onJumpPunch: (dir: -1 | 1) => void;
  onQuickLog: (fid: 'A' | 'B') => void;
}

interface ContentRect {
  x: number;
  y: number;
  w: number;
  h: number;
  cw: number;
  ch: number;
}

/**
 * Compute exact rendered <video> content rectangle inside an `object-contain` container
 * so normalized [0..1] skeletons/hitboxes never shift or stretch when resizing.
 */
function computeVideoContentRect(video: HTMLVideoElement | null, container: HTMLElement | null): ContentRect | null {
  if (!container) return null;
  const cw = container.clientWidth;
  const ch = container.clientHeight;
  if (cw <= 0 || ch <= 0) return null;
  if (!video || !video.videoWidth || !video.videoHeight) {
    return { x: 0, y: 0, w: cw, h: ch, cw, ch };
  }
  const vidRatio = video.videoWidth / video.videoHeight;
  const boxRatio = cw / ch;
  if (vidRatio > boxRatio) {
    const w = cw;
    const h = cw / vidRatio;
    return { x: 0, y: (ch - h) * 0.5, w, h, cw, ch };
  }
  const h = ch;
  const w = ch * vidRatio;
  return { x: (cw - w) * 0.5, y: 0, w, h, cw, ch };
}

export function DualVideoPlayer({
  sessionId,
  roundId,
  roundStartOffsetS = 0,
  isRealVideo,
  fps = 30,
  duration,
  currentTime,
  playing,
  playbackRate,
  manualOffsetMs,
  syncOffsetMs,
  positions,
  events,
  fightersMeta,
  overlays,
  onToggleOverlay,
  onTogglePlay,
  onSeek,
  onRateChange,
  onJumpPunch,
  onQuickLog,
}: DualVideoPlayerProps) {
  const frontBoxRef = useRef<HTMLDivElement | null>(null);
  const backBoxRef = useRef<HTMLDivElement | null>(null);
  const frontCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const backCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frontVideoRef = useRef<HTMLVideoElement | null>(null);
  const backVideoRef = useRef<HTMLVideoElement | null>(null);
  const [resizeTick, setResizeTick] = useState(0);

  // Observe container resizes so overlay content rects remain pixel-exact
  useEffect(() => {
    const ro = new ResizeObserver(() => setResizeTick((n) => n + 1));
    if (frontBoxRef.current) ro.observe(frontBoxRef.current);
    if (backBoxRef.current) ro.observe(backBoxRef.current);
    return () => ro.disconnect();
  }, []);

  const curPos = positions.find((p) => p.t >= currentTime) || positions[positions.length - 1];
  const frameStep = 1 / Math.max(15, fps);

  // Draw overlays (letterbox-aligned to exact rendered <video> content rectangle)
  useEffect(() => {
    const draw = (
      canvas: HTMLCanvasElement | null,
      video: HTMLVideoElement | null,
      box: HTMLElement | null,
      cam: 'front' | 'back'
    ) => {
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const rect = computeVideoContentRect(isRealVideo ? video : null, box) || {
        x: 0, y: 0, w: 640, h: 360, cw: 640, ch: 360,
      };
      const targetW = Math.max(1, Math.round(rect.cw * dpr));
      const targetH = Math.max(1, Math.round(rect.ch * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.cw, rect.ch);

      if (isRealVideo) {
        // Real video mode: translate into exact object-contain video rectangle and draw
        // crisp event HUD / impact flash only (never misaligned synthetic cartoon skeletons).
        ctx.save();
        ctx.translate(rect.x, rect.y);
        const activeEv = events.find((e) => !e.deleted && Math.abs(e.timestamp - currentTime) < 0.28);
        if (activeEv && overlays.physicsHud) {
          const isHit = activeEv.landed;
          const borderCol = isHit ? '#00e676' : '#64748b';
          const pad = 10;
          const boxW = Math.min(rect.w - pad * 2, 290);
          const boxH = 38;
          ctx.fillStyle = 'rgba(6, 9, 15, 0.86)';
          ctx.fillRect(pad, rect.h - boxH - pad, boxW, boxH);
          ctx.strokeStyle = borderCol;
          ctx.lineWidth = isHit ? 2 : 1;
          ctx.strokeRect(pad, rect.h - boxH - pad, boxW, boxH);

          ctx.fillStyle = isHit ? '#00e676' : '#cbd5e1';
          ctx.font = 'bold 11px JetBrains Mono, monospace';
          const who = activeEv.fighter_id === 'A' ? fightersMeta.A.name : fightersMeta.B.name;
          ctx.fillText(
            `${who.toUpperCase()} · ${activeEv.punch_type.toUpperCase()} · ${isHit ? 'LANDED' : 'MISS'}`,
            pad + 10,
            rect.h - boxH - pad + 16
          );
          ctx.fillStyle = '#94a3b8';
          ctx.font = '10px JetBrains Mono, monospace';
          ctx.fillText(
            `${activeEv.target_zone.toUpperCase()} · ${activeEv.peak_velocity} t/s · ${activeEv.distance_m.toFixed(2)}m · R${activeEv.round}`,
            pad + 10,
            rect.h - boxH - pad + 30
          );
        }
        // Subtle live border pulse on landed hit
        if (activeEv && activeEv.landed && overlays.hitboxes) {
          const alpha = Math.max(0, 1 - Math.abs(activeEv.timestamp - currentTime) / 0.28);
          ctx.strokeStyle = `rgba(0, 230, 118, ${alpha * 0.7})`;
          ctx.lineWidth = 4;
          ctx.strokeRect(2, 2, rect.w - 4, rect.h - 4);
        }
        ctx.restore();
      } else {
        // Demo simulation mode: draw full arena + fighters + skeleton/hitboxes/ReID
        renderCameraView(
          ctx,
          rect.cw,
          rect.ch,
          cam,
          currentTime,
          curPos,
          events,
          overlays,
          true,
          fightersMeta.A.shirt_hex,
          fightersMeta.B.shirt_hex
        );
      }
    };
    draw(frontCanvasRef.current, frontVideoRef.current, frontBoxRef.current, 'front');
    draw(backCanvasRef.current, backVideoRef.current, backBoxRef.current, 'back');
  }, [currentTime, curPos, events, overlays, isRealVideo, fightersMeta, resizeTick]);

  // Synchronize HTML5 <video> elements to the EXACT same master timeline as pipeline_runner.py:
  //   totalOffsetSec = (syncOffsetMs + manualOffsetMs) / 1000
  //   baseF = max(0, -totalOffsetSec)  (e.g. +6.28s when offset is -6280ms -> Front started earlier)
  //   baseB = max(0,  totalOffsetSec)  (e.g.  0.00s when offset is -6280ms)
  //   t_front = currentTime + baseF,  t_back = currentTime + baseB
  useEffect(() => {
    if (!isRealVideo) return;
    const vf = frontVideoRef.current;
    const vb = backVideoRef.current;
    const offsetSec = (syncOffsetMs + manualOffsetMs) / 1000;
    const baseF = Math.max(0, -offsetSec);
    const baseB = Math.max(0, offsetSec);
    const driftTol = playing ? 0.22 : 0.04;
    const localTime = Math.max(0, currentTime - roundStartOffsetS);
    if (vf) {
      if (vf.playbackRate !== playbackRate) vf.playbackRate = playbackRate;
      const targetF = Math.max(0, localTime + baseF);
      if (Math.abs(vf.currentTime - targetF) > driftTol) vf.currentTime = targetF;
      if (playing && vf.paused) vf.play().catch(() => {});
      if (!playing && !vf.paused) vf.pause();
    }
    if (vb) {
      if (vb.playbackRate !== playbackRate) vb.playbackRate = playbackRate;
      const targetB = Math.max(0, localTime + baseB);
      if (Math.abs(vb.currentTime - targetB) > driftTol) vb.currentTime = targetB;
      if (playing && vb.paused) vb.play().catch(() => {});
      if (!playing && !vb.paused) vb.pause();
    }
  }, [isRealVideo, playing, playbackRate, currentTime, roundStartOffsetS, syncOffsetMs, manualOffsetMs]);

  const overlayButtons: { key: keyof OverlayToggles; label: string }[] = [
    { key: 'skeleton', label: 'Skeleton' },
    { key: 'hitboxes', label: 'Hitboxes' },
    { key: 'gloveTrails', label: 'Glove Trails' },
    { key: 'reidBoxes', label: 'ReID IDs' },
    { key: 'physicsHud', label: 'Impact HUD' },
  ];

  const speeds = [0.25, 0.5, 1, 2];

  return (
    <div className="rounded-xl border border-slateborder bg-slatecard overflow-hidden">
      {/* Header overlay toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slateborder bg-obsidian/70 px-3 py-2">
        <div className="flex items-center gap-2">
          <span className="inline-flex h-2 w-2 rounded-full bg-landed animate-pulse" />
          <span className="font-mono text-[11px] font-bold uppercase tracking-wider text-slate-200">
            Dual-View Synchronized Player
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
            SYNC {(syncOffsetMs + manualOffsetMs).toFixed(0)}ms
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1">
          {overlayButtons.map((b) => (
            <button
              key={b.key}
              onClick={() => onToggleOverlay(b.key)}
              className={`rounded border px-2 py-0.5 text-[10px] font-semibold transition ${
                overlays[b.key]
                  ? 'border-landed/60 bg-landed/15 text-landed'
                  : 'border-slateborder bg-obsidian text-slate-400 hover:text-slate-200'
              }`}
            >
              {b.label}
            </button>
          ))}
        </div>
      </div>

      {/* Side-by-side cameras */}
      <div className="grid grid-cols-1 gap-px bg-slateborder md:grid-cols-2">
        {(['front', 'back'] as const).map((cam) => (
          <div key={cam} ref={cam === 'front' ? frontBoxRef : backBoxRef} className="relative aspect-video bg-obsidian overflow-hidden">
            {isRealVideo && (
              <video
                ref={cam === 'front' ? frontVideoRef : backVideoRef}
                src={api.videoUrl(sessionId, cam, roundId)}
                muted
                playsInline
                preload="auto"
                onLoadedMetadata={() => setResizeTick((n) => n + 1)}
                className="h-full w-full object-contain"
              />
            )}
            <canvas
              ref={cam === 'front' ? frontCanvasRef : backCanvasRef}
              className={`h-full w-full ${isRealVideo ? 'pointer-events-none absolute inset-0' : ''}`}
            />
            <div className="pointer-events-none absolute left-2.5 top-2.5 flex items-center gap-2 rounded bg-obsidian/80 px-2 py-1 font-mono text-[10px] font-bold border border-slateborder">
              <span className={cam === 'front' ? 'text-redcorner' : 'text-bluecorner'}>
                CAM {cam === 'front' ? 'A · FRONT' : 'B · BACK'}
              </span>
              <span className="text-slate-400">{Math.round(fps)} FPS</span>
            </div>
          </div>
        ))}
      </div>

      {/* Transport controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slateborder bg-obsidian/80 px-3 py-2">
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => onJumpPunch(-1)}
            title="Previous punch"
            className="rounded-md border border-slateborder bg-slatecard p-1.5 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => onSeek(Math.max(0, currentTime - frameStep))}
            title="Step -1 frame (←)"
            className="rounded-md border border-slateborder bg-slatecard p-1.5 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={onTogglePlay}
            title="Play / Pause (Space)"
            className="flex h-8 w-8 items-center justify-center rounded-md bg-white text-obsidian transition hover:bg-slate-200"
          >
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 ml-0.5" />}
          </button>
          <button
            onClick={() => onSeek(Math.min(duration, currentTime + frameStep))}
            title="Step +1 frame (→)"
            className="rounded-md border border-slateborder bg-slatecard p-1.5 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => onJumpPunch(1)}
            title="Next punch"
            className="rounded-md border border-slateborder bg-slatecard p-1.5 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>
          <span className="ml-2 font-mono text-xs text-slate-200 tabular">
            {Math.floor(currentTime / 60)}:{(currentTime % 60).toFixed(2).padStart(5, '0')}
          </span>
        </div>

        {/* Speed selector */}
        <div className="flex items-center gap-1">
          {speeds.map((s) => (
            <button
              key={s}
              onClick={() => onRateChange(s)}
              className={`rounded px-2 py-1 font-mono text-[11px] font-bold transition ${
                playbackRate === s
                  ? 'bg-slate-700 text-white ring-1 ring-slate-500'
                  : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
              }`}
            >
              {s}x
            </button>
          ))}
        </div>

        {/* Hotkey punch logging */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => onQuickLog('A')}
            className="rounded-md border border-redcorner/60 bg-redcorner/15 px-2.5 py-1 text-[11px] font-bold text-redcorner hover:bg-redcorner/25"
          >
            [A] Log Red Shot
          </button>
          <button
            onClick={() => onQuickLog('B')}
            className="rounded-md border border-bluecorner/60 bg-bluecorner/15 px-2.5 py-1 text-[11px] font-bold text-bluecorner hover:bg-bluecorner/25"
          >
            [B] Log Blue Shot
          </button>
        </div>
      </div>
    </div>
  );
}
