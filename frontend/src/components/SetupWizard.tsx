import { useEffect, useState } from 'react';
import { Check, ChevronRight, Crosshair, FolderOpen, Loader2, Play, Sparkles, Upload, Waves } from 'lucide-react';
import { api } from '../api';
import { ProgressMeta, RoundPairMeta, SessionResults, SyncData } from '../types';

interface SetupWizardProps {
  demoResults: SessionResults;
  onAnalysisReady: (results: SessionResults, isRealVideo: boolean) => void;
}

const DEFAULT_FRONT_CORNERS = [[0.20, 0.52], [0.80, 0.52], [0.95, 0.90], [0.05, 0.90]];
const DEFAULT_BACK_CORNERS = [[0.18, 0.50], [0.82, 0.50], [0.96, 0.88], [0.04, 0.88]];

export function SetupWizard({ demoResults, onAnalysisReady }: SetupWizardProps) {
  const [step, setStep] = useState<1 | 2 | 3 | 4>(1);
  const [sessionId, setSessionId] = useState<string>(demoResults.session_id);
  const [frontFile, setFrontFile] = useState<File | null>(null);
  const [backFile, setBackFile] = useState<File | null>(null);
  const [intakeMode, setIntakeMode] = useState<'single' | 'rounds'>('single');
  const [roundInputs, setRoundInputs] = useState([
    { round_id: 'R1', front_path: '', back_path: '' },
    { round_id: 'R2', front_path: '', back_path: '' },
    { round_id: 'R3', front_path: '', back_path: '' },
  ]);
  const [roundPairsMeta, setRoundPairsMeta] = useState<RoundPairMeta[]>([]);
  const [localFrontPath, setLocalFrontPath] = useState('');
  const [localBackPath, setLocalBackPath] = useState('');
  const [videosLinked, setVideosLinked] = useState(false);
  const [previewTimeS, setPreviewTimeS] = useState<number>(120);
  const [syncData, setSyncData] = useState<SyncData>(demoResults.sync);
  const [manualOffsetMs, setManualOffsetMs] = useState<number>(0);

  // 4-Corner calibration state
  const [frontCorners, setFrontCorners] = useState<number[][]>(DEFAULT_FRONT_CORNERS);
  const [backCorners, setBackCorners] = useState<number[][]>(DEFAULT_BACK_CORNERS);
  const [activeCornerIdx, setActiveCornerIdx] = useState<{ cam: 'front' | 'back'; idx: number }>({ cam: 'front', idx: 0 });

  // Boxer Identification state
  const [nameA, setNameA] = useState(demoResults.fighters_meta.A.name);
  const [nameB, setNameB] = useState(demoResults.fighters_meta.B.name);
  const [gloveOverrideA, setGloveOverrideA] = useState('');
  const [gloveOverrideB, setGloveOverrideB] = useState('');
  const [bboxFrontA, setBboxFrontA] = useState<number[]>(demoResults.fighters_meta.A.bbox_front);
  const [bboxFrontB, setBboxFrontB] = useState<number[]>(demoResults.fighters_meta.B.bbox_front);
  const [detectedFps, setDetectedFps] = useState<number>(demoResults.fps || 30);
  const [flags, setFlags] = useState({
    enable_clahe: true,
    enable_optical_flow: true,
    enable_audio_fusion: true,
    enable_clinch_gate: true,
    velocity_threshold: 3.1,
    nms_cooldown_ms: 450,
    inference_stride: 2,
    batch_size: 4,
    chunk_frames: 400,
    half_precision: true,
    yolo_imgsz: 1280,
    max_duration_seconds: 1800,
    ignore_initial_seconds: 8,
    enable_rest_filter: true,
    auto_detect_rest: true,
    enable_selective_recovery: true,
    recovery_backend: 'crop_yolo_temporal' as 'crop_yolo_temporal' | 'videopose3d' | 'motionbert_lite',
  });
  const [roundScheduleMode, setRoundScheduleMode] = useState<'auto' | 'manual'>('auto');
  const [roundWindowsText, setRoundWindowsText] = useState('0:00-3:00, 4:00-7:00, 8:00-11:00');
  const [frontCutsText, setFrontCutsText] = useState('');
  const [backCutsText, setBackCutsText] = useState('');
  const [progMeta, setProgMeta] = useState<ProgressMeta | null>(null);

  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stageMsg, setStageMsg] = useState('');
  const [error, setError] = useState<string | null>(null);

  const validRoundInputs = roundInputs.filter((r) => r.front_path.trim() && r.back_path.trim());
  const hasLocalPaths = intakeMode === 'single' ? Boolean(localFrontPath.trim() && localBackPath.trim()) : validRoundInputs.length > 0;
  const hasUploadedBoth = Boolean(frontFile && backFile);
  const hasRealMedia = videosLinked || hasUploadedBoth || hasLocalPaths;

  const parseRoundWindows = (raw: string): number[][] => {
    const toSec = (s: string) => {
      const parts = s.trim().split(':').map(Number);
      if (parts.length === 2 && !parts.some(isNaN)) return parts[0] * 60 + parts[1];
      const v = Number(s.trim());
      return isNaN(v) ? 0 : v;
    };
    return raw
      .split(',')
      .map((seg) => seg.trim().split('-'))
      .filter((pair) => pair.length === 2)
      .map(([a, b]) => [toSec(a), toSec(b)])
      .filter(([a, b]) => b > a + 2);
  };

  const handleUploadAndProceed = async () => {
    setError(null);
    if (intakeMode === 'rounds') {
      if (validRoundInputs.length === 0) {
        setError('Enter at least Round 1 Front & Back video paths for 6-clip mode.');
        return;
      }
      setBusy(true);
      try {
        const created = await api.createSession(`${nameA} vs ${nameB} (${validRoundInputs.length}R Match)`);
        setSessionId(created.session_id);
        await api.ingestRounds(created.session_id, validRoundInputs, `${nameA} vs ${nameB}`);
        const synced = await api.syncRounds(created.session_id);
        setRoundPairsMeta(synced.round_pairs);
        const firstSync = synced.round_pairs[0]?.sync;
        if (firstSync) setSyncData(firstSync);
        const firstFps = synced.round_pairs[0]?.front_meta?.fps;
        if (typeof firstFps === 'number') setDetectedFps(firstFps);
        setVideosLinked(true);
        setStep(2);
      } catch (e) {
        setError(String(e));
      } finally {
        setBusy(false);
      }
      return;
    }
    if (!hasUploadedBoth && !hasLocalPaths) {
      setStep(2);
      return;
    }
    setBusy(true);
    try {
      const label = hasLocalPaths ? localFrontPath.split(/[/\\]/).pop() : frontFile!.name;
      const created = await api.createSession(`${nameA} vs ${nameB} (${label})`);
      setSessionId(created.session_id);
      if (hasLocalPaths) {
        const ing = await api.ingestLocal(created.session_id, localFrontPath, localBackPath, `${nameA} vs ${nameB}`);
        if (ing.front_meta && typeof ing.front_meta.fps === 'number') setDetectedFps(ing.front_meta.fps);
      } else {
        const up = await api.uploadVideos(created.session_id, frontFile, backFile);
        if (up.front_meta && typeof up.front_meta.fps === 'number') setDetectedFps(up.front_meta.fps);
      }
      setVideosLinked(true);
      const synced = await api.runSync(created.session_id);
      setSyncData(synced.sync);
      setStep(2);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveCalibration = async () => {
    setBusy(true);
    try {
      await api.saveCalibration(sessionId, frontCorners, backCorners);
      setStep(4);
    } catch {
      setStep(4);
    } finally {
      setBusy(false);
    }
  };

  const handleStartAnalysis = async () => {
    setError(null);
    setBusy(true);
    setProgress(5);
    setStageMsg('Starting multi-view fusion pipeline...');
    try {
      await api.identifyBoxers(sessionId, {
        fighter_a: {
          name: nameA,
          bbox_front: bboxFrontA,
          bbox_back: demoResults.fighters_meta.A.bbox_back,
          glove_override_hex: gloveOverrideA || undefined,
          stance: 'orthodox',
        },
        fighter_b: {
          name: nameB,
          bbox_front: bboxFrontB,
          bbox_back: demoResults.fighters_meta.B.bbox_back,
          glove_override_hex: gloveOverrideB || undefined,
          stance: 'orthodox',
        },
      });
      if (intakeMode === 'rounds' && roundPairsMeta.length > 0) {
        await api.analyzeRounds(sessionId, {
          enable_clahe: flags.enable_clahe,
          enable_optical_flow: flags.enable_optical_flow,
          enable_audio_fusion: flags.enable_audio_fusion,
          enable_clinch_gate: flags.enable_clinch_gate,
          velocity_threshold: flags.velocity_threshold,
          nms_cooldown_ms: flags.nms_cooldown_ms,
          inference_stride: flags.inference_stride,
          batch_size: flags.batch_size,
          chunk_frames: flags.chunk_frames,
          half_precision: flags.half_precision,
          yolo_imgsz: flags.yolo_imgsz,
          ignore_initial_seconds: 0.5,
          enable_selective_recovery: flags.enable_selective_recovery,
          recovery_backend: flags.recovery_backend,
        });
      } else {
        const round_windows = roundScheduleMode === 'manual' ? parseRoundWindows(roundWindowsText) : [];
        const front_cuts = parseRoundWindows(frontCutsText);
        const back_cuts = parseRoundWindows(backCutsText);
        await api.startAnalysis(sessionId, {
          ...flags,
          auto_detect_rest: roundScheduleMode === 'auto',
          round_windows,
          front_cuts,
          back_cuts,
        });
      }
    } catch (e) {
      setError(String(e));
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!busy || step !== 4) return;
    const timer = setInterval(async () => {
      try {
        const st = await api.getStatus(sessionId);
        setProgress(st.progress);
        setStageMsg(st.stage);
        if (st.progress_meta) setProgMeta(st.progress_meta);
        if (st.status === 'completed') {
          clearInterval(timer);
          const res = await api.getResults(sessionId);
          setBusy(false);
          onAnalysisReady(res, hasRealMedia);
        } else if (st.status === 'failed') {
          clearInterval(timer);
          setBusy(false);
          setError(st.error || 'Pipeline failed');
        }
      } catch {
        clearInterval(timer);
        setBusy(false);
      }
    }, 350);
    return () => clearInterval(timer);
  }, [busy, step, sessionId, hasRealMedia, onAnalysisReady]);

  const cornerLabels = ['TL', 'TR', 'BR', 'BL'];

  const renderWaveform = (arr: number[], color: string, shiftPx = 0) => (
    <svg viewBox="0 0 220 44" className="h-12 w-full rounded bg-obsidian border border-slateborder">
      <g transform={`translate(${shiftPx}, 0)`}>
        {arr.map((v, i) => {
          const h = Math.max(2, v * 36);
          return <rect key={i} x={i} y={22 - h / 2} width="0.85" height={h} fill={color} opacity="0.85" />;
        })}
      </g>
    </svg>
  );

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {/* Wizard Step Bar */}
      <div className="grid grid-cols-4 gap-2">
        {[
          { id: 1, title: 'Upload Cameras', icon: Upload },
          { id: 2, title: 'Audio Auto-Sync', icon: Waves },
          { id: 3, title: '4-Corner Calibration', icon: Crosshair },
          { id: 4, title: 'Boxer ReID & Run', icon: Sparkles },
        ].map(({ id, title, icon: Icon }) => {
          const active = step === id;
          const done = step > id;
          return (
            <button
              key={id}
              onClick={() => setStep(id as 1 | 2 | 3 | 4)}
              className={`flex items-center gap-2 rounded-xl border px-3 py-2.5 text-left transition ${
                active
                  ? 'border-redcorner bg-redcorner/10 text-white'
                  : done
                    ? 'border-landed/50 bg-landed/5 text-landed'
                    : 'border-slateborder bg-slatecard text-slate-400'
              }`}
            >
              <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-current text-[11px] font-bold">
                {done ? <Check className="h-3.5 w-3.5" /> : <Icon className="h-3 w-3" />}
              </div>
              <span className="truncate text-xs font-semibold">{title}</span>
            </button>
          );
        })}
      </div>

      {error && (
        <div className="rounded-lg border border-redcorner/50 bg-redcorner/10 px-4 py-2 text-xs text-redcorner">
          {error}
        </div>
      )}

      {/* Step 1: Upload Videos */}
      {step === 1 && (
        <div className="rounded-xl border border-slateborder bg-slatecard p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white">1. Upload Synchronized Smartphone Feeds</h2>
              <p className="text-xs text-slate-400">
                Choose either 2-Clip (one long video per camera) or 6-Clip (R1, R2, R3 pre-trimmed pairs with independent per-round sync).
              </p>
            </div>
            <div className="flex items-center rounded-lg border border-slateborder bg-obsidian p-1 text-[11px] font-bold">
              <button
                onClick={() => setIntakeMode('single')}
                className={`rounded px-3 py-1 transition ${intakeMode === 'single' ? 'bg-redcorner text-white' : 'text-slate-400 hover:text-white'}`}
              >
                2-Clip (Single)
              </button>
              <button
                onClick={() => setIntakeMode('rounds')}
                className={`rounded px-3 py-1 transition ${intakeMode === 'rounds' ? 'bg-landed text-obsidian' : 'text-slate-400 hover:text-white'}`}
              >
                6-Clip (R1/R2/R3)
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-slateborder bg-obsidian/70 px-4 py-3 text-[11px] leading-relaxed text-slate-300">
            <div className="mb-1 text-xs font-bold text-white">Phone setup tips (no coach or overhead camera needed)</div>
            <ul className="list-disc space-y-0.5 pl-4">
              <li>Use two phones on chairs, a table, or cheap tripods at chest height, about 2 to 3 m from the ring.</li>
              <li>Place the phones on different sides, 90 degrees or more apart, and keep both fighters fully in frame.</li>
              <li>Do not move a phone during the round. Use the rear camera at 1080p and 60 fps if the phone can.</li>
              <li>Keep the light behind the phones, and clap once before the round to help the audio sync.</li>
            </ul>
          </div>

          {intakeMode === 'rounds' ? (
            <div className="rounded-xl border border-landed/40 bg-obsidian/80 p-4 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-landed flex items-center gap-1.5">
                  <FolderOpen className="h-4 w-4" /> Per-Round Camera Pairs (Rest Breaks Already Trimmed)
                </span>
                <span className="font-mono text-[10px] text-slate-400">Independent audio sync per round · shared homography</span>
              </div>
              {roundInputs.map((r, idx) => (
                <div key={r.round_id} className="grid grid-cols-1 gap-2 md:grid-cols-12 items-center">
                  <div className="md:col-span-1 font-mono text-xs font-bold text-white">{r.round_id}</div>
                  <input
                    value={r.front_path}
                    onChange={(e) => setRoundInputs((prev) => prev.map((it, i) => (i === idx ? { ...it, front_path: e.target.value } : it)))}
                    placeholder={`Cam A (Front) path for ${r.round_id}`}
                    className="md:col-span-5 rounded-lg border border-redcorner/40 bg-slatecard px-3 py-2 font-mono text-xs text-white placeholder:text-slate-600"
                  />
                  <input
                    value={r.back_path}
                    onChange={(e) => setRoundInputs((prev) => prev.map((it, i) => (i === idx ? { ...it, back_path: e.target.value } : it)))}
                    placeholder={`Cam B (Back) path for ${r.round_id}`}
                    className="md:col-span-6 rounded-lg border border-bluecorner/40 bg-slatecard px-3 py-2 font-mono text-xs text-white placeholder:text-slate-600"
                  />
                </div>
              ))}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {([
                  { label: 'Camera A — Front View', file: frontFile, set: setFrontFile, accent: 'border-redcorner/60' },
                  { label: 'Camera B — Back / Opposite View', file: backFile, set: setBackFile, accent: 'border-bluecorner/60' },
                ] as const).map((slot) => (
                  <label
                    key={slot.label}
                    className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed ${
                      slot.file ? slot.accent : 'border-slateborder hover:border-slate-500'
                    } bg-obsidian p-8 text-center transition`}
                  >
                    <Upload className="h-7 w-7 text-slate-400" />
                    <div className="text-sm font-bold text-white">{slot.label}</div>
                    <div className="font-mono text-xs text-slate-400">
                      {slot.file ? `${slot.file.name} (${(slot.file.size / 1e6).toFixed(1)} MB)` : 'MP4 / MOV · 60fps recommended'}
                    </div>
                    <input
                      type="file"
                      accept="video/mp4,video/quicktime,video/*"
                      className="hidden"
                      onChange={(e) => slot.set(e.target.files?.[0] || null)}
                    />
                  </label>
                ))}
              </div>
              {/* Zero-copy local disk paths for huge 15-min videos */}
              <div className="rounded-xl border border-slateborder bg-obsidian/80 p-4 space-y-2.5">
                <div className="flex items-center gap-2 text-xs font-bold text-slate-200">
                  <FolderOpen className="h-4 w-4 text-landed" />
                  <span>Or Link Local 15-Min Video Paths Directly (Zero-Copy, Instant)</span>
                </div>
                <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                  <input
                    value={localFrontPath}
                    onChange={(e) => setLocalFrontPath(e.target.value)}
                    placeholder="C:\Users\USER\Videos\front_cam.mp4"
                    className="rounded-lg border border-slateborder bg-slatecard px-3 py-2 font-mono text-xs text-white placeholder:text-slate-600"
                  />
                  <input
                    value={localBackPath}
                    onChange={(e) => setLocalBackPath(e.target.value)}
                    placeholder="C:\Users\USER\Videos\back_cam.mp4"
                    className="rounded-lg border border-slateborder bg-slatecard px-3 py-2 font-mono text-xs text-white placeholder:text-slate-600"
                  />
                </div>
              </div>
            </>
          )}

          <div className="flex items-center justify-between">
            <button
              onClick={() => onAnalysisReady(demoResults, false)}
              className="rounded-lg border border-slateborder bg-obsidian px-4 py-2 text-xs font-semibold text-slate-200 hover:border-landed"
            >
              Skip & Open Demo Dashboard
            </button>
            <button
              onClick={handleUploadAndProceed}
              disabled={busy}
              className="flex items-center gap-1.5 rounded-lg bg-redcorner px-5 py-2 text-xs font-bold text-white hover:bg-red-500 disabled:opacity-50"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              {intakeMode === 'rounds'
                ? 'Link Rounds & Auto-Sync Each'
                : hasLocalPaths
                  ? 'Link Paths & Auto-Sync Audio'
                  : hasUploadedBoth
                    ? 'Upload & Auto-Sync Audio'
                    : 'Continue with Demo Media'}
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* Step 2: Audio Auto-Sync */}
      {step === 2 && (
        <div className="rounded-xl border border-slateborder bg-slatecard p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white">2. Audio Waveform Auto-Synchronization</h2>
              <p className="text-xs text-slate-400">FFT cross-correlation aligns bell rings, claps, and glove pops. Fine-tune to the exact millisecond below.</p>
            </div>
            <div className="rounded-lg border border-landed/50 bg-landed/10 px-3 py-1.5 font-mono text-xs text-landed">
              AUTO OFFSET: {syncData.offset_ms}ms · CONF {Math.round(syncData.confidence * 100)}%
            </div>
          </div>

          {roundPairsMeta.length > 0 && (
            <div className="rounded-lg border border-slateborder bg-obsidian p-3 space-y-2">
              <div className="font-mono text-[10px] font-bold uppercase text-slate-300">
                Independent Per-Round Sync &amp; VFR / Drift Check
              </div>
              <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
                {roundPairsMeta.map((rp) => {
                  const s = rp.sync;
                  const warns = s?.warnings || [];
                  return (
                    <div
                      key={rp.round_id}
                      className={`rounded-lg border px-3 py-2 text-xs ${
                        warns.length === 0 ? 'border-landed/40 bg-landed/5' : 'border-clinch/50 bg-clinch/10'
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono font-bold">
                        <span className="text-white">{rp.round_id}</span>
                        <span className={warns.length === 0 ? 'text-landed' : 'text-amber-300'}>
                          {s ? `${s.offset_ms}ms · ${Math.round(s.confidence * 100)}%` : 'Pending'}
                        </span>
                      </div>
                      {warns.length > 0 ? (
                        <ul className="mt-1 space-y-0.5 text-[10px] text-amber-200">
                          {warns.map((w, wi) => <li key={wi}>⚠ {w}</li>)}
                        </ul>
                      ) : (
                        <div className="mt-1 text-[10px] text-landed/80">✓ Sync &amp; FPS clean</div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="space-y-3">
            <div>
              <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-400">
                <span className="text-redcorner">CAMERA A (FRONT) AUDIO ENVELOPE</span>
                <span>0.00s – Reference</span>
              </div>
              {renderWaveform(syncData.waveform_front, '#ff3b4f', 0)}
            </div>
            <div>
              <div className="mb-1 flex justify-between font-mono text-[10px] text-slate-400">
                <span className="text-bluecorner">CAMERA B (BACK) ALIGNED ENVELOPE</span>
                <span>Offset {(syncData.offset_ms + manualOffsetMs).toFixed(1)}ms</span>
              </div>
              {renderWaveform(syncData.waveform_back, '#3b82f6', manualOffsetMs / 40)}
            </div>
          </div>

          <div className="rounded-lg border border-slateborder bg-obsidian p-4">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200">Manual Frame-by-Frame Sync Fine-Tune</span>
              <span className="font-mono font-bold text-white tabular">{manualOffsetMs >= 0 ? `+${manualOffsetMs}` : manualOffsetMs} ms</span>
            </div>
            <input
              type="range"
              min={-1000}
              max={1000}
              step={1}
              value={manualOffsetMs}
              onChange={(e) => setManualOffsetMs(Number(e.target.value))}
              className="w-full accent-redcorner"
            />
            <div className="mt-2 flex items-center gap-2">
              {[-16.7, -1, 0, 1, 16.7].map((d) => (
                <button
                  key={d}
                  onClick={() => setManualOffsetMs(d === 0 ? 0 : Math.round(manualOffsetMs + d))}
                  className="rounded border border-slateborder bg-slatecard px-2 py-1 font-mono text-[10px] text-slate-300 hover:border-slate-500"
                >
                  {d === 0 ? 'Reset' : `${d > 0 ? '+' : ''}${d === -16.7 ? '-1f' : d === 16.7 ? '+1f' : `${d}ms`}`}
                </button>
              ))}
            </div>
          </div>

          {/* Per-Camera Cut / Trim (Independent raw timestamp masks for Cam A & Cam B) */}
          <div className="rounded-lg border border-slateborder bg-obsidian p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-200">Per-Camera Cut / Trim (Optional · mm:ss-mm:ss)</span>
              <span className="font-mono text-[10px] text-slate-400">
                Excludes pauses/jumps without altering {syncData.offset_ms}ms baseline
              </span>
            </div>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
              <div className="space-y-1">
                <label className="block font-mono text-[10px] text-redcorner">CAM A (FRONT) RAW CUTS</label>
                <input
                  value={frontCutsText}
                  onChange={(e) => setFrontCutsText(e.target.value)}
                  placeholder="e.g. 0:00-0:06, 6:10-6:15"
                  className="w-full rounded border border-slateborder bg-slatecard px-2.5 py-1.5 font-mono text-xs text-white placeholder:text-slate-600"
                />
              </div>
              <div className="space-y-1">
                <label className="block font-mono text-[10px] text-bluecorner">CAM B (BACK) RAW CUTS</label>
                <input
                  value={backCutsText}
                  onChange={(e) => setBackCutsText(e.target.value)}
                  placeholder="e.g. 0:00-0:08, 6:08-6:14"
                  className="w-full rounded border border-slateborder bg-slatecard px-2.5 py-1.5 font-mono text-xs text-white placeholder:text-slate-600"
                />
              </div>
            </div>
            {(parseRoundWindows(frontCutsText).length > 0 || parseRoundWindows(backCutsText).length > 0) && (
              <div className="font-mono text-[10px] text-landed">
                Active trims: Cam A ({parseRoundWindows(frontCutsText).length}) · Cam B ({parseRoundWindows(backCutsText).length}) — skipped cleanly during fusion
              </div>
            )}
          </div>

          <div className="flex justify-end">
            <button
              onClick={() => {
                api.saveManualOffset(sessionId, manualOffsetMs).catch(() => {});
                api.saveCuts(sessionId, parseRoundWindows(frontCutsText), parseRoundWindows(backCutsText)).catch(() => {});
                setStep(3);
              }}
              className="flex items-center gap-1.5 rounded-lg bg-redcorner px-5 py-2 text-xs font-bold text-white hover:bg-red-500"
            >
              Next: 4-Corner Calibration <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* Step 3: 4-Corner Homography */}
      {step === 3 && (
        <div className="rounded-xl border border-slateborder bg-slatecard p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-white">3. 4-Corner Ring Floor Homography</h2>
              <p className="text-xs text-slate-400">
                Scrub to a clear frame (when both cameras are unobstructed), select a corner (TL / TR / BR / BL), and click the 4 floor corners on each camera feed.{intakeMode === 'rounds' ? ' Shared across R1/R2/R3 by default.' : ''}
              </p>
            </div>
            {hasRealMedia && (
              <div className="flex items-center gap-2 rounded-lg border border-slateborder bg-obsidian px-3 py-1.5 text-xs">
                <span className="text-slate-400">Preview Frame:</span>
                <input
                  type="range"
                  min={0}
                  max={1350}
                  step={5}
                  value={previewTimeS}
                  onChange={(e) => setPreviewTimeS(Number(e.target.value))}
                  className="w-36 accent-landed"
                />
                <span className="font-mono font-bold text-landed tabular">
                  {Math.floor(previewTimeS / 60)}:{String(previewTimeS % 60).padStart(2, '0')}
                </span>
              </div>
            )}
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {(['front', 'back'] as const).map((cam) => {
              const corners = cam === 'front' ? frontCorners : backCorners;
              const setCorners = cam === 'front' ? setFrontCorners : setBackCorners;
              return (
                <div key={cam} className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className={cam === 'front' ? 'font-bold text-redcorner' : 'font-bold text-bluecorner'}>
                      CAM {cam === 'front' ? 'A (FRONT)' : 'B (BACK)'} — Frame 1
                    </span>
                    <div className="flex gap-1">
                      {cornerLabels.map((lbl, idx) => (
                        <button
                          key={lbl}
                          onClick={() => setActiveCornerIdx({ cam, idx })}
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                            activeCornerIdx.cam === cam && activeCornerIdx.idx === idx
                              ? 'bg-landed text-obsidian'
                              : 'bg-obsidian text-slate-400 border border-slateborder'
                          }`}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const x = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
                      const y = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
                      const next = corners.map((pt, i) => (i === activeCornerIdx.idx ? [Number(x.toFixed(3)), Number(y.toFixed(3))] : pt));
                      setCorners(next);
                      setActiveCornerIdx({ cam, idx: (activeCornerIdx.idx + 1) % 4 });
                    }}
                    className="relative aspect-video cursor-crosshair overflow-hidden rounded-lg border border-slateborder bg-obsidian telemetry-grid"
                  >
                    {hasRealMedia && (
                      <img
                        src={api.frameUrl(
                          sessionId,
                          cam,
                          cam === 'front'
                            ? Math.max(0, previewTimeS + (syncData.offset_ms < 0 ? -syncData.offset_ms / 1000 : 0))
                            : Math.max(0, previewTimeS + (syncData.offset_ms > 0 ? syncData.offset_ms / 1000 : 0))
                        )}
                        alt={cam}
                        className="h-full w-full object-cover opacity-85"
                      />
                    )}
                    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full">
                      <polygon
                        points={corners.map(([x, y]) => `${x * 100},${y * 100}`).join(' ')}
                        fill="rgba(0,230,118,0.14)"
                        stroke="#00e676"
                        strokeWidth="0.8"
                      />
                      {corners.map(([x, y], idx) => (
                        <g key={idx}>
                          <circle cx={x * 100} cy={y * 100} r="2.2" fill="#00e676" />
                          <text x={x * 100 + 2} y={y * 100 - 2} fill="#fff" fontSize="4" fontWeight="bold">
                            {cornerLabels[idx]}
                          </text>
                        </g>
                      ))}
                    </svg>
                  </div>
                </div>
              );
            })}
          </div>
          <div className="flex justify-end">
            <button
              onClick={handleSaveCalibration}
              disabled={busy}
              className="flex items-center gap-1.5 rounded-lg bg-redcorner px-5 py-2 text-xs font-bold text-white hover:bg-red-500"
            >
              Compute Homography & Continue <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      )}

      {/* Step 4: Boxer ReID Identification & Launch */}
      {step === 4 && (
        <div className="rounded-xl border border-slateborder bg-slatecard p-6 space-y-5">
          <div>
            <h2 className="text-lg font-bold text-white">4. Boxer Identification, Anti-Swap ReID & Launch</h2>
            <p className="text-xs text-slate-400">
              Label both corners, optionally override glove color, and toggle lighting normalization & impact physics modules before running analysis.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-lg border border-redcorner/40 bg-obsidian p-4 space-y-3">
              <div className="text-xs font-bold uppercase text-redcorner">Boxer A — Red Corner</div>
              <input value={nameA} onChange={(e) => setNameA(e.target.value)} className="w-full rounded border border-slateborder bg-slatecard px-3 py-1.5 text-sm text-white" />
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span>Glove Override:</span>
                <input type="color" value={gloveOverrideA || '#ef4444'} onChange={(e) => setGloveOverrideA(e.target.value)} className="h-7 w-10 rounded border border-slateborder bg-transparent" />
                <button onClick={() => setGloveOverrideA('')} className="text-[10px] underline">Auto HSV</button>
              </div>
              <div className="flex gap-2 font-mono text-[10px] text-slate-500">
                <span>Box Front: [{bboxFrontA.map((v) => v.toFixed(2)).join(', ')}]</span>
                <button onClick={() => setBboxFrontA([0.28, 0.22, 0.48, 0.80])} className="text-slate-300 underline">Reset</button>
              </div>
            </div>

            <div className="rounded-lg border border-bluecorner/40 bg-obsidian p-4 space-y-3">
              <div className="text-xs font-bold uppercase text-bluecorner">Boxer B — Blue Corner</div>
              <input value={nameB} onChange={(e) => setNameB(e.target.value)} className="w-full rounded border border-slateborder bg-slatecard px-3 py-1.5 text-sm text-white" />
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span>Glove Override:</span>
                <input type="color" value={gloveOverrideB || '#3b82f6'} onChange={(e) => setGloveOverrideB(e.target.value)} className="h-7 w-10 rounded border border-slateborder bg-transparent" />
                <button onClick={() => setGloveOverrideB('')} className="text-[10px] underline">Auto HSV</button>
              </div>
              <div className="flex gap-2 font-mono text-[10px] text-slate-500">
                <span>Box Front: [{bboxFrontB.map((v) => v.toFixed(2)).join(', ')}]</span>
                <button onClick={() => setBboxFrontB([0.52, 0.22, 0.72, 0.80])} className="text-slate-300 underline">Reset</button>
              </div>
            </div>
          </div>

          {/* Pipeline robustness flags */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
            {[
              { key: 'enable_clahe', label: 'LAB CLAHE Lighting' },
              { key: 'enable_optical_flow', label: 'Optical Flow Gloves' },
              { key: 'enable_audio_fusion', label: 'Audio Impact Pop' },
              { key: 'enable_clinch_gate', label: 'Clinch Pause (>0.7s)' },
            ].map(({ key, label }) => {
              const k = key as 'enable_clahe' | 'enable_optical_flow' | 'enable_audio_fusion' | 'enable_clinch_gate';
              return (
                <button
                  key={key}
                  onClick={() => setFlags((prev) => ({ ...prev, [k]: !prev[k] }))}
                  className={`rounded-lg border px-3 py-2 font-semibold transition ${
                    flags[k] ? 'border-landed/60 bg-landed/10 text-landed' : 'border-slateborder bg-obsidian text-slate-400'
                  }`}
                >
                  {flags[k] ? '✓ ' : ''}{label}
                </button>
              );
            })}
          </div>

          {/* Long 15-min Round & Rest Filter + RTX 2060 Tuning */}
          <div className="rounded-lg border border-slateborder bg-obsidian p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-200">15-Min Round &amp; Rest-Break Filter (RTX 2060 Tuned)</div>
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <div className="flex items-center gap-1.5">
                  <label className="text-slate-400">YOLO Stride:</label>
                  <select
                    value={flags.inference_stride}
                    onChange={(e) => setFlags((prev) => ({ ...prev, inference_stride: Number(e.target.value) }))}
                    className="rounded border border-slateborder bg-slatecard px-2 py-1 font-mono text-xs text-white"
                  >
                    <option value={1}>Every frame (Full {detectedFps.toFixed(1)} fps)</option>
                    <option value={2}>Every 2 frames ({(detectedFps / 2).toFixed(1)} fps · balanced)</option>
                    <option value={3}>Every 3 frames ({(detectedFps / 3).toFixed(1)} fps · fast)</option>
                  </select>
                </div>
                <div className="flex items-center gap-1.5">
                  <label className="text-slate-400">Batch (FP16):</label>
                  <select
                    value={flags.batch_size}
                    onChange={(e) => setFlags((prev) => ({ ...prev, batch_size: Number(e.target.value) }))}
                    className="rounded border border-slateborder bg-slatecard px-2 py-1 font-mono text-xs text-white"
                  >
                    <option value={4}>4 pairs (imgsz=1280 optimal)</option>
                    <option value={8}>8 pairs (high throughput)</option>
                    <option value={2}>2 pairs (ultra-low VRAM)</option>
                  </select>
                </div>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <button
                onClick={() => setRoundScheduleMode('auto')}
                className={`rounded border px-3 py-1 font-semibold ${roundScheduleMode === 'auto' ? 'border-landed bg-landed/15 text-landed' : 'border-slateborder text-slate-400'}`}
              >
                Auto-Detect Rest Breaks
              </button>
              <button
                onClick={() => setRoundScheduleMode('manual')}
                className={`rounded border px-3 py-1 font-semibold ${roundScheduleMode === 'manual' ? 'border-landed bg-landed/15 text-landed' : 'border-slateborder text-slate-400'}`}
              >
                Exact Round Timestamps
              </button>
              {roundScheduleMode === 'manual' && (
                <input
                  value={roundWindowsText}
                  onChange={(e) => setRoundWindowsText(e.target.value)}
                  placeholder="0:00-3:00, 4:00-7:00, 8:00-11:00"
                  className="flex-1 min-w-[240px] rounded border border-slateborder bg-slatecard px-2.5 py-1 font-mono text-xs text-white"
                />
              )}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slateborder/60 text-xs">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setFlags((prev) => ({ ...prev, enable_selective_recovery: !prev.enable_selective_recovery }))}
                  className={`rounded border px-3 py-1 font-semibold ${
                    flags.enable_selective_recovery ? 'border-landed bg-landed/15 text-landed' : 'border-slateborder text-slate-400'
                  }`}
                >
                  {flags.enable_selective_recovery ? '✓ ' : ''}Selective Recovery
                </button>
                <span className="text-[10px] text-slate-500">Runs only on occluded candidate windows</span>
              </div>
              {flags.enable_selective_recovery && (
                <select
                  value={flags.recovery_backend}
                  onChange={(e) => setFlags((prev) => ({ ...prev, recovery_backend: e.target.value as 'crop_yolo_temporal' | 'videopose3d' | 'motionbert_lite' }))}
                  className="rounded border border-slateborder bg-slatecard px-2 py-1 font-mono text-[11px] text-white"
                >
                  <option value="crop_yolo_temporal">crop_yolo_temporal (default · RTX 2060)</option>
                  <option value="videopose3d">videopose3d (optional hook)</option>
                  <option value="motionbert_lite">motionbert_lite (optional hook)</option>
                </select>
              )}
            </div>
          </div>

          {busy && (
            <div className="rounded-lg border border-slateborder bg-obsidian p-4 space-y-2">
              <div className="flex justify-between font-mono text-xs">
                <span className="text-landed">{stageMsg}</span>
                <span className="font-bold text-white tabular">{progress}%</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                <div className="h-full bg-gradient-to-r from-redcorner via-clinch to-landed transition-all duration-300" style={{ width: `${progress}%` }} />
              </div>
              {progMeta && (
                <div className="flex flex-wrap gap-4 font-mono text-[10px] text-slate-400">
                  <span>Round: <strong className="text-white">R{progMeta.current_round}</strong></span>
                  <span>Frames: <strong className="text-white tabular">{progMeta.frames_done}/{progMeta.total_frames}</strong></span>
                  <span>VRAM: <strong className="text-white tabular">{progMeta.vram_mb} MB</strong></span>
                  <span>Stride: <strong className="text-white">{progMeta.stride}x</strong></span>
                  {progMeta.eta_s !== null && <span>ETA: <strong className="text-landed tabular">{Math.round(progMeta.eta_s)}s</strong></span>}
                </div>
              )}
            </div>
          )}

          <div className="flex justify-end">
            <button
              onClick={handleStartAnalysis}
              disabled={busy}
              className="flex items-center gap-2 rounded-lg bg-landed px-6 py-2.5 text-sm font-extrabold text-obsidian hover:bg-emerald-400 disabled:opacity-60"
            >
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              Start Multi-View Fusion Analysis
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
