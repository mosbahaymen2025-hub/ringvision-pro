import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { api } from './api';
import { DashboardView } from './components/DashboardView';
import { Navbar } from './components/Navbar';
import { ReviewView } from './components/ReviewView';
import { SetupWizard } from './components/SetupWizard';
import { TacticalView } from './components/TacticalView';
import { Capabilities, OverlayToggles, PunchEvent, SessionResults, ViewTab } from './types';

export default function App() {
  const [activeTab, setActiveTab] = useState<ViewTab>('dashboard');
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [sessions, setSessions] = useState<{ session_id: string; title: string; status: string; progress?: number; mode: string; has_front_video: boolean; has_back_video: boolean }[]>([]);
  const [results, setResults] = useState<SessionResults | null>(null);
  const [isRealVideo, setIsRealVideo] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modelLabel, setModelLabel] = useState<string | null>(null);
  const sessionStatusRef = useRef<Record<string, string>>({});

  // Playback state shared across Dashboard & Review screens
  const [currentTime, setCurrentTime] = useState(2.0);
  const [playing, setPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [overlays, setOverlays] = useState<OverlayToggles>({
    skeleton: true,
    hitboxes: true,
    gloveTrails: true,
    reidBoxes: true,
    physicsHud: true,
  });

  const loadSession = useCallback(async (sid: string) => {
    const res = await api.getResults(sid);
    setResults(res);
    setIsRealVideo(res.mode === 'live_cv');
    setCurrentTime(res.round_windows?.[0]?.[0] ?? 0);
    setSelectedEventId(res.events.find((e) => !e.deleted)?.id || null);
  }, []);

  const refreshSessions = useCallback(async () => {
    const list = await api.listSessions();
    const next = list.sessions as { session_id: string; title: string; status: string; progress?: number; mode: string; has_front_video: boolean; has_back_video: boolean }[];
    setSessions(next);
    for (const s of next) sessionStatusRef.current[s.session_id] = s.status;
    return next;
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const h = await api.health();
        setCapabilities(h.capabilities);
        api.feedbackStatus().then((st) => setModelLabel(st.model_label || st.model_info?.model_label || null)).catch(() => {});
        const list = await refreshSessions();
        const preferred =
          list.find((s) => s.session_id === 'rv-bfe18007' && s.status === 'completed')?.session_id ||
          list.find((s) => s.session_id === 'rv-9faea0a7' && s.status === 'completed')?.session_id ||
          list.find((s) => s.mode === 'live_cv' && s.status === 'completed')?.session_id ||
          h.demo_session_id;
        await loadSession(preferred);
      } catch (e) {
        setError(`Could not connect to RingVision Pro backend API at /api (${String(e)}). Start FastAPI with: python backend/run.py`);
      } finally {
        setLoading(false);
      }
    })();
  }, [loadSession, refreshSessions]);

  // Poll session list so processing sessions and newly completed results stay in sync
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        const activeId = results?.session_id;
        const prevStatus = activeId ? sessionStatusRef.current[activeId] : undefined;
        await refreshSessions();
        if (activeId) {
          const nowStatus = sessionStatusRef.current[activeId];
          if (prevStatus === 'processing' && nowStatus === 'completed') {
            const res = await api.getResults(activeId);
            setResults(res);
          }
        }
      } catch {
        // Ignore transient polling errors
      }
    }, 5000);
    return () => clearInterval(timer);
  }, [results?.session_id, refreshSessions]);

  // High-precision playback clock using requestAnimationFrame
  const lastFrameRef = useRef<number | null>(null);
  useEffect(() => {
    if (!playing || !results) {
      lastFrameRef.current = null;
      return;
    }
    let rafId = 0;
    const tick = (now: number) => {
      if (lastFrameRef.current !== null) {
        const dt = ((now - lastFrameRef.current) / 1000) * playbackRate;
        setCurrentTime((t) => {
          const next = t + dt;
          if (next >= results.duration_s) {
            setPlaying(false);
            return results.duration_s;
          }
          return next;
        });
      }
      lastFrameRef.current = now;
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, playbackRate, results]);

  const handleToggleOverlay = useCallback((key: keyof OverlayToggles) => {
    setOverlays((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleJumpPunch = useCallback(
    (dir: -1 | 1) => {
      if (!results) return;
      const evs = results.events.filter((e) => !e.deleted);
      if (!evs.length) return;
      const target =
        dir === 1
          ? evs.find((e) => e.timestamp > currentTime + 0.08) || evs[0]
          : [...evs].reverse().find((e) => e.timestamp < currentTime - 0.08) || evs[evs.length - 1];
      setSelectedEventId(target.id);
      setCurrentTime(Math.max(0, target.timestamp - 0.15));
    },
    [results, currentTime]
  );

  const handleQuickLog = useCallback(
    async (fid: 'A' | 'B') => {
      if (!results) return;
      try {
        const { event, summary } = await api.addEvent(results.session_id, {
          fighter_id: fid,
          timestamp: currentTime,
          punch_type: 'jab',
          target_zone: 'head',
          landed: true,
        });
        setResults((prev) =>
          prev
            ? {
                ...prev,
                events: [...prev.events, event].sort((a, b) => a.timestamp - b.timestamp),
                summary,
              }
            : prev
        );
        setSelectedEventId(event.id);
      } catch (e) {
        console.error(e);
      }
    },
    [results, currentTime]
  );

  const handleUpdateEvent = useCallback(
    async (id: string, patch: Partial<Pick<PunchEvent, 'punch_type' | 'target_zone' | 'outcome' | 'blocked' | 'landed' | 'verified' | 'fighter_id'>>) => {
      if (!results) return;
      try {
        const { event, summary } = await api.updateEvent(results.session_id, id, patch);
        setResults((prev) =>
          prev
            ? {
                ...prev,
                events: prev.events.map((e) => (e.id === id ? event : e)),
                summary,
              }
            : prev
        );
      } catch (e) {
        console.error(e);
      }
    },
    [results]
  );

  const handleDeleteEvent = useCallback(
    async (id: string) => {
      if (!results) return;
      try {
        const { summary } = await api.deleteEvent(results.session_id, id);
        setResults((prev) =>
          prev
            ? {
                ...prev,
                events: prev.events.map((e) => (e.id === id ? { ...e, deleted: true } : e)),
                summary,
              }
            : prev
        );
      } catch (e) {
        console.error(e);
      }
    },
    [results]
  );

  // Global ringside keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!results) return;
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'a' || e.key === 'A') {
        handleQuickLog('A');
      } else if (e.key === 'b' || e.key === 'B') {
        handleQuickLog('B');
      } else if (e.key === 'ArrowRight') {
        setCurrentTime((t) => Math.min(results.duration_s, t + 1 / 60));
      } else if (e.key === 'ArrowLeft') {
        setCurrentTime((t) => Math.max(0, t - 1 / 60));
      } else if ((e.key === 'v' || e.key === 'V') && selectedEventId) {
        handleUpdateEvent(selectedEventId, { verified: true });
      } else if ((e.key === 'd' || e.key === 'D' || e.key === 'Delete') && selectedEventId && activeTab === 'review') {
        handleDeleteEvent(selectedEventId);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [results, selectedEventId, activeTab, handleQuickLog, handleUpdateEvent, handleDeleteEvent]);

  if (loading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-obsidian text-slate-300">
        <Loader2 className="h-8 w-8 animate-spin text-redcorner" />
        <div className="font-mono text-xs uppercase tracking-widest">Initializing RingVision Pro Telemetry…</div>
      </div>
    );
  }

  if (error || !results) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-obsidian p-6">
        <div className="max-w-lg rounded-xl border border-redcorner/50 bg-slatecard p-6 text-center space-y-2">
          <h1 className="text-lg font-bold text-redcorner">Backend API Offline</h1>
          <p className="text-xs text-slate-300">{error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-obsidian text-slate-100">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        sessionId={results.session_id}
        sessionTitle={`${results.fighters_meta.A.name} vs ${results.fighters_meta.B.name}`}
        sessions={sessions}
        onSwitchSession={(sid) => {
          loadSession(sid).then(() => refreshSessions()).catch(() => {});
        }}
        mode={results.mode}
        capabilities={capabilities}
        verifiedPct={results.summary.human_qa_pct}
        estimatedAccuracy={results.summary.estimated_accuracy}
        modelLabel={modelLabel}
      />

      <main className="mx-auto max-w-[1600px] p-4">
        {activeTab === 'setup' && (
          <SetupWizard
            demoResults={results}
            onAnalysisReady={(nextResults, real) => {
              setResults(nextResults);
              setIsRealVideo(real);
              setCurrentTime(0);
              setSelectedEventId(nextResults.events[0]?.id || null);
              setActiveTab('dashboard');
              refreshSessions().catch(() => {});
            }}
          />
        )}

        {activeTab === 'dashboard' && (
          <DashboardView
            results={results}
            isRealVideo={isRealVideo}
            currentTime={currentTime}
            playing={playing}
            playbackRate={playbackRate}
            selectedEventId={selectedEventId}
            overlays={overlays}
            onToggleOverlay={handleToggleOverlay}
            onTogglePlay={() => setPlaying((p) => !p)}
            onSeek={setCurrentTime}
            onRateChange={setPlaybackRate}
            onJumpPunch={handleJumpPunch}
            onSelectEvent={(ev) => {
              setSelectedEventId(ev.id);
              setCurrentTime(Math.max(0, ev.timestamp - 0.15));
            }}
            onQuickLog={handleQuickLog}
          />
        )}

        {activeTab === 'review' && (
          <ReviewView
            results={results}
            isRealVideo={isRealVideo}
            currentTime={currentTime}
            playing={playing}
            playbackRate={playbackRate}
            selectedEventId={selectedEventId}
            overlays={overlays}
            onToggleOverlay={handleToggleOverlay}
            onTogglePlay={() => setPlaying((p) => !p)}
            onSeek={setCurrentTime}
            onRateChange={setPlaybackRate}
            onJumpPunch={handleJumpPunch}
            onSelectEvent={(ev) => setSelectedEventId(ev.id)}
            onQuickLog={handleQuickLog}
            onUpdateEvent={handleUpdateEvent}
            onDeleteEvent={handleDeleteEvent}
          />
        )}

        {activeTab === 'tactical' && (
          <TacticalView
            results={results}
            currentTime={currentTime}
            onJumpToTime={(t) => {
              setCurrentTime(t);
              setActiveTab('review');
            }}
          />
        )}
      </main>
    </div>
  );
}
