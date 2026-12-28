import { CalibrateReport, Capabilities, FeedbackStatus, FighterId, ProgressMeta, PunchEvent, PunchOutcome, PunchType, RoundPairMeta, SessionResults, SyncData, TargetZone } from './types';

const API_BASE = '/api';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const msg = await res.text();
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<{ status: string; capabilities: Capabilities; demo_session_id: string }>(`${API_BASE}/health`),

  listSessions: () => jsonFetch<{ sessions: { session_id: string; title: string; status: string; progress?: number; stage?: string; mode: string; has_front_video: boolean; has_back_video: boolean }[] }>(`${API_BASE}/sessions`),

  createSession: (title: string, useDemo = false) =>
    jsonFetch<{ session_id: string; title: string; status: string; mode: string }>(`${API_BASE}/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, use_demo: useDemo }),
    }),

  uploadVideos: async (sessionId: string, frontFile: File | null, backFile: File | null) => {
    const form = new FormData();
    if (frontFile) form.append('front_cam', frontFile);
    if (backFile) form.append('back_cam', backFile);
    return jsonFetch<{ session_id: string; front_meta: Record<string, unknown>; back_meta: Record<string, unknown> }>(
      `${API_BASE}/sessions/${sessionId}/upload`,
      { method: 'POST', body: form }
    );
  },

  ingestLocal: (sessionId: string, frontPath: string, backPath: string, title?: string) =>
    jsonFetch<{ session_id: string; front_meta: Record<string, unknown>; back_meta: Record<string, unknown> }>(
      `${API_BASE}/sessions/${sessionId}/ingest-local`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ front_path: frontPath, back_path: backPath, title }),
      }
    ),

  ingestRounds: (
    sessionId: string,
    rounds: { round_id: string; front_path: string; back_path: string; front_cuts?: number[][]; back_cuts?: number[][]; manual_offset_ms?: number }[],
    title?: string
  ) =>
    jsonFetch<{ session_id: string; round_pairs: RoundPairMeta[] }>(
      `${API_BASE}/sessions/${sessionId}/ingest-rounds`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rounds, title }),
      }
    ),

  syncRounds: (sessionId: string) =>
    jsonFetch<{ session_id: string; round_pairs: RoundPairMeta[] }>(
      `${API_BASE}/sessions/${sessionId}/sync-rounds`,
      { method: 'POST' }
    ),

  runSync: (sessionId: string) =>
    jsonFetch<{ session_id: string; sync: SyncData; manual_offset_ms: number }>(`${API_BASE}/sessions/${sessionId}/sync`, {
      method: 'POST',
    }),

  saveManualOffset: (sessionId: string, manualOffsetMs: number) =>
    jsonFetch<{ manual_offset_ms: number }>(`${API_BASE}/sessions/${sessionId}/sync`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ manual_offset_ms: manualOffsetMs }),
    }),

  saveCuts: (sessionId: string, frontCuts: number[][], backCuts: number[][]) =>
    jsonFetch<{ session_id: string; front_cuts: number[][]; back_cuts: number[][] }>(`${API_BASE}/sessions/${sessionId}/cuts`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ front_cuts: frontCuts, back_cuts: backCuts }),
    }),

  saveCalibration: (sessionId: string, frontCorners: number[][], backCorners: number[][]) =>
    jsonFetch<{ calibration: SessionResults['calibration'] }>(`${API_BASE}/sessions/${sessionId}/calibrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ front_corners: frontCorners, back_corners: backCorners }),
    }),

  identifyBoxers: (
    sessionId: string,
    payload: {
      fighter_a: { name: string; bbox_front: number[]; bbox_back: number[]; glove_override_hex?: string; stance: string };
      fighter_b: { name: string; bbox_front: number[]; bbox_back: number[]; glove_override_hex?: string; stance: string };
    }
  ) =>
    jsonFetch<{ fighters_meta: SessionResults['fighters_meta'] }>(`${API_BASE}/sessions/${sessionId}/identify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  startAnalysis: (
    sessionId: string,
    flags: {
      enable_clahe: boolean;
      enable_optical_flow: boolean;
      enable_audio_fusion: boolean;
      enable_clinch_gate: boolean;
      velocity_threshold: number;
      nms_cooldown_ms: number;
      inference_stride?: number;
      batch_size?: number;
      chunk_frames?: number;
      half_precision?: boolean;
      yolo_imgsz?: number;
      max_duration_seconds?: number;
      ignore_initial_seconds?: number;
      enable_rest_filter?: boolean;
      auto_detect_rest?: boolean;
      round_windows?: number[][];
      front_cuts?: number[][];
      back_cuts?: number[][];
      enable_selective_recovery?: boolean;
      recovery_backend?: 'crop_yolo_temporal' | 'videopose3d' | 'motionbert_lite';
    }
  ) =>
    jsonFetch<{ session_id: string; status: string }>(`${API_BASE}/sessions/${sessionId}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(flags),
    }),

  analyzeRounds: (
    sessionId: string,
    flags: {
      enable_clahe: boolean;
      enable_optical_flow: boolean;
      enable_audio_fusion: boolean;
      enable_clinch_gate: boolean;
      velocity_threshold: number;
      nms_cooldown_ms: number;
      inference_stride?: number;
      batch_size?: number;
      chunk_frames?: number;
      half_precision?: boolean;
      yolo_imgsz?: number;
      ignore_initial_seconds?: number;
      enable_selective_recovery?: boolean;
      recovery_backend?: 'crop_yolo_temporal' | 'videopose3d' | 'motionbert_lite';
    }
  ) =>
    jsonFetch<{ session_id: string; status: string }>(`${API_BASE}/sessions/${sessionId}/analyze-rounds`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(flags),
    }),

  getStatus: (sessionId: string) =>
    jsonFetch<{ status: string; progress: number; stage: string; mode: string; progress_meta?: ProgressMeta; error?: string }>(`${API_BASE}/sessions/${sessionId}/status`),

  getResults: (sessionId: string) => jsonFetch<SessionResults>(`${API_BASE}/sessions/${sessionId}/results`),

  addEvent: (
    sessionId: string,
    payload: { fighter_id: FighterId; timestamp: number; punch_type: PunchType; target_zone: TargetZone; landed: boolean; blocked?: boolean; outcome?: PunchOutcome; hand?: 'left' | 'right'; notes?: string }
  ) =>
    jsonFetch<{ event: PunchEvent; summary: SessionResults['summary'] }>(`${API_BASE}/sessions/${sessionId}/events`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateEvent: (sessionId: string, eventId: string, patch: Partial<Pick<PunchEvent, 'fighter_id' | 'punch_type' | 'target_zone' | 'outcome' | 'blocked' | 'landed' | 'verified' | 'deleted' | 'notes'>>) =>
    jsonFetch<{ event: PunchEvent; summary: SessionResults['summary'] }>(`${API_BASE}/sessions/${sessionId}/events/${eventId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),

  deleteEvent: (sessionId: string, eventId: string) =>
    jsonFetch<{ deleted_id: string; summary: SessionResults['summary'] }>(`${API_BASE}/sessions/${sessionId}/events/${eventId}`, {
      method: 'DELETE',
    }),

  feedbackStatus: () => jsonFetch<FeedbackStatus>(`${API_BASE}/feedback/status`),

  calibrateFromFeedback: () =>
    jsonFetch<CalibrateReport>(`${API_BASE}/feedback/calibrate`, { method: 'POST' }),

  exportUrl: (sessionId: string, fmt: 'json' | 'csv' | 'report') => `${API_BASE}/sessions/${sessionId}/export/${fmt}`,
  videoUrl: (sessionId: string, cam: 'front' | 'back', roundId?: string) =>
    `${API_BASE}/sessions/${sessionId}/video/${cam}${roundId ? `?round_id=${encodeURIComponent(roundId)}` : ''}`,
  frameUrl: (sessionId: string, cam: 'front' | 'back', t = 0, roundId?: string) =>
    `${API_BASE}/sessions/${sessionId}/frame/${cam}?t=${t}${roundId ? `&round_id=${encodeURIComponent(roundId)}` : ''}`,
};
