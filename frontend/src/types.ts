export type FighterId = 'A' | 'B';
export type PunchType = 'jab' | 'cross' | 'hook' | 'uppercut';
export type TargetZone = 'head' | 'body';
export type RangeState = 'in_range' | 'out_of_range' | 'clinch';
export type ViewTab = 'dashboard' | 'review' | 'tactical' | 'setup';

export interface Capabilities {
  device: string;
  gpu_name?: string | null;
  vram_total_mb?: number | null;
  vram_used_mb?: number | null;
  has_cv2: boolean;
  has_scipy: boolean;
  has_torch: boolean;
  has_ultralytics: boolean;
  has_mediapipe: boolean;
  has_ffmpeg: boolean;
  live_cv_ready: boolean;
  mode: string;
}

export interface ProgressMeta {
  frames_done: number;
  total_frames: number;
  eta_s: number | null;
  current_round: number;
  vram_mb: number;
  rest_breaks_skipped: number;
  stride: number;
}

export interface PhysicsTelemetry {
  deceleration: number;
  decel_confirmed: boolean;
  head_snap_accel: number;
  head_snap_confirmed: boolean;
  audio_peak_z: number;
  audio_confirmed: boolean;
  physics_score: number;
}

export type PunchOutcome = 'landed' | 'blocked' | 'missed';

export interface ClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface CalibrateReport {
  ok: boolean;
  model_label?: string;
  engine: string;
  model_path: string;
  total_labels: number;
  class_counts: Record<PunchOutcome, number>;
  cv_folds: number;
  overall_accuracy_pct: number;
  macro_f1_pct?: number;
  train_accuracy_pct: number;
  per_class: Record<PunchOutcome, ClassMetric>;
  confusion_matrix: number[][];
  labels: PunchOutcome[];
  ready_for_rerun: boolean;
  old_thresholds: Record<string, number>;
  new_thresholds: Record<string, number>;
  old_accuracy_pct: number;
  new_accuracy_pct: number;
}

export interface FeedbackStatus {
  total_labels: number;
  trainable_labels?: number;
  excluded_placeholders?: number;
  raw_records: number;
  min_required: number;
  ready_to_tune: boolean;
  counts: Record<string, number>;
  class_counts: Record<PunchOutcome, number>;
  model_ready: boolean;
  model_label?: string | null;
  model_info?: { model_label?: string | null; feature_version?: number; feature_count?: number; engine?: string; cv_accuracy_pct?: number; trained_at?: string | null } | null;
  model_path: string;
  jsonl_path: string;
  learned_thresholds: CalibrateReport | null;
}

export interface GeometryFeatures {
  glove_to_head_dist: number | null;
  glove_to_guard_dist: number | null;
  glove_to_body_dist: number | null;
  head_guard_margin: number | null;
  glove_to_head_front: number | null;
  glove_to_head_back: number | null;
  glove_to_guard_front: number | null;
  glove_to_guard_back: number | null;
  approach_speed: number;
  pre_impact_decel: number;
  head_disp_post: number;
  guard_disp_post: number;
  audio_align_ms: number | null;
  audio_peak_z: number;
  front_vis_conf: number;
  back_vis_conf: number;
  cam_b_fallback: string | null;
  cross_view_agreement: string;
  depth_consistency: number | null;
  distance_m: number;
}

export interface RoundPairMeta {
  round_id: string;
  round?: number;
  start_s?: number;
  end_s?: number;
  duration_s?: number;
  fps?: number;
  front_video_path?: string;
  back_video_path?: string;
  front_meta?: Record<string, unknown>;
  back_meta?: Record<string, unknown>;
  sync?: SyncData | null;
  manual_offset_ms?: number;
  front_cuts?: number[][];
  back_cuts?: number[][];
  calibration?: SessionResults['calibration'] | null;
  selective_recovery?: {
    enabled: boolean;
    backend: string;
    calls_made: number;
    max_windows_per_round: number;
    recoveries_succeeded: number;
    avg_ms_per_window: number;
    notice?: string | null;
  } | null;
}

export interface PunchEvent {
  id: string;
  fighter_id: FighterId;
  hand: 'left' | 'right';
  punch_type: PunchType;
  target_zone: TargetZone;
  outcome?: PunchOutcome;
  blocked?: boolean;
  landed: boolean;
  timestamp: number;
  local_timestamp?: number;
  round: number;
  round_id?: string;
  frame_idx: number;
  peak_velocity: number;
  elbow_angle: number;
  extension: number;
  distance_m: number;
  front_conf: number;
  back_conf: number;
  view_source: 'front' | 'back' | 'fused' | 'manual';
  occlusion_recovered: boolean;
  front_hit: boolean;
  back_hit: boolean;
  physics: PhysicsTelemetry;
  geometry_features?: GeometryFeatures;
  placement: { zone_name: string; x: number; y: number };
  confidence: number;
  flagged: boolean;
  verified: boolean;
  source: 'ai' | 'human';
  deleted: boolean;
  notes: string;
}

export interface SyncData {
  offset_ms: number;
  confidence: number;
  peak_correlation: number;
  z_score: number;
  waveform_front: number[];
  waveform_back: number[];
  correlation_curve: { lag_ms: number; score: number }[];
  method?: string;
  note?: string;
  round_id?: string;
  fps_delta?: number;
  warnings?: string[];
  quality_ok?: boolean;
  vfr_front?: { probed: boolean; is_vfr: boolean; r_fps?: number | null; avg_fps?: number | null; delta_fps?: number };
  vfr_back?: { probed: boolean; is_vfr: boolean; r_fps?: number | null; avg_fps?: number | null; delta_fps?: number };
}

export interface FighterMeta {
  fighter_id: FighterId;
  name: string;
  corner: 'red' | 'blue';
  stance: string;
  shirt_hex: string;
  glove_hex: string;
  glove_override: boolean;
  bbox_front: number[];
  bbox_back: number[];
}

export interface FighterStats {
  fighter_id: FighterId;
  name: string;
  corner: 'red' | 'blue';
  thrown: number;
  landed: number;
  blocked?: number;
  missed: number;
  accuracy: number;
  head_thrown: number;
  head_landed: number;
  head_blocked?: number;
  body_thrown: number;
  body_landed: number;
  body_blocked?: number;
  types: Record<PunchType, { thrown: number; landed: number; blocked?: number }>;
  placement_points: { x: number; y: number; zone_name: string; punch_type: string; timestamp: number }[];
  zone_counts: Record<string, number>;
  center_control_pct: number;
  avg_velocity: number;
  verified_count: number;
}

export interface RoundStat {
  round: number;
  start_s: number;
  end_s: number;
  a_thrown: number;
  a_landed: number;
  a_blocked?: number;
  a_accuracy: number;
  b_thrown: number;
  b_landed: number;
  b_blocked?: number;
  b_accuracy: number;
  winner: 'A' | 'B' | 'EVEN';
}

export interface ExchangeItem {
  id: string;
  index: number;
  start: number;
  end: number;
  shots: number;
  initiator: FighterId;
  first_landed_by: FighterId | null;
  counter_by: FighterId | null;
  a_landed: number;
  b_landed: number;
  winner: 'A' | 'B' | 'EVEN';
}

export interface RingPosition {
  t: number;
  a: [number, number];
  b: [number, number];
  distance_m: number;
  state: RangeState;
}

export interface ClinchWindow {
  start: number;
  end: number;
  duration: number;
}

export interface AnalysisSummary {
  fighters: Record<FighterId, FighterStats>;
  rounds: RoundStat[];
  output_bins: { t: number; label: string; a_thrown: number; a_landed: number; b_thrown: number; b_landed: number; momentum: number }[];
  exchanges: ExchangeItem[];
  total_events: number;
  total_clinch_s: number;
  clinch_pct: number;
  verified_count: number;
  human_qa_pct: number;
  estimated_accuracy: number;
  swaps_prevented: number;
  occlusion_recoveries: number;
  rest_breaks_count?: number;
  total_rest_s?: number;
}

export interface SessionResults {
  session_id: string;
  classifier_model?: string | null;
  rescore_utc?: string;
  mode: string;
  multi_round_mode?: boolean;
  backend_engine?: string;
  title: string;
  fps: number;
  inference_stride?: number;
  batch_size?: number;
  duration_s: number;
  rounds_count: number;
  round_duration_s: number;
  round_windows?: number[][];
  rest_windows?: { start: number; end: number; duration: number; reason?: string }[];
  round_pairs?: RoundPairMeta[];
  sync: SyncData;
  manual_offset_ms: number;
  calibration: {
    front_corners: number[][];
    back_corners: number[][];
    H_front: number[][];
    H_back: number[][];
  };
  fighters_meta: Record<FighterId, FighterMeta>;
  clinch_windows: ClinchWindow[];
  ring_positions: RingPosition[];
  events: PunchEvent[];
  summary: AnalysisSummary;
  pipeline_flags: Record<string, boolean>;
  notice?: string;
}

export interface OverlayToggles {
  skeleton: boolean;
  hitboxes: boolean;
  gloveTrails: boolean;
  reidBoxes: boolean;
  physicsHud: boolean;
}
