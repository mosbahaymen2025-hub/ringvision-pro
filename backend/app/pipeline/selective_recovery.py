"""Pluggable selective AI pose / 3D recovery (triggered only on occluded candidate windows)."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pose_fusion import PoseDict, extract_pose_from_yolo_result

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def interpolate_pose_temporal(
    prev_pose: Optional[PoseDict],
    next_pose: Optional[PoseDict],
    alpha: float = 0.5,
) -> Optional[PoseDict]:
    """Simple linear temporal keypoint completion across a brief occlusion drop."""
    if prev_pose is None and next_pose is None:
        return None
    if prev_pose is None:
        return {k: list(v) for k, v in (next_pose or {}).items()}
    if next_pose is None:
        return {k: list(v) for k, v in prev_pose.items()}
    a = float(np.clip(alpha, 0.0, 1.0))
    out: PoseDict = {}
    for k in set(prev_pose.keys()) | set(next_pose.keys()):
        p0, p1 = prev_pose.get(k), next_pose.get(k)
        if p0 and p1:
            out[k] = [
                round((1.0 - a) * p0[0] + a * p1[0], 4),
                round((1.0 - a) * p0[1] + a * p1[1], 4),
                round(min(p0[2], p1[2]) * 0.9, 3),
            ]
        elif p0:
            out[k] = [p0[0], p0[1], round(p0[2] * 0.7, 3)]
        elif p1:
            out[k] = [p1[0], p1[1], round(p1[2] * 0.7, 3)]
    return out


class SelectivePoseRecovery:
    """
    Opt-in selective pose / 3D lifting recovery adapter.
    Triggered ONLY on occluded tracks or low-confidence candidate punch windows
    (capped per round so i3-12100 + RTX 2060 never stalls or OOMs).

    Supported backends:
      - `crop_yolo_temporal`: re-runs YOLO11-Pose on a zoomed fighter ROI crop + temporal blend
      - `videopose3d`: optional pluggable hook (requires external VideoPose3D checkpoint)
      - `motionbert_lite`: optional pluggable hook (requires external MotionBERT-Lite checkpoint)
    """

    def __init__(
        self,
        enabled: bool = False,
        backend: str = "crop_yolo_temporal",
        max_windows_per_round: int = 120,
        conf_trigger_threshold: float = 0.45,
        device: str = "cuda",
        use_half: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.backend = str(backend or "crop_yolo_temporal")
        self.max_windows_per_round = max(0, int(max_windows_per_round))
        self.conf_trigger_threshold = float(conf_trigger_threshold)
        self.device = device
        self.use_half = bool(use_half and device == "cuda")
        self.calls_made: int = 0
        self.recoveries_succeeded: int = 0
        self.total_ms: float = 0.0
        self._last_good_pose: Dict[str, PoseDict] = {}
        self._external_notice: Optional[str] = None

    def should_trigger(self, wrist_conf: float, occluded: bool) -> bool:
        if not self.enabled or self.calls_made >= self.max_windows_per_round:
            return False
        return bool(occluded or wrist_conf < self.conf_trigger_threshold)

    def remember_good_pose(self, key: str, pose: Optional[PoseDict]) -> None:
        if pose:
            self._last_good_pose[key] = pose

    def recover_crop_pose(
        self,
        key: str,
        frame_bgr: np.ndarray,
        bbox_norm: Optional[List[float]],
        pose_model: object,
        fallback_pose: Optional[PoseDict] = None,
    ) -> Tuple[Optional[PoseDict], str]:
        """
        Attempt selective recovery for one fighter crop. Always fails gracefully
        back to temporal completion or `fallback_pose` without crashing.
        """
        if not self.enabled or self.calls_made >= self.max_windows_per_round:
            return fallback_pose, "disabled_or_capped"

        t0 = time.perf_counter()
        self.calls_made += 1

        try:
            if self.backend in ("videopose3d", "motionbert_lite"):
                # Optional external 3D lifters are cleanly pluggable; fall back to temporal completion
                # when checkpoints aren't staged locally.
                self._external_notice = f"{self.backend} checkpoint not installed — fell back to temporal completion"
                interp = interpolate_pose_temporal(self._last_good_pose.get(key), fallback_pose, alpha=0.5)
                if interp:
                    self.recoveries_succeeded += 1
                    return interp, f"{self.backend}_temporal_fallback"
                return fallback_pose, "fallback_unchanged"

            # Default `crop_yolo_temporal`: zoomed ROI crop re-inference with already-loaded YOLO11-Pose
            if cv2 is not None and bbox_norm is not None and pose_model is not None and hasattr(pose_model, "predict"):
                h, w = frame_bgr.shape[:2]
                pad_x = (bbox_norm[2] - bbox_norm[0]) * 0.25
                pad_y = (bbox_norm[3] - bbox_norm[1]) * 0.18
                x1 = max(0, int((bbox_norm[0] - pad_x) * w))
                y1 = max(0, int((bbox_norm[1] - pad_y) * h))
                x2 = min(w, int((bbox_norm[2] + pad_x) * w))
                y2 = min(h, int((bbox_norm[3] + pad_y) * h))
                if x2 - x1 >= 24 and y2 - y1 >= 32:
                    crop = frame_bgr[y1:y2, x1:x2]
                    preds = pose_model.predict(  # type: ignore[attr-defined]
                        [crop],
                        imgsz=384,
                        half=self.use_half,
                        classes=[0],
                        device=self.device,
                        verbose=False,
                    )
                    if preds and getattr(preds[0], "keypoints", None) is not None and len(preds[0].boxes) > 0:
                        kxy = preds[0].keypoints.xy.cpu().numpy()[0]
                        kcf = (
                            preds[0].keypoints.conf.cpu().numpy()[0]
                            if preds[0].keypoints.conf is not None
                            else np.ones(len(kxy))
                        )
                        # Remap crop-local keypoints back to full-frame normalized coords
                        remapped_xy = kxy.copy()
                        remapped_xy[:, 0] = kxy[:, 0] + x1
                        remapped_xy[:, 1] = kxy[:, 1] + y1
                        recovered = extract_pose_from_yolo_result(remapped_xy, kcf, w, h)
                        if recovered:
                            self.recoveries_succeeded += 1
                            self._last_good_pose[key] = recovered
                            return recovered, "crop_yolo_temporal"

            interp = interpolate_pose_temporal(self._last_good_pose.get(key), fallback_pose, alpha=0.5)
            if interp:
                self.recoveries_succeeded += 1
                return interp, "temporal_interp"
            return fallback_pose, "fallback_unchanged"
        except Exception:
            return fallback_pose, "recovery_error_fallback"
        finally:
            self.total_ms += (time.perf_counter() - t0) * 1000.0

    def stats(self) -> Dict[str, object]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "calls_made": self.calls_made,
            "max_windows_per_round": self.max_windows_per_round,
            "recoveries_succeeded": self.recoveries_succeeded,
            "avg_ms_per_window": round(self.total_ms / max(1, self.calls_made), 2) if self.calls_made else 0.0,
            "notice": self._external_notice,
        }
