"""Pydantic request/response schemas for the RingVision Pro API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class CreateSessionRequest(BaseModel):
    title: str = "New Sparring Analysis"
    use_demo: bool = False


class IngestLocalRequest(BaseModel):
    front_path: str
    back_path: str
    title: Optional[str] = None


class RoundPairInput(BaseModel):
    round_id: str = Field(..., pattern="^R[1-9][0-9]?$")
    front_path: str
    back_path: str
    front_cuts: List[List[float]] = Field(default_factory=list)
    back_cuts: List[List[float]] = Field(default_factory=list)
    manual_offset_ms: float = Field(default=0.0, ge=-25000.0, le=25000.0)
    calibration: Optional[Dict[str, object]] = None


class IngestRoundsRequest(BaseModel):
    rounds: List[RoundPairInput] = Field(..., min_length=1, max_length=12)
    title: Optional[str] = None


class SyncOffsetRequest(BaseModel):
    manual_offset_ms: float = Field(..., ge=-25000.0, le=25000.0)


class CutRangesRequest(BaseModel):
    front_cuts: List[List[float]] = Field(default_factory=list)
    back_cuts: List[List[float]] = Field(default_factory=list)


class CalibrationRequest(BaseModel):
    front_corners: List[List[float]] = Field(..., min_length=4, max_length=4)
    back_corners: List[List[float]] = Field(..., min_length=4, max_length=4)


class FighterIdentifyInput(BaseModel):
    name: str
    bbox_front: List[float] = Field(..., min_length=4, max_length=4)
    bbox_back: List[float] = Field(..., min_length=4, max_length=4)
    glove_override_hex: Optional[str] = None
    stance: str = "orthodox"


class IdentifyRequest(BaseModel):
    fighter_a: FighterIdentifyInput
    fighter_b: FighterIdentifyInput


class AnalyzeRequest(BaseModel):
    enable_clahe: bool = True
    enable_optical_flow: bool = True
    enable_audio_fusion: bool = True
    enable_clinch_gate: bool = True
    velocity_threshold: float = 3.1
    nms_cooldown_ms: float = 200.0
    inference_stride: int = Field(default=2, ge=1, le=6)
    batch_size: int = Field(default=4, ge=1, le=32)
    chunk_frames: int = Field(default=400, ge=100, le=3000)
    half_precision: bool = True
    yolo_imgsz: int = Field(default=1280, ge=320, le=1920)
    max_duration_seconds: float = Field(default=1800.0, ge=10.0, le=7200.0)
    ignore_initial_seconds: float = Field(default=8.0, ge=0.0, le=120.0)
    enable_rest_filter: bool = True
    auto_detect_rest: bool = True
    round_windows: List[List[float]] = Field(default_factory=list)
    front_cuts: List[List[float]] = Field(default_factory=list)
    back_cuts: List[List[float]] = Field(default_factory=list)
    enable_selective_recovery: bool = True
    recovery_backend: str = Field(default="crop_yolo_temporal", pattern="^(crop_yolo_temporal|videopose3d|motionbert_lite)$")


class AnalyzeRoundsRequest(BaseModel):
    enable_clahe: bool = True
    enable_optical_flow: bool = True
    enable_audio_fusion: bool = True
    enable_clinch_gate: bool = True
    velocity_threshold: float = 3.1
    nms_cooldown_ms: float = 450.0
    inference_stride: int = Field(default=2, ge=1, le=6)
    batch_size: int = Field(default=4, ge=1, le=32)
    chunk_frames: int = Field(default=400, ge=100, le=3000)
    half_precision: bool = True
    yolo_imgsz: int = Field(default=1280, ge=320, le=1920)
    ignore_initial_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    enable_selective_recovery: bool = True
    recovery_backend: str = Field(default="crop_yolo_temporal", pattern="^(crop_yolo_temporal|videopose3d|motionbert_lite)$")


class AddEventRequest(BaseModel):
    fighter_id: str = Field(..., pattern="^[AB]$")
    timestamp: float = Field(..., ge=0.0)
    punch_type: str = "jab"
    target_zone: str = "head"
    landed: bool = True
    blocked: bool = False
    outcome: Optional[str] = Field(default=None, pattern="^(landed|blocked|missed)$")
    hand: str = "left"
    notes: str = ""


class UpdateEventRequest(BaseModel):
    fighter_id: Optional[str] = Field(default=None, pattern="^[AB]$")
    punch_type: Optional[str] = None
    target_zone: Optional[str] = None
    landed: Optional[bool] = None
    blocked: Optional[bool] = None
    outcome: Optional[str] = Field(default=None, pattern="^(landed|blocked|missed)$")
    verified: Optional[bool] = None
    deleted: Optional[bool] = None
    notes: Optional[str] = None


class SessionMetaResponse(BaseModel):
    session_id: str
    title: str
    status: str
    progress: int
    stage: str
    mode: str
    has_front_video: bool
    has_back_video: bool
    extra: Dict[str, object] = {}
