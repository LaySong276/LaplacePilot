"""Vision recognition engine: template/hash matching, narrow-pool card/NP/stage recognition, and debug overlays."""

from backend.core.vision.matcher import (
    DetectionBox,
    compute_dhash,
    crop_roi,
    encode_jpeg,
    hamming_distance,
    load_image,
    match_template,
    match_template_all,
    render_overlay,
)
from backend.core.vision.recognizer import (
    BattleStage,
    BattleVision,
    CommandCardInfo,
    FrameAnalysis,
)

__all__ = [
    "BattleStage",
    "BattleVision",
    "CommandCardInfo",
    "DetectionBox",
    "FrameAnalysis",
    "compute_dhash",
    "crop_roi",
    "encode_jpeg",
    "hamming_distance",
    "load_image",
    "match_template",
    "match_template_all",
    "render_overlay",
]
