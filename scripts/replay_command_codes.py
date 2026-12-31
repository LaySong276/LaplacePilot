"""Offline JP 16:9 detail-page probe. Run python -m scripts.replay_command_codes FILE ...

Pass local PNGs in capture order. Popup images alone cannot establish which
slot was tapped. Never treat a missing badge candidate as a confirmed empty.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend.core.vision.ocr import LocalOcrEngine


@dataclass(frozen=True)
class CardEvidence:
    number: int
    color: str
    center: tuple[int, int]  # expected badge center in source pixels
    badge_candidate: bool


def locate_cards(frame: np.ndarray) -> list[CardEvidence]:
    """Find the repeated portrait strip at arbitrary scroll heights, not battle cards."""
    height, width = frame.shape[:2]
    if width * 9 != height * 16 or height < 720:
        return []
    image = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # JP detail panel geometry at 1080p. The center of each portrait excludes
    # colored frames, badges and the enhancement text below the card.
    centers = [round(1297.25 + offset * 206.25) for offset in range(-2, 3)]
    strips = np.stack([gray[:, x - 40 : x + 40] for x in centers]).astype(np.float32)
    textured = strips.std(axis=2).mean(axis=0) > 24
    blurred = np.stack([cv2.GaussianBlur(strip, (5, 5), 1) for strip in strips])
    repeated = blurred.std(axis=0).mean(axis=1) < 12
    scores = np.convolve(textured & repeated, np.ones(88), mode="valid")
    candidates = np.flatnonzero(scores >= 75)
    if not candidates.size or np.ptp(candidates) > 50:
        return []
    y = int(scores.argmax()) + 15
    if y < 27 or y + 180 > gray.shape[0]:
        return []

    cards = []
    scale = height / 1080
    for number, x in enumerate(centers, start=1):
        banner = image[y + 96 : y + 177, x - 96 : x + 96]
        hue, sat, val = cv2.split(cv2.cvtColor(banner, cv2.COLOR_BGR2HSV))
        vivid = (sat > 130) & (val > 95)
        masks = [(hue < 10) | (hue > 165), (hue > 35) & (hue < 90), (hue > 90) & (hue < 135)]
        counts = [np.count_nonzero(vivid & mask) for mask in masks]
        second, best = sorted(counts)[-2:]
        if best < 1800 or best < second * 1.5:
            return []
        color = "BQA"[int(np.argmax(counts))]
        # A round badge protrudes above the card into the plain panel background.
        # Texture here suggests a popup worth inspecting, never a specific code ID.
        bx = x + 66
        cap = gray[y - 20 : y - 7, bx - 12 : bx + 12]
        center = (round(bx * scale), round(y * scale))
        cards.append(CardEvidence(number, color, center, bool(cap.std() > 18)))
    return cards


def popup_title(frame: np.ndarray) -> tuple[str, float] | None:
    """Require both a high-confidence title and the COMMAND CODE subtitle."""
    height, width = frame.shape[:2]
    if width * 9 != height * 16 or height < 720:
        return None
    header = frame[: round(height * 150 / 1080), round(width * 750 / 1920) :]
    boxes = LocalOcrEngine.read_boxes(header, server="JP")
    if not any(
        text.upper().replace(" ", "") == "COMMANDCODE" and score >= 0.9 and rect[1] > height * 0.06
        for text, rect, score in boxes
    ):
        return None
    titles = [
        (text, score)
        for text, rect, score in boxes
        if rect[1] < height * 0.04 and rect[3] > height * 0.05 and score >= 0.9
    ]
    return titles[0] if len(titles) == 1 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.images:
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            parser.error(f"Invalid image: {path.name}")
        print(path.name, locate_cards(frame) or popup_title(frame) or "unavailable")


if __name__ == "__main__":
    main()
