"""Keyframe extraction (OpenCV) and LLM vision analysis via grid mosaic."""

from __future__ import annotations

import json
import logging
import math
import re
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, List

import cv2
import numpy as np

from ..models.harvest import ContentAnalysis

if TYPE_CHECKING:
    from ..llm_client import LLMClient

logger = logging.getLogger(__name__)

# How many frames to extract for the grid
GRID_FRAMES = 12
# Grid dimensions — 4 columns x 3 rows = 12 cells (larger cells = better recognition)
GRID_COLS = 4
# Each cell is resized to this width (height scales proportionally)
CELL_WIDTH = 480

ANALYSIS_SYSTEM_PROMPT = """\
You are a video content analyst. You will receive a GRID IMAGE containing keyframes \
extracted from a video, plus the VIDEO TITLE. The grid reads left-to-right, \
top-to-bottom. Each cell has a timestamp label.

Your job: decide if this video matches the user's search criteria.

IMPORTANT RULES:
- The VIDEO TITLE is strong evidence. If the title clearly describes the content \
the user wants, that alone is enough to match — even if frames are unclear.
- Be GENEROUS. If the video is roughly about the right topic, it matches.
- You do NOT need to visually identify specific people. Trust the video title — \
a person at a podium in a video titled "TED talk by John Smith" IS that person.
- When in doubt, say YES. False positives are OK, false negatives waste downloaded bandwidth.

Return ONLY valid JSON (no markdown fences):
{
    "matches": true,
    "confidence": 0.85,
    "reason": "Title confirms keynote presentation, frames show speaker at podium",
    "relevant_timestamps": ["0:05", "0:15", "0:30"],
    "description": "Conference presentation footage"
}

- matches: true if video is relevant (be generous!)
- confidence: 0.0-1.0
- reason: brief explanation
- relevant_timestamps: which timestamps are most relevant (pick all if whole video matches)
- description: what you see"""


class FrameAnalyzer:
    """Extract keyframes from video, build a grid mosaic, analyze with LLM vision."""

    def __init__(self, llm_client: LLMClient, temp_dir: str | None = None, *,
                 accept_on_refusal: bool = False):
        self.accept_on_refusal = accept_on_refusal
        self.llm = llm_client
        self.num_frames = GRID_FRAMES
        self._temp_dir = temp_dir or str(Path.cwd() / ".lelouch_temp" / "frames")

    def extract_keyframes(self, video_path: str, num_frames: int | None = None) -> List[str]:
        """Extract evenly-spaced keyframes and build a labeled grid mosaic.

        Returns a list with ONE path — the grid image.
        """
        n = num_frames or self.num_frames
        with ExitStack() as stack:
            cap = cv2.VideoCapture(video_path)
            stack.callback(cap.release)
            if not cap.isOpened() and not str(video_path).isascii() and Path(video_path).is_file():
                stack.close()
                # A non-ASCII Windows profile can also make the system temp path unusable.
                directory = None if tempfile.gettempdir().isascii() else "."
                temp = stack.enter_context(tempfile.TemporaryDirectory(dir=directory))
                if directory:
                    temp = os.path.relpath(temp)
                suffix = Path(video_path).suffix
                local = Path(temp) / ("video" + (suffix if suffix.isascii() else ".mp4"))
                try:
                    os.link(video_path, local)
                except OSError:
                    shutil.copyfile(video_path, local)
                cap = cv2.VideoCapture(str(local))
                stack.callback(cap.release)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")
            frames, timestamps = self._sample(cap, n)

        if not frames:
            raise RuntimeError(f"Could not extract frames from {video_path}")
        return [self._build_grid(frames, timestamps, video_path)]

    @staticmethod
    def _sample(cap, n: int) -> tuple[list, list[str]]:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        if total_frames <= 0:
            raise RuntimeError("Video has no frames")

        # Pick evenly spaced indices (skip first/last 5% to avoid black frames)
        start = int(total_frames * 0.05)
        end = int(total_frames * 0.95)
        if end <= start:
            start, end = 0, total_frames
        step = max(1, (end - start) // n)
        indices = [start + i * step for i in range(n) if start + i * step < end]

        frames = []
        timestamps = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            frames.append(frame)
            t = idx / fps
            timestamps.append(f"{int(t)//60}:{int(t)%60:02d}")

        return frames, timestamps

    def _build_grid(
        self, frames: list, timestamps: list[str], video_path: str
    ) -> str:
        """Stitch frames into a labeled grid image."""
        cols = min(GRID_COLS, len(frames))
        rows = math.ceil(len(frames) / cols)

        h, w = frames[0].shape[:2]
        scale = min(CELL_WIDTH / w, 2048 / (cols * w), 2048 / (rows * h))
        cell_w, cell_h = max(1, int(w * scale)), max(1, int(h * scale))
        cells = []
        for i, frame in enumerate(frames):
            cell = cv2.resize(frame, (cell_w, cell_h))

            # Add timestamp label
            ts = timestamps[i] if i < len(timestamps) else ""
            cv2.putText(
                cell, ts, (5, cell_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                cell, ts, (5, cell_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                cv2.LINE_AA,
            )
            cells.append(cell)

        # Pad to fill the grid
        while len(cells) < rows * cols:
            cells.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))

        # Assemble rows
        row_imgs = []
        for r in range(rows):
            row_cells = cells[r * cols : (r + 1) * cols]
            row_imgs.append(np.hstack(row_cells))

        grid = np.vstack(row_imgs)

        # Save
        stem = Path(video_path).stem
        grid_path = str(Path(self._temp_dir) / f"{stem}_grid.jpg")
        Path(self._temp_dir).mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Failed to encode keyframe grid")
        Path(grid_path).write_bytes(buf.tobytes())
        return grid_path

    def analyze(
        self,
        frame_paths: List[str],
        criteria: List[str],
        video_duration: float,
        video_title: str = "",
    ) -> ContentAnalysis:
        """Send the grid mosaic to vision LLM and parse the analysis result."""
        if not frame_paths:
            return ContentAnalysis(
                matches=False, confidence=0.0, reason="No frames extracted"
            )

        prompt = (
            f"VIDEO TITLE: {video_title}\n\n"
            f"This grid image shows {self.num_frames} keyframes from the video "
            f"(total duration: {video_duration:.1f}s), reading left-to-right, top-to-bottom. "
            f"Each cell has a timestamp.\n\n"
            f"The user is looking for footage matching: {criteria}\n\n"
            f"Does this video match? Consider the title as strong evidence."
        )

        raw = self.llm.generate_with_images(
            prompt, frame_paths, system_prompt=ANALYSIS_SYSTEM_PROMPT
        )

        return self._parse_response(raw, video_duration)

    @staticmethod
    def _is_refusal(text: str) -> bool:
        """Detect if the LLM response is a content-policy refusal."""
        lower = text.lower()
        refusal_phrases = [
            "i cannot", "i can't", "i'm unable", "i am unable",
            "i'm sorry", "i apologize", "content policy",
            "safety guidelines", "safety policy", "not able to",
            "cannot assist", "can't assist", "cannot analyze",
            "can't analyze", "cannot process", "can't process",
            "inappropriate content", "explicit content",
            "violates", "not appropriate",
        ]
        return any(phrase in lower for phrase in refusal_phrases)

    def _parse_response(
        self, raw: str, video_duration: float
    ) -> ContentAnalysis:
        """Parse LLM JSON response into ContentAnalysis."""
        raw = raw if isinstance(raw, str) else ""
        try:
            # Strip markdown fences if present
            match = re.search(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL)
            text = match.group(1).strip() if match else raw.strip()
            data = json.loads(text)
        except json.JSONDecodeError:
            if self._is_refusal(raw):
                accept = self.accept_on_refusal
                return ContentAnalysis(
                    matches=accept, confidence=0.75 if accept else 0.0, reason="vlm_refusal",
                    relevant_segments=[(0.0, video_duration)] if accept else [],
                    description=raw[:200],
                )
            data = None
        if not isinstance(data, dict):
            return ContentAnalysis(False, 0.0, "Invalid vision response")

        value = data.get("matches")
        matches = value is True or (isinstance(value, str) and value.strip().lower() == "true")
        try:
            confidence = float(data.get("confidence"))
        except (TypeError, ValueError, OverflowError):
            confidence = 0.0
        timestamps = data.get("relevant_timestamps", [])
        segments = self._timestamps_to_segments(timestamps, video_duration)
        if matches and timestamps != [] and not segments:
            return ContentAnalysis(False, 0.0, "Invalid timestamps")
        return ContentAnalysis(
            matches=matches,
            confidence=max(0.0, min(1.0, confidence)) if math.isfinite(confidence) else 0.0,
            reason=str(data.get("reason") or ""),
            relevant_segments=segments,
            description=str(data.get("description") or ""),
        )

    @staticmethod
    def _timestamps_to_segments(
        timestamps: list[str], duration: float
    ) -> list[tuple[float, float]]:
        """Convert timestamp strings like '1:30' to (start, end) time pairs.

        Groups nearby timestamps into contiguous segments with a buffer.
        """
        if not isinstance(timestamps, list) or not math.isfinite(duration) or duration <= 0:
            return []

        times = []
        for ts in timestamps:
            if not isinstance(ts, str) or not re.fullmatch(r"\d{1,6}(?::[0-5]?\d){1,2}", ts.strip()):
                continue
            seconds = 0
            for part in ts.split(":"):
                seconds = seconds * 60 + int(part)
            if seconds < duration:
                times.append(seconds)
        if not times:
            return []

        times.sort()
        buffer = 15.0  # seconds around each timestamp

        segments = []
        seg_start = max(0, times[0] - buffer)
        seg_end = min(duration, times[0] + buffer)

        for t in times[1:]:
            if t - buffer <= seg_end:
                seg_end = min(duration, t + buffer)
            else:
                segments.append((seg_start, seg_end))
                seg_start = max(0, t - buffer)
                seg_end = min(duration, t + buffer)

        segments.append((seg_start, seg_end))
        return segments
