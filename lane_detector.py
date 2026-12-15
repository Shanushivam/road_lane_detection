"""Detect and draw road lane boundaries in images or video frames."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable parameters for the lane-detection pipeline."""

    canny_low: int = 50
    canny_high: int = 150
    hough_threshold: int = 25
    min_line_length: int = 25
    max_line_gap: int = 40
    roi_top_y: float = 0.60
    roi_top_half_width: float = 0.08
    roi_bottom_half_width: float = 0.45


class LaneDetector:
    """Find lane lines using colour filtering, edges, and line fitting."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """Return a BGR frame with detected lane lines overlaid."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        edges = self._road_edges(frame)
        segments = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180, threshold=self.config.hough_threshold,
            minLineLength=self.config.min_line_length, maxLineGap=self.config.max_line_gap,
        )
        overlay = np.zeros_like(frame)
        for line in self._lane_lines(segments, frame.shape):
            cv2.line(overlay, line[0], line[1], (0, 255, 0), 10, cv2.LINE_AA)
        return cv2.addWeighted(frame, 1.0, overlay, 0.8, 0)

    def _road_edges(self, frame: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0, 190, 0), (180, 255, 255))
        yellow = cv2.inRange(hls, (15, 30, 115), (45, 204, 255))
        lane_colours = cv2.bitwise_or(white, yellow)
        blurred = cv2.GaussianBlur(lane_colours, (5, 5), 0)
        edges = cv2.Canny(blurred, self.config.canny_low, self.config.canny_high)

        height, width = edges.shape
        top_y = int(height * self.config.roi_top_y)
        centre_x = width // 2
        polygon = np.array([[
            (int(width * (0.5 - self.config.roi_bottom_half_width)), height),
            (centre_x - int(width * self.config.roi_top_half_width), top_y),
            (centre_x + int(width * self.config.roi_top_half_width), top_y),
            (int(width * (0.5 + self.config.roi_bottom_half_width)), height),
        ]], dtype=np.int32)
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(edges, mask)

    def _lane_lines(
        self, segments: np.ndarray | None, shape: tuple[int, ...]
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        if segments is None:
            return []

        height, width = shape[:2]
        centre_x = width / 2
        left_points: list[tuple[int, int]] = []
        right_points: list[tuple[int, int]] = []
        for x1, y1, x2, y2 in segments.reshape(-1, 4):
            dx = x2 - x1
            if dx == 0:
                continue
            slope = (y2 - y1) / dx
            midpoint = (x1 + x2) / 2
            if not 0.45 < abs(slope) < 2.5:
                continue
            if slope < 0 and midpoint < centre_x:
                left_points.extend(((x1, y1), (x2, y2)))
            elif slope > 0 and midpoint >= centre_x:
                right_points.extend(((x1, y1), (x2, y2)))

        top_y = int(height * self.config.roi_top_y)
        bottom_y = height - 1
        lines = []
        for points in (left_points, right_points):
            fitted = self._fit_line(points, top_y, bottom_y, width)
            if fitted is not None:
                lines.append(fitted)
        return lines

    @staticmethod
    def _fit_line(
        points: Iterable[tuple[int, int]], top_y: int, bottom_y: int, width: int
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        values = list(points)
        if len(values) < 2:
            return None
        xs, ys = zip(*values)
        slope, intercept = np.polyfit(xs, ys, 1)
        if abs(slope) < 1e-6:
            return None
        top_x = int(np.clip((top_y - intercept) / slope, 0, width - 1))
        bottom_x = int(np.clip((bottom_y - intercept) / slope, 0, width - 1))
        return (bottom_x, bottom_y), (top_x, top_y)


def process_image(detector: LaneDetector, source: Path, destination: Path) -> None:
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"Could not read image: {source}")
    if not cv2.imwrite(str(destination), detector.annotate(frame)):
        raise ValueError(f"Could not write image: {destination}")


def process_video(detector: LaneDetector, source: Path, destination: Path) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Could not create video: {destination}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(detector.annotate(frame))
    finally:
        capture.release()
        writer.release()


def infer_mode(source: Path) -> str:
    if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}:
        return "image"
    return "video"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect road lanes in an image or video.")
    parser.add_argument("input", type=Path, help="Input image or video file")
    parser.add_argument("output", type=Path, help="Destination image or video file")
    parser.add_argument("--mode", choices=("auto", "image", "video"), default="auto")
    args = parser.parse_args()

    mode = infer_mode(args.input) if args.mode == "auto" else args.mode
    detector = LaneDetector()
    if mode == "image":
        process_image(detector, args.input, args.output)
    else:
        process_video(detector, args.input, args.output)


if __name__ == "__main__":
    main()
