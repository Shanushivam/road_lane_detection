# Road Lane Detection

An OpenCV project that detects left and right road-lane boundaries in still images and video. The detector combines colour thresholding, Canny edge detection, a trapezoidal road region, and Hough line segments to produce a lane overlay.

## Features

- Runs on either images or video files
- Detects common white and yellow lane markings
- Keeps the processing pipeline configurable in one place
- Draws the fitted left and right lane lines directly on the input

## Requirements

- Python 3.9 or newer
- OpenCV
- NumPy

Install the dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Process an image:

```bash
python3 lane_detector.py input.jpg output.jpg --mode image
```

Process a video:

```bash
python3 lane_detector.py drive.mp4 annotated_drive.mp4 --mode video
```

Use automatic input detection when the file extension is clear:

```bash
python3 lane_detector.py input.mp4 output.mp4
```

Run `python3 lane_detector.py --help` for the complete command-line reference.

## Pipeline

1. Convert the frame to HLS colour space and isolate white and yellow markings.
2. Smooth the masked frame and find edges with the Canny detector.
3. Limit edge detection to a trapezoid covering the road ahead.
4. Find candidate segments with the probabilistic Hough transform.
5. Fit separate left and right lane lines and overlay them on the original frame.

## Project layout

```text
lane_detector.py             Command-line application and detection pipeline
tests/test_lane_detector.py  Synthetic-frame test
requirements.txt             Runtime dependencies
```

## Notes

This is a classical computer-vision approach, designed for clearly marked roads and a forward-facing camera. It may need tuning for nighttime footage, sharp curves, glare, worn markings, or different camera positions.
