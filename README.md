# cam-stream

Live camera filter viewer for **Kria KV260** + **See3CAM_CU27**.

`cam-stream` captures camera frames with GStreamer, applies OpenCV filters in Python, and renders output using one of these backends:
- `x11` (desktop window)
- `fb` (`/dev/fb0` framebuffer)
- `kms` (GStreamer `kmssink`)

## Requirements

- Python 3.10+
- GStreamer 1.20+ and plugins (`v4l2src`, `jpegdec`, `videoconvert`, sinks)
- PyGObject (`gi`) for GStreamer bindings
- `opencv-python-headless`
- `numpy`

Install Python packages:

```bash
pip3 install opencv-python-headless numpy
```

## Quick Start

```bash
cd ~/cam-stream

# List filters
python3 stream.py --list

# Run with defaults
python3 stream.py

# Run with a specific filter
python3 stream.py --filter edges

# Full example
python3 stream.py -d /dev/video0 -W 1280 -H 720 -r 30 --filter cartoon --output fb
```

## Kria Safety Precautions

`stream.py` now includes conservative safeguards intended to avoid overloading or hanging the Kria:
- Capture requests are clamped to safe limits (`<=1920x1080`, `<=60 fps`) unless `--unsafe-capture` is used.
- BLAS/OpenMP thread counts are constrained to reduce CPU oversubscription.
- Process niceness is lowered (best-effort) to reduce system impact.
- Runtime watchdog stops the stream if frames stall for too long.
- Safety shutdown checks stop the stream on high SoC temperature, high memory use, or repeated frame-processing errors.

Recommended on-device command:

```bash
python3 stream.py --telemetry --output fb
```

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `-d`, `--device` | `/dev/video0` | V4L2 camera device |
| `-W`, `--width` | `1280` | Capture width |
| `-H`, `--height` | `720` | Capture height |
| `-r`, `--fps` | `30` | Target frame rate |
| `-f`, `--filter` | `none` | Filter name |
| `-o`, `--output` | `auto` | Display backend: `auto`, `x11`, `fb`, `kms` |
| `--list` | — | Print filters and exit |
| `--overlay` | on | Show filter name + FPS overlay |
| `--no-overlay` | — | Disable overlay |
| `--telemetry` | off | Print periodic runtime telemetry |
| `--telemetry-interval` | `5.0` | Telemetry period (seconds) |
| `--watchdog-timeout` | `8.0` | Stop if no frames arrive for this many seconds |
| `--max-temp-c` | `85.0` | Safety shutdown threshold for SoC temperature |
| `--max-rss-mb` | `900.0` | Safety shutdown threshold for process RSS memory |
| `--max-frame-errors` | `200` | Safety shutdown threshold for processing errors |
| `--unsafe-capture` | off | Disable capture clamping safeguards |
| `--no-safety-limits` | off | Disable thermal/memory/error watchdog checks |

## Available Filters

```text
blur               Gaussian blur
brighten           Increase brightness and contrast
cartoon            Cartoon / cel-shading effect
clahe              CLAHE adaptive contrast enhancement
cool               Cool color temperature
darken             Decrease brightness
edges              Canny edge detection (white on black)
edges_color        Canny edges overlaid on color frame
emboss             Emboss / relief effect
equalize           Histogram equalization (per channel)
grayscale          Convert to grayscale
invert             Invert colors
laplacian          Laplacian edge sharpening
median             Median blur (noise reduction)
none               No filter - raw camera output
pixelate           Pixelate / mosaic effect
saturate           Boost color saturation
sepia              Warm sepia tone
sharpen            Unsharp mask sharpening
threshold          Binary threshold (black & white)
warm               Warm color temperature
```

## Runtime Controls

Get process PID, then send signals to switch filters without restarting:

```bash
pgrep -f stream.py

# Next filter
kill -USR1 <PID>

# Previous filter
kill -USR2 <PID>

# Stop
kill -TERM <PID>
```

`Ctrl+C` also stops the stream.

## Display Backends

- `auto` (default): tries `x11` if available, then `fb`, then `kms`
- `x11`: OpenCV/GStreamer window on active X11 desktop
- `fb`: direct framebuffer output to `/dev/fb0`
- `kms`: GStreamer `appsrc -> kmssink` path

## Project Files

- `stream.py`: main entrypoint, argument parsing, control loop, telemetry
- `pipeline.py`: GStreamer capture pipeline and format fallback (MJPG -> UYVY)
- `filters.py`: filter registry and image effects
- `display.py`: output backends and backend selection
