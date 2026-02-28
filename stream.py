#!/usr/bin/env python3
"""
cam-stream – See3CAM_CU27 live filter viewer for Kria KV260

Usage:
  python3 stream.py [OPTIONS]

Options:
  -d, --device     V4L2 device (default: /dev/video0)
  -W, --width      Capture width  (default: 1280)
  -H, --height     Capture height (default: 720)
  -r, --fps        Frame rate     (default: 30)
  -f, --filter     Filter name    (default: none)  use --list to see all
  -o, --output     Display backend: fb | kms       (default: fb)
  --list           List available filters and exit
  --overlay        Show filter name and FPS overlay on frame
  --no-overlay     Disable overlay (default when --overlay not given)

Interactive controls (press key on keyboard if a window is open, or
send SIGUSR1/SIGUSR2 to cycle filters):
  Ctrl+C  → quit
"""

import argparse
import glob
import os
import signal
import sys
import time
import threading

# Reduce CPU oversubscription on embedded targets.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import filters as flt
import display as disp
from pipeline import CapturePipeline


def _ensure_display():
    """
    If $DISPLAY is not set, probe common X11 sockets and set it automatically.
    Also set $XAUTHORITY to the GDM/user session authority file if needed.
    """
    if os.environ.get("DISPLAY"):
        return
    for d in (":1", ":0"):
        sock = f"/tmp/.X11-unix/X{d.lstrip(':')}"
        if os.path.exists(sock):
            os.environ["DISPLAY"] = d
            break
    if not os.environ.get("XAUTHORITY"):
        for path in (
            "/run/user/1000/gdm/Xauthority",
            os.path.expanduser("~/.Xauthority"),
        ):
            if os.path.exists(path):
                os.environ["XAUTHORITY"] = path
                break


_ensure_display()


def parse_args():
    p = argparse.ArgumentParser(
        description="Stream See3CAM_CU27 with live processing filters to monitor"
    )
    p.add_argument("-d", "--device",  default="/dev/video0")
    p.add_argument("-W", "--width",   type=int, default=1280)
    p.add_argument("-H", "--height",  type=int, default=720)
    p.add_argument("-r", "--fps",     type=int, default=30)
    p.add_argument("-f", "--filter",  default="none",
                   help="Filter to apply (use --list to see options)")
    p.add_argument("-o", "--output",  default="auto",
                   choices=["auto", "x11", "fb", "kms"],
                   help="Display backend: auto (default), x11=OpenCV window, "
                        "fb=framebuffer, kms=GStreamer kmssink")
    p.add_argument("--list",    action="store_true", help="List filters and exit")
    p.add_argument("--overlay", action="store_true", default=True,
                   help="Show filter name and FPS on frame (default: on)")
    p.add_argument("--no-overlay", dest="overlay", action="store_false")
    p.add_argument("--telemetry", action="store_true",
                   help="Log runtime telemetry periodically (fps/errors/rss/temp)")
    p.add_argument("--telemetry-interval", type=float, default=5.0,
                   help="Telemetry period in seconds (default: 5.0)")
    p.add_argument("--watchdog-timeout", type=float, default=8.0,
                   help="Stop stream if no frames arrive for this many seconds (default: 8.0)")
    p.add_argument("--max-temp-c", type=float, default=85.0,
                   help="Safety shutdown threshold for SoC temp in C (default: 85.0)")
    p.add_argument("--max-rss-mb", type=float, default=900.0,
                   help="Safety shutdown threshold for process RSS in MB (default: 900.0)")
    p.add_argument("--max-frame-errors", type=int, default=200,
                   help="Safety shutdown threshold for frame processing errors (default: 200)")
    p.add_argument("--unsafe-capture", action="store_true",
                   help="Disable capture clamping safety checks")
    p.add_argument("--no-safety-limits", dest="safety_limits", action="store_false", default=True,
                   help="Disable thermal/memory/error watchdog shutdown checks")
    return p.parse_args()


def _sanitize_capture_settings(width, height, fps, unsafe_capture=False):
    """
    Clamp capture settings to conservative limits unless explicitly disabled.
    """
    if unsafe_capture:
        return width, height, fps

    safe_w = min(max(160, int(width)), 1920)
    safe_h = min(max(120, int(height)), 1080)
    safe_fps = min(max(1, int(fps)), 60)
    if (safe_w, safe_h, safe_fps) != (width, height, fps):
        print(
            "[safety] Capture request adjusted "
            f"{width}x{height}@{fps} -> {safe_w}x{safe_h}@{safe_fps}",
            file=sys.stderr,
        )
    return safe_w, safe_h, safe_fps


def _validate_device(device):
    if not os.path.exists(device):
        print(f"[error] Device not found: {device}", file=sys.stderr)
        sys.exit(1)
    if not os.access(device, os.R_OK):
        print(f"[error] Device not readable: {device}", file=sys.stderr)
        sys.exit(1)


def draw_overlay(frame, filter_name, fps):
    import cv2
    text_filter = f"Filter: {filter_name}"
    text_fps    = f"FPS: {fps:.1f}"
    font        = cv2.FONT_HERSHEY_SIMPLEX
    scale       = 0.7
    thickness   = 2
    pad         = 8

    for text, y in [(text_filter, 30), (text_fps, 60)]:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.rectangle(frame,
                      (pad - 2, y - th - 2),
                      (pad + tw + 2, y + 2),
                      (0, 0, 0), -1)
        cv2.putText(frame, text, (pad, y), font, scale, (0, 255, 80), thickness,
                    cv2.LINE_AA)
    return frame


def _read_rss_mb():
    """Return current process RSS in MB, or None if unavailable."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return kb / 1024.0
    except Exception:
        return None
    return None


def _read_soc_temp_c():
    """Return max thermal zone temp in C, or None if unavailable."""
    max_c = None
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if not raw:
                continue
            val = float(raw)
            # Common kernel interfaces expose millidegrees C.
            celsius = val / 1000.0 if val > 1000 else val
            if max_c is None or celsius > max_c:
                max_c = celsius
        except Exception:
            continue
    return max_c


def main():
    args = parse_args()
    _validate_device(args.device)
    args.width, args.height, args.fps = _sanitize_capture_settings(
        args.width, args.height, args.fps, unsafe_capture=args.unsafe_capture
    )

    try:
        os.nice(5)
    except Exception:
        pass

    if args.list:
        print("\nAvailable filters:")
        for name, desc in flt.list_filters():
            print(f"  {name:<18} {desc}")
        print()
        return

    if args.filter not in flt.FILTER_REGISTRY:
        print(f"[error] Unknown filter '{args.filter}'. Use --list to see options.",
              file=sys.stderr)
        sys.exit(1)

    # ── State shared between threads ──────────────────────────────────────────
    state = {
        "filter":       args.filter,
        "filter_names": sorted(flt.FILTER_REGISTRY.keys()),
        "frame_count":  0,
        "fps":          0.0,
        "last_ts":      time.monotonic(),
        "frame_errors": 0,
        "total_frames": 0,
        "last_frame_ts": time.monotonic(),
        "quit":         False,
    }
    state_lock = threading.Lock()

    # ── Display backend ───────────────────────────────────────────────────────
    display = disp.create_display(args.width, args.height, args.fps, prefer=args.output)

    # ── Frame callback ────────────────────────────────────────────────────────
    def on_frame(bgr):
        try:
            with state_lock:
                current_filter = state["filter"]
                state["frame_count"] += 1
                state["total_frames"] += 1
                state["last_frame_ts"] = time.monotonic()
                now = time.monotonic()
                elapsed = now - state["last_ts"]
                if elapsed >= 1.0:
                    state["fps"] = state["frame_count"] / elapsed
                    state["frame_count"] = 0
                    state["last_ts"] = now
                fps = state["fps"]

            processed = flt.apply(current_filter, bgr)

            if args.overlay:
                processed = draw_overlay(processed, current_filter, fps)

            display.write(processed)
        except Exception as e:
            with state_lock:
                state["frame_errors"] += 1
                n = state["frame_errors"]
            if n <= 5 or (n % 100 == 0):
                print(f"[stream] Frame processing error #{n}: {e}", file=sys.stderr)

    # ── Signal handlers for filter cycling ───────────────────────────────────
    def _cycle_filter(direction):
        with state_lock:
            names = state["filter_names"]
            idx = names.index(state["filter"]) if state["filter"] in names else 0
            idx = (idx + direction) % len(names)
            state["filter"] = names[idx]
            print(f"[stream] Filter → {state['filter']}", file=sys.stderr)

    signal.signal(signal.SIGUSR1, lambda *_: _cycle_filter(+1))
    signal.signal(signal.SIGUSR2, lambda *_: _cycle_filter(-1))

    def _quit(*_):
        with state_lock:
            state["quit"] = True

    signal.signal(signal.SIGTERM, _quit)
    signal.signal(signal.SIGINT,  _quit)

    # ── Start pipeline ────────────────────────────────────────────────────────
    print(f"[stream] Device   : {args.device}", file=sys.stderr)
    print(f"[stream] Capture  : {args.width}x{args.height} @ {args.fps} fps", file=sys.stderr)
    print(f"[stream] Filter   : {args.filter}", file=sys.stderr)
    print(f"[stream] Display  : {args.output}", file=sys.stderr)
    print(f"[stream] PID      : {__import__('os').getpid()}", file=sys.stderr)
    print(f"[stream] Safety   : {'on' if args.safety_limits else 'off'}", file=sys.stderr)
    print(f"[stream] Cycle filter: kill -USR1 <PID>  (forward)  kill -USR2 <PID>  (back)",
          file=sys.stderr)
    print(f"[stream] Quit     : Ctrl+C or kill -TERM <PID>", file=sys.stderr)

    cap = CapturePipeline(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        on_frame=on_frame,
    )
    cap.start()

    def _telemetry_loop():
        interval = max(0.5, float(args.telemetry_interval))
        while True:
            with state_lock:
                if state["quit"]:
                    return
                current_filter = state["filter"]
                fps = state["fps"]
                frame_errors = state["frame_errors"]

            rss_mb = _read_rss_mb()
            temp_c = _read_soc_temp_c()

            rss_str = f"{rss_mb:.1f} MB" if rss_mb is not None else "n/a"
            temp_str = f"{temp_c:.1f} C" if temp_c is not None else "n/a"
            print(
                f"[telemetry] filter={current_filter} fps={fps:.1f} "
                f"errors={frame_errors} rss={rss_str} temp={temp_str}",
                file=sys.stderr,
            )
            time.sleep(interval)

    if args.telemetry:
        threading.Thread(target=_telemetry_loop, daemon=True).start()

    try:
        while not state["quit"] and cap.running:
            if args.safety_limits:
                with state_lock:
                    last_frame_ts = state["last_frame_ts"]
                    frame_errors = state["frame_errors"]

                stall_for = time.monotonic() - last_frame_ts
                if stall_for > max(1.0, args.watchdog_timeout):
                    print(
                        f"[safety] No frames for {stall_for:.1f}s; stopping stream.",
                        file=sys.stderr,
                    )
                    with state_lock:
                        state["quit"] = True
                    break

                if frame_errors >= max(1, args.max_frame_errors):
                    print(
                        f"[safety] Frame errors reached {frame_errors}; stopping stream.",
                        file=sys.stderr,
                    )
                    with state_lock:
                        state["quit"] = True
                    break

                rss_mb = _read_rss_mb()
                if rss_mb is not None and rss_mb >= args.max_rss_mb:
                    print(
                        f"[safety] RSS {rss_mb:.1f} MB >= {args.max_rss_mb:.1f} MB; stopping stream.",
                        file=sys.stderr,
                    )
                    with state_lock:
                        state["quit"] = True
                    break

                temp_c = _read_soc_temp_c()
                if temp_c is not None and temp_c >= args.max_temp_c:
                    print(
                        f"[safety] SoC temp {temp_c:.1f} C >= {args.max_temp_c:.1f} C; stopping stream.",
                        file=sys.stderr,
                    )
                    with state_lock:
                        state["quit"] = True
                    break
            time.sleep(0.25)
    finally:
        with state_lock:
            state["quit"] = True
        cap.stop()
        display.close()
        print("[stream] Stopped.", file=sys.stderr)


if __name__ == "__main__":
    main()
