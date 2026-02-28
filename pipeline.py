"""
GStreamer capture pipeline.

Reads frames from the See3CAM_CU27 via v4l2src and delivers raw BGR numpy
arrays via a callback.

Format selection (tried in order):
  1. MJPG  – compressed, lower USB bandwidth
  2. UYVY  – uncompressed, works on all resolutions without a decoder
"""

import sys
import threading
import numpy as np


def _build_pipeline_str(device, width, height, fps):
    """
    Return a GStreamer pipeline string, preferring MJPG over UYVY.
    The output is rate-limited with videorate to avoid overwhelming CPU/memory
    on embedded targets when the camera negotiates very high native frame rates.
    """
    fps = max(1, int(fps))
    # Try MJPG first (lower USB bandwidth, higher achievable fps)
    mjpg = (
        f"v4l2src device={device} ! "
        f"image/jpeg,width={width},height={height} ! "
        f"jpegdec ! "
        f"videorate ! "
        f"video/x-raw,framerate={fps}/1 ! "
        f"videoconvert ! "
        f"video/x-raw,format=BGR ! "
        f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
    )
    # UYVY fallback (no decoder needed)
    uyvy = (
        f"v4l2src device={device} ! "
        f"video/x-raw,format=UYVY,width={width},height={height} ! "
        f"videorate ! "
        f"video/x-raw,framerate={fps}/1 ! "
        f"videoconvert ! "
        f"video/x-raw,format=BGR ! "
        f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
    )
    return mjpg, uyvy


class CapturePipeline:
    """
    GStreamer-based capture pipeline.

    Tries MJPG first, falls back to UYVY if negotiation fails.
    Decoded frames are delivered to `on_frame(bgr_ndarray)` in a background thread.
    """

    def __init__(self, device="/dev/video0", width=1280, height=720, fps=30,
                 on_frame=None):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self._Gst = Gst

        self._on_frame = on_frame or (lambda f: None)
        self._running = False
        self._thread = None

        mjpg_str, uyvy_str = _build_pipeline_str(device, width, height, fps)
        # Candidates tried in order at start() time; no probe needed
        self._pipeline_candidates = [(mjpg_str, "MJPG"), (uyvy_str, "UYVY")]
        # Create a placeholder pipeline (will be replaced in _try_start)
        self._pipeline = Gst.parse_launch(mjpg_str)
        self._appsink = self._pipeline.get_by_name("sink")
        self._appsink.connect("new-sample", self._on_new_sample)

        self._width = width
        self._height = height

    def _on_new_sample(self, sink):
        from gi.repository import Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR

        buf = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        w = structure.get_value("width")
        h = structure.get_value("height")

        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.ERROR

        try:
            frame = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((h, w, 3)).copy()
        finally:
            buf.unmap(mapinfo)

        try:
            self._on_frame(frame)
        except Exception as e:
            print(f"[pipeline] Frame callback error: {e}", file=sys.stderr)
            return Gst.FlowReturn.OK
        return Gst.FlowReturn.OK

    def start(self):
        for pipeline_str, label in self._pipeline_candidates:
            if self._try_start(pipeline_str, label):
                return
        print("[pipeline] All pipeline candidates failed", file=sys.stderr)
        self._running = False

    def _try_start(self, pipeline_str, label):
        """Attempt to start a specific pipeline. Returns True on success."""
        self._pipeline.set_state(self._Gst.State.NULL)
        # Rebuild pipeline for this candidate
        print(f"[pipeline] Trying {label}: {pipeline_str}", file=sys.stderr)
        self._pipeline = self._Gst.parse_launch(pipeline_str)
        self._appsink = self._pipeline.get_by_name("sink")
        self._appsink.connect("new-sample", self._on_new_sample)

        ret = self._pipeline.set_state(self._Gst.State.PLAYING)
        if ret == self._Gst.StateChangeReturn.FAILURE:
            print(f"[pipeline] {label}: immediate failure", file=sys.stderr)
            return False

        _ret, state, _pending = self._pipeline.get_state(timeout=5 * self._Gst.SECOND)
        if state != self._Gst.State.PLAYING:
            bus = self._pipeline.get_bus()
            msg = bus.pop_filtered(
                self._Gst.MessageType.ERROR | self._Gst.MessageType.WARNING
            )
            if msg and msg.type == self._Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                print(f"[pipeline] {label} error: {err.message}", file=sys.stderr)
            else:
                print(f"[pipeline] {label}: did not reach PLAYING "
                      f"(state={state.value_nick})", file=sys.stderr)
            self._pipeline.set_state(self._Gst.State.NULL)
            return False

        print(f"[pipeline] Selected format: {label}", file=sys.stderr)
        self._running = True
        # Poll bus for errors/EOS in a background thread (no GLib main loop needed)
        self._thread = threading.Thread(target=self._bus_poll, daemon=True)
        self._thread.start()
        return True

    def _bus_poll(self):
        """Poll the GStreamer bus for error/EOS messages without a GLib main loop."""
        bus = self._pipeline.get_bus()
        msg_types = (
            self._Gst.MessageType.ERROR
            | self._Gst.MessageType.EOS
            | self._Gst.MessageType.WARNING
        )
        while self._running:
            msg = bus.timed_pop_filtered(100 * self._Gst.MSECOND, msg_types)
            if msg is None:
                continue
            if msg.type == self._Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                print(f"[pipeline] GStreamer error: {err.message}", file=sys.stderr)
                print(f"[pipeline] Debug: {debug}", file=sys.stderr)
                self._running = False
                break
            elif msg.type == self._Gst.MessageType.EOS:
                print("[pipeline] End of stream", file=sys.stderr)
                self._running = False
                break
            elif msg.type == self._Gst.MessageType.WARNING:
                w, _dbg = msg.parse_warning()
                print(f"[pipeline] GStreamer warning: {w.message}", file=sys.stderr)

    def stop(self):
        self._running = False
        if self._pipeline:
            self._pipeline.set_state(self._Gst.State.NULL)

    @property
    def running(self):
        return self._running
