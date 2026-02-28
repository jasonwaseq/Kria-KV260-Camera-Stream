"""
Display output backends for the Kria KV260.

Priority order (auto-selected by create_display):
  1. X11 window  – OpenCV imshow, used when a DISPLAY is available
  2. Framebuffer – mmap /dev/fb0, works without a desktop
  3. GStreamer appsrc → kmssink  (fallback via GStreamer)
"""

import os
import sys
import struct
import mmap
import fcntl
import ctypes
import numpy as np


# ── X11 window via GStreamer ximagesink ───────────────────────────────────────

class X11Display:
    """
    Display frames in a fullscreen window on an X11 desktop using GStreamer
    ximagesink.  Works whenever $DISPLAY is set (e.g. GNOME running on Kria).
    """

    def __init__(self, width, height, fps=30, display_env=None):
        self._available = False
        self._pipeline = None
        self._appsrc = None
        self._w = width
        self._h = height
        self._fps = fps
        self._frame_count = 0

        if display_env:
            os.environ.setdefault("DISPLAY", display_env)

        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst, GLib
            Gst.init(None)

            pipeline_str = (
                f"appsrc name=src format=time is-live=true block=false "
                f"stream-type=0 max-buffers=2 leaky-type=downstream "
                f"caps=video/x-raw,format=BGR,width={width},height={height},"
                f"framerate={fps}/1 ! "
                f"videoconvert ! "
                f"ximagesink name=sink sync=false force-aspect-ratio=true"
            )
            self._pipeline = Gst.parse_launch(pipeline_str)
            self._appsrc = self._pipeline.get_by_name("src")

            # Push one black frame so the pipeline can preroll
            import numpy as np
            black = np.zeros((height, width, 3), dtype=np.uint8)
            buf0 = Gst.Buffer.new_wrapped(bytes(black))
            buf0.pts = 0
            buf0.duration = Gst.SECOND // fps

            ret = self._pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError("Pipeline failed to start")
            self._appsrc.emit("push-buffer", buf0)
            self._frame_count = 1

            ret2, state, _ = self._pipeline.get_state(timeout=3 * Gst.SECOND)
            if state != Gst.State.PLAYING:
                raise RuntimeError(f"Pipeline state: {state.value_nick}")
            self._Gst = Gst
            self._available = True
        except Exception as e:
            print(f"[display] X11 init failed: {e}", file=sys.stderr)
            if self._pipeline:
                self._pipeline.set_state(
                    __import__("gi.repository", fromlist=["Gst"]).Gst.State.NULL
                )

    @property
    def available(self):
        return self._available

    @property
    def size(self):
        return (self._w, self._h)

    def write(self, bgr_frame):
        if not self._available:
            return
        import cv2
        h, w = bgr_frame.shape[:2]
        if w != self._w or h != self._h:
            bgr_frame = cv2.resize(bgr_frame, (self._w, self._h))

        data = bytes(bgr_frame)
        buf = self._Gst.Buffer.new_wrapped(data)
        duration = self._Gst.SECOND // self._fps
        buf.pts = self._frame_count * duration
        buf.duration = duration
        self._frame_count += 1
        ret = self._appsrc.emit("push-buffer", buf)
        if ret != self._Gst.FlowReturn.OK:
            print(f"[display] X11 push-buffer returned {ret.value_nick}", file=sys.stderr)

    def close(self):
        if self._pipeline:
            self._pipeline.set_state(self._Gst.State.NULL)
        self._available = False


# ── KMS/DRM via libdrm ────────────────────────────────────────────────────────

class KMSDisplay:
    """
    Minimal KMS display using the Python 'pydrm' or raw ioctl approach.
    Falls back gracefully if the device is not available.
    """

    def __init__(self, device="/dev/dri/card0"):
        self._available = False
        try:
            import drm  # python-drm or pydrm
            self._drm = drm
            self._available = True
        except ImportError:
            pass

    @property
    def available(self):
        return self._available

    def write(self, bgr_frame):
        pass  # placeholder – full DRM dumb-buffer impl would go here


# ── Framebuffer display ───────────────────────────────────────────────────────

# ioctl numbers for /dev/fb0
FBIOGET_VSCREENINFO = 0x4600
FBIOGET_FSCREENINFO = 0x4602

class FBVarScreenInfo(ctypes.Structure):
    _fields_ = [
        ("xres",           ctypes.c_uint32),
        ("yres",           ctypes.c_uint32),
        ("xres_virtual",   ctypes.c_uint32),
        ("yres_virtual",   ctypes.c_uint32),
        ("xoffset",        ctypes.c_uint32),
        ("yoffset",        ctypes.c_uint32),
        ("bits_per_pixel", ctypes.c_uint32),
        ("grayscale",      ctypes.c_uint32),
        # colour bitfields (8 × uint32) – we only need bpp
        ("_pad",           ctypes.c_uint32 * 34),
    ]


class FramebufferDisplay:
    """
    Write BGR frames directly to /dev/fb0.
    Handles 32-bpp (XRGB8888) and 16-bpp (RGB565) framebuffers.
    """

    def __init__(self, device="/dev/fb0"):
        self._fb = None
        self._mm = None
        self._w = 0
        self._h = 0
        self._bpp = 0
        self._stride = 0
        self._available = False

        if not os.path.exists(device):
            return
        try:
            self._fb = open(device, "rb+")
            vinfo = FBVarScreenInfo()
            fcntl.ioctl(self._fb, FBIOGET_VSCREENINFO, vinfo)
            self._w   = vinfo.xres
            self._h   = vinfo.yres
            self._bpp = vinfo.bits_per_pixel
            self._stride = self._w * (self._bpp // 8)
            # Use the full virtual buffer size (handles double-buffered FBs)
            yres_virtual = vinfo.yres_virtual if vinfo.yres_virtual >= vinfo.yres else vinfo.yres
            fb_size = self._stride * yres_virtual
            self._mm = mmap.mmap(self._fb.fileno(), fb_size)
            self._available = True
            print(f"[display] FB: {self._w}x{self._h} bpp={self._bpp} "
                  f"(virtual yres={yres_virtual})", file=sys.stderr)
        except Exception as e:
            print(f"[display] Framebuffer init failed: {e}", file=sys.stderr)
            if self._fb:
                self._fb.close()
                self._fb = None

    @property
    def available(self):
        return self._available

    @property
    def size(self):
        return (self._w, self._h)

    def write(self, bgr_frame):
        if not self._available:
            return
        import cv2
        h, w = bgr_frame.shape[:2]
        # Resize to fit framebuffer if needed
        if w != self._w or h != self._h:
            bgr_frame = cv2.resize(bgr_frame, (self._w, self._h))

        if self._bpp == 32:
            # Convert BGR → BGRX (32-bit)
            bgra = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2BGRA)
            data = bgra.tobytes()
        elif self._bpp == 16:
            # Convert BGR → RGB565
            rgb565 = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2BGR565)
            data = rgb565.tobytes()
        else:
            return  # unsupported bpp

        self._mm.seek(0)
        self._mm.write(data)

    def close(self):
        if self._mm:
            self._mm.close()
        if self._fb:
            self._fb.close()
        self._available = False


# ── GStreamer appsrc → kmssink ────────────────────────────────────────────────

class GstKMSDisplay:
    """
    Push BGR frames into a GStreamer pipeline that outputs via kmssink.
    Used when the framebuffer approach is unavailable or insufficient.
    """

    def __init__(self, width, height, fps=30):
        self._available = False
        self._pipeline = None
        self._appsrc = None
        self._w = width
        self._h = height
        self._fps = fps
        self._frame_count = 0

        try:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst, GLib
            Gst.init(None)

            pipeline_str = (
                f"appsrc name=src format=time is-live=true block=false "
                f"max-buffers=2 leaky-type=downstream "
                f"caps=video/x-raw,format=BGRx,width={width},height={height},"
                f"framerate={fps}/1 ! "
                f"videoconvert ! "
                f"kmssink sync=false"
            )
            self._pipeline = Gst.parse_launch(pipeline_str)
            self._appsrc = self._pipeline.get_by_name("src")
            self._pipeline.set_state(Gst.State.PLAYING)
            self._Gst = Gst
            self._available = True
        except Exception as e:
            print(f"[display] GstKMS init failed: {e}", file=sys.stderr)

    @property
    def available(self):
        return self._available

    @property
    def size(self):
        return (self._w, self._h)

    def write(self, bgr_frame):
        if not self._available:
            return
        import cv2
        import gi
        from gi.repository import Gst

        h, w = bgr_frame.shape[:2]
        if w != self._w or h != self._h:
            bgr_frame = cv2.resize(bgr_frame, (self._w, self._h))

        # BGR → BGRx (add alpha channel for GStreamer BGRx format)
        bgrx = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2BGRA)
        data = bytes(bgrx)

        buf = Gst.Buffer.new_wrapped(data)
        duration = Gst.SECOND // self._fps
        buf.pts = self._frame_count * duration
        buf.duration = duration
        self._frame_count += 1
        ret = self._appsrc.emit("push-buffer", buf)
        if ret != Gst.FlowReturn.OK:
            print(f"[display] KMS push-buffer returned {ret.value_nick}", file=sys.stderr)

    def close(self):
        if self._pipeline:
            self._pipeline.set_state(self._Gst.State.NULL)
        self._available = False


# ── Factory ───────────────────────────────────────────────────────────────────

def create_display(width, height, fps=30, prefer="auto"):
    """
    Return the best available display backend.

    prefer: "auto" → try X11 if $DISPLAY is set, else fb, else kms
            "x11"  → X11 window (requires a running desktop / $DISPLAY)
            "fb"   → framebuffer /dev/fb0 (no desktop needed)
            "kms"  → GStreamer kmssink (no desktop needed)
    """
    # Detect X11 display: honour $DISPLAY or probe common sockets
    x11_display = os.environ.get("DISPLAY", "")
    if not x11_display:
        for d in (":1", ":0"):
            sock = f"/tmp/.X11-unix/X{d.lstrip(':')}"
            if os.path.exists(sock):
                x11_display = d
                break

    def make_x11():
        return X11Display(width, height, fps, display_env=x11_display or None)

    backends = {
        "x11": make_x11,
        "fb":  lambda: FramebufferDisplay("/dev/fb0"),
        "kms": lambda: GstKMSDisplay(width, height, fps),
    }

    if prefer == "auto":
        order = (["x11", "fb", "kms"] if x11_display else ["fb", "kms"])
    elif prefer in backends:
        # Put preferred first, then the rest as fallbacks
        order = [prefer] + [k for k in ["x11", "fb", "kms"] if k != prefer]
    else:
        order = ["fb", "kms"]

    for name in order:
        d = backends[name]()
        if d.available:
            print(f"[display] Using backend: {name}", file=sys.stderr)
            return d

    print("[display] WARNING: no display backend available – frames will be dropped",
          file=sys.stderr)
    return _NullDisplay()


class _NullDisplay:
    available = False

    @property
    def size(self):
        return (1920, 1080)

    def write(self, frame):
        pass

    def close(self):
        pass
