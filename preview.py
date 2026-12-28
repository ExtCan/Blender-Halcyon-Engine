"""The viewport preview's working half, free of bpy so it can be tested.

The engine's `view_update` exports the scene (main thread, where bpy access
is legal) and hands it here; `view_draw` reports what view is wanted and
blits whatever frame is newest. Everything BETWEEN those two -- the worker
thread, the render, the coalescing of a fast orbit down to the newest view,
the abort of a stale in-flight frame -- lives in this module and runs
against the bpy-free exported scene, which is exactly why the test suite
can drive it without Blender.

Rules the class keeps:

* One worker at a time, and IT FINISHES. The first field build aborted the
  in-flight render every time the camera moved -- and since the abort could
  only land between render stages, each render burned most of its work
  before dying, so during an orbit NOTHING ever completed and the preview
  only updated when the camera stopped. Now a moving camera renders DRAFTS
  (coarser by DRAFT_FACTOR) that run to completion and stream in, and the
  full-quality frame renders once the view rests. The only renders an
  abort may kill are a refine overtaken by new motion (its draft is
  already on screen) and anything belonging to a re-exported scene.
* No bpy off the main thread, ever. The worker touches only the exported
  scene, the settings copy, and NumPy. The one bpy import in this file is
  inside a guarded redraw request, and the guard is the point.
* No silent blanks. Every failure prints one `[Halcyon viewport]` line
  with the traceback, once per distinct reason -- a viewport that renders
  nothing must at least say why.
* The device switch means the viewport too. A worker thread has no GPU
  context -- the reason this path was pinned to the CPU for its whole
  life -- but that is the exact problem the F12 marshal solved: the
  worker renders, and each driver burst crosses to the main thread,
  which always has a context. The worker enables marshalling around its
  own render (the marshal refcounts, so an overlapping F12 cannot switch
  it off underneath), and TRY-holds the one-render-at-a-time pipeline
  lock: when an F12 or the self-test holds the driver, that one viewport
  frame renders on the CPU and says so once, because a draft nobody can
  see the difference on must never stall a final frame.
"""

import copy
import math
import threading
import time
import weakref

import numpy as np

from .core import post
from .core import render as core_render
from .gpu import marshal

#: the view is "in motion" for this long after its last change; drafts
#: render while it holds, the refine starts once it lapses
DRAFT_WINDOW = 0.35

#: drafts render at preview_scale * this -- a quarter of the pixels
DRAFT_FACTOR = 2

#: the most pixels a DRAFT may cost, whatever the pixel size: motion
#: frames exist to be fluid, and the divisor grows until they fit.
#: ~64k pixels is the 352x144-class frame the field machine renders at
#: a few frames a second through the full pipeline
DRAFT_BUDGET_PX = 64_000
#: R254: the pixel budget of the viewport's light-shaft march. F12
#: marches every pixel; a refine marches a box-averaged proxy of at most
#: this many and upsamples the smear (core/post.light_shafts), so a
#: volumetric lamp costs the viewport tens of milliseconds, not seconds
SHAFT_PROXY_PX = 48_000

#: how far past the window's lapse the armed recheck fires -- enough that
#: the clock has definitely crossed it, small enough to feel instant
RECHECK_SLACK = 0.05

#: R255: real-time slices holding the pipeline right now (the main
#: thread runs one at a time; a list so workers read it without a lock),
#: and how long another viewport's worker waits one out before it
#: renders on the CPU instead (see _render)
_RT_SLICE = [0]
RT_SLICE_WAIT = 0.5

# ---------------------------------------------------------------- redraws
#
# Requesting a redraw from a WORKER THREAD must touch NOTHING of bpy.
# 1.25.88 registered a bpy timer per completed frame from the worker;
# 1.25.89 poked one per GPU BURST -- a redraw storm the field described
# as "flashes violently", with Blender's context-state assert still
# flooding. All of it is now a pure-threading FLAG, and ONE persistent
# main-thread timer (registered from view_draw, which IS the main
# thread) polls it. Zero cross-thread bpy, zero timer churn.

_REDRAW = {'want': False, 'engine': None, 'timer': False,
           'flags': 0, 'draws': 0, 'busy': 0}

#: R255: the poll's two paces. A parked frame used to wait up to 30 ms
#: for the poll to notice its flag -- at every rest, on every playback
#: frame, and under every worker that finished between two redraws. While
#: any worker is rendering (or a flag is up) the poll now looks on every
#: pass of Blender's main loop; an idle viewport keeps the slow pace
POLL_IDLE = 0.03
POLL_BUSY = 0.002


def poll_interval():
    """The redraw poll's next interval: fast while a frame is coming."""
    return POLL_BUSY if (_REDRAW['busy'] > 0 or _REDRAW['want']) \
        else POLL_IDLE


def request_redraw_flag(engine=None):
    """Safe from any thread: set the flag; the main-thread poll acts."""
    if engine is not None:
        _REDRAW['engine'] = engine
    _REDRAW['want'] = True
    _REDRAW['flags'] += 1


def ensure_redraw_timer():
    """Start the ONE polling timer. Call from the MAIN thread only
    (view_draw / view_update). Headless: quietly does nothing."""
    if _REDRAW['timer']:
        return
    try:
        import bpy as _bpy

        def _poll():
            import sys
            if getattr(sys, 'is_finalizing', lambda: False)():
                return None             # interpreter teardown: unregister
            if _REDRAW['want']:
                _REDRAW['want'] = False
                eng = _REDRAW.get('engine')
                if eng is not None:
                    try:
                        eng.tag_redraw()
                    except Exception:                           # noqa: BLE001
                        _REDRAW['engine'] = None
            # the ONE guaranteed main-thread heartbeat: parked GPU
            # objects (replaced blit textures, evicted uploads) release
            # here once their in-flight window has passed
            try:
                from .gpu import device as _dev
                _dev.collect()
            except BaseException:                               # noqa: BLE001
                pass
            return poll_interval()

        _bpy.app.timers.register(_poll, first_interval=POLL_BUSY,
                                 persistent=True)
        _REDRAW['timer'] = True
    except Exception:                                           # noqa: BLE001
        _REDRAW['timer'] = False


def _black_measure(img, tile=24, band=48):
    """(black fraction, per-tile black map) of a frame -- the guard's eyes.

    The whole-frame fraction catches full blackouts; the TILE map catches
    a single material's region going dark, which can sit under any
    whole-frame threshold. Tiles smaller than one grid cell fall back to
    the fraction alone."""
    a = np.asarray(img, np.float32)
    # R255: the guard looked at every pixel of every parked frame through
    # a reduction over the 3-long channel axis -- 44-59 ms of a 1280x720
    # frame and 99-129 ms of a 1920x1080 one, for a number compared
    # against 20% and 50%. EVERY pixel is still read, sooner: the channel
    # maximum is taken slice against slice, a band of rows at a time
    # through one reused buffer, and the flags are counted in integers.
    # The same bits out (the fraction and every tile): 1.5 ms at
    # 1280x720, 3 ms at 1920x1080.
    # (Review: the first form of this round also SAMPLED a large frame on
    # a stride of 2, 3, 4 or 6 from row and column 0, and an even stride
    # reads ONE phase of a picture whose black has a period: CRT
    # scanlines at full strength black every other row, an ordered
    # dither every other pixel. A 1280x720 refine of the HERCULES preset
    # measured 98% black where its draft, small enough to be measured
    # whole, measured 44% -- a "blackout", so every such refine was
    # shaded again on the CPU and no real-time kit was ever armed at
    # that size.)
    h, w = a.shape[:2]
    bk = np.empty((h, w), np.bool_)
    buf = np.empty((min(band, h), w), np.float32)
    for y in range(0, h, band):
        s = a[y:y + band]
        b = buf[:s.shape[0]]
        np.maximum(s[..., 0], s[..., 1], out=b)
        np.maximum(b, s[..., 2], out=b)
        np.less_equal(b, 1.0 / 255.0, out=bk[y:y + band])
    frac = float(np.float64(np.count_nonzero(bk)) / np.float64(h * w)) \
        if h * w else float('nan')
    th, tw = h // tile, w // tile
    if th < 1 or tw < 1:
        return frac, None
    rows = np.add.reduce(
        bk[:th * tile, :tw * tile].reshape(th, tile, tw * tile),
        axis=1, dtype=np.uint16)
    cells = np.add.reduce(rows.reshape(th, tw, tile), axis=2,
                          dtype=np.uint32)
    return frac, (cells / np.float64(tile * tile)).astype(np.float32)


def _scrubbed(img):
    """The frame the viewport parks: float32, finite, and its OWN memory.

    R255: np.nan_to_num ran over every parked frame -- three passes and a
    copy, 15-18 ms at 1280x720 and 30-50 ms at 1920x1080 -- to repair
    what a frame almost never holds. One dot product says whether any
    value is NaN or infinite (either poisons the sum of squares; nothing
    cancels, the terms are non-negative), and only a frame that fails it
    pays the repair. The copy stays: the parked frame is uploaded later,
    on the draw side, and must not alias an array a cache may reuse."""
    img = np.asarray(img, np.float32)
    flat = img.reshape(-1)
    with np.errstate(over='ignore', invalid='ignore'):
        clean = bool(np.isfinite(np.dot(flat, flat)))
        if not clean:
            # the sum can overflow over honest values: ask each one
            clean = bool(np.isfinite(flat).all())
    if clean:
        return np.array(img, np.float32, order='C', copy=True)
    return np.ascontiguousarray(
        np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0))


class Cancelled(Exception):
    """Raised inside the worker when a newer view supersedes its render."""


def shape_settings(settings, w, h):
    """Turn a scene's render settings into viewport settings, in place.

    The look stays the F12 look -- dither, CRT, the whole post chain are
    the point of this engine -- and since 1.25.83 the DEVICE stays the
    F12 device too: the top-of-panel switch governs the viewport exactly
    as it governs a final render, with every per-frame refusal falling
    back by name through the same plan. What this strips is everything
    about HOW a final frame runs that makes no sense per redraw: worker
    processes (a pool per draft), anti-aliasing (drafts are quarter-res
    already), the stats firehose (one line per refine survives, behind
    the same Timing Breakdown toggle), and Blender-side sizing.
    """
    scale = max(int(getattr(settings, 'preview_scale', 1)), 1)
    settings.resolution_x = max(int(w) // scale, 4)
    settings.resolution_y = max(int(h) // scale, 4)
    if not getattr(settings, 'viewport_gpu', True):
        # the Debug bisect switch: viewport frames CPU, F12 untouched
        settings.render_device = 'CPU'
    settings.aa_mode = 'NONE'
    settings.aa_samples = 1
    settings.output_scale = 'NONE'
    settings.pixel_aspect_x = settings.pixel_aspect_y = 1.0
    settings.use_processes = False
    settings.progressive = False
    settings.motion_blur = False
    # stats: the full breakdown is per-frame console spam at draft rate;
    # remember the wish and print one line per completed refine instead
    settings._viewport_stats = bool(getattr(settings, 'show_stats', False))
    settings.show_stats = False
    settings._viewport = True         # quiets the per-frame depth report
    # R253: the viewport's rect comes from the DRAW side (engine._view_rect
    # -> want(rect=...)), never from the scene's F12 border: a free view
    # has no scene border, and the settings signature would otherwise
    # re-render every view each time Blender's Render Region toggles
    settings.use_border = False
    settings.border_min_x = settings.border_min_y = 0.0
    settings.border_max_x = settings.border_max_y = 1.0
    return settings


def border_in_frame(frame, border):
    """R253: Blender's camera-view rule (Cycles BlenderSync::get_buffer_
    params): the scene's render border is RELATIVE to the camera frame,
    so a border (fractions 0..1 of the frame) maps into the frame's
    region-fraction rect. `frame` None means the whole region."""
    if border is None:
        return None
    fr = (0.0, 0.0, 1.0, 1.0) if frame is None else tuple(
        float(v) for v in frame)
    fw, fh = fr[2] - fr[0], fr[3] - fr[1]
    b = tuple(float(v) for v in border)
    return (fr[0] + b[0] * fw, fr[1] + b[1] * fh,
            fr[0] + b[2] * fw, fr[1] + b[3] * fh)


def region_rect(w, h, frame=None, border=None):
    """R253: the viewport's render rect as region fractions, or None.

    `frame` is the camera frame's rect (region fractions, bottom-left
    origin) when Camera Frame Only applies, `border` the render border
    as region fractions (already mapped into the frame in camera view:
    border_in_frame). The two intersect; the result is quantised to
    whole region pixels with Blender's own truncation on every edge
    (pipeline.cc: border * size, int) so the key is stable across the
    sub-pixel jitter of a zooming camera view; None when nothing
    applies, the rect is empty, or it is the whole region. The fifth
    element says whether the CAMERA FRAME shaped the rect: the worker
    then crops BEFORE the post chain (the frame's own corner is the
    pattern origin, as it is for F12) and the draw side blits at the
    rect; a border-only rect keeps the post over the whole region and
    the frame carries alpha 0 outside."""
    if frame is None and border is None:
        return None
    w, h = max(int(w), 1), max(int(h), 1)

    def _clamp(r):
        r = tuple(float(v) for v in r)
        if not all(math.isfinite(v) for v in r):
            return None
        return (min(max(r[0], 0.0), 1.0), min(max(r[1], 0.0), 1.0),
                min(max(r[2], 0.0), 1.0), min(max(r[3], 0.0), 1.0))
    r = (0.0, 0.0, 1.0, 1.0)
    frame_only = False
    if frame is not None:
        fr = _clamp(frame)
        if fr is not None:
            r = fr
            frame_only = True
    if border is not None:
        br = _clamp(border)
        if br is not None:
            r = (max(r[0], br[0]), max(r[1], br[1]),
                 min(r[2], br[2]), min(r[3], br[3]))
    if r[2] <= r[0] or r[3] <= r[1]:
        return None
    x0, y0 = int(r[0] * w), int(r[1] * h)
    x1, y1 = int(r[2] * w), int(r[3] * h)
    x0, y0 = min(max(x0, 0), w - 1), min(max(y0, 0), h - 1)
    x1, y1 = min(max(x1, x0 + 1), w), min(max(y1, y0 + 1), h)
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return None
    return (x0 / w, y0 / h, x1 / w, y1 / h, bool(frame_only))


def crop_shaft_sources(shafts, full_size, rect):
    """R254: the light-shaft anchors of a region-sized render, carried
    through the camera-frame crop: ((x, y), strength) in the region's
    ndc -> the same screen point in the cropped frame's ndc (post maps
    ndc onto (size - 1), as the flare anchors do). An anchor outside the
    crop stays outside: shafts converge on it from inside the frame."""
    if not shafts:
        return shafts
    W0, H0 = full_size
    x0, y0, x1, y1 = rect
    bw, bh = x1 - x0, y1 - y0
    moved = []
    for (hx, hy), amount in shafts:
        px = (float(hx) * 0.5 + 0.5) * (W0 - 1) - x0
        py = (float(hy) * 0.5 + 0.5) * (H0 - 1) - y0
        moved.append((((px / max(bw - 1, 1)) * 2.0 - 1.0,
                       (py / max(bh - 1, 1)) * 2.0 - 1.0), amount))
    return moved



def _frame_ref(frame):
    """What Viewport.texture() remembers of the parked frame its texture
    was made from: a reference that only THAT array answers.

    R255 (second review). The key was id(frame), sound for as long as
    every parked frame was uploaded before the next one parked: the
    frame behind the key was then alive, and nothing else could sit at
    its address. A hardware frame on the screen ends that -- a frame of
    another view can park and be replaced without ever being asked for
    (the view went away and came back inside the motion window) -- and
    the frame behind the key is then garbage whose address the next
    refine may be given: the screen kept the texture of a frame that no
    longer existed, at rest, until another frame parked (3 of 67 such
    round trips in the review's run; 2,283 of 4,800 pixels). A weak
    reference dies with its array, so a recycled address answers
    nothing; and it holds no frame alive (a strong one would keep a
    whole extra frame for as long as the hardware's is shown)."""
    try:
        return weakref.ref(frame)
    except TypeError:
        return lambda: frame

class Viewport:
    """Per-engine viewport state: one worker, one newest frame, one texture."""

    def __init__(self, clock=None):
        self.lock = threading.Lock()
        self.clock = clock or time.monotonic   # injectable, for the tests
        self.scene = None
        self.settings = None
        self.version = 0          # bumped by every view_update export
        self.wanted = None        # (key, camera, w, h) most recently drawn-for
        self.done_key = None      # (key, version, draft) the parked frame is of
        self.frame = None         # (H,W,4) float32, ready to blit
        # R253: where the parked frame goes on the region (fractions
        # x0, y0, x1, y1) in camera-frame mode, else None (whole region)
        self.frame_rect = None
        self.abort = False
        self.busy = False
        self._inflight_draft = False
        self._last_change = -1e9  # when the wanted view or scene last moved
        self._tex = None
        self._tex_of = None       # the parked frame _tex was made from
        self._said = set()
        self.last_engaged = None  # 'GPU'/'CPU': what the last frame used
        self._recheck_armed = False   # one pending window-lapse redraw, max
        self._black_prev = None   # black fraction of the last parked frame
        self._black_tiles_prev = None  # per-tile black map of the same
        self._black_key = None    # the view key those stats belong to
        self._black_moved = False  # real-time frames ran since they were taken
        self._rt_stand = None     # (version, why): refused whatever the view
        self.guard_count = 0      # GPU frames the black guard re-shaded
        self._split_said = False  # first refine prints its split once
        # R255: real-time navigation (gpu/realtime.py). `_rt_kit` is the
        # last whole-region GPU refine's draw list, good for the scene
        # version it was recorded at; `_rt_out` is the target its motion
        # frames land in -- the VIEWPORT's, never the kit's, because it
        # is what the screen shows
        self._rt_kit = None
        self._rt_version = None   # the scene version the kit is of
        self._rt_out = None       # device.Target the motion frames fill
        self._rt_tex = None       # ... its colour texture, for the blit
        self._rt_key = None       # (key, version) of the frame in _rt_out
        self._rt_show = False     # the newest picture is a real-time one
        self._rt_pending = False  # a main-thread slice is scheduled
        self.rt_frames = 0        # motion frames the hardware drew
        self._blit = None         # the rect of the picture texture() gave

    def __del__(self):
        # leaving rendered view destroys the engine and this viewport;
        # the blit texture's last draw can still be queued in the Vulkan
        # render graph, so it parks in the screen grave (released after
        # later redraws, or swept to the wall-clock graveyard at reset),
        # never freed by direct GC. During INTERPRETER
        # FINALIZATION (Blender exit) this does nothing at all: imports
        # and even exception machinery are half-dismantled there, and an
        # exception escaping a __del__ at that point is exactly the
        # unraisable-error crash a field exit log showed.
        try:
            import sys
            if getattr(sys, 'is_finalizing', lambda: False)():
                return
            from .gpu import device as _dev
            _dev.bury_screen(self._tex)
            self._tex = None
            # R255: the armed kit's targets and the motion frames' own
            # go back the way a frame without a readback must
            self._rt_drop(self._rt_kit)
            self._rt_kit = None
            self._rt_show = False
            self._rt_tex = None
            _dev.retire_target(self._rt_out)
            self._rt_out = None
            try:
                from . import fault_note
                # places 'the user left rendered view' on the timeline,
                # so a later fatal is not pinned on the viewport
                fault_note('viewport engine destroyed (left rendered '
                           'view)', key='vp-bye', limit=3)
            except Exception:                                   # noqa: BLE001
                pass
        except BaseException:                                   # noqa: BLE001
            pass

    # ------------------------------------------------------------- reporting
    def complain(self, what, detail=''):
        """Console-loud, once per distinct reason: a blank viewport must
        never be silent again."""
        if what in self._said:
            return
        self._said.add(what)
        print(f'[Halcyon viewport] {what}')
        if detail:
            print(detail)

    # ------------------------------------------------------------ main thread
    def set_scene(self, scene, settings):
        # material EXCLUSIVE light groups bind at scene arrival, so the
        # viewport's light loops (CPU draft and GPU frame alike) read
        # the same set F12 collects at render entry
        try:
            from .core.render import collect_exclusive_lights
            collect_exclusive_lights(scene)
        except Exception:                                       # noqa: BLE001
            pass
        with self.lock:
            self.scene = scene
            self.settings = settings
            self.version += 1
            # a re-export outdates anything mid-flight -- but a DRAFT
            # still runs to completion. Aborting drafts here is how
            # animation playback showed NOTHING: every frame's export
            # killed the previous frame's draft before it could park
            # (the R25 orbit bug, scene-version edition -- the field
            # named it: "running an animation in the viewport, it does
            # not update in realtime"). A one-export-stale draft parks
            # and streams; the version guard in kick() re-drafts the
            # newest export next, and refines it the moment the exports
            # stop. Only a REFINE dies here: a full-quality frame of an
            # outdated scene is expensive work nobody will look at.
            if self.busy and not self._inflight_draft:
                self.abort = True
            self._last_change = self.clock()   # an edit storm drafts too

    def has_scene(self):
        with self.lock:
            return self.scene is not None

    @staticmethod
    def _settings_sig(st):
        return tuple(sorted((k, repr(v)) for k, v in vars(st).items()
                            if not k.startswith('_')))

    def set_settings(self, settings):
        """Settings may have changed, the scene did not: keep the parked
        export, and re-render ONLY if the settings really differ.

        The cheap half of set_scene, for view_update calls whose
        depsgraph updates touch nothing renderable (the field runs
        add-ons that poke the depsgraph constantly; every poke was a
        full 100-object re-export followed by a draft+refine cascade).
        An identical-settings poke now costs nothing at all.
        """
        with self.lock:
            if self.settings is not None and \
                    self._settings_sig(settings) == \
                    self._settings_sig(self.settings):
                return
            self.settings = settings
            self.version += 1
            if self.busy and not self._inflight_draft:
                self.abort = True
            self._last_change = self.clock()

    def want(self, camera, w, h, rect=None):
        """Record the view the draw side asked for.

        Animation-frame and data changes arrive as `set_scene` exports
        (version bumps); this records only what the draw side knows -- the
        camera and the region. A changed view marks the motion clock, and
        aborts ONLY an in-flight refine: its draft is already parked, so
        nothing on screen is lost, and the worker frees up for the next
        draft instead of finishing a full frame of a view nobody is at.
        A draft in flight always runs to completion -- killing those is
        the exact bug that made the preview update only at rest.

        R253: `rect` is the render rect (region_rect's tuple) or None;
        it joins the key, so a changed border or camera frame re-kicks
        and an unchanged one costs nothing.
        """
        key = self._key(camera, w, h, rect)
        with self.lock:
            changed = self.wanted is not None and self.wanted[0] != key
            self.wanted = (key, camera, w, h, rect)
            if changed:
                self._last_change = self.clock()
                if self.busy and not self._inflight_draft:
                    self.abort = True

    def _arm_recheck(self, engine):
        """One redraw request for the moment the motion window lapses.

        Called (under the lock) when a parked draft declines to refine
        because the view is still inside the window. If the camera moves
        again first, the fired redraw finds a new window and re-arms with
        the new remainder -- it converges to firing once, just after the
        view truly rests. Never stacks: one armed recheck at a time.
        """
        if self._recheck_armed:
            return
        self._recheck_armed = True
        delay = max(DRAFT_WINDOW - (self.clock() - self._last_change),
                    0.0) + RECHECK_SLACK
        if not self._schedule_recheck(engine, delay):
            self._recheck_armed = False    # headless / no timers: no-op

    def _schedule_recheck(self, engine, delay):
        """The bpy half of the recheck, split out so the headless suite can
        capture the decision without a main loop. True if scheduled."""
        try:
            import bpy as _bpy
        except Exception:                                       # noqa: BLE001
            return False

        def _fire(vp=self, eng=engine):
            vp._recheck_armed = False
            try:
                if eng is not None:
                    eng.tag_redraw()   # -> view_draw -> kick: at rest now
            except Exception:                                   # noqa: BLE001
                pass
            return None                # run once

        try:
            _bpy.app.timers.register(_fire, first_interval=float(delay))
        except Exception:                                       # noqa: BLE001
            return False
        return True

    @staticmethod
    def _key(camera, w, h, rect=None):
        cam = None
        if camera is not None:
            cam = (tuple(np.round(np.asarray(camera.matrix_world,
                                             np.float64).reshape(-1), 5)),
                   tuple(np.round(np.asarray(camera.projection,
                                             np.float64).reshape(-1), 5)),
                   camera.type)
        if rect is None:
            # the pre-R253 key, byte for byte: a whole-region view keys
            # exactly as it always did
            return (cam, int(w), int(h))
        # R253: the rect, rounded like the matrices (region_rect already
        # quantised it to whole pixels, so a jittering camera-view zoom
        # does not re-kick drafts)
        return (cam, int(w), int(h),
                tuple(float(np.round(float(v), 6)) for v in rect[:4])
                + (bool(rect[4]) if len(rect) > 4 else False,))

    def kick(self, engine=None, standard=False):
        """Start a worker for the newest wanted view, if one is due.

        In motion (within DRAFT_WINDOW of the last change) the render is a
        draft; at rest it is full preview quality. A parked draft of the
        current view re-kicks once the view rests, so the picture sharpens
        the moment the orbit ends; a parked full frame of the current view
        kicks nothing, so a resting viewport costs zero.

        R255: with a real-time kit armed for this scene, a moving view is
        not a draft at all -- the hardware redraws the last refine's own
        draw list under the new camera, at the refine's full size, in a
        main-thread slice BETWEEN redraws (never here: this runs inside
        the draw callback). The refine at rest is unchanged, and is what
        the next kit is made from. `standard` skips that road for this
        one call (the slice itself asks, when it could not draw).
        """
        stale = None
        slice_due = False
        with self.lock:
            if self.busy or self.scene is None or self.wanted is None:
                return False
            if self._rt_pending:
                # a slice is on its way: it reads the newest wanted view
                # when it runs, so there is nothing to add
                return False
            key, camera, w, h = self.wanted[:4]
            rect = self.wanted[4] if len(self.wanted) > 4 else None
            moving = (self.clock() - self._last_change) < DRAFT_WINDOW
            done = self.done_key
            if done is not None and done[0] == key and done[1] == self.version:
                if not done[2]:
                    # parked full frame of this very view (and the draw
                    # side shows it whatever the hardware drew since:
                    # texture(), _parked_is_wanted)
                    return False
                if moving:
                    # parked draft is enough while moving -- but Blender
                    # only redraws on EVENTS, and a GPU draft finishes in
                    # milliseconds, so its completion redraw lands INSIDE
                    # the motion window and this decline is the last word
                    # until the next input. The field named it: "doesn't
                    # always refine on stopping; pressing the middle mouse
                    # button usually fixes it" -- the MMB press was the
                    # missing event. Arm ONE timer for the window's lapse
                    # so the refine invites itself.
                    self._arm_recheck(engine)
                    return False
                # parked draft, view at rest: refine
            kit = self._rt_kit
            if kit is not None and not self._rt_ready(w, h, None):
                # the scene, the settings or the region moved on: the
                # kit is of a frame that no longer exists
                stale, self._rt_kit = kit, None
                kit = None
                try:
                    from .gpu import realtime as _rt
                    if _rt.LAST.get('status') == 'armed':
                        _rt.LAST.update(status='waiting')
                except Exception:                               # noqa: BLE001
                    pass
            if kit is not None and not standard and rect is None:
                if self._rt_key == (key, self.version):
                    if moving:
                        # this very view is in the target, drawn by the
                        # hardware: it is the picture, and the refine
                        # invites itself at rest. (Review: said again
                        # here, because a frame of another view may have
                        # been parked or shown since -- the view went
                        # away and came back inside the motion window)
                        if self._rt_tex is not None:
                            self._rt_show = True
                        self._arm_recheck(engine)
                        return False
                    # at rest: the refine below replaces it -- and until
                    # it parks, this hardware frame is the picture.
                    # (Second review: the first kick after the view
                    # came back can be this one -- a worker was still
                    # busy inside the motion window -- and the screen
                    # kept the OTHER view's parked draft for as long as
                    # the refine took, with this very view sitting in
                    # the target)
                    if self._rt_tex is not None:
                        self._rt_show = True
                elif moving:
                    self._rt_pending = True
                    slice_due = True
            if not slice_due:
                draft = moving
                self.busy = True
                self.abort = False
                self._inflight_draft = draft
                scene, settings, version = (self.scene, self.settings,
                                            self.version)
        if stale is not None:
            self._rt_drop(stale)
        if slice_due:
            if self._schedule_rt(engine):
                return False
            # no main loop to run a slice in (headless): the standard
            # road draws this view
            with self.lock:
                self._rt_pending = False
            return self.kick(engine, standard=True)
        _REDRAW['busy'] += 1
        worker = threading.Thread(
            target=self._work, name='halcyon-viewport',
            args=(engine, scene, settings, camera, w, h, key, version, draft,
                  rect),
            daemon=True)
        worker.start()
        return True

    def _work(self, *args):
        """The worker thread's body: one frame, and the poll's fast pace
        for exactly as long as it runs."""
        try:
            self._render(*args)
        finally:
            _REDRAW['busy'] = max(_REDRAW['busy'] - 1, 0)

    # ------------------------------------------------- R255: real-time frames
    def _rt_size(self, w, h):
        """The frame size a refine of this region renders at."""
        scale = max(int(getattr(self.settings, 'preview_scale', 1)), 1)
        return max(int(w) // scale, 4), max(int(h) // scale, 4)

    def _rt_ready(self, w, h, rect):
        """The armed kit when it can draw this region's next frame, else
        None. Called under the lock."""
        kit = self._rt_kit
        if kit is None or rect is not None or self.settings is None \
                or self._rt_version != self.version:
            return None
        try:
            from .gpu import realtime as _rt
            W, H = self._rt_size(w, h)
            out = self._rt_out
            if not kit.usable(W, H) or not _rt.enabled(self.settings) \
                    or out is None \
                    or getattr(out, 'offscreen', None) is None \
                    or (out.width, out.height) != (W, H):
                return None
        except Exception:                                       # noqa: BLE001
            return None
        return kit

    @staticmethod
    def _rt_drop(kit):
        """Release a kit this viewport no longer draws with."""
        if kit is None:
            return
        try:
            kit.release()
        except Exception:                                       # noqa: BLE001
            pass

    def _schedule_rt(self, engine):
        """The bpy half of a real-time slice, split out like the recheck's
        so the headless suite can run the step itself. True if scheduled.

        A one-shot timer at zero delay: Blender runs it on the main
        thread at the top of its next loop pass, after that pass's events
        and BEFORE its redraw -- so the frame the slice draws is the one
        that very redraw blits."""
        try:
            import bpy as _bpy
        except Exception:                                       # noqa: BLE001
            return False

        def _fire(vp=self, eng=engine):
            try:
                vp._rt_step(eng)
            except BaseException:                               # noqa: BLE001
                import traceback
                vp._rt_pending = False
                vp.complain('a real-time frame failed',
                            traceback.format_exc())
            return None                # run once

        try:
            _bpy.app.timers.register(_fire, first_interval=0.0)
        except Exception:                                       # noqa: BLE001
            return False
        return True

    def _rt_step(self, engine=None):
        """One motion frame from the armed kit. MAIN THREAD, between
        redraws -- a timer slice, never the draw callback.

        The whole frame is one submission with no readback: the hardware
        rasterises the scene under the wanted camera, every recorded pass
        runs over that, and the picture lands in the viewport's own
        target for the next redraw to blit. Anything in the way -- a
        worker that started meanwhile, a render holding the driver, a
        kit the scene outgrew, a draw that failed -- hands this view to
        the standard road, by name where there is something to name."""
        from .gpu import device as _dev
        from .gpu import realtime as _rt
        with self.lock:
            self._rt_pending = False
            if self.busy or self.scene is None or self.wanted is None:
                return False
            key, camera, w, h = self.wanted[:4]
            rect = self.wanted[4] if len(self.wanted) > 4 else None
            version = self.version
            kit = self._rt_ready(w, h, rect)
            out = self._rt_out
        if kit is None:
            self.kick(engine, standard=True)
            return False
        ok, info, held, tex = False, '', False, None
        try:
            held = marshal.PIPELINE.acquire(blocking=False)
            if held:
                # another viewport's worker that finds the pipeline held
                # reads this: a slice is milliseconds, worth waiting out
                # (an F12 is not)
                _RT_SLICE[0] += 1
                ok, info = kit.draw(camera, out)
                if ok:
                    tex = _dev.target_texture(out)
        except Exception as exc:                                # noqa: BLE001
            ok, info = False, f'{type(exc).__name__}: {exc}'
        finally:
            if held:
                _RT_SLICE[0] -= 1
                marshal.PIPELINE.release()
        if ok:
            with self.lock:
                self._rt_key = (key, version)
                self._rt_tex = tex
                self._rt_show = True
                self.rt_frames += 1
                # the black guard compares a frame with the one PARKED
                # before it, and drafts used to walk that comparison
                # along the orbit. These frames are never read back, so
                # the refine this motion ends in has no neighbour to be
                # compared with: a view that turned to face an empty
                # backdrop is not a blackout.
                # (Review: the JUMP and the tile comparison are what is
                # switched off, for that one refine. Forgetting the
                # previous measure altogether made every refine after a
                # move a "very first GPU frame" again, and a view that
                # is rightly 97% black -- a space scene turned to its
                # backdrop -- was shaded twice and raised that alarm at
                # every rest.)
                self._black_moved = True
                self._black_tiles_prev = None
                self._black_key = None
            self.last_engaged = 'GPU (real-time)'
            if _rt.LAST.get('status') != 'armed':
                # (review) the kit drew: whatever the last refine said
                # (a render region that has gone since), the road is on
                # (a re-projector's line keeps the exact road's reason)
                _rt.said_armed(kit)
            if kit.slow >= _rt.SLOW_FRAMES:
                # the hardware is not keeping up at this size, and every
                # frame holds the interface: this picture stays, drafts
                # take over from the next one
                why = (f'a moving frame takes '
                       f'{kit.gpu_ms + kit.prep_ms:.0f} ms at '
                       f'{kit.width}x{kit.height} on this machine, '
                       'which holds the interface; drafts leave it free')
                with self.lock:
                    if self._rt_kit is kit:
                        self._rt_kit = None
                _rt.refuse(kit, why, slow=True)
                self.complain('real-time navigation stopped: ' + why)
            if engine is not None:
                try:
                    engine.tag_redraw()
                except Exception:                               # noqa: BLE001
                    pass
            return True
        if held:
            # the kit itself failed: it is not tried again, and the
            # reason is printed once
            with self.lock:
                if self._rt_kit is kit:
                    self._rt_kit = None
                if not getattr(kit, 'declined', False) \
                        and not getattr(kit, 'timeout', False):
                    # R255 (third review): the driver was asked and the
                    # frame failed, so the target may be half drawn over
                    # the view its key names, and texture() shows the
                    # target whenever that view comes back
                    self._rt_key = None
            self._rt_drop(kit)
            why = str(info).splitlines()[0] if info else 'unknown'
            _rt.LAST.update(status='refused', why=why)
            self.complain('real-time navigation stopped: ' + why
                          + '. The standard road draws the view',
                          str(info) if '\n' in str(info) else '')
        self.kick(engine, standard=True)
        return False

    def _rt_arm(self, rec, facts, settings, version, picture=None,
                scene=None, camera=None, stand=None):
        """Turn a finished refine's device record into a kit (or audit
        the armed one against it). WORKER THREAD, pipeline held: every
        driver call inside crosses to the main thread like the frame's
        own did. Never raises.

        R255 (field): `picture` is the refine as parked, of `scene` under
        `camera`. Where the exact road refuses the frame, moving frames
        are re-projected from it (realtime.arm), and the re-projector
        sits where a kit sits. `rec` None with `stand` (the standing
        refusal): the refine was not recorded, and only the
        re-projector is armed (realtime.arm_plain)."""
        try:
            from .gpu import device as _dev
            from .gpu import realtime as _rt
            W, H = int(settings.resolution_x), int(settings.resolution_y)
            with self.lock:
                prior = self._rt_kit
                keep = (prior is not None and self._rt_version == version
                        and prior.usable(W, H))
                # nothing draws with a kit while it is audited
                self._rt_kit = None
                out = self._rt_out
            if prior is not None and not keep:
                self._rt_drop(prior)
                prior = None
            if out is None or getattr(out, 'offscreen', None) is None \
                    or (out.width, out.height) != (W, H):
                # the motion frames' own target, at the frame's size. The
                # replaced one may be on screen: it goes back the way a
                # frame without a readback must (device.retire_target)
                with self.lock:
                    self._rt_show = False
                    self._rt_tex = None
                    self._rt_key = None
                    self._rt_out = None
                _dev.retire_target(out)
                out = _dev.Target(W, H)
                with self.lock:
                    self._rt_out = out
            scn = None
            if scene is not None:
                scn = copy.copy(scene)
                if camera is not None:
                    scn.camera = camera
                scn.settings = settings
            if rec is None:
                kit, _why = _rt.arm_plain(scn, settings, picture, out,
                                          stand, prior=prior)
            else:
                kit, _why = _rt.arm(rec, facts[0], facts[1], out,
                                    prior=prior, picture=picture, scene=scn)
            with self.lock:
                # the trial drew into the target: whatever view it held
                # is gone
                self._rt_key = None
                if kit is not None and version == self.version:
                    self._rt_kit, self._rt_version = kit, version
                    kit = None
                if rec is not None and _rt.standing(_why):
                    # R255 (review): refused for what the scene state IS
                    # (a transparent film, Near Clip: Reject, glass).
                    # Every refine of this version would be recorded --
                    # each hidden material's pass drawn -- to hear the
                    # same answer: not recorded again until the scene or
                    # a setting changes (_render). R255 (field): also
                    # when a re-projector armed in its place -- it is
                    # extended from the unrecorded refines
                    self._rt_stand = (version, _why)
            self._rt_drop(kit)        # armed for a scene that moved on
        except Exception:                                       # noqa: BLE001
            import traceback
            self.complain('arming real-time navigation failed',
                          traceback.format_exc())

    # ---------------------------------------------------------- worker thread
    def _render(self, engine, scene, settings, camera, w, h, key, version,
                draft=False, rect=None):
        holding = False
        # R253: the render rect (region fractions + the camera-frame
        # flag) -- the per-frame settings copy carries it as Blender's
        # own border fields, render() shades the rect only, and in
        # camera-frame mode the worker crops BEFORE the post chain and
        # parks where the frame goes
        frame_only = bool(rect[4]) if (rect is not None and len(rect) > 4) \
            else False
        frame_rect = None
        try:
            # a fresh copy per frame: the stored settings object must not
            # accumulate this frame's resolution or device decisions
            stored = settings
            settings = stored.copy()
            settings._viewport = getattr(stored, '_viewport', True)
            settings._viewport_stats = getattr(stored, '_viewport_stats',
                                               False)
            scale = max(int(getattr(settings, 'preview_scale', 1)), 1)
            if draft:
                orbit = int(getattr(settings, 'orbit_scale', 0) or 0)
                if orbit > 0:
                    # the user chose their motion pixel size outright
                    scale = orbit
                else:
                    scale *= DRAFT_FACTOR
                    # Auto: a draft exists to keep MOTION fluid, so it
                    # gets a pixel BUDGET, not a fixed divisor. At
                    # Pixel Size X1 a half-res draft of a 1409x577
                    # region is 204k pixels -- measured at ~0.5-1 s a
                    # frame on the real file, a 1-2 fps slideshow the
                    # field called 'incredibly laggy'. The divisor
                    # grows until the draft fits the budget; the
                    # REFINE still honours the user's pixel size
                    # exactly, so rest quality is untouched
                    while (max(int(w) // scale, 4)
                           * max(int(h) // scale, 4)) > DRAFT_BUDGET_PX:
                        scale += 1
                # R254: draft-sized shadow maps. A draft shrinks the
                # picture and a traced shadow shrinks with it, but a
                # moved lamp re-baked its maps at full size on every
                # draft -- a 131x86 picture paying for six 512 (or 2048)
                # cube faces was most of each drag step. The draft's
                # maps follow its pixels: half the side at twice the
                # refine's pixel size, a quarter at four times or more.
                # The Softness is in TEXELS, so it shrinks with the map
                # and the blur keeps its world width. The divisor rides
                # this frame's settings copy only (core/lights._map_size;
                # RenderSettings.copy carries it through the roads inside
                # the frame): draft and refine maps are separate cache
                # entries, and the refine and every F12 keep their own.
                # Only where it makes the draft's bake cheaper: on a
                # mesh whose bake follows the TRIANGLE count a smaller
                # map costs the same, and the refine -- which used to be
                # served the draft's full-size map -- would pay a second
                # bake for nothing (core/lights.draft_map_divisor)
                rel = scale // max(int(getattr(settings, 'preview_scale',
                                               1)), 1)
                from .core import lights as _lights
                div = _lights.draft_map_divisor(scene, settings, rel)
                if div > 1:
                    settings._shadow_map_div = div
                    settings.shadow_softness = \
                        float(settings.shadow_softness) / div
            settings.resolution_x = max(int(w) // scale, 4)
            settings.resolution_y = max(int(h) // scale, 4)
            if rect is not None:
                settings.use_border = True
                settings.border_min_x = float(rect[0])
                settings.border_min_y = float(rect[1])
                settings.border_max_x = float(rect[2])
                settings.border_max_y = float(rect[3])
            else:
                settings.use_border = False
            if camera is not None:
                scene.camera = camera
            scene.settings = settings

            def _post(img_in, stx):
                """The post chain for this frame: whole-region (border
                mode: the rect is a window onto the region's render, the
                patterns stay anchored to the region) or, in camera-frame
                mode, over the CROPPED frame so the frame's own corner is
                the pattern origin exactly as an F12 of the frame"""
                flares = getattr(scene, 'last_flares', None)
                # R254: the screen-space light shafts (a Sun's only
                # volumetric effect) were F12-only -- the render computed
                # the sources and this call never passed them. A refine
                # draws them through the proxy march; a draft, which
                # exists to keep motion fluid, does not
                shafts = None if draft else getattr(scene, 'last_shafts',
                                                    None)
                cvg = getattr(scene, 'last_cvg', None)   # R251 C001
                tsize = (stx.resolution_x, stx.resolution_y)
                rp = core_render.region_pixels(stx, stx.resolution_x,
                                               stx.resolution_y) \
                    if frame_only else None
                if rp is not None:
                    x0, y0, x1, y1 = rp
                    W0, H0 = int(stx.resolution_x), int(stx.resolution_y)
                    img_in = np.ascontiguousarray(img_in[y0:y1, x0:x1])
                    if cvg is not None and getattr(cvg, 'shape', (0, 0))[:2] \
                            == (H0, W0):
                        cvg = np.ascontiguousarray(cvg[y0:y1, x0:x1])
                    elif cvg is not None:
                        cvg = None
                    if flares:
                        # ndc sources through the crop (post maps ndc
                        # onto (size - 1), the sources' own convention)
                        bw, bh = x1 - x0, y1 - y0
                        moved = []
                        for src in flares:
                            try:
                                s2 = dict(src)
                                sx = (float(s2['x']) * 0.5 + 0.5) * (W0 - 1) - x0
                                sy = (float(s2['y']) * 0.5 + 0.5) * (H0 - 1) - y0
                                s2['x'] = (sx / max(bw - 1, 1)) * 2.0 - 1.0
                                s2['y'] = (sy / max(bh - 1, 1)) * 2.0 - 1.0
                                moved.append(s2)
                            except Exception:                   # noqa: BLE001
                                moved.append(src)
                        flares = moved
                    shafts = crop_shaft_sources(shafts, (W0, H0), rp)
                    tsize = (x1 - x0, y1 - y0)
                    try:
                        from .gpu import frame as _FRc
                        # the resident frame is region-sized; the crop is
                        # a CPU edit, named
                        _FRc.edited(stx, 'camera frame crop')
                    except Exception:                           # noqa: BLE001
                        pass
                out = post.process(img_in, stx,
                                   frame=getattr(scene, 'frame', 0),
                                   cvg=cvg,
                                   coverage=None,
                                   seed=getattr(stx, 'seed', 0),
                                   target_size=tsize,
                                   # R195: the per-lamp flares draw in the
                                   # rendered viewport too -- the field set
                                   # the dial, looked exactly here, and saw
                                   # nothing because this call never passed
                                   # the sources the render had computed
                                   flare_sources=flares,
                                   shaft_sources=shafts,
                                   shaft_proxy=SHAFT_PROXY_PX)
                return out, rp

            wants_gpu = str(getattr(settings, 'render_device',
                                    'CPU')).upper() == 'GPU'
            if wants_gpu:
                holding = marshal.PIPELINE.acquire(blocking=False)
                if not holding and _RT_SLICE[0] > 0:
                    # R255: the holder is another viewport's real-time
                    # frame on the main thread -- one slice, not a
                    # render. Waiting it out keeps this frame on the
                    # driver (and recordable); nothing the slice does
                    # waits for a worker, so the wait cannot lock
                    holding = marshal.PIPELINE.acquire(
                        timeout=RT_SLICE_WAIT)
                if holding:
                    marshal.enable()
                    # bursts cross to the main thread via the marshal's
                    # TIMER pump, between redraws -- never inside a draw
                    # callback. 1.25.89-.91 ran them inside view_draw and
                    # the whole scene flashed rapidly whenever bursts
                    # streamed (motion AND refines); the field called it
                    # a seizure risk. The pump model never flashed.
                else:
                    # an F12 or the self-test is on the driver: this one
                    # frame renders on the CPU rather than racing it
                    settings.render_device = 'CPU'
                    self.complain(
                        'the driver is busy with another render -- '
                        'viewport frames shade on the CPU until it '
                        'finishes')
            self.last_engaged = ('GPU' if wants_gpu and holding else 'CPU')

            def tick(_frac, _msg):
                if self.abort:
                    raise Cancelled()

            t0 = time.perf_counter()
            try:
                from . import fault_note
                fault_note(
                    f'viewport render started '
                    f'({settings.resolution_x}x{settings.resolution_y} '
                    f'device={getattr(settings, "render_device", "?")} '
                    f'{"draft" if draft else "refine"})', key='vp-start')
            except Exception:                                   # noqa: BLE001
                pass
            marshal.acct_reset()      # per-frame crossing/wait accounting
            settings._keep_gpu_frame = True     # R250: for the post chain
            # R255: a whole-region refine on the driver is RECORDED at
            # the device boundary -- every upload, target, draw and
            # readback, in order -- and that record is what the hardware
            # replays under a moving camera (gpu/realtime.py). Nothing of
            # the frame itself changes but one thing: a recorded frame
            # draws the pass of every material, on screen or not, because
            # the next camera may look at any of them
            rec = None
            rt_facts = None
            stood = None
            if not draft and rect is None and holding and \
                    self.last_engaged == 'GPU':
                try:
                    from .gpu import device as _rdev
                    from .gpu import realtime as _rt
                    stand = self._rt_stand
                    if stand is not None and stand[0] != version:
                        stand = self._rt_stand = None
                    if stand is not None:
                        # this scene state is refused whatever the view
                        # (_rt_arm): the frame is the unrecorded one,
                        # and the panel keeps the reason
                        _rt.said_standing(stand[1], settings)
                        if _rt.enabled(settings):
                            stood = stand[1]
                    elif _rt.enabled(settings):
                        post.LAST_CHAIN.clear()
                        rec = _rdev.record_begin()
                except Exception:                               # noqa: BLE001
                    rec = None
            elif not draft and rect is not None and holding and \
                    self.last_engaged == 'GPU':
                try:
                    # R255 (review): not recorded, and said
                    from .gpu import realtime as _rt
                    _rt.said_region(frame_only, settings)
                except Exception:                               # noqa: BLE001
                    pass
            try:
                img = core_render.render(scene, settings, progress=tick)
                try:
                    from . import fault_note
                    # splits the crash window: a fatal AFTER this line is
                    # in post/guard/park on the worker's own arrays; a
                    # fatal between 'readback completed' and this line is
                    # inside the render's GPU stage or its return to the
                    # worker
                    fault_note('render returned to the worker '
                               f'({self.last_engaged})', key='vp-back',
                               limit=3)
                except Exception:                               # noqa: BLE001
                    pass
                img, _rp = _post(img, settings)
                if rec is not None:
                    from .gpu import frame as _FRr
                    rt_facts = (dict(_FRr.LAST), dict(post.LAST_CHAIN))
            finally:
                if rec is not None:
                    try:
                        _rdev.record_end()
                    except Exception:                           # noqa: BLE001
                        rec = None
            if _rp is not None:
                frame_rect = (_rp[0] / float(settings.resolution_x),
                              _rp[1] / float(settings.resolution_y),
                              _rp[2] / float(settings.resolution_x),
                              _rp[3] / float(settings.resolution_y))

            def _measure(img_m, stx):
                """R253: the black guard measures the RECT only -- a
                border frame is zero outside by contract, and a border
                change must never read as a blackout"""
                if rect is None or frame_only:
                    return _black_measure(img_m)
                rp2 = core_render.region_pixels(stx, img_m.shape[1],
                                                img_m.shape[0])
                if rp2 is None:
                    return _black_measure(img_m)
                return _black_measure(img_m[rp2[1]:rp2[3], rp2[0]:rp2[2]])
            # THE BLACK-FRAME GUARD (a field instrument). The field's
            # "materials randomly turning pure black" was found at its
            # root in R248: the GPU plan cached passes only for the
            # materials on screen at its first frame, and a material
            # that came into view later had no pass and stayed at the
            # target's cleared zero (gpu/shade.py: a plan now covers
            # every material, a hit lacking one re-plans, and a pixel
            # no pass wrote refuses the frame by name). The guard stays
            # as the instrument it was: a GPU frame whose black fraction
            # JUMPS against the previous parked frame of the same view
            # is re-shaded on the CPU (kept, so a flash never reaches
            # the screen) and counted, with one console line naming the
            # event -- paste it. A legitimately dark scene converges and
            # costs at most one spurious CPU frame at a hard cut.
            if self.last_engaged == 'GPU':
                blk, tiles = _measure(img, settings)
                prev = self._black_prev
                ptiles = self._black_tiles_prev
                flips = 0
                if ptiles is not None and tiles is not None and \
                        ptiles.shape == tiles.shape and \
                        self._black_key == key:
                    # a MATERIAL-sized blackout can sit under any
                    # whole-frame threshold: count TILES that flipped
                    # from mostly-lit to near-black. ONLY against a frame
                    # of the SAME VIEW -- across a moving camera, tiles
                    # flip legitimately as content crosses the frame, and
                    # an ungated tile guard would misfire on every orbit
                    flips = int(((ptiles < 0.5) & (tiles > 0.9)).sum())
                # R255 (review): real-time frames ran since `prev` was
                # measured (see _rt_step) -- it is no neighbour of this one
                moved = self._black_moved
                self._black_moved = False
                jumped = prev is not None and not moved \
                    and blk - prev > 0.20
                # THE FIRST-FRAME HOLE, closed: with no previous frame to
                # compare against, a 100%-black first GPU frame parked
                # unchallenged -- and a session that crashes or is closed
                # before frame two shows the user NOTHING, ever. The
                # field lived inside this hole for an entire arc: every
                # session was a first frame. A first GPU frame that is
                # near-TOTALLY black re-shades on the CPU like any other
                # guard hit; a legitimately empty scene re-shades once,
                # comes back just as black, and converges.
                first_black = prev is None and blk >= 0.97
                if jumped or flips >= 2 or first_black:
                    self.guard_count += 1
                    why = (f'{blk * 100.0:.0f}% black on the very first '
                           'GPU frame' if first_black else
                           f'{blk * 100.0:.0f}% black where the previous '
                           f'frame was {(prev or 0.0) * 100.0:.0f}%'
                           if jumped else
                           f'{flips} regions newly black')
                    print(f'[Halcyon viewport] a GPU frame came back '
                          f'{why} -- re-shaded on '
                          f'the CPU and kept (guard #{self.guard_count}, '
                          f'{"draft" if draft else "refine"} '
                          f'{settings.resolution_x}x'
                          f'{settings.resolution_y}). Paste this line.')
                    retry = settings.copy()
                    retry._viewport = getattr(settings, '_viewport', True)
                    retry._viewport_stats = False
                    retry.render_device = 'CPU'
                    scene.settings = retry
                    img = core_render.render(scene, retry, progress=tick)
                    img, _rp = _post(img, retry)
                    self.last_engaged = 'CPU (guard)'
                    rec = None        # R255: nothing of a guarded frame
                    stood = None
                    blk, tiles = _measure(img, retry)
                self._black_prev = blk
                self._black_tiles_prev = tiles
                self._black_key = key
            else:
                self._black_prev, self._black_tiles_prev = \
                    _measure(img, settings)
                self._black_key = key
                self._black_moved = False
            stats_on = getattr(settings, '_viewport_stats', False)
            if not draft and (stats_on or not self._split_said):
                # the split prints for the FIRST refine of a session
                # even without Show Stats: the one line that names the
                # slow stage must not depend on a toggle nobody found
                self._split_said = True
                if stats_on:
                    print(f'[Halcyon viewport] refine '
                          f'{settings.resolution_x}x'
                          f'{settings.resolution_y} '
                          f'in {time.perf_counter() - t0:.2f}s on '
                          f'{self.last_engaged} '
                          f'(census: {_REDRAW["flags"]} redraw flags, '
                          f'guard {self.guard_count})')
                # the field's performance instrument: where the frame's
                # milliseconds actually went. Same doctrine as the crash
                # milestones -- one pasted line beats a round of guessing
                try:
                    parts = []
                    from .gpu.shade import LAST_TIMINGS as _LT
                    for k in ('plan_ms', 'pack_upload_ms', 'draw_read_ms',
                              'reflect_ms', 'composite_ms'):
                        if _LT.get(k):
                            parts.append(f"{k[:-3]} {float(_LT[k]):.0f}")
                    if _LT.get('burst_draw_ms') or \
                            _LT.get('burst_read_ms'):
                        # R175b: submission vs GPU-execution halves of
                        # the draw burst, measured inside the crossing
                        parts.append(
                            f"burst "
                            f"{float(_LT.get('burst_draw_ms', 0.0)):.0f}"
                            f"+{float(_LT.get('burst_read_ms', 0.0)):.0f}")
                    if _LT.get('compile_ms'):
                        # the 45-second first refine, named: driver
                        # shader compilation, once per plan
                        parts.append(
                            f"COMPILE {int(_LT.get('compile_n', 0))}x "
                            f"{float(_LT['compile_ms']):.0f}")
                    from .gpu.craster import LAST_RASTER as _LR
                    rtot = sum(float(v) for v in _LR.values()
                               if isinstance(v, (int, float)))
                    if rtot:
                        parts.append(f'raster {rtot:.0f}')
                    # R171: whether THIS refine's rasterisation came from
                    # the G-buffer cache, and if not, which key component
                    # (or gate) broke it -- the field misses, the
                    # headless twin hits, and this word is the difference
                    from .core.render import _GBUF_STATS as _GS
                    if _GS.get('last'):
                        parts.append(f"gbuf {_GS['last']}")
                    # R172: the LAST export's split, viewport edition --
                    # F12 already prints it; the viewport's own
                    # view_update exports were invisible, and whether
                    # THEY hit the mesh cache is half the field question
                    from . import export as _EXP
                    _es = getattr(_EXP, 'EXPORT_SPLIT', None) or {}
                    if _es.get('total_ms'):
                        _d = ''
                        if _es.get('dirt_all'):
                            _d = f" dirt ALL({_es['dirt_all']})"
                        elif _es.get('dirt_n'):
                            _d = f" dirt {int(_es['dirt_n'])}u"
                        parts.append(
                            f"export meshes {int(_es.get('meshes', 0))}x "
                            f"{_es.get('mesh_ms', 0.0):.0f}"
                            f" (+{int(_es.get('cached', 0))} cached)"
                            + _d)
                    acct = marshal.acct()
                    if acct.get('crossings'):
                        wait = max(acct['wall_ms'] - acct['exec_ms'], 0.0)
                        parts.append(
                            f"marshal {acct['crossings']}x "
                            f"exec {acct['exec_ms']:.0f} wait {wait:.0f}")
                    if parts:
                        print('[Halcyon viewport] split (ms): '
                              + ', '.join(parts) + '. Paste this line.')
                except Exception:                               # noqa: BLE001
                    pass
            img = np.asarray(img, np.float32)
            if img.ndim != 3 or img.shape[2] not in (3, 4):
                raise ValueError(f'viewport frame has shape {img.shape}')
            if img.shape[2] == 3:
                img = np.concatenate(
                    [img, np.ones(img.shape[:2] + (1,), np.float32)], 2)
            img = _scrubbed(img)
            arming = (rec is not None and rt_facts is not None) \
                or stood is not None
            with self.lock:
                self.frame = img
                self.frame_rect = frame_rect
                self.done_key = (key, version, draft)
                self._rt_show = False     # the newest picture is this one
                # R255: a recorded refine keeps the worker busy while its
                # record becomes a real-time kit -- the pipeline is held,
                # and no frame of either road may start under it
                if not arming:
                    self.busy = False
            try:
                from . import fault_note
                blk_pct = (self._black_prev or 0.0) * 100.0
                fault_note(
                    f'viewport frame parked '
                    f'({settings.resolution_x}x{settings.resolution_y} '
                    f'{"draft" if draft else "refine"} on '
                    f'{self.last_engaged}, {blk_pct:.0f}% black)',
                    key='vp-frame')
            except Exception:                                   # noqa: BLE001
                pass
            if arming:
                # the refine goes to the screen now; the kit is tried
                # behind it
                self._request_redraw(engine)
                try:
                    if rec is not None and rt_facts is not None:
                        self._rt_arm(rec, rt_facts, settings, version,
                                     picture=img, scene=scene,
                                     camera=camera)
                    else:
                        # R255 (field): not recorded (the refusal stands),
                        # re-projected all the same
                        self._rt_arm(None, None, settings, version,
                                     picture=img, scene=scene,
                                     camera=camera, stand=stood)
                finally:
                    with self.lock:
                        self.busy = False
        except Cancelled:
            with self.lock:
                self.busy = False     # the next draw kicks the newer view
        except Exception:                                       # noqa: BLE001
            import traceback
            with self.lock:
                self.busy = False
            self.complain('the viewport render failed',
                          traceback.format_exc())
        finally:
            try:
                from .gpu import frame as _FR
                _FR.release(settings)     # R250: nothing stays resident
            except Exception:                                   # noqa: BLE001
                pass
            if holding:
                marshal.disable()
                marshal.PIPELINE.release()
        self._request_redraw(engine)

    @staticmethod
    def _request_redraw(engine):
        """Ask the UI to draw again, from off the main thread.

        FLAG-ONLY since 1.25.90: the worker touches NOTHING of bpy --
        not tag_redraw (removed in .89), not even timers.register (a
        per-frame/per-burst registration from the worker was the last
        cross-thread bpy call standing, and the context-state flood
        outlived every other theory). The flag is read by ONE persistent
        main-thread poll started in view_draw.
        """
        if engine is None:
            return
        request_redraw_flag(engine)

    # ------------------------------------------------------------ draw thread
    def texture(self, gpu):
        """The newest frame as a GPUTexture, rebuilt only when it changed.

        The REPLACED texture is never dropped here: the previous redraw's
        display-space draw of it may still sit queued in Blender's Vulkan
        render graph, and destroying it mid-flight is a driver access
        violation at the next swap (the field crash, verbatim: nvoglv64
        under vkCmdPipelineBarrier the moment rendered view opened on a
        heavy scene -- a refine burst churns several of these a second).
        It parks in the SCREEN grave and releases only after a full
        swapchain depth of later redraws (device.draw_tick) -- readback
        epochs never retire it, because a readback proves our offscreen
        subgraph flushed, not Blender's screen-draw stream. And nothing
        collects HERE: this runs inside the draw callback, mid-recording,
        the worst possible moment to hand the driver a free().
        """
        from .gpu import device as _dev
        with self.lock:
            # R255 (third review): the target is shown when it holds THIS
            # very view at this scene version, not only while `_rt_show`
            # is up. kick() raised that flag again only with a kit armed
            # and no worker busy, and the Viewport drops its kit at every
            # frame the kit hands back: at rest on the view the hardware
            # had drawn, after a move across a flip of the lobe vote, the
            # screen was another view's 40 x 30 draft until the refine
            # parked (4,800 of 4,800 pixels off this view's frame), and
            # with a worker busy, the draft of a view visited in between
            # (1,942 of 4,800)
            rk, wanted = self._rt_key, self.wanted
            here = (rk is not None and wanted is not None
                    and rk == (wanted[0], self.version))
            if (self._rt_show or here) and self._rt_tex is not None \
                    and not self._parked_is_wanted():
                # R255: the newest picture is a real-time frame, and it
                # never left the GPU -- the blit reads the target the
                # hardware drew it into
                self._blit = None
                return self._rt_tex
            frame = self.frame
            self._blit = self.frame_rect
        of = self._tex_of
        if self._tex is not None and of is not None and of() is frame:
            return self._tex
        ih, iw = frame.shape[:2]
        flat = np.ascontiguousarray(frame.ravel())
        try:
            buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat)
        except (TypeError, ValueError):
            buf = gpu.types.Buffer('FLOAT', flat.shape[0], flat.tolist())
        _dev.bury_screen(self._tex)
        self._tex = gpu.types.GPUTexture((iw, ih), format='RGBA32F', data=buf)
        self._tex_of = _frame_ref(frame)
        # the upload's SOURCE rides the same redraw clock as the texture:
        # Vulkan records, and if the backend consumes staging data at
        # flush, `flat`/`buf` dying at return would hand the deferred
        # upload freed pages
        _dev.bury_screen((flat, buf))
        return self._tex

    def _parked_is_wanted(self):
        """Called under the lock, with a real-time frame newer than the
        parked one: True when the PARKED frame is still the picture to
        show.

        R255 (review). kick() starts nothing on a view whose full frame
        is parked, and that is every view that comes back to where it
        rested -- a numpad view toggled away and back, a fly cancelled,
        Esc after playback. The hardware frame of the view it came back
        FROM stayed on the screen, at rest, until something else changed
        (2,113 of 4,800 pixels in the review's run), and it stayed while
        a worker was busy too, where kick() is not even asked. So the
        draw side says which picture is this view's: a parked refine of
        the wanted view at this scene version always; any other parked
        frame of the wanted view (a draft, a frame from before an edit)
        unless the hardware frame is of this very view, which is the
        same view at the full size."""
        done, wanted = self.done_key, self.wanted
        if done is None or wanted is None or done[0] != wanted[0]:
            return False
        if not done[2] and done[1] == self.version:
            return True
        rk = self._rt_key
        return rk is None or rk[0] != done[0]

    def blit_rect(self):
        """Where the picture texture() JUST returned goes on the region:
        the parked frame's rect (camera-frame mode), or None for the
        whole region -- which a real-time frame always is. Read with the
        picture, under one lock, so a frame parking between the two
        calls cannot pair one picture with the other's rect."""
        return self._blit

    @staticmethod
    def placeholder_color(depsgraph):
        """The flat fill's colour: the world's, else near-black."""
        col = (0.02, 0.02, 0.025, 1.0)
        sc = getattr(depsgraph, 'scene', None)
        world = getattr(sc, 'world', None)
        if world is not None:
            try:
                c = world.color
                col = (float(c[0]), float(c[1]), float(c[2]), 1.0)
            except Exception:                                   # noqa: BLE001
                pass
        return col

    def clear_region(self, depsgraph):
        """R253: fill the whole region with the placeholder colour -- the
        camera-frame blit lands on top of it, so the pixels outside the
        frame show the viewport's own background (Blender's passepartout
        darkens them as usual) instead of last redraw's leftovers."""
        import gpu
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=self.placeholder_color(depsgraph))

    def draw_placeholder(self, depsgraph):
        """First frame not ready (or nothing to render): flat dark fill, so
        entering rendered mode visibly DID something while the worker runs."""
        try:
            self.clear_region(depsgraph)
        except Exception:                                       # noqa: BLE001
            import traceback
            self.complain('the placeholder draw failed',
                          traceback.format_exc())
