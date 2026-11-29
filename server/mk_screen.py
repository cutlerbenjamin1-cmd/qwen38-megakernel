"""The console's full-screen view on a terminal: panels with gauges, a chart of the reply rates and a table of the
requests instead of the scrolling log. Text mode as on a PC of the early 1990s: the VGA palette, and code page 437's
box, shade and half-block characters only."""
import collections
import errno
import math
import os
import re
import stat
import sys
import tempfile
import threading
import time
import unicodedata

from mk_log import log, secs

MIN_W, MIN_H = 80, 20  # a smaller window shows the log
KEPT_LINES = 2000  # log lines kept for the log view, and written to the terminal when the screen closes
KEPT_REQUESTS = 200
RATE_MIN = 32  # a reply of fewer tokens is left out of the decode rates' chart and mean: latency, not throughput

VGA = {"black": (0, 0, 0), "cyan": (0, 170, 170), "gray": (170, 170, 170), "dgray": (85, 85, 85),
       "lgreen": (85, 255, 85), "lcyan": (85, 255, 255), "lred": (255, 85, 85), "lmagenta": (255, 85, 255),
       "white": (255, 255, 255)}
SGR = []  # a style is an index into it


def style(fg, bg="black"):
    SGR.append("\x1b[38;2;{};{};{};48;2;{};{};{}m".format(*VGA[fg], *VGA[bg]))
    return len(SGR) - 1


TEXT, VALUE, DIM, FRAME, HEAD = style("gray"), style("white"), style("dgray"), style("cyan"), style("white")
GOOD, WARN, BAD, CYAN = style("lgreen"), style("lmagenta"), style("lred"), style("lcyan")
TITLE, KEY = style("black", "cyan"), style("white", "black")

# a request's state: what the screen calls it
BADGE = {"waiting": ("WAITING", WARN), "preparing": ("PREPARING", TEXT), "queued": ("QUEUED", WARN),
         "encode": ("IMAGES", CYAN), "prefill": ("PREFILL", CYAN), "decode": ("DECODE", GOOD), "done": ("DONE", TEXT),
         "refused": ("REFUSED", WARN), "gone": ("LEFT", WARN), "error": ("ERROR", BAD)}
# the state after each kind of event (Board.event)
STATES = {"prepare": "preparing", "request": "prefill", "encode": "encode", "prefill": "prefill", "prompt": "decode",
          "decode": "decode", "reply": "done"}
PHASES = (("thinking", "▒", CYAN), ("answer", "█", VALUE), ("tool call", "▓", WARN))
# the prompt line's cache note, as short as the screen needs it (the log has the sentence)
NOTE = re.compile(r"CACHE MISS|nothing reused|nothing cached[^:,]*|continued from there|resumed at the checkpoint at [\d,]+")
RID_LINE = re.compile(r"\[mk-server\] \d\d:\d\d:\d\d #(\d+) (.*)")
# the table's columns: (title, width, alignment, the order they go in when the window is narrow: the highest first)
COLUMNS = (("#", 5, ">", 0), ("time", 8, "<", 6), ("route", 9, "<", 5), ("prompt", 8, ">", 0), ("cached", 13, "<", 2),
           ("prefill", 11, ">", 4), ("reply", 7, ">", 0), ("tok/s", 6, ">", 0), ("drafts", 10, "<", 3),
           ("finish", 10, "<", 1), ("took", 8, ">", 1))


def clean(text):
    """one cell per character: control, format, zero-width, combining and double-width characters become '?', so that
    text from outside (a client's, a file name) reaches the terminal as plain cells, never as an escape sequence"""
    if text.isascii() and text.isprintable():  # (most text: as it is)
        return text
    return "".join(ch if ch.isprintable() and not unicodedata.combining(ch) and unicodedata.category(ch) not in ("Mn", "Me")
                   and not (0x1160 <= ord(ch) <= 0x11ff or 0xd7b0 <= ord(ch) <= 0xd7ff)  # (Hangul vowels and finals: no cell)
                   and unicodedata.east_asian_width(ch) not in "WF" else "?" for ch in text.replace("\t", " "))


def fit(text, width, align="<"):
    """text in exactly `width` cells: padded, or cut with a mark"""
    text = str(text)
    if len(text) > width:
        text = text[:width - 1] + "»" if width > 0 else ""
    return f"{text:{align}{width}}"


def short(n):
    """a count that keeps to 7 characters however large: 99,999, 123k, 1.06M"""
    return f"{n:,}" if n < 100000 else f"{n / 1e3:.0f}k" if n < 999500 else f"{n / 1e6:.2f}M" if n < 999.5e6 else f"{n / 1e9:.2f}G"


def hms(s):
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def cells(width, fractions, whole=False):
    """how many of a gauge's `width` cells each of `fractions` (of the whole, left to right) gets. Rounded down, so
    the gauge is full only at 100%; a part above zero gets a cell while one is left. whole: the fractions are shares
    of something complete (the cells left over go to the largest)"""
    out, acc, used = [], 0.0, 0
    for f in fractions:
        acc += min(max(f, 0.0), 1.0)
        n = max(min(int(acc * width + 1e-9), width) - used, 0)
        if f > 0 and n == 0 and used < width:
            n = 1
        out.append(n)
        used += n
    if whole and used < width and any(f > 0 for f in fractions):
        out[max(range(len(out)), key=lambda k: fractions[k])] += width - used
    return out


def columns(values, width, height, top=None):
    """a column chart of the last `width` values, the newest at the right edge: `height` strings, the top row first.
    Half blocks: two levels per row; a value above zero shows at least the lowest"""
    vals = list(values)[-width:] if width > 0 else []
    top = top or max(vals, default=0) or 1
    rows = [[" "] * width for _ in range(height)]
    for i, v in enumerate(vals):
        level = min(max(round(v / top * height * 2), 1 if v > 0 else 0), height * 2)
        for r in range(height):
            rows[height - 1 - r][width - len(vals) + i] = "█" if level >= 2 * r + 2 else "▄" if level == 2 * r + 1 else " "
    return ["".join(r) for r in rows]


class Canvas:
    """a screen of characters, each with a style"""

    def __init__(self, w, h, st=TEXT):
        self.w, self.h = max(w, 1), max(h, 1)
        self.ch = [[" "] * self.w for _ in range(self.h)]
        self.st = [[st] * self.w for _ in range(self.h)]

    def put(self, x, y, text, st):
        """text at (x, y), cut at the edges; returns the column after it. No cell holds a control character (rows()
        writes the cells to the terminal as they are)"""
        if not text.isprintable():
            text = clean(text)
        if 0 <= y < self.h:
            ch, sty = self.ch[y], self.st[y]
            for i, c in enumerate(text, x):
                if 0 <= i < self.w:
                    ch[i], sty[i] = c, st
        return x + len(text)

    def puts(self, x, y, parts, end):
        """parts one after another up to column `end`: each a (text, style) or a list of them that stays together. The
        first that does not fit is left out with all after it (a number cut short reads as another number); a
        (text, style, True), free text, is cut with a mark instead"""
        for part in parts:
            group = [part] if isinstance(part, tuple) else part
            if sum(len(p[0]) for p in group) > end - x:
                if len(group[0]) > 2 and end - x >= 12:
                    x = self.put(x, y, fit(group[0][0], end - x), group[0][1])
                break
            for p in group:
                x = self.put(x, y, p[0], p[1])
        return x

    def text(self):
        return ["".join(row) for row in self.ch]

    def rows(self):
        """each row as it is written to a terminal: its characters with a color sequence wherever the style changes"""
        out = []
        for ch, sty in zip(self.ch, self.st):
            parts, cur = [], None
            for c, st in zip(ch, sty):
                if st != cur:
                    parts.append(SGR[st])
                    cur = st
                parts.append(c)
            out.append("".join(parts))
        return out


def chart_step(peak, mean=0.0):
    """the tok/s of half a row of the three-row chart: a round value that puts `peak` at 6 steps, the top, or below,
    and `mean` at 5.4 or below (its line has no place at the top edge; only replies that are nearly all alike make
    the scale wider for it). The rows' middles, which the axis names, are 1, 3 and 5 steps, whole numbers (50 150
    250, 25 75 125, 20 60 100)"""
    need = max(peak / 6, mean / 5.4)
    if need <= 1:
        return 1
    mag = 10 ** math.floor(math.log10(need))
    return next(m * mag for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * mag >= need * (1 - 1e-9) and m * mag % 1 == 0)


def bar(c, x, y, width, parts, whole=False):
    """a gauge: parts [(fraction, character, style)] left to right, the rest shaded. A solid last part that ends inside
    a cell ends with a shade of its color for a quarter, a half or three quarters of the cell (a shade on black as
    the rest is: no seam), and one too small for a cell is such a shade: full only at 100%, any part above zero
    shows. A shaded part ends on a whole cell"""
    ns = cells(width, [p[0] for p in parts], whole)
    last = max((k for k, n in enumerate(ns) if n), default=None)
    end = ""
    if last is not None and not whole and parts[last][1] == "█":
        quarters = min(int(sum(min(max(p[0], 0.0), 1.0) for p in parts) * 4 * width + 1e-9), 4 * width) - 4 * sum(ns)
        if quarters < 0:  # (it has a cell for being above zero)
            ns[last] -= 1
            quarters = max(quarters + 4, 1 if sum(ns) else 2)  # (alone, the lightest shade is the empty gauge's)
        end = " ░▒▓"[quarters].strip()
    for n, (_, glyph, st) in zip(ns, parts):
        x = c.put(x, y, glyph * n, st)
    if end:
        x = c.put(x, y, end, parts[last][2])
    c.put(x, y, "░" * (width - sum(ns) - len(end)), DIM)


def rule(c, y, ends, titles=(), joints=()):
    """a line of the frame with its panels' titles: ends = left corner, line, right corner; joints [(x, character)]"""
    c.put(0, y, ends[0] + ends[1] * (c.w - 2) + ends[2], FRAME)
    for x, glyph in joints:
        c.put(x, y, glyph, FRAME)
    for x, title in titles:
        c.put(x, y, f" {title} ", HEAD)


class Req:
    """a request on the screen. Board.event sets the fields its callers name"""

    def __init__(self, rid, route, now):
        self.rid, self.route, self.t, self.state = rid, route, now, "preparing"
        self.stream, self.model, self.what, self.tok = False, "", "", 0  # what: "3 messages, 11 tools, thinking"
        self.cached = self.new = 0  # prompt tokens reused / to prefill
        self.prompted = False  # the prompt is processed (cached and new are final)
        self.pf_done = self.pf_total = 0  # the prefill's progress
        self.pf_el, self.pf_s, self.pf_rate, self.note = 0.0, None, None, ""
        self.n_gen = self.steps = self.stepped = self.drafted = self.accepted = 0
        self.el, self.phase = 0.0, {}  # the decode's seconds, its tokens by the part of the reply
        self.finish, self.took, self.slot = "", None, None
        self.text = ""  # its last log line that is not routine (an error, a refusal, a disconnect)


class Board:
    """what the screen shows, and how it is drawn (draw: a Canvas). The server reports through Console: line (every log
    line) and event (the requests' progress)."""
    FPS = 10  # frames a second while a request runs or a glide is on its way
    IDLE_FPS = 0  # frames a second otherwise; 0: once a second, for the clock
    LOAD_FPS = 4  # frames a second while the model loads (the wait's own motion; nothing is served yet)

    def __init__(self, info, clock=time.time):
        # model, url, ctx, slots, then the ready event's: drafts, exact, images, video, gauges
        self.info = {k: clean(v) if isinstance(v, str) else v for k, v in info.items()}
        self.clock = clock
        # (re-entrant: what a Board method writes to stderr while it holds the lock, a warning, comes back as a line)
        self.lock = threading.RLock()
        self.t0, self.t_ready = clock(), None
        self.live = {}  # rid -> Req, in arrival order
        self.done = collections.deque(maxlen=KEPT_REQUESTS)  # the newest first
        self.lines = collections.deque(maxlen=KEPT_LINES)
        self.notes = collections.deque(maxlen=64)  # the lines that are not a request's routine ones, with their time
        self.rates = collections.deque(maxlen=256)  # each reply's decode tok/s
        self.pf_rates = collections.deque(maxlen=256)
        self.n = dict.fromkeys(("done", "refused", "gone", "error"), 0)
        self.n_cached = self.n_new = self.n_gen = self.n_drafted = self.n_accepted = self.ctx_used = 0
        self.mode, self.scroll, self.keys = "board", 0, False
        self.g = {}  # the server's gauges as of this frame (info["gauges"])
        self.dirty = True
        self.t_frame, self.dt = None, 0.0  # the last frame's time, the seconds from it to this one
        self.eased, self.was, self.moving = {}, {}, False  # glide's values of this frame and the last

    # ---- what the server reports ----
    def line(self, text, routine=False):
        now = time.strftime("%H:%M:%S", time.localtime(self.clock()))
        with self.lock:
            for ln in map(clean, text.split("\n")):
                self.lines.append(ln)
                if self.scroll:  # (a scrolled log view stays where it is)
                    self.scroll += 1
                m = RID_LINE.match(ln)
                if not routine:
                    note = ln[len("[mk-server] "):] if ln.startswith("[mk-server] ") else f"{now} {ln}"
                    # (the ready line's settings are in the title and the bottom row)
                    self.notes.append(re.sub(r"^(\S+ ready in [\d.]+ s): .*", r"\1", note))
                    if m and int(m.group(1)) in self.live:
                        self.live[int(m.group(1))].text = m.group(2)
            self.dirty = True

    def event(self, kind, rid=0, **kw):
        """ready: the server's settings (info). A request's: arrive (route, waiting), prepare, request (stream, model,
        what, tok, queued), encode (note), prefill (new, pf_done, pf_total, pf_el, slot), prompt (cached, new, pf_s,
        pf_rate, note, slot), decode (n_gen, phase, steps, stepped, el), reply (those and drafted, accepted, finish,
        took), end (how: done, refused, gone, error). Their texts are kept cleaned: a request's model is the client's"""
        if kind not in ("decode", "prefill"):  # (the progress, 4 times a second while the engine works: numbers only)
            kw = {k: clean(v) if isinstance(v, str) else v for k, v in kw.items()}
        with self.lock:
            now = self.clock()
            self.dirty = True
            if kind == "ready":
                self.info.update(kw)
                self.t_ready = now
                return
            if kind == "arrive":
                r = self.live[rid] = Req(rid, kw["route"], now)
                r.state = "waiting" if kw.get("waiting") else "preparing"
                return
            r = self.live.get(rid)
            if r is None:
                return
            if kind == "end":
                del self.live[rid]
                how = kw.get("how", "error")
                if how == "done" and r.state != "done":  # (answered with an error inside its route: its line says which)
                    how = "refused" if re.match(r"4\d\d\b", r.text) else "error"
                r.state = how
                r.took = now - r.t  # (from its arrival: with its wait for the engine or a slot)
                self.n[r.state] += 1
                self.done.appendleft(r)
                return
            vars(r).update(kw)
            r.state = "queued" if kw.get("queued") else STATES.get(kind, r.state)
            single = not self.info.get("slots")
            if kind == "prompt":
                r.prompted = True
                self.n_cached += r.cached
                self.n_new += r.new
                if r.pf_rate:
                    self.pf_rates.append(r.pf_rate)
            if single and kind in ("request", "prompt", "decode", "reply"):
                self.ctx_used = r.tok + r.n_gen
            if kind == "reply":
                self.n_gen += r.n_gen
                self.n_drafted += r.drafted
                self.n_accepted += r.accepted
                if r.n_gen >= RATE_MIN and r.el > 0:
                    self.rates.append(r.n_gen / r.el)

    def key(self, name, page=10):
        with self.lock:
            if name == "l":
                self.mode, self.scroll = ("log" if self.mode == "board" else "board"), 0
            elif self.mode == "log":
                self.scroll = max({"up": self.scroll + 1, "down": self.scroll - 1, "pgup": self.scroll + page,
                                   "pgdn": self.scroll - page, "home": len(self.lines) * 4, "end": 0}.get(name, self.scroll), 0)
            self.dirty = True

    # ---- drawing ----
    def draw(self, w, h):
        try:  # (the server's numbers, read before the lock: a log line from there would wait for it)
            self.g = self.info["gauges"]() if self.info.get("gauges") else {}
        except Exception:
            self.g = {}
        with self.lock:
            self.dirty = False
            now = self.clock()
            self.dt = now - self.t_frame if self.t_frame is not None else 0.0
            self.t_frame, self.was, self.eased, self.moving = now, self.eased, {}, False
            c = Canvas(w, h)
            small = c.w < MIN_W or c.h < MIN_H
            self.draw_title(c)
            if small or self.mode == "log":
                self.draw_log(c)
            else:
                self.draw_board(c)
            self.draw_keys(c, small)
            return c

    def glide(self, key, value, tau=0.2):
        """`value` for a gauge or a chart, approached from what `key` had in the last frame (63% of the way in `tau`
        seconds) instead of jumped to: the server reports a request's progress 4 times a second, the screen draws more
        often. The value itself in the first frame with `key`, a second or more after the last frame, and when the
        clock stands still. Not for a number shown as text: that one is exact"""
        old = self.was.get(key)
        if old is not None and 0 < self.dt < 1 and abs(value - old) > 1e-3 * max(abs(value), abs(old), 1e-9):
            value = old + (value - old) * (1 - math.exp(-self.dt / tau))
            self.moving = True
        self.eased[key] = value
        return value

    def draw_title(self, c):
        now = self.clock()
        c.put(0, 0, " " * c.w, TITLE)
        x = c.put(0, 0, " MEGAKERNEL ", KEY) + 1
        right = f"{self.info.get('url', '')}   up {hms(now - self.t0)}   {time.strftime('%H:%M:%S', time.localtime(now))} "
        if len(right) > c.w - x:
            right = right[-10:]
        c.put(x, 0, fit(self.info.get("model", ""), max(min(c.w - x - len(right) - 1, len(self.info.get("model", ""))), 0)), TITLE)
        c.put(c.w - len(right), 0, right, TITLE)

    def draw_keys(self, c, small):
        y = c.h - 1
        c.put(0, y, " " * c.w, TITLE)
        keys = []
        if self.keys and not small:
            keys.append(("L", "Dashboard" if self.mode == "log" else "Log"))
        if self.keys and small:
            keys.append(("PgUp PgDn", "Scroll"))
        elif self.keys and self.mode == "log":
            keys += [("↑↓", "Scroll"), ("PgUp PgDn", "Page"), ("End", "Latest")]
        keys.append(("Ctrl+C", "Quit"))
        x = 0
        for key, label in keys:
            x = c.put(c.put(x, y, f" {key} ", KEY), y, f" {label} ", TITLE)
        i = self.info
        if small:
            feats = [f"dashboard from {MIN_W} x {MIN_H}"]
        else:
            feats = [f"{i['slots']} slots of {i.get('ctx') or 0:,}" if i.get("slots") else f"ctx {i.get('ctx') or 0:,}"]
            if self.t_ready is not None:
                feats.append(f"{i['drafts']} drafts per cycle" if i.get("drafts") else "no drafts")
                if i.get("exact"):
                    feats.append("exact reuse")
                if i.get("images"):
                    feats.append("images + video" if i.get("video") else "images")
        while len(feats) > 1 and len(" · ".join(feats)) > c.w - x - 2:  # (a narrow window: the first ones)
            feats.pop()
        text = " · ".join(feats) + " "
        if len(text) <= c.w - x - 1:
            c.put(c.w - len(text), y, text, TITLE)

    def draw_log(self, c):
        rows = c.h - 2
        out = []  # the last lines, wrapped: the newest first
        for ln in reversed(self.lines):
            parts = [ln[i:i + c.w] for i in range(0, len(ln), c.w)] or [""]
            out += reversed(parts)
            if len(out) >= rows + self.scroll:
                break
        self.scroll = max(min(self.scroll, len(out) - rows), 0)
        for k, ln in enumerate(reversed(out[self.scroll:self.scroll + rows])):
            c.put(0, 1 + k, ln, self.note_style(ln))

    @staticmethod
    def note_style(ln):
        low = ln.lower()
        if "error" in low or "traceback" in low or "failed" in low:
            return BAD
        if "warning" in low or "cache miss" in low or "disconnected" in low or re.search(r"#\d+ 4\d\d\b|-> 4\d\d\b", ln):
            return WARN
        return TEXT

    def draw_board(self, c):
        w, h, now = c.w, c.h, self.clock()
        slots = self.info.get("slots") or 0
        live = list(self.live.values())
        n_now = 3 if not slots else min(max(slots, 2) + 1, 6)
        while h - 13 - n_now < 3 and n_now > 3:  # (the rows left for the table and the messages)
            n_now -= 1
        free = h - 13 - n_now
        n_msg = min(max(free * 3 // 10, 2 if free > 3 else 1), 6)
        n_tab = free - n_msg
        y_req = 8 + n_now
        y_msg = y_req + 2 + n_tab
        split = min(max(w // 2, 48), w - 30)  # (the engine panel's numbers need its width first)
        for y in range(2, h - 2):
            c.put(0, y, "║", FRAME)
            c.put(w - 1, y, "║", FRAME)
        for y in range(2, 7):
            c.put(split, y, "║", FRAME)
        waiting = sum(1 for r in live if r.state in ("waiting", "queued"))
        if live:
            now_title = "Now" + (f" · {waiting} waiting" if waiting else "")
        else:
            now_title = "Last request" if self.done else "Now"
        sw = w - split - 4
        if sw < self.STATS_W:  # (the numbers' names: over their columns)
            speed = [(split + 2, "tok/s"), (split + 11, "last"), (split + 18, "mean"), (split + 25, "peak")]
        else:
            shown = max(sw - 6, 0) - len(self.decoding())
            what = f"the last {shown} replies" if len(self.rates) > shown > 0 else "a column per reply"
            titles = (f"Speed, tok/s ({what}, white: running)", f"Speed, tok/s ({what})")
            speed = [(split + 2, next((t for t in titles if len(t) + 4 <= sw), "Speed, tok/s"))]
        rule(c, 1, "╔═╗", [(2, "Engine, since start")] + speed, [(split, "╦")])
        rule(c, 7, "╠═╣", [(2, now_title)], [(split, "╩")])
        rule(c, y_req, "╠═╣", [(2, "Requests")])
        rule(c, y_msg, "╠═╣", [(2, "Messages")])
        rule(c, h - 2, "╚═╝")
        self.draw_engine(c, 2, split - 3, slots, live, waiting)
        self.draw_speed(c, split + 2, w - split - 4)
        self.draw_now(c, 8, n_now, slots, live, now)
        self.draw_table(c, y_req + 1, n_tab)
        for k, ln in enumerate(list(self.notes)[-n_msg:]):
            c.put(2, y_msg + 1 + k, fit(ln, w - 4), self.note_style(ln))

    @staticmethod
    def gauge(c, x, y, width, label, parts, text, st=VALUE):
        """a label, a bar and its numbers on one row (the bars of a panel are one width: its numbers get 26 cells)"""
        c.put(x, y, label, TEXT)
        bw = min(max(width - 36, 6), 24)
        bar(c, x + 9, y, bw, parts)
        c.put(x + 10 + bw, y, fit(text, max(width - 10 - bw, 0)), st)

    def draw_engine(self, c, x, width, slots, live, waiting):
        g, ctx = self.g, self.info.get("ctx") or 0
        if slots:
            busy = sum(1 for r in live if r.state in ("prefill", "decode"))
            self.gauge(c, x, 2, width, "Slots", [(self.glide("slots", busy / slots), "█", GOOD)],
                       f"{busy} of {slots} busy, {waiting} waiting")
        else:
            f = self.ctx_used / ctx if ctx else 0.0
            self.gauge(c, x, 2, width, "Context", [(self.glide("ctx", f), "█", GOOD if f < 0.7 else WARN if f < 0.9 else BAD)],
                       f"{self.ctx_used:,} / {ctx:,}  {100 * f:.0f}%")
        total = self.n_cached + self.n_new
        if total:
            self.gauge(c, x, 3, width, "Cache", [(self.glide("cache", self.n_cached / total), "▓", CYAN)],
                       f"{100 * self.n_cached / total:.0f}% of {short(total)} tok reused")
        else:
            self.gauge(c, x, 3, width, "Cache", [], "no prompts yet", TEXT)
        if self.n_drafted:
            self.gauge(c, x, 4, width, "Drafts", [(self.glide("drafts", self.n_accepted / self.n_drafted), "█", GOOD)],
                       f"{100 * self.n_accepted / self.n_drafted:.0f}% of {short(self.n_drafted)} accepted")
        else:
            self.gauge(c, x, 4, width, "Drafts", [], "none yet" if self.info.get("drafts") or self.t_ready is None else "off", TEXT)
        if g.get("store_mib"):
            used = g.get("store_used", 0) / 2**20
            self.gauge(c, x, 5, width, "Parked", [(self.glide("parked", used / g["store_mib"]), "█", CYAN)],
                       f"{g.get('parked', 0)} parked, {used / 1024:.1f} / {g['store_mib'] / 1024:.3g} GiB")
        else:
            c.put(x, 5, "Output", TEXT)
            c.put(x + 9, 5, fit(f"{short(self.n_gen)} tok generated", max(width - 9, 0)), VALUE)
        c.put(x, 6, "Requests", TEXT)
        here = [(f"{len(live) - waiting} running", GOOD)] if len(live) - waiting else []
        if waiting:
            here.append((f"{waiting} waiting", WARN))
        ended = [(f"{self.n[key]} {label}", st) for key, label, st in
                 (("error", "failed", BAD), ("refused", "refused", WARN), ("gone", "left", WARN)) if self.n[key]]
        # (a narrow panel: closer together, then the ones the Now panel does not show first)
        for rest, gap in ((here + ended, "  "), (here + ended, " "), (ended + here, " ")):
            parts = [(f"{self.n['done']} done", VALUE)] + [(gap + text, st) for text, st in rest]
            if sum(len(p[0]) for p in parts) <= width - 9:
                break
        c.puts(x + 9, 6, parts, x + width)

    STATS_W = 44  # the Speed panel's width from which its numbers have their names beside them

    def decoding(self):
        """the requests whose reply is long enough for a rate so far: the chart's white columns"""
        return [r for r in self.live.values() if r.state == "decode" and r.n_gen >= RATE_MIN and r.el > 0]

    def stats(self, c, x, y, width, label, vals, fmt):
        """last, mean and peak on a row; in a narrow panel three columns under those names in its title"""
        parts = [(label, TEXT)]
        if vals and width < self.STATS_W:
            c.put(x, y, label, TEXT)
            for k, v in enumerate((vals[-1], sum(vals) / len(vals), max(vals))):
                c.put(x + 7 + 7 * k, y, f"{format(v, fmt):>7}"[-7:], VALUE)
            return
        if vals:
            for name, v in (("last", vals[-1]), ("mean", sum(vals) / len(vals)), ("peak", max(vals))):
                parts.append([(f"  {name} ", TEXT), (format(v, fmt), VALUE)])
        else:
            parts.append(("  none yet", TEXT))
        c.puts(x, y, parts, x + width)

    def draw_speed(self, c, x, width):
        rates = list(self.rates)
        self.stats(c, x, 2, width, "Decode ", rates, ".1f")
        self.chart(c, x, 3, width, rates)
        self.stats(c, x, 6, width, "Prefill", list(self.pf_rates), ",.0f")

    def chart(self, c, x, y, width, rates):
        """the decode rates on three rows: a column for each reply, the newest at the right, then a white one for each
        reply being written, at its rate so far. Half blocks: a row is two steps of the scale, the axis names the
        rate at each row's middle, where its tick and a half block's top are, and the floor is zero. The line is the
        replies' mean, at the nearest step as the columns are. The scale covers all the rates the numbers above are
        of, so it seldom changes"""
        live = [self.glide(("rate", r.rid), r.n_gen / r.el) for r in self.decoding()]
        pw = max(width - 6, 0)
        step = chart_step(max(rates + live, default=0), sum(rates) / len(rates) if rates else 0.0)
        pitch = next((p for p in (3, 2) if (len(rates) + len(live)) * p - 1 <= pw), 1)  # (wide, with a gap, while all fit)
        vals = [v if k < max(pitch - 1, 1) else 0 for v in rates + live for k in range(pitch)][:-1 if pitch > 1 else None]
        x_live = x + 6 + pw - (len(live) * pitch - (pitch > 1) if live else 0)
        mean = round(sum(rates) / len(rates) / step) if rates else -1
        for k, row in enumerate(columns(vals, pw, 3, 6 * step)):
            c.put(x, y + k, f"{step * (5 - 2 * k):>5.0f}" if vals else " " * 5, TEXT)
            c.put(x + 5, y + k, "┤" if vals else "│", DIM)
            if mean in (4 - 2 * k, 5 - 2 * k):  # (the row's foot or its middle: where a column of that level ends)
                c.put(x + 6, y + k, ("─" if mean % 2 else "_") * pw, DIM)
                if pw - len(vals) >= 8:
                    c.put(x + 7, y + k, " mean ", TEXT)
            for i, ch in enumerate(row, x + 6):
                if ch != " ":
                    c.put(i, y + k, ch, VALUE if i >= x_live else GOOD)

    def draw_now(self, c, y, n, slots, live, now):
        x, end = 2, c.w - 2
        if not live and not self.done:
            if self.t_ready is None:
                k = int((now - self.t0) * self.LOAD_FPS) % 12
                k = k if k < 7 else 12 - k
                c.puts(x, y, [("Loading the model  ", VALUE), ("░" * k + "▒▓█▓▒" + "░" * (6 - k), CYAN),
                              (f"  {secs(now - self.t0)}", TEXT)], end)
            else:
                c.puts(x, y, [(f"Ready in {secs(self.t_ready - self.t0)}.", GOOD),
                              (f" Waiting for the first request on {self.info.get('url', '')}", TEXT)], end)
            return
        if slots:
            live.sort(key=lambda r: (r.slot is None, r.slot or 0, r.rid))  # (a slot's request stays on its row)
            for k, r in enumerate(live[:n]):
                self.now_row(c, y + k, r, now)
            if len(live) > n:
                c.put(x, y + n - 1, fit(f"and {len(live) - n + 1} more", end - x), WARN)
            if not live:
                self.now_row(c, y, self.done[0], now)
            return
        # one request at a time: the one the engine works on, else the first waiting, else the last one done
        self.now_big(c, y, next((r for r in live if r.state != "waiting"), live[0] if live else self.done[0]), now)

    def prompt_bar(self, c, x, y, bw, r):
        """the prompt's bar: the cached tokens, then the prefilled ones; returns its legend as (text, style) parts"""
        tok = max(r.tok, 1)
        if r.prompted:
            bar(c, x, y, bw, [(r.cached / tok, "▓", CYAN), (r.new / tok, "█", GOOD)])
            t = [[("▓", CYAN), (f" {r.cached:,} cached  ", VALUE)]] if r.cached else []
            t.append([("█", GOOD), (f" {r.new:,} new", VALUE)])
            if r.pf_rate:
                t.append((f" at {r.pf_rate:,.0f} tok/s", VALUE))
            if r.pf_s is not None:
                t.append((f" ({secs(r.pf_s)})" if r.pf_rate else f" in {secs(r.pf_s)}", TEXT))
            note = NOTE.search(r.note)
            note = note.group().replace(" from there", "").replace("the checkpoint at ", "") if note else r.note
            return t + [(f"  {note}", BAD if note == "CACHE MISS" else TEXT)]
        if r.state == "prefill" and r.new:
            cached = r.tok - r.new
            f = r.pf_done / r.pf_total if r.pf_total else 0.0
            bar(c, x, y, bw, [(cached / tok, "▓", CYAN), (self.glide(("pf", r.rid), f) * r.new / tok, "█", GOOD)])
            t = [[("▓", CYAN), (f" {cached:,} cached  ", VALUE)]] if cached else []
            if not r.pf_total:
                return t + [[("█", GOOD), (f" {r.new:,} new", VALUE)]]
            t.append([("█", GOOD), (f" {r.pf_done:,} / {r.pf_total:,} new ({100 * f:.0f}%)", VALUE)])
            if r.pf_done and r.pf_el > 0:
                rate = r.pf_done / r.pf_el
                t += [(f"  {rate:,.0f} tok/s", VALUE), (f"  ~{secs((r.pf_total - r.pf_done) / rate)} left", TEXT)]
            return t
        bar(c, x, y, bw, [])
        return [(f"{r.tok:,} tok" if r.tok else "", TEXT)] + ([(f"  {r.note}", TEXT, True)] if r.note and r.state == "encode" else [])

    @staticmethod
    def spinner(r):
        """a request the engine works on: a dot that swells and shrinks a step with each report of its progress (4 a
        second), so it stands still when the engine does"""
        el = r.el if r.state == "decode" else r.pf_el if r.state == "prefill" else None
        return " " if el is None else "·∙■∙"[int(el * 4 + 0.5) % 4]

    def now_big(self, c, y, r, now):
        x, end = 2, c.w - 2
        badge, st = BADGE.get(r.state, (r.state.upper(), TEXT))
        timer = secs(now - r.t) if r.rid in self.live else secs(r.took or 0.0)
        c.put(end - len(timer), y, timer, VALUE)
        c.put(end - len(timer) - 4 - len(badge), y, f"{self.spinner(r)} {badge}", st)
        head = [(f"#{r.rid} {r.route}{' stream' if r.stream else ''}", HEAD)]
        if r.model:
            head.append((f" '{r.model}'", VALUE, True))
        if r.what:
            head.append((f"  {r.what}", TEXT, True))
        c.puts(x, y, head, end - len(timer) - len(badge) - 6)
        bw = min(max((end - x) // 5, 10), 32)
        tx = x + 9 + bw  # (the legends: two cells after the bars, whose characters they repeat)
        c.put(x, y + 1, "Prompt", TEXT)
        c.put(x, y + 2, "Reply", TEXT)
        c.puts(tx, y + 1, self.prompt_bar(c, x + 7, y + 1, bw, r), end)
        if r.state in ("refused", "gone", "error"):
            bar(c, x + 7, y + 2, bw, [])
            c.put(tx, y + 2, fit(r.text, max(end - tx, 0)), st)
            return
        ph = [(r.phase.get(k, 0), glyph, pst, k) for k, glyph, pst in PHASES]
        total = sum(p[0] for p in ph)
        bar(c, x + 7, y + 2, bw, [(self.glide(("part", r.rid, k), v / total), glyph, pst) for v, glyph, pst, k in ph] if total else [],
            whole=True)
        if not r.n_gen:
            return
        t = [(f"{f'{r.n_gen:,} tok':>9}", VALUE)]  # (fixed widths: what follows stays in place as the numbers grow)
        if r.n_gen > 1 and r.el > 0:
            t.append((f"  {r.n_gen / r.el:5.1f} tok/s", GOOD))
        if r.finish:
            t.append((f"  finish {r.finish}", VALUE))
        for v, glyph, pst, k in sorted(ph, key=lambda p: -p[0]):  # (the bar's legend: its largest part first)
            if v:
                t.append([("  " + glyph, pst), (f" {k} {v:,}", TEXT)])
        if r.steps:
            t.append((f"  {r.stepped / r.steps:.2f} tok/cycle", TEXT))
        if r.drafted:
            t.append((f"  drafts {100 * r.accepted / r.drafted:.0f}%", TEXT))
        c.puts(tx, y + 2, t, end)

    def now_row(self, c, y, r, now):
        """a request on one row (--agents: several run at once)"""
        x, end = 2, c.w - 2
        badge, st = BADGE.get(r.state, (r.state.upper(), TEXT))
        timer = secs(now - r.t) if r.rid in self.live else secs(r.took or 0.0)
        c.put(end - len(timer), y, timer, VALUE)
        end -= len(timer) + 2
        x = c.put(x, y, fit(f"#{r.rid}", 5), HEAD)
        x = c.put(x, y, fit(f"slot {r.slot}" if r.slot is not None else "", 7), TEXT)
        x = c.put(x, y, fit(f"{self.spinner(r)} {badge}", 12), st)
        bw = 12 if c.w >= 100 else 8
        t = self.prompt_bar(c, x, y, bw, r)
        x += bw + 2
        reply = []
        if r.n_gen:
            reply = [(" │ ", DIM), (f"{r.n_gen:,} tok", VALUE)]
            if r.n_gen > 1 and r.el > 0:
                reply.append((f"  {r.n_gen / r.el:.1f} tok/s", GOOD))
        if r.prompted:  # (one row: the counts without the legend's words, or their sum where the reply needs the room)
            room = end - x - sum(len(p[0]) for p in reply)
            counts = f"{r.cached:,} cached + {r.new:,} new"
            t = [(counts if len(counts) <= room else f"{r.tok:,} tok", VALUE)]
            if r.pf_rate and len(counts) + len(f" at {r.pf_rate:,.0f} tok/s") <= room:
                t.append((f" at {r.pf_rate:,.0f} tok/s", TEXT))
        if r.state in ("refused", "gone", "error"):
            t = [(r.text, st, True)]
        elif r.n_gen:
            t += reply
            if r.steps:
                t.append((f"  {r.stepped / r.steps:.2f} tok/cycle", TEXT))
            if r.finish:
                t.append((f"  finish {r.finish}", VALUE))
        c.puts(x, y, t, end)

    def draw_table(self, c, y, n):
        x0, width = 2, c.w - 4
        cols = list(COLUMNS)
        while sum(col[1] + 1 for col in cols) - 1 > width and len(cols) > 1:
            cols.remove(max(cols, key=lambda col: col[3]))
        spare = width - sum(col[1] + 1 for col in cols)
        if spare >= 24:  # (a wide window: what each request was)
            cols += [("", 1, "<", 0), ("request", spare - 2, "<", 0)]
        x = x0
        for title, cw, align, _ in cols:
            c.put(x, y, fit(title, cw, align), TEXT)
            x += cw + 1
        if not self.done:
            c.put(x0, y + 1, fit("no request has finished yet", width), TEXT)
        for k, r in enumerate(list(self.done)[:n]):
            failed = r.state != "done"
            st = BADGE[r.state][1] if failed else VALUE
            x = x0
            for title, cw, align, _ in cols:
                if failed and title not in ("#", "time", "route", "prompt"):  # (the rest of the row: why)
                    c.put(x, y + 1 + k, fit(r.text or BADGE[r.state][0].lower(), x0 + width - x), st)
                    break
                self.cell(c, x, y + 1 + k, cw, align, title, r, st)
                x += cw + 1

    @staticmethod
    def cell(c, x, y, cw, align, title, r, st):
        if title == "cached" and r.prompted:
            f = r.cached / max(r.tok, 1)
            bar(c, x, y, 8, [(f, "▓", CYAN)])
            miss = "CACHE MISS" in r.note  # (a conversation that should have been reused, read again in full)
            c.put(x + 8, y, " MISS" if miss else f"{100 * f:>4.0f}%", BAD if miss else st)
            return
        if title == "drafts" and r.drafted:
            f = r.accepted / r.drafted
            bar(c, x, y, 5, [(f, "█", GOOD)])
            c.put(x + 5, y, f"{100 * f:>4.0f}%", st)
            return
        text = {"#": lambda: r.rid, "time": lambda: time.strftime("%H:%M:%S", time.localtime(r.t)), "route": lambda: r.route,
                "prompt": lambda: f"{r.tok:,}" if r.tok else "",
                "prefill": lambda: f"{r.pf_rate:,.0f} tok/s" if r.pf_rate else secs(r.pf_s) if r.pf_s is not None else "",
                "reply": lambda: f"{r.n_gen:,}", "tok/s": lambda: f"{r.n_gen / r.el:.1f}" if r.n_gen > 1 and r.el > 0 else "",
                "finish": lambda: r.finish, "took": lambda: secs(r.took) if r.took is not None else "",
                "request": lambda: r.what, "": lambda: ""}.get(title, lambda: "-")()
        c.put(x, y, fit(text, cw, align), WARN if title == "finish" and r.finish == "length" else st)


class Feed:
    """sys.stderr while the screen is up: what Python writes there (a traceback, a warning) becomes lines of the view"""
    encoding, errors = "utf-8", "replace"

    def __init__(self, sink):
        self.sink, self.buf, self.lock = sink, "", threading.Lock()

    def write(self, s):
        with self.lock:
            *lines, self.buf = (self.buf + s).split("\n")
            if len(self.buf) > 65536:  # (text without a line end is not gathered without limit)
                lines, self.buf = lines + [self.buf], ""
        for ln in lines:
            self.sink(ln)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False

    def fileno(self):
        return 2


class LinkRefused(OSError):
    """MK_CONSOLE_LOG names a symbolic link or another reparse point: the log is not written through it"""


def open_unfollowed(path, flags, mode=0o600, same=None):
    """os.open(path, flags, mode) that follows no symbolic link at path (its last part) and opens no other reparse
    point: O_NOFOLLOW where the OS has it (POSIX); without it (Windows, whose os.open follows links and creates a
    missing target) a link there is refused before the open. On every OS the file opened must then be the one lstat
    finds at path (checked on the descriptor: a path changed meanwhile is caught too), and with same (a descriptor) that
    file. Else LinkRefused, with nothing written: flags without O_TRUNC, the caller truncates"""
    def link(st):
        return stat.S_ISLNK(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    refused = f"{path!r} is a symbolic link or another reparse point, which the console log does not follow"
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        if not nofollow and link(os.lstat(path)):
            raise LinkRefused(refused)
    except FileNotFoundError:
        pass
    try:
        fd = os.open(path, flags | nofollow, mode)
    except OSError as e:  # (O_NOFOLLOW on a link: ELOOP; FreeBSD's EMLINK)
        if nofollow and e.errno in (errno.ELOOP, getattr(errno, "EMLINK", None)):
            raise LinkRefused(refused) from None
        raise
    try:
        at, got = os.lstat(path), os.fstat(fd)
        if link(at):
            raise LinkRefused(refused)
        ref = os.fstat(same) if same is not None else at
        if (got.st_dev, got.st_ino) != (at.st_dev, at.st_ino) or (got.st_dev, got.st_ino) != (ref.st_dev, ref.st_ino):
            raise LinkRefused(f"{path!r} changed while it was opened (a link put there?)")
    except BaseException:
        os.close(fd)
        raise
    return fd


class Capture:
    """the console's log file, and file descriptor 2 while the screen is up. The engine's library writes its lines to
    descriptor 2 itself, which would land in the middle of the picture: the descriptor is pointed at the file, and
    lines() returns what the engine added since. The server's own lines are written there as well (write), so the file
    is the whole console in order and on disk at once: when the process is ended from inside the engine (its watchdog,
    a sticky CUDA error: _exit, which runs no cleanup) the reason and the log are there to read.
    A clean close removes it. path: the file to use (MK_CONSOLE_LOG; a symbolic link or reparse point there is not
    followed: LinkRefused), else a new one in the temporary directory."""

    def __init__(self, path=None):
        binary = getattr(os, "O_BINARY", 0)
        if path:
            self.fd = open_unfollowed(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | binary)
            try:
                os.ftruncate(self.fd, 0)
                rd = open_unfollowed(path, os.O_RDONLY | binary, same=self.fd)
            except BaseException:
                os.close(self.fd)
                raise
            self.rd = os.fdopen(rd, "rb")
        else:
            fd, path = tempfile.mkstemp(prefix="mk-server-", suffix=".log")
            os.close(fd)
            self.fd = os.open(path, os.O_WRONLY | os.O_APPEND | binary)
            self.rd = open(path, "rb")
        self.path, self.tail, self.lock = path, b"", threading.Lock()
        self.own = collections.deque()  # the server's lines written and not yet read back (lines() leaves them out)
        self.saved = os.dup(2)
        os.dup2(self.fd, 2)

    def write(self, text):
        data = [ln.encode("utf-8", "replace") for ln in text.split("\n")]
        with self.lock:
            self.own.extend(data)
            os.write(self.fd, b"\n".join(data) + b"\n")

    def lines(self, last=False):
        """the engine's lines since the last call (last: with one not ended yet)"""
        out = []
        with self.lock:
            *got, self.tail = (self.tail + self.rd.read()).split(b"\n")
            if last and self.tail:
                got, self.tail = got + [self.tail], b""
            for ln in got:
                # (one of the server's own; after an engine line without its end, that line's start comes with it)
                if self.own and (ln.endswith(self.own[0]) if self.own[0] else not ln):
                    ln = ln[:len(ln) - len(self.own.popleft())]
                    if not ln:
                        continue
                out.append(ln.decode("utf-8", "replace").rstrip("\r"))
        return out

    def close(self):
        os.dup2(self.saved, 2)
        os.close(self.saved)
        os.close(self.fd)
        self.rd.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass


class Keys:
    """the keyboard without waiting for Enter: read() returns the keys pressed since (their names). ok: there is one"""
    WIN = {"H": "up", "P": "down", "I": "pgup", "Q": "pgdn", "G": "home", "O": "end"}
    ANSI = {"[A": "up", "[B": "down", "[5~": "pgup", "[6~": "pgdn", "[H": "home", "[F": "end", "[1~": "home", "[4~": "end"}

    def __init__(self):
        self.ok, self.saved = False, None
        try:
            if os.name == "nt":
                import msvcrt
                self.msvcrt, self.ok = msvcrt, sys.stdin is not None and sys.stdin.isatty()
            elif sys.stdin is not None and sys.stdin.isatty():
                import termios
                self.fd = sys.stdin.fileno()
                self.saved = termios.tcgetattr(self.fd)
                mode = termios.tcgetattr(self.fd)
                mode[3] &= ~(termios.ICANON | termios.ECHO)  # (Ctrl+C stays a signal)
                termios.tcsetattr(self.fd, termios.TCSADRAIN, mode)
                self.ok = True
        except Exception:  # (no console, no termios: no keys)
            self.ok = False

    def read(self):
        out = []
        if not self.ok:
            return out
        if os.name == "nt":
            while self.msvcrt.kbhit():
                ch = self.msvcrt.getwch()
                if ch in "\x00\xe0":
                    out.append(self.WIN.get(self.msvcrt.getwch(), ""))
                elif ch == "\x03":  # (read as a key: still the interrupt it was meant as)
                    import _thread
                    _thread.interrupt_main()
                else:
                    out.append(ch.lower())
            return out
        import select
        data = b""
        while select.select([self.fd], [], [], 0)[0]:
            got = os.read(self.fd, 64)
            if not got:
                break
            data += got
        text = data.decode("utf-8", "replace")
        while text:
            m = re.match(r"\x1b(\[[0-9;]*[A-Za-z~])", text)
            if m:
                out.append(self.ANSI.get(m.group(1), ""))
                text = text[m.end():]
            else:
                out.append(text[0].lower())
                text = text[1:]
        return out

    def close(self):
        if self.saved is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


class Screen:
    """the full-screen console on a terminal: a thread draws the Board a few times a second in the terminal's alternate
    screen, writing only the rows that changed. While it is up nothing else may write to the terminal: sys.stderr is a
    Feed and file descriptor 2 a Capture, both ending as lines of the Board. close() gives the terminal back and writes
    the log lines to it, so the session's log is there to scroll through afterwards. A fault of the screen's own never
    reaches the request that reported to it: it is said once among the messages."""
    ENTER = "\x1b[?1049h\x1b[?25l\x1b[?7l"  # the alternate screen, no cursor, no wrapping at the right edge
    LEAVE = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"

    def __init__(self, board, out, size, keys=None, capture=None, restore=None):
        self.board, self.out, self.size, self.keys, self.capture, self.restore = board, out, size, keys, capture, restore
        self.prev, self.dims, self.painted, self.cost = [], None, 0.0, 0.0
        self.stop, self.thread, self.stderr = threading.Event(), None, None
        self.out_lock, self.closed, self.failed = threading.Lock(), False, False
        board.keys = bool(keys and keys.ok)

    # ---- the view of mk_log.Console ----
    def line(self, text, routine=False):
        try:
            if self.capture is not None:
                self.capture.write(text)
                self.engine_lines()  # (what the engine wrote before this line comes before it)
            self.board.line(text, routine)
        except Exception as e:
            self.fail(e)

    def event(self, kind, rid=0, **kw):
        try:
            self.board.event(kind, rid, **kw)
        except Exception as e:
            self.fail(e)

    def fail(self, e):
        if not self.failed:
            self.failed = True
            try:
                self.board.line(f"error in the console's screen (the log file has every line): {e!r}")
            except Exception:
                pass

    def engine_lines(self):
        capture = self.capture
        if capture is not None:
            for ln in capture.lines():
                self.board.line(ln)

    def start(self):
        self.stderr, sys.stderr = sys.stderr, Feed(self.line)
        if self.capture is not None:
            self.line(f"console log, kept if the server ends without closing its screen: {self.capture.path}")
        self.out.write(self.ENTER)
        self.paint()
        self.thread = threading.Thread(target=self.run, name="mk-screen", daemon=True)
        self.thread.start()

    def paint(self):
        """draws the board: the rows that differ from the last frame's (all of them after the window changed its size)"""
        t = time.monotonic()
        w, h = self.size()
        rows = self.board.draw(w, h).rows()
        buf = []
        if (w, h) != self.dims:
            self.dims, self.prev = (w, h), []
            buf.append("\x1b[0m\x1b[2J")
        for y, row in enumerate(rows):
            if y >= len(self.prev) or self.prev[y] != row:
                buf.append(f"\x1b[{y + 1};1H{row}")
        self.prev, self.painted = rows, time.monotonic()
        with self.out_lock:
            if buf and not self.closed:  # (in one write, as one update where the terminal knows synchronized output)
                self.out.write("\x1b[?2026h" + "".join(buf) + "\x1b[0m\x1b[?2026l")
                self.out.flush()
        self.cost = time.monotonic() - t

    def poll(self):
        """the keys pressed and the lines the engine wrote since the last call"""
        self.engine_lines()
        for key in self.keys.read() if self.keys is not None else ():
            self.board.key(key, max(self.size()[1] - 3, 1))

    def pace(self):
        """the seconds from a frame to the next: the board's rate while a request runs or a glide is on its way, its
        loading rate before the model is ready, its idle rate otherwise, what changed within 0.1 s, the clock every
        second. Never under 20 times what the last frame took (a slow terminal or a huge window slows the screen
        down, not the server)"""
        b = self.board
        fps = b.FPS if b.live or b.moving else b.LOAD_FPS if b.t_ready is None else b.IDLE_FPS
        due = min(1.0 / fps if fps > 0 else 1.0, 0.1 if b.dirty else 1.0)
        return min(max(due, 20 * self.cost), 1.0)

    def run(self):
        nap = 0.05
        while not self.stop.wait(nap):
            try:
                self.poll()
                if time.monotonic() - self.painted >= self.pace() or self.size() != self.dims:
                    self.paint()
                nap = min(max(self.painted + self.pace() - time.monotonic(), 0.01), 0.05)  # (the keys: 20 times a second)
            except Exception as e:  # (a frame that failed: the next one is tried)
                self.fail(e)

    def close(self):
        """gives the terminal back (first: nothing after it may keep the terminal), then the session's log lines"""
        self.stop.set()
        locked = self.out_lock.acquire(timeout=2)  # (a frame being written; not waited for without end)
        try:
            self.closed = True
            self.out.write(self.LEAVE)
            self.out.flush()
        except Exception:
            pass
        finally:
            if locked:
                self.out_lock.release()
        for step in (self.keys.close if self.keys is not None else None, self.restore):
            try:
                if step is not None:
                    step()
            except Exception:
                pass
        if self.thread is not None and self.thread.is_alive():  # (one start() could not start cannot be joined)
            self.thread.join(2)
        feed, capture, self.capture = sys.stderr, self.capture, None
        if capture is not None:  # (file descriptor 2 first: then sys.stderr has the terminal again)
            try:
                for ln in capture.lines(last=True):
                    self.board.line(ln)
            finally:
                capture.close()
        if self.stderr is not None:
            sys.stderr = self.stderr
            if isinstance(feed, Feed) and feed.buf:
                self.board.line(feed.buf)
        with self.board.lock:
            lines = list(self.board.lines)
        try:
            self.out.write("".join(ln + "\n" for ln in lines))
            self.out.close()
        except Exception:
            pass


def vt_mode(fd):
    """turns on a Windows console's VT sequences; returns the function that puts its mode back, or None: it has none"""
    if os.name != "nt":
        return lambda: None
    import ctypes
    import msvcrt
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, mode = ctypes.c_void_p(msvcrt.get_osfhandle(fd)), ctypes.c_uint32()
    if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
        return None
    if not k32.SetConsoleMode(handle, mode.value | 0x0001 | 0x0004):  # (processed output, virtual terminal sequences)
        return None
    return lambda: k32.SetConsoleMode(handle, mode.value)


def open_screen(info):
    """the full-screen console on stderr's terminal, started; None when stderr is not a terminal that can show it (a
    file, a pipe, a console without VT sequences, TERM=dumb), is not the process's own stream, the process runs in the
    background of its terminal (drawing there would cover the shell, and setting the keyboard would stop the process),
    or the log file cannot be made. MK_CONSOLE_LOG names the log file (a launcher that prints it after a crash)."""
    err = sys.stderr
    if err is None or err is not sys.__stderr__ or os.environ.get("TERM") == "dumb":
        return None
    fd = restore = None
    try:
        if not err.isatty():
            return None
        err.flush()
        fd = os.dup(err.fileno())
        if os.name != "nt" and os.tcgetpgrp(fd) != os.getpgrp():
            raise OSError("in the background")
        restore = vt_mode(fd)
        if restore is None:
            raise OSError("no VT sequences")
        capture = Capture(os.environ.get("MK_CONSOLE_LOG"))
    except (OSError, ValueError, AttributeError) as e:
        if restore is not None:
            restore()
        if fd is not None:
            os.close(fd)
        if isinstance(e, LinkRefused):  # (the view needs its log file: the plain console, and why)
            log(f"warning: MK_CONSOLE_LOG: {e}: the full-screen view is off, the console shows the log lines")
        return None
    out = open(fd, "w", encoding="utf-8", errors="replace", newline="")

    def size():
        try:
            return tuple(os.get_terminal_size(fd))
        except (OSError, ValueError):
            return 80, 24
    screen = Screen(Board(info), out, size, Keys(), capture, restore)
    try:
        screen.start()
    except BaseException:  # (descriptor 2, sys.stderr and the terminal as they were; then the error, where it is seen)
        screen.close()
        raise
    if os.name != "nt":  # (a kill: the default ends the process with the terminal still in the screen)
        import signal
        try:
            if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
                signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
        except ValueError:  # (not the main thread)
            pass
    return screen
