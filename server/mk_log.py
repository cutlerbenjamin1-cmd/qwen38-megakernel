"""The console: log lines, the status line and the number formats they use."""
import re
import shutil
import sys
import threading
import time

from mk_limits import WARN_KEY_LEN, WARN_KEYS

# control characters in a log line (a request's path or fields reach the console): shown escaped, but for tab and newline
LOG_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# what LOG_CONTROL lets through (a traceback's lines) that a client's text in a line must not have: it could start a
# line of its own (a forged one); Unicode's line and paragraph separators too; and the bidirectional controls, which
# reorder how the rest of the line reads on a terminal or in a viewer that applies them
LOG_BREAKS = re.compile("[\t\n\u2028\u2029\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
LOG_TEXT_MAX = 2000  # characters of a client's text (a 4xx message, a warning) in a log line


class Console:
    """stderr: log lines, and on a terminal one status line under them that is rewritten in place while a request runs
    (a carriage return and spaces, no escape sequences: works in any console). A log line erases the status line and it
    is drawn again below it. Off a terminal (a log file, a pipe) only the log lines are written.
    With a view (mk_screen.Screen: the full-screen console) the lines and the requests' progress (event) go to it
    instead, and there is no status line.
    A write that fails (the disk under a log file full, the reader of a pipe gone, a closed stream) loses its line only:
    every request logs, and an exception here would end it, or the accept loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.text = ""  # the status line ("": none)
        self.shown = 0  # columns it occupies on the screen
        self.view = None

    def tty(self):
        if self.view is not None:
            return True
        try:
            return sys.stderr.isatty()
        except (AttributeError, ValueError):  # (no stderr, a closed one)
            return False

    def _erase(self, s):
        if self.shown:
            s.write("\r" + " " * self.shown + "\r")
            self.shown = 0

    def _draw(self, s):
        if self.text:
            # one row less than the width: a line that fills the row would wrap, and \r only returns to the last row
            t = self.text[:max(shutil.get_terminal_size((120, 24)).columns - 1, 20)]
            s.write("\r" + t + " " * max(self.shown - len(t), 0))
            self.shown = max(self.shown, len(t))

    def line(self, text, routine=False):
        """routine: one of a request's three lines (rlog), which a view shows as a row of its table"""
        text = LOG_CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", text)
        with self.lock:
            if self.view is not None:
                self.view.line(text, routine)
                return
            s = sys.stderr
            if s is None:
                return
            live = self.tty()
            try:
                if live:
                    self._erase(s)
                s.write(text + "\n")
                if live:
                    self._draw(s)
                s.flush()
            except (OSError, ValueError):
                pass

    def status(self, text):
        """sets the status line ("": removes it); nothing off a terminal"""
        with self.lock:
            s = sys.stderr
            if self.view is not None or s is None or text == self.text or not self.tty():
                return
            self.text = text
            try:
                if not text:
                    self._erase(s)
                else:
                    self._draw(s)
                s.flush()
            except (OSError, ValueError):
                pass

    def event(self, kind, rid=0, **fields):
        """a request's progress as numbers, for a view (mk_screen.Board.event has the kinds); nothing without one"""
        view = self.view
        if view is not None:
            view.event(kind, rid, **fields)


CON = Console()
VERBOSE = False  # -v / MK_VERBOSE: vlog's lines too (the cache's bookkeeping, the load's details)


def one_line(text, n=LOG_TEXT_MAX):
    """a client's text (a path, a method, a 4xx message) for a log line: kept on that line (tabs and line breaks shown
    escaped, as Console.line shows the other control characters) and cut to n characters"""
    text, cut = str(text), ""
    if len(text) > n:
        text, cut = text[:n], f"... ({len(text) - n:,} more characters)"
    return LOG_BREAKS.sub(lambda m: f"\\x{ord(m.group()):02x}" if m.group() < "\x80" else f"\\u{ord(m.group()):04x}",
                          text) + cut


def log(*a):
    CON.line(" ".join(["[mk-server]", time.strftime("%H:%M:%S"), *map(str, a)]))


def rlog(*a):
    """a request's routine line: what it is, its prompt, its reply, its wait for the engine"""
    CON.line(" ".join(["[mk-server]", time.strftime("%H:%M:%S"), *map(str, a)]), routine=True)


def vlog(*a):
    if VERBOSE:
        log(*a)


class Notes:
    """what a request's conversion skipped or converted, as (key, message) notes for Server.warn_once: the first message of
    each key, and no more keys than warn_once keeps (a body can hold millions of skipped blocks)"""

    def __init__(self):
        self.first = {}

    def append(self, note):
        key = note[0][:WARN_KEY_LEN]
        if key not in self.first and len(self.first) < WARN_KEYS:
            self.first[key] = note[1]

    def __iter__(self):
        return iter(self.first.items())


def secs(s):
    """a duration for the console: 0.42 s, 7.3 s, 2 min 05 s"""
    if s < 10:
        return f"{s:.2f} s"
    if s < 60:
        return f"{s:.1f} s"
    return f"{int(s // 60)} min {int(s % 60):02d} s"


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def mib(n):
    return f"{n / 2**20:,.0f} MiB"
