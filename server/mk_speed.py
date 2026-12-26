"""The alarm for a card that decodes slower than it should, and for one whose free memory runs out: another program on the
GPU, or memory that Windows moved to system RAM, slows a reply many times over without any error."""
import os
import platform
import statistics

# Wall milliseconds per decode cycle on a healthy card: a + b c + d (e + f c), c the context in thousands of tokens, d the
# drafts verified per cycle, by the driver's name of the card. Fitted for the served build on UD-Q4_K_XL at -d 7, q8_0 and
# preset F alike, from 0 to 261k tokens (served replies of 100 cycles or more: sd 0.5 to 1%, the worst 4% over it). A build
# whose cycles take another time needs a new fit: with -v the server logs each long reply's c, d and ms; least squares
# over a few dozen of them, at short, middle and long context, gives the four numbers. A card without one is not judged
CYCLE_FIT = {"NVIDIA GeForce RTX 3090": (20.6, 0.035, 0.71, 0.0049)}
FIT_MODEL_BYTES = 17.8e9  # the largest model file the fit holds for: more bytes per token take more time (fewer: less)
SLOW_CYCLES = 100  # a reply of fewer timed cycles is not judged
HOST_S = 0.005  # a cycle after which the server took longer than this (a client that reads slowly, fed tokens) is not timed
VRAM_LOW, VRAM_OK = 256, 384  # MiB free: a warning below the first, the next one only after the second was reached again


def shares_vram():
    """the driver can move this process's memory to system RAM for another program's sake (Windows, WSL2)"""
    return os.name == "nt" or "microsoft" in platform.uname().release.lower()


class CycleClock:
    """the wall time of one reply's engine cycles, from the end of one step call to the end of the next"""

    def __init__(self, skip=0):
        """skip: the first cycles left out (the card's clocks come up)"""
        self.times, self.last, self.skip = [], None, skip

    def add(self, t0, t1):
        """a step call began at t0 and ended at t1 (time.perf_counter)"""
        if self.last is not None and t0 - self.last <= HOST_S:
            self.times.append(t1 - self.last)
        self.last = t1

    def ms(self):
        """milliseconds per cycle, or None for too few. A pause of the whole machine (sleep) is a cycle or two that took
        many times the usual one: left out"""
        t = self.times[self.skip:]
        if len(t) < SLOW_CYCLES:
            return None
        most = 3 * statistics.median(t)
        return 1e3 * statistics.fmean(x for x in t if x <= most)


class SpeedAlarm:
    """judges long replies against CYCLE_FIT: two in a row over the limit are a slow spell, told once"""

    def __init__(self, fit, percent):
        self.fit, self.limit = fit, 1 + percent / 100
        self.slow, self.told = 0, False

    def expected(self, ctx, drafts):
        a, b, e, f = self.fit
        c = ctx / 1000
        return a + b * c + drafts * (e + f * c)

    def judge(self, ms, ctx, drafts):
        """True for the reply that makes it a slow spell"""
        if ms <= self.limit * self.expected(ctx, drafts):
            self.slow, self.told = 0, False
            return False
        self.slow += 1
        tell = self.slow >= 2 and not self.told
        self.told = self.told or tell
        return tell
