"""The engine's request lock, and the slot scheduler behind --agents."""
import collections
import contextlib
import itertools
import os
import queue
import threading
import time
import traceback
import weakref

import mk_log
from mk_errors import ContextOverflow, PrefillCancelled
from mk_limits import env_int
from mk_log import CON, log


class FifoLock:
    """the engine's lock: requests get it in the order they arrive (threading.Lock wakes an arbitrary waiter). A waiter
    whose client leaves gives its turn up (turn(gone)): it holds no body and no place in the line meanwhile"""

    POLL_S = 0.5  # how often a waiting request asks whether its client is still there (besides each release)

    def __init__(self):
        self._cv = threading.Condition()
        self._tickets = itertools.count()
        self._turn = 0
        self._held = self._aside = False
        self._left = set()  # tickets whose waiters gave their turn up

    def acquire(self, gone=None):
        """True once the lock is the caller's. gone (the waiting request's client left: () -> bool) is asked while it
        waits: False once it is True, the turn given up"""
        with self._cv:
            t = next(self._tickets)
            try:
                while not (self._turn == t and not self._held):
                    self._cv.wait(None if gone is None else self.POLL_S)
                    if gone is not None and not (self._turn == t and not self._held) and gone():
                        self._leave(t)
                        return False
            except BaseException:  # (a ticket nobody takes would stall every one after it)
                self._leave(t)
                raise
            self._held = True
        return True

    def _leave(self, t):
        """(under _cv) ticket t gives its turn up; the turn passes over such tickets as it reaches them"""
        self._left.add(t)
        self._advance()

    def _advance(self):
        while not self._held and self._turn in self._left:
            self._left.discard(self._turn)
            self._turn += 1
        self._cv.notify_all()

    def release(self):
        with self._cv:
            self._held = self._aside = False
            self._turn += 1
            self._advance()

    @contextlib.contextmanager
    def turn(self, gone=None):
        """with lock.turn(gone) as got: the block holds the lock, or got is False (the client left while it waited: the
        block runs without it)"""
        got = self.acquire(gone)
        try:
            yield got
        finally:
            if got:
                self.release()

    @contextlib.contextmanager
    def aside(self):
        """with lock.aside() as got: the block holds the lock, or got is False (a request holds it or waits for it). For
        work of a moment that is no request: locked() does not tell of it"""
        with self._cv:
            t = next(self._tickets)
            got = self._turn == t and not self._held
            if got:
                self._held = self._aside = True
            else:
                self._leave(t)
        try:
            yield got
        finally:
            if got:
                self.release()

    def locked(self):
        return self._held and not self._aside

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


SLOT_OWN_CTX = 1024  # --agents: the positions of the engine's own sequence (the warm-up's; the slots have their own)


PREFIX_CHUNK = 4096  # common_prefix compares slices of this many tokens at C speed before it looks at single tokens


def common_prefix(a, b):
    """the length of the common prefix of two token lists: slices compared a chunk at a time, then the tokens of the
    first chunk that differs one by one (~10x faster than a loop over the tokens at 232k; the same count)"""
    n, i = min(len(a), len(b)), 0
    while i < n:
        j = min(i + PREFIX_CHUNK, n)
        if a[i:j] != b[i:j]:
            for k in range(i, j):
                if a[k] != b[k]:
                    return k
        i = j
    return n


EDIT_TAIL = 32  # tokens right before a reply that tell which message it answers (SlotScheduler.answered)
SOLO_PIECE = 4096  # MK_PF_SOLO's default with two or more slots: a request that arrives meanwhile waits about 2 s
SHARE_COPY = 64  # what a copy from another slot costs, in tokens read: a slot that holds the prompt's rows itself goes first
SHARE_MIN = 1024  # MKEngine's: a shared checkpoint lies at least this many tokens past what the slot reuses
IDLE_HALF_S = 300  # when a slot is needed, a conversation idle this long counts half: an agent's waits minutes for its tools


def reply_starts(toks, marker):
    """the positions of the assistant messages in a prompt, its generation prompt included (marker: the tokens each starts
    with; (): unknown, none)"""
    out, k = [], 0
    try:
        while marker:
            k = toks.index(marker[0], k)
            if tuple(toks[k:k + len(marker)]) == marker:
                out.append(k)
            k += 1
    except ValueError:
        pass
    return out


class SlotJob:
    """a request in the slot scheduler (--agents): its prompt, sampling and token limit go in; each engine cycle's tokens
    come out through q (a list per cycle; []: the reply cannot go on, its slot's context is full; an exception: the
    engine failed). state: queued (waiting for a free slot), prefill, decode, done"""

    POLL_S = 0.05  # how often a request waiting for its tokens asks whether its client is still there

    def __init__(self, sched, toks, sp, max_new, rid=0, think=None, share=0):
        self.sched, self.toks, self.sp, self.max_new, self.rid = sched, toks, sp, max_new, rid
        self.share = share  # how many of its first tokens the client's other prompts begin with too (0: not known)
        self.think = think  # its thinking and the cap on it (mk_think.ThinkCap; None: never cut)
        self.q = queue.Queue()
        self.state, self.slot, self.reused, self.left, self.n = "queued", None, 0, len(toks), 0
        self.passed = 0  # prompt tokens fed to other slots while this prompt waited to be fed (SlotScheduler.cycle)
        self.match = self.held = 0  # the prompt's common prefix with its slot's sequence, that sequence's length
        # its common prefix with other jobs' prompts, which SlotScheduler._awaits asks for in every cycle (weak: a job outlives its
        # request as its slot's latest, and must not keep the prompts it was read beside)
        self.same = weakref.WeakKeyDictionary()
        # the slot's (cycles, drafted, accepted) when the job began decoding, the job's own since (None: unknown), and
        # those as of the last cycle the request took from q (they travel with each cycle's tokens: the scheduler may
        # have run further cycles by the time the request stops)
        self.st0 = self.spent = self.seen = None
        self.closed = False
        self.t_submit, self.t_begin = time.time(), None
        self.gone, self.rest = (lambda: False), []

    def close(self):
        """the request is done with the job (its reply ended, it failed, or its client left): the scheduler drops it
        from the queue, abandons its prefill, or takes its slot out of the next cycle"""
        if not self.closed:
            self.closed = True
            self.sched.wake()

    def _get(self, tick=None):
        """the next item of q; None once gone() is True (the job is closed)"""
        while True:
            try:
                item = self.q.get(timeout=self.POLL_S)
            except queue.Empty:
                if self.gone():
                    self.close()
                    return None
                if tick is not None:
                    tick()
                continue
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, tuple):  # (a cycle's tokens and the job's counts after it)
                item, self.seen = item
            return item

    def prompt(self, gone, progress=None):
        """waits until the prompt is processed: (the reply's first token, the prompt tokens the slot reused). gone() (the
        client left) is asked every POLL_S meanwhile: PrefillCancelled once it is True. progress(cached, processed,
        total): a request's return_progress (Server.prompt_progress's events), called when the prefill starts, as it
        goes (every 0.5 s at most) and when it is done"""
        self.gone = gone
        total, seen = len(self.toks), [None, 0.0]

        def tick():
            if progress is None or self.state != "prefill":
                return
            done, now = total - self.left, time.monotonic()
            if seen[0] is None or (done > seen[0] and now - seen[1] >= 0.5):
                seen[:] = [done, now]
                progress(self.reused, done, total)
        first = self._get(tick)
        if first is None:
            raise PrefillCancelled("while it waited for a free slot" if self.state == "queued" else
                                   f"at {total - self.left:,} of {total:,} tok")
        if not first:  # (Server._generate leaves the reply room in the context before it submits)
            raise RuntimeError("the slot had no room for the reply")
        if progress is not None:
            if seen[0] is None:
                progress(self.reused, self.reused, total)
            progress(self.reused, total, total)
        self.rest = first[1:]
        return first[0], self.reused

    def step(self, left=0):
        """the tokens of the job's next engine cycle (left: Server.own_step's; the scheduler runs ahead by itself); None: the
        client left meanwhile (the job is closed); []: the slot's context is full"""
        if self.rest:
            out, self.rest = self.rest, []
            return out
        return self._get()


class SlotScheduler:
    """--agents N: one thread owns the engine's parallel slots (MKEngine::slots_open: up to N conversations, each with
    its own KV cache and recurrent state) and decodes every admitted request together, one engine cycle for all of them
    (mk_slots_step: one batched launch; a lone slot runs the solo megakernel); each request thread (Server._generate)
    gets the tokens of its cycles through its SlotJob. Requests wait for a free slot in arrival order and take the one
    that can start the prompt furthest in (restorable), less what that discards of the slot's last prompt (a
    conversation's next turn goes back to its own slot and prefills only its new tokens; an empty slot goes before
    another conversation's). A conversation whose client changed its history stays in its slot too (answered): what it
    discards there is its own old copy. When every free slot holds another conversation, the one that is cheapest to lose
    makes room: the tokens it would have to read again, counting less the longer it has been idle (IDLE_HALF_S), so a
    long one that waits for its tools outlasts short ones that just finished, and one nobody continues goes in the end.
    With exact reuse a prompt also starts from what it shares with another slot (MK_SLOT_SHARE: the engine copies those rows
    and takes the state from a checkpoint it saved where the client's system block ends, SlotJob.share, or where two prompts
    parted; Engine.slot_match counts them for the slot choice). Agents started together wait for the first one to reach that
    checkpoint (_awaits), instead of each reading the same system prompt.
    While slots decode, a waiting prompt is fed in chunks, one per cycle right before their step (a failed chunk fails
    only its own request: the step is a call of its own; MK_PF_MIX rows, default 256; MK_PF_MIX=0: MK_PF_CHUNK tokens
    between the cycles, default 512, 0: the whole prompt), so they keep decoding while a long prompt is read; while none
    decodes, MK_PF_SOLO tokens per call (default 4,096, so that others get in between; one slot: 0, the whole prompt). Of
    several waiting prompts the one with the fewest tokens left is fed first, unless another was passed over for as many
    tokens as it has left: that one goes on to its end, so none waits longer than its own feed takes. Prompts that one
    chunk completes are read one after the other before the replies go on (_reads_on). With MK_EXACT the
    chunks change no row (the engine feeds every chunk but a prompt's last as batched rows, each ending on the 32-token
    scan grid: up to 31 tokens off the budget; a last chunk of 32 tokens or fewer joins the one before, so the prompt
    keeps its checkpoint), so a prompt that arrives while others decode gets the reply it gets alone. A closed job is
    dropped from the queue, its prefill abandoned at the next chunk, or its slot left out of the next cycle; a prompt fed
    by a call of its own (no slot decodes, or MK_PF_MIX=0) is stopped inside the call, at the engine's next chunk
    (Engine.cancel_when), where the slot stays with MK_EXACT (else: back at the newest checkpoint the call neither saved
    nor evicted). Open-jet's SlotScheduler (--parallel / --agents), with jobs that can be closed at any point.

    With MK_EXACT (exact reuse; --agents sets it), a prompt never reuses the rows a slot decoded: those depend on how many
    drafts each cycle verified, which depends on the slots decoding beside it. A prompt that reaches into the slot's last
    reply resumes at a checkpoint inside its last prompt, as Server.load_prompt restores a checkpoint with --exact-reuse:
    the engine's slot_begin goes back there itself under MK_EXACT (also in a slot whose bookkeeping a failure cleared);
    the scheduler's own first slot_begin with the last prompt's tokens changes nothing then, and keeps a library without
    that rule exact.

    The engine's keep-warm load (MK_KEEP_WARM_S) is armed when the scheduler goes idle and stopped before its next GPU
    work (each slot call that runs GPU work stops it too: capi.cpp's gpu_engine)."""

    def __init__(self, eng, n, ctx, asst=(), idle=lambda: None):
        self.eng, self.n, self.ctx = eng, n, ctx
        self.idle = idle  # called when the last request is done, with the engine at rest
        self.asst = asst  # the tokens an assistant message starts with (Server.asst_marker)
        self.exact = bool(getattr(eng, "exact", False))
        self.mix = env_int("MK_PF_MIX", 256, 0)
        self.chunk = env_int("MK_PF_CHUNK", 512, 0)
        self.solo = env_int("MK_PF_SOLO", SOLO_PIECE if n > 1 else 0, 0)
        if mk_log.VERBOSE:  # (tokens per call while no slot decodes, in the form of the engine's line for MK_PF_CAP)
            CON.line(f"[mk] slot prefill chunk: {self.solo} tokens (MK_PF_SOLO {self.solo}"
                     f"{': the whole prompt in one call' if not self.solo else ''})")
        self.watch = getattr(eng, "cancel_when", None)
        # a prompt can start from the beginning it shares with another slot's (the engine copies it: MK_SLOT_SHARE)
        self.shares = self.exact and n > 0 and bool(getattr(eng, "slot_share", False)) and env_int("MK_SLOT_SHARE", 2, 0) > 0
        self.cv = threading.Condition()
        self.pending = collections.deque()  # jobs waiting for a slot (under cv)
        self.free = list(range(n))
        self.filling, self.active = {}, {}  # slot -> job: its prompt is fed (the oldest first) / it decodes
        self.ahead = 0  # prompts read since the replies' last cycle (_reads_on)
        self.admit = {}  # job -> slot (None: not chosen yet): out of pending, not in filling yet
        self.seq = [[] for _ in range(n)]  # each slot's tokens as the engine holds them (prompt, reply): the slot choice
        self.held = [0] * n  # the length of each slot's last prompt (what another conversation's prompt would discard)
        # each slot's checkpoints as the slot choice sees them: the one each completed prompt saves before its last token,
        # of the last MK_SLOT_CK prompts (slots_open has checked the value). An estimate: the engine may keep an older one
        # instead of the second newest
        self.cks = [[] for _ in range(n)]
        self.n_cks = max(1, min(64, int(os.environ.get("MK_SLOT_CK", "").strip() or 2)))
        self.clock = time.monotonic
        self.since = [self.clock()] * n  # when each slot's last reply (or abandoned prompt) ended
        self.last = [None] * n  # each slot's latest job (GET /slots)
        self.warm = False  # the keep-warm load is armed
        self.cycles = 0
        self.stats = eng.slot_stats if getattr(eng, "slot_stats_ok", False) else None  # (a slot's draft counters)
        threading.Thread(target=self.run, name="mk-slots", daemon=True).start()

    def submit(self, toks, sp, max_new, rid=0, think=None, share=0):
        """a request: toks, sp = (temp, top_p, top_k, min_p, seed), at most max_new tokens, think: its ThinkCap, share: the
        end of its system block; returns its SlotJob"""
        job = SlotJob(self, toks, sp, max_new, rid, think, share)
        with self.cv:
            self.pending.append(job)
            self.cv.notify()
        return job

    def wake(self):
        with self.cv:
            self.cv.notify()

    def counts(self):
        """(requests waiting for a slot, requests in a slot)"""
        return len(self.pending), len(self.filling) + len(self.active)

    def full(self):
        """a request sent now would wait for a slot"""
        return len(self.pending) >= len(self.free)

    def snapshot(self):
        """each slot's state for GET /slots (read from the HTTP threads while the scheduler runs)"""
        out = []
        for s in range(self.n):
            j = self.last[s]
            st = j.state if j is not None and j.state in ("prefill", "decode") else "idle"
            out.append({"state": st, "id_task": j.rid if j else -1, "n_prompt_tokens": len(j.toks) if j else 0,
                        "n_cached": j.reused if j else 0, "prefill_left": j.left if st == "prefill" else 0,
                        "n_decoded": j.n if j else 0, "n_past": len(self.seq[s])})
        return out

    def restorable(self, slot, match):
        """the prompt tokens the slot would not have to feed, of the `match` its sequence shares with the prompt: all of
        them when the prompt goes on from the sequence's end (with exact reuse only if no decoded row is in it), else
        those up to its newest checkpoint among them (0: none, it would start over)"""
        if match == len(self.seq[slot]) and (not self.exact or match <= self.held[slot]):
            return match
        return max((p for p in self.cks[slot] if p <= match), default=0)

    def shared(self, slot, toks):
        """the prompt tokens the engine would not have to read in that slot, copies from other slots included (0: unknown)"""
        if not self.shares:
            return 0
        try:
            return self.eng.slot_match(slot, toks)
        except Exception as e:  # (the slot choice goes on without it)
            log(f"slot {slot}: {e}")
            return 0

    def answered(self, slot, toks, match, replies):
        """where the prompt (its assistant messages at `replies`) has the reply to the last message of the slot's last
        prompt, 0: nowhere. With one the slot holds this conversation as it was before that reply, however early the
        client has changed its history since. A fork from an earlier turn has none, nor has another conversation that
        starts with the same messages; a request that quotes the conversation under a system prompt of its own is told
        by the match, which ends before the first reply"""
        if not replies or match < replies[0] + len(self.asst):
            return 0
        last = reply_starts(self.seq[slot][:self.held[slot]], self.asst)[-1:]
        tail = [self.seq[slot][max(0, k - EDIT_TAIL):k] for k in last]
        return next((k for k in reversed(replies[:-1]) if toks[max(0, k - EDIT_TAIL):k] in tail), 0)

    def score(self, slot, toks, match, replies, now):
        """the slot choice takes the highest: the tokens the slot saves less those of its last prompt that another
        conversation's prompt discards. Its own conversation discards nothing anyone comes back for: no charge, and it
        goes before an empty slot (of two copies of it, the later one). A slot that discards more than it saves comes
        after all others, however long it is idle; among those the idle time discounts what is lost. What a slot holds can be
        copied into every other one: with a copy on offer only a slot that discards next to nothing goes first"""
        here, own = self.restorable(slot, match), self.answered(slot, toks, match, replies)
        copy = self.shared(slot, toks) - SHARE_COPY
        saved = max(here, copy)
        lost = self.held[slot] - min(match, saved)
        if own:
            return True, 2 * saved, own
        if lost <= SHARE_COPY if copy > 0 else here >= lost:  # (an empty slot too)
            return True, saved - lost, 0
        return False, saved - lost * IDLE_HALF_S / (IDLE_HALF_S + now - self.since[slot]), 0

    def _awaits(self, slot):
        """the prompt in the slot has not been read yet, and one that is being read (or goes before it) begins the same: (the
        other's slot, the position of the checkpoint it will save there). None: nothing to wait for"""
        job, best = self.filling[slot], None
        if not self.shares or job.left < len(job.toks) - job.reused:
            return None
        before = True
        for s, other in self.filling.items():
            if s == slot:
                before = False
                continue
            fed = len(other.toks) - other.left
            if other.closed or (not before and fed == other.reused):
                continue
            at = [other.share // 32 * 32] if other.share // 32 * 32 - other.reused >= SHARE_MIN else []
            at = [p for p in at + [(len(other.toks) - 1) // 32 * 32] if fed < p and p - job.reused >= SHARE_MIN]
            if at and (best is None or max(at) > best[1]):
                same = job.same.get(other)
                if same is None:
                    same = job.same[other] = common_prefix(other.toks, job.toks[:-1])
                p = max((p for p in at if p <= same), default=0)
                if p and (best is None or p > best[1]):
                    best = s, p
        return best

    def _begin(self, slot, job):
        """the job's prompt goes into the slot: what of it is there already"""
        more = (job.share,) if self.shares else ()
        job.reused = self.eng.slot_begin(slot, job.toks, *job.sp, *more)
        job.left = len(job.toks) - job.reused
        # (the slot's later checkpoints went with their rows, those of its last conversation past a copied beginning too)
        self.cks[slot] = [p for p in self.cks[slot] if p <= min(job.reused, job.match)]

    def _again(self, slot):
        """the slot's prompt, not read yet, takes what other slots have read of it since it got the slot. False: that failed,
        and the request with it"""
        job = self.filling[slot]
        try:
            if (self.shares and not job.closed and job.left == len(job.toks) - job.reused
                    and self.shared(slot, job.toks) > job.reused):
                self._begin(slot, job)
        except Exception as e:
            del self.filling[slot]
            self._fail(slot, job, e)
            return False
        return True

    def _end(self, job):
        job.state = "done"
        job.q.put([])  # (a request still waiting for tokens: the reply ends here)

    def _release(self, slot):
        """the slot is free: its conversation is idle from now on"""
        self.free.append(slot)
        self.since[slot] = self.clock()

    def _finish(self, slot):
        job = self.active.pop(slot)
        self._release(slot)
        self._end(job)

    def _fail(self, slot, job, e):
        """the engine failed on the job's slot: the request gets the error; the slot's state is unknown (its next prompt
        is matched against nothing). slot None: the job had none yet"""
        job.state = "done"
        job.q.put(e)
        if slot is None:
            return
        self.seq[slot], self.held[slot], self.cks[slot] = [], 0, []
        self._release(slot)

    def _abandon(self, slot, job, kept):
        """the job's prompt is not fed further (its client left): the slot keeps `kept` (as the engine holds it)"""
        del self.filling[slot]
        self.seq[slot], self.held[slot] = list(kept), len(kept)
        self.cks[slot] = [p for p in self.cks[slot] if p <= len(kept)]
        self._release(slot)
        self._end(job)

    def _kept(self, slot):
        """the slot's tokens as the engine holds them ([]: unknown, its next prompt is matched against nothing)"""
        try:
            return self.eng.slot_sequence(slot)
        except Exception as e:
            log(f"slot {slot}: {e}")
            return []

    def _prefilled(self, slot, job):
        """the job's prompt is in: its slot decodes from now on"""
        del self.filling[slot]
        p = len(job.toks) - 1
        p = p // 32 * 32 if self.exact else p  # (MK_EXACT: checkpoints are on the 32-token scan grid)
        if p > job.reused or self.exact and p and p not in self.cks[slot]:  # (else the prompt resumed at it)
            self.cks[slot] = (self.cks[slot] + [p])[-self.n_cks:]
        job.max_new = min(job.max_new, self.ctx - len(job.toks) - ContextOverflow.RESERVE)
        if job.max_new <= 0:
            self._release(slot)
            self._end(job)
        else:
            job.state = "decode"
            if self.stats is not None:
                try:  # (the counters are the reply line's only: a failed read leaves them unknown, the reply goes on)
                    job.st0 = self.stats(slot)
                    job.spent = (0, 0, 0)
                except Exception as e:
                    log(f"slot {slot}: draft counters: {e!r}")
            self.active[slot] = job

    def _reads_on(self, fed):
        """a prompt has just been read (fed: its slot) whose reply goes on, and another waits that one chunk completes, or that
        has no slot yet: it is read before the replies go on, at most n - 1 behind the first. So the last of several agents
        that send at once does not wait for a cycle of the others' replies per prompt before it. The replies' cycles come
        with more slots in each; one with fewer cycles left than prompts wait ends later by those prompts"""
        most = (self.mix or self.chunk) + 32  # (Impl::slot_chunk takes a last piece of up to 32 tokens along)
        more = fed in self.active and self.ahead < self.n - 1 and (
            any(j.left <= most and not j.closed for j in self.filling.values()) or bool(self.pending and self.free))
        self.ahead = self.ahead + 1 if more else 0
        return more

    def _step(self, slots):
        """one engine call for decoding slots, their tokens to their requests; False: it failed, and they with it"""
        try:
            out = self.eng.slots_step(slots)
        except Exception as e:
            for s in slots:
                self._fail(s, self.active.pop(s), e)
            return False
        for s, toks in zip(slots, out):
            job = self.active[s]
            if not toks:  # (its context is full: the reply ends at its length)
                self._finish(s)
                continue
            if job.think is not None:
                try:
                    toks = self._end_thinking(s, job, toks)
                except Exception as e:  # (the slot's own request fails, the others have their tokens)
                    self._fail(s, self.active.pop(s), e)
                    continue
            self.seq[s] += toks
            job.n += len(toks)
            if job.st0 is not None:
                try:  # (as in _prefilled: the reply keeps its counts so far)
                    job.spent = tuple(b - a for a, b in zip(job.st0, self.stats(s)))
                except Exception as e:
                    job.st0 = None
                    log(f"slot {s}: draft counters: {e!r}")
            job.q.put((toks, job.spent))
            if job.n >= job.max_new or any(self.eng.is_eog(t) for t in toks):
                self._finish(s)
        return True

    def _end_thinking(self, slot, job, toks):
        """the slot's new tokens; where the thinking cap cuts inside them: those before the cut, the ones fed to end the
        thinking and the one the model goes on with. Decided here, not by the request's thread: that one reads the tokens
        while the slot's next cycles run"""
        cut = job.think.look(toks)
        if cut is None:
            return toks
        keep, ids = cut
        self.eng.slot_feed(slot, len(self.seq[slot]) + keep, ids)
        return toks[:keep] + ids + self.eng.slots_step([slot])[0]  # (hands out the feed's token, no launch)

    def run(self):
        while True:
            try:
                self.cycle()
            except Exception as e:  # (a fault of the scheduler's own: its requests get it, the next ones are served)
                log(f"slot scheduler: {e!r}")
                CON.line(traceback.format_exc().rstrip())
                for s in list(self.filling):
                    self._fail(s, self.filling.pop(s), e)
                for s in list(self.active):
                    self._fail(s, self.active.pop(s), e)
                for job in list(self.admit):
                    self._fail(self.admit.pop(job), job, e)

    def cycle(self):
        """admits waiting requests to free slots, feeds one prompt chunk, runs one engine cycle of the decoding slots"""
        eng = self.eng
        with self.cv:
            while True:
                for job in [j for j in self.pending if j.closed]:  # (its client left while it waited)
                    self.pending.remove(job)
                    self._end(job)
                if self.pending or self.filling or self.active:
                    break
                if not self.warm:  # idle: the GPU's clocks stay up for MK_KEEP_WARM_S, as after a request one at a time
                    self.warm = True
                    self.idle()
                    eng.keep_warm(True)
                self.cv.wait()
            now = self.clock()
            while self.pending and self.free:
                job = self.pending.popleft()
                self.admit[job] = None
                # the slot holding this conversation; else the one whose loss costs least (an empty one before evicting
                # another conversation whose shared tokens no checkpoint covers): reused - discarded tokens of the slot's
                # last prompt (open-jet counts its reply too, which the conversation's own next turn re-renders: then a
                # long reply could send that turn to another conversation's slot)
                match = {s: common_prefix(self.seq[s], job.toks) for s in self.free}
                replies = reply_starts(job.toks, self.asst)
                slot = max(self.free, key=lambda s: self.score(s, job.toks, match[s], replies, now))
                self.free.remove(slot)
                self.admit[job], job.match = slot, match[slot]
        if self.warm:
            self.warm = False
            eng.keep_warm(False)
        for job, slot in list(self.admit.items()):
            job.held = len(self.seq[slot])
            try:
                # (exact reuse: see the class; a slot holding nothing past its last prompt, one whose prompt was
                # abandoned, is kept whole: from its end the first call could only go back to an earlier checkpoint)
                p = self.held[slot]
                if self.exact and 0 < p < len(self.seq[slot]) and job.match >= p:
                    eng.slot_begin(slot, job.toks[:p], *job.sp)
                self._begin(slot, job)
            except Exception as e:  # (reported to the request; the others go on)
                del self.admit[job]
                self._fail(slot, job, e)
                continue
            job.slot, job.t_begin, job.state = slot, time.time(), "prefill"
            self.seq[slot], self.held[slot], self.last[slot] = list(job.toks), len(job.toks), job
            self.filling[slot] = job
            del self.admit[job]
        for slot in [s for s, j in self.active.items() if j.closed]:
            self._finish(slot)
        fed = None  # (the slot whose prompt this cycle completes)
        if self.filling:  # one chunk of a waiting prompt: a closed one's slot is freed first; then the prompt with the
            # fewest tokens left (the oldest of those), unless one was passed over for as many tokens as it has left: the
            # oldest such, to its end. So no prompt waits longer than its own feed takes (MK_EXACT: the order changes no row)
            # A prompt that begins as one being read waits for that one's checkpoint and copies what lies before it: that part
            # is read for both, so it does not pass over the waiting one, whose turn goes to the other
            waits = {s: w for s in self.filling for w in [self._awaits(s)] if w} if len(self.filling) > 1 else {}
            slot = next((s for s, j in self.filling.items() if j.closed), None)
            if slot is None:
                due = next((s for s, j in self.filling.items() if j.passed >= j.left), None)
                slot = due
                while slot in waits:  # (it waits for one that is fed, or that got its slot before it: no circle)
                    slot = waits[slot][0]
            if slot is None:
                slot = min((s for s in self.filling if s not in waits), key=lambda s: self.filling[s].left)
            job = self.filling[slot]
            there = self._again(slot)  # (the prompt it waited for may have ended early, behind a checkpoint that serves it)
            try:
                if not there:
                    pass
                elif job.closed:  # (the slot keeps what was fed)
                    eng.slot_prefill(slot, 0)
                    self._abandon(slot, job, job.toks[:len(job.toks) - job.left])
                else:
                    mixed = self.active and self.mix > 0
                    # (a call of its own can hold the whole prompt: a watcher stops it once the job is closed; a mixed
                    # chunk of 256 rows is within one engine chunk, which a cancel does not split)
                    left = job.left
                    rows = self.mix if mixed else (self.chunk if self.active else self.solo) or 1 << 30
                    ends = [p - (len(job.toks) - left) for s, p in waits.values() if s == slot]
                    rows = min([rows] + [k for k in ends if k > 0])
                    with self.watch(lambda: job.closed) if self.watch and not mixed else contextlib.nullcontext():
                        job.left = eng.slot_prefill(slot, rows)
                    for s, other in self.filling.items():  # (the prompts this chunk went before)
                        if other is not job and waits.get(s, (None, 0))[0] != slot:
                            other.passed += left - job.left
                    for s in [s for s, (at, p) in waits.items() if at == slot and len(job.toks) - job.left >= p]:
                        self._again(s)
                    if job.left == 0:
                        self._prefilled(slot, job)
                        fed = slot
            except PrefillCancelled:  # (its client left during the call: the slot holds a prefix of the prompt)
                self._abandon(slot, job, self._kept(slot))
            except Exception as e:  # (the chunk's own request fails: the decoding slots were not stepped, they go on)
                self.filling.pop(slot, None)
                self._fail(slot, job, e)
        if fed in self.active:  # (its first token, which the prompt's last chunk made: the engine hands it out, no launch)
            self._step([fed])
        if self._reads_on(fed):
            return
        if self.active and self._step(sorted(self.active)):
            self.cycles += 1
