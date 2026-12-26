"""The engine's C API through ctypes."""
import array
import contextlib
import ctypes
import json
import os
import re
import threading

import mk_limits
from mk_errors import BadRequest, ContextOverflow, PrefillCancelled

# the C API version this binding is written for: qwen38_mk_c.h's QWEN38_MK_API_VERSION (tests/test_engine_capi.py checks
# that they agree)
API_VERSION = 1

# a -DMK_MAXD definition in the build's flags (nvcc's -D NAME=VALUE or -DNAME=VALUE; a C integer: decimal, hex, octal)
MAXD_FLAG = re.compile(r"-D\s*MK_MAXD=(0[xX][0-9a-fA-F]+|\d+)(?![\w.])")
# mk_build_info's maxd field in build info that is not JSON (MKFLAGS with a quote; the field comes after the flags)
MAXD_RAW = re.compile(r'"maxd": (\d+)[,}]')


def reply_reserve(build):
    """the positions a reply leaves free at the context's end (ContextOverflow.RESERVE) for a library's build (mk_build_info):
    the engine steps while n + MAXD + 2 < ctx, MAXD the verify pass's rows, 8, or 16 in a -DMK_MAXD=16 build. MAXD is the
    build's own number ("maxd"); a library before it: the last -DMK_MAXD definition in the flags, as for the compiler.
    Build info that is not JSON is searched as text"""
    if not isinstance(build, dict):
        return ContextOverflow.RESERVE
    maxd = build.get("maxd")
    if "raw" in build:
        found = MAXD_RAW.findall(str(build["raw"]))
        maxd = int(found[-1]) if found else None
    if not (isinstance(maxd, int) and not isinstance(maxd, bool) and maxd > 0):
        found = MAXD_FLAG.findall(str(build.get("flags", build.get("raw", ""))))
        if not found:
            return ContextOverflow.RESERVE
        v = found[-1]
        maxd = int(v, 16) if v[:2] in ("0x", "0X") else int(v, 8) if len(v) > 1 and v[0] == "0" else int(v)
    return max(ContextOverflow.RESERVE, maxd + 3)


# the ids Engine.tokenize's first pass has room for at most: a text with more is tokenized twice (the first pass counts)
TOKENIZE_IDS = 1 << 20


def c_ints(values):
    """a list of ints (token ids) as a C int array for the C API, through array('i') (C int too): several times faster
    than ctypes' constructor for a long prompt, the same bytes; a value outside int's range is an OverflowError, where
    ctypes' constructor would wrap it. The ctypes array keeps the array it is made from alive."""
    a = array.array("i", values)
    return (ctypes.c_int * len(a)).from_buffer(a) if a else (ctypes.c_int * 0)()


def ints(out, n):
    """the first n values of a C int array (ctypes) as a list, read through its buffer"""
    return memoryview(out).cast("B").cast("i")[:n].tolist()


class Engine:
    """ctypes binding of capi.cpp"""

    def __init__(self, lib, model, ctx, n_draft, draft_vocab, kv_mode=-1, mtp=None):
        L = self.L = ctypes.CDLL(lib)
        # a library of another C API version is refused before the load; one before mk_api_version is served with what
        # its exports offer (the hasattr checks below)
        if hasattr(L, "mk_api_version"):
            L.mk_api_version.restype, L.mk_api_version.argtypes = ctypes.c_int, []
            v = L.mk_api_version()
            if v != API_VERSION:
                raise RuntimeError(f"{lib} has C API version {v}, this server needs version {API_VERSION} "
                                   f"(qwen38_mk_c.h): use a library and a server of the same build (rebuild the library)")
        vp, ip, cp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p
        sig = {
            "mk_new": (vp, [cp, ctypes.c_int, ctypes.c_int, cp, ctypes.c_int]),
            "mk_last_error": (cp, []),
            "mk_chat_template": (ctypes.c_int, [vp, cp, ctypes.c_int]),
            "mk_tokenize": (ctypes.c_int, [vp, cp, ctypes.c_int, ip, ctypes.c_int]),
            "mk_piece": (ctypes.c_int, [vp, ctypes.c_int, cp, ctypes.c_int]),
            "mk_is_eog": (ctypes.c_int, [vp, ctypes.c_int]),
            "mk_set_sampling": (ctypes.c_int, [vp, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                                               ctypes.c_ulonglong]),
            "mk_set_penalty": (ctypes.c_int, [vp, ctypes.c_float, ctypes.c_float]),
            "mk_prefill": (ctypes.c_int, [vp, ip, ctypes.c_int]),
            "mk_prefill_ck": (ctypes.c_int, [vp, ip, ctypes.c_int, ctypes.c_int]),
            "mk_step": (ctypes.c_int, [vp, ip, ctypes.c_int]),
            "mk_reset": (None, [vp]),
            "mk_truncate": (ctypes.c_int, [vp, ctypes.c_int]),
            "mk_sequence": (ctypes.c_int, [vp, ip, ctypes.c_int]),
            "mk_committed": (ctypes.c_int, [vp]),
            "mk_checkpoint_pos": (ctypes.c_int, [vp]),
            "mk_rewind_to_checkpoint": (ctypes.c_int, [vp]),
        }
        opt = {  # checkpoint pool (libraries before it: one checkpoint)
            "mk_prefill_cks": (ctypes.c_int, [vp, ip, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int]),
            "mk_checkpoints": (ctypes.c_int, [vp, ip, ctypes.c_int]),
            "mk_rewind_to": (ctypes.c_int, [vp, ctypes.c_int]),
        }
        for name, (res, args) in sig.items():
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        self.pool = all(hasattr(L, name) for name in opt)
        if self.pool:
            for name, (res, args) in opt.items():
                f = getattr(L, name)
                f.restype, f.argtypes = res, args
        # images (libraries before it: text only)
        self.images = hasattr(L, "mk_prefill_img")
        if self.images:
            L.mk_prefill_img.restype = ctypes.c_int
            L.mk_prefill_img.argtypes = [vp, ip, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ip, ip, ip,
                                         ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
            L.mk_n_embd.restype, L.mk_n_embd.argtypes = ctypes.c_int, []
        dv = draft_vocab.encode() if draft_vocab else None
        if mtp is not None:  # --mtp FILE / --no-mtp ("none"); otherwise the model file's MTP layer (or MK_MTP / MK_NO_MTP)
            if not hasattr(L, "mk_new_mtp"):
                raise RuntimeError("--mtp / --no-mtp need a newer libqwen38mk (mk_new_mtp)")
            L.mk_new_mtp.restype = vp
            L.mk_new_mtp.argtypes = [cp, ctypes.c_int, ctypes.c_int, cp, ctypes.c_int, cp]
            self.h = L.mk_new_mtp(model.encode(), ctx, n_draft, dv, kv_mode, mtp.encode())
        else:
            self.h = L.mk_new(model.encode(), ctx, n_draft, dv, kv_mode)
        if not self.h:
            raise RuntimeError(L.mk_last_error().decode(errors="replace"))
        self.has_mtp = True  # False: no MTP layer, plain decoding at depth 0
        if hasattr(L, "mk_has_mtp"):
            L.mk_has_mtp.restype, L.mk_has_mtp.argtypes = ctypes.c_int, [vp]
            self.has_mtp = L.mk_has_mtp(self.h) == 1
        self.ctx = ctx
        self._pieces = {}
        # MK_EXACT engines (exact reuse): prefill rows do not depend on the chunking; see Server.load_prompt
        self.exact = False
        if hasattr(L, "mk_exact"):
            L.mk_exact.restype, L.mk_exact.argtypes = ctypes.c_int, [vp]
            self.exact = L.mk_exact(self.h) == 1
        # keep-warm (MK_KEEP_WARM_S; libraries before it: none)
        self._warm = hasattr(L, "mk_keep_warm")
        if self._warm:
            L.mk_keep_warm.restype, L.mk_keep_warm.argtypes = ctypes.c_double, [vp, ctypes.c_int]
        # prefill cancel (libraries before it: a disconnect during a prefill is noticed when it ends)
        self._cancel = hasattr(L, "mk_cancel")
        if self._cancel:
            L.mk_cancel.restype, L.mk_cancel.argtypes = ctypes.c_int, [vp, ctypes.c_int]
        # prefill progress for the console (libraries before it: elapsed time only)
        self._progress = hasattr(L, "mk_prefill_progress")
        if self._progress:
            L.mk_prefill_progress.restype, L.mk_prefill_progress.argtypes = None, [vp, ip, ip]
        # decode statistics (mk_stats2: 64-bit, with the page-locked host memory; libraries before it: mk_stats, whose
        # long is 32 bits on Windows); the library's build (commit, engine flags; libraries before it: unknown)
        self._stats = hasattr(L, "mk_stats")
        if self._stats:
            lp = ctypes.POINTER(ctypes.c_long)
            L.mk_stats.restype, L.mk_stats.argtypes = None, [vp, lp, lp, lp]
        self._stats2 = hasattr(L, "mk_stats2")
        if self._stats2:
            L.mk_stats2.restype = ctypes.c_int
            L.mk_stats2.argtypes = [vp, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
        # conversation state in host memory: side requests and parked conversations (libraries before it: neither)
        self.store = hasattr(L, "mk_park")
        if self.store:
            ll, llp, ci = ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), ctypes.c_int
            for name, res, args in (("mk_store_budget", ci, [vp, ll]), ("mk_store_reserve", ci, [vp, ll]),
                                    ("mk_store_info", ci, [vp, llp, ci]), ("mk_kv_sizes", None, [vp, llp, llp, llp, llp]),
                                    ("mk_side_begin", ci, [vp]), ("mk_side_end", ci, [vp]), ("mk_side_drop", ci, [vp]),
                                    ("mk_side_active", ci, [vp]), ("mk_park", ci, [vp, ci]), ("mk_unpark", ci, [vp, ci]),
                                    ("mk_park_drop", ci, [vp, ci]), ("mk_park_need", ll, [vp, ci])):
                f = getattr(L, name)
                f.restype, f.argtypes = res, args
        # a side request's own conversation parked after it, and continued inside a later one (libraries before: neither)
        # (MK_STORE_LIVE=0 on an MK_EXACT engine: the copies hold no live recurrent state and window rings)
        self.store_live = not self.exact or mk_limits.env_int("MK_STORE_LIVE", 1, 0) != 0
        # (the host store grows by this many bytes; the engine has checked the value)
        self.store_chunk = max(1, int(os.environ.get("MK_STORE_CHUNK_MIB", "").strip() or 32)) << 20
        self.side_keep = self.store and hasattr(L, "mk_side_end_park") and hasattr(L, "mk_side_unpark")
        if self.side_keep:
            L.mk_side_end_park.restype, L.mk_side_end_park.argtypes = ctypes.c_int, [vp, ctypes.c_int, ip]
            L.mk_side_unpark.restype, L.mk_side_unpark.argtypes = ctypes.c_int, [vp, ctypes.c_int]
        # a conversation's state in the caller's buffers (--keep-conversations; libraries before it: nothing is saved)
        ci, tx = ctypes.c_int, ctypes.c_char_p
        keeps = {"mk_keep_desc": [vp, tx, ci], "mk_keep_rows": [vp, ci, ci, ci, tx, ci], "mk_keep_ck": [vp, ci, ci, tx, ci, ip],
                 "mk_keep_spans": [vp, ci, ip, ci], "mk_keep_put_rows": [vp, ci, ci, ci, tx, ci],
                 "mk_keep_put": [vp, ip, ci, ip, ci, ci, tx, ci]}
        self.keeps = self.store and all(hasattr(L, name) for name in keeps)
        for name, args in keeps.items() if self.keeps else ():
            f = getattr(L, name)
            f.restype, f.argtypes = ci, args
        # pinned checkpoints: a prompt's shared prefix (a client's system prompt and tools) survives the pool's thinning
        # and parking (libraries before them: nothing is pinned, parked conversations keep their newest checkpoints only)
        self.ck_pins = hasattr(L, "mk_ck_pin") and hasattr(L, "mk_ck_pinned")
        if self.ck_pins:
            L.mk_ck_pin.restype, L.mk_ck_pin.argtypes = ctypes.c_int, [vp, ip, ctypes.c_int]
            L.mk_ck_pinned.restype, L.mk_ck_pinned.argtypes = ctypes.c_int, [vp, ip, ctypes.c_int]
        # the GPU's free memory and name (libraries before them: unknown)
        self._device = hasattr(L, "mk_device_mem") and hasattr(L, "mk_device_name")
        if self._device:
            llp = ctypes.POINTER(ctypes.c_longlong)
            L.mk_device_mem.restype, L.mk_device_mem.argtypes = ctypes.c_int, [vp, llp, llp]
            L.mk_device_name.restype, L.mk_device_name.argtypes = ctypes.c_int, [vp, cp, ctypes.c_int]
        # step ahead: a step launches the next cycle before it returns its tokens (libraries before it: the next call does)
        self.steps_ahead = hasattr(L, "mk_step_ahead") and hasattr(L, "mk_step_finish")
        if self.steps_ahead:
            L.mk_step_ahead.restype, L.mk_step_ahead.argtypes = ctypes.c_int, [vp, ip, ctypes.c_int, ctypes.c_int]
            L.mk_step_finish.restype, L.mk_step_finish.argtypes = ctypes.c_int, [vp]
        # tokens fed into a running reply (--think-cap; libraries before it: the thinking is never cut)
        self.feeds = hasattr(L, "mk_feed") and hasattr(L, "mk_slot_feed")
        if self.feeds:
            L.mk_feed.restype, L.mk_feed.argtypes = ctypes.c_int, [vp, ctypes.c_int, ip, ctypes.c_int]
            L.mk_slot_feed.restype = ctypes.c_int
            L.mk_slot_feed.argtypes = [vp, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int]
        # parallel slots (--agents: SlotScheduler; open-jet's slot API, MKEngine::slots_open; libraries before them: none)
        self.slots = all(hasattr(L, n) for n in ("mk_slots_open2", "mk_slot_begin2", "mk_slot_prefill", "mk_slots_step",
                                                 "mk_slot_sequence"))
        if self.slots:
            ci, cf = ctypes.c_int, ctypes.c_float
            for name, args in (("mk_slots_open2", [vp, ci, ci, ci]),
                               ("mk_slot_begin2", [vp, ci, ip, ci, cf, cf, ci, cf, ctypes.c_ulonglong, ci, ci]),
                               ("mk_slot_prefill", [vp, ci, ci]), ("mk_slots_step", [vp, ip, ci, ip, ci, ip]),
                               ("mk_slot_sequence", [vp, ci, ip, ci])):
                f = getattr(L, name)
                f.restype, f.argtypes = ci, args
        # a beginning shared between slots (libraries before it: a slot reuses its own sequence only)
        self.slot_share = self.slots and hasattr(L, "mk_slot_match")
        if self.slot_share:
            L.mk_slot_match.restype, L.mk_slot_match.argtypes = ctypes.c_int, [vp, ctypes.c_int, ip, ctypes.c_int]
        # each slot's decode cycles and drafts (the reply lines' draft acceptance; libraries before it: none)
        self.slot_stats_ok = self.slots and hasattr(L, "mk_slot_stats")
        if self.slot_stats_ok:
            lp = ctypes.POINTER(ctypes.c_long)
            # (PyDLL keeps the interpreter's lock over the call: it only copies three counters, and a call that gives the
            # lock away waits behind every client thread to get it back, once per slot and cycle)
            self._slot_stats = ctypes.PyDLL(lib).mk_slot_stats
            self._slot_stats.restype, self._slot_stats.argtypes = ctypes.c_int, [vp, ctypes.c_int, lp, lp, lp]
        self.n_vocab = 0  # (libraries before mk_n_vocab: unknown)
        if hasattr(L, "mk_n_vocab"):
            L.mk_n_vocab.restype, L.mk_n_vocab.argtypes = ctypes.c_int, [vp]
            self.n_vocab = L.mk_n_vocab(self.h)
        # tokenizer flags and token attributes (libraries before them: special tokens always parsed, no BOS / EOS)
        self.tok_flags = hasattr(L, "mk_tokenize2") and hasattr(L, "mk_token_attr") and self.n_vocab > 0
        if self.tok_flags:
            L.mk_tokenize2.restype = ctypes.c_int
            L.mk_tokenize2.argtypes = [vp, cp, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            L.mk_token_attr.restype, L.mk_token_attr.argtypes = ctypes.c_int, [vp, ctypes.c_int]
        self._controls = self._longest = self._eog = None  # (_walk_vocab, once)
        self.build = None
        if hasattr(L, "mk_build_info"):
            L.mk_build_info.restype, L.mk_build_info.argtypes = ctypes.c_char_p, []
            raw = L.mk_build_info().decode(errors="replace")
            try:
                self.build = json.loads(raw)
            except ValueError:
                self.build = {"raw": raw}
        self.reserve = reply_reserve(self.build)

    def stats(self):
        """(decode cycles, drafted tokens, accepted drafts) since the load or the engine's last reset (a cache miss, a
        CUDA error), or None (a library without mk_stats)"""
        if self._stats2:
            out = (ctypes.c_longlong * 3)()
            if self.L.mk_stats2(self.h, out, 3) == 3:
                return out[0], out[1], out[2]
        if not self._stats:
            return None
        c, d, a = ctypes.c_long(), ctypes.c_long(), ctypes.c_long()
        self.L.mk_stats(self.h, ctypes.byref(c), ctypes.byref(d), ctypes.byref(a))
        return c.value, d.value, a.value

    def pinned_bytes(self):
        """the page-locked host memory the process holds through the library now, bytes (the token table, the checkpoint
        pool, the host store's chunks, the slots' checkpoints, ...: mk_stats2's out[6]; host counters, any thread), or
        None (a library without mk_stats2)"""
        if not self._stats2:
            return None
        out = (ctypes.c_longlong * 7)()
        return out[6] if self.L.mk_stats2(self.h, out, 7) == 7 else None

    def pinned_mib(self):
        """pinned_bytes in MiB (one decimal), or None"""
        b = self.pinned_bytes()
        return None if b is None else round(b / 2**20, 1)

    def vram_free(self):
        """the GPU's free memory in MiB, every program's use counted, or None (unknown)"""
        if not self._device:
            return None
        v = ctypes.c_longlong()
        return v.value >> 20 if self.L.mk_device_mem(self.h, ctypes.byref(v), None) == 0 else None

    def gpu_name(self):
        """the driver's name of the GPU, or None (unknown)"""
        if not self._device:
            return None
        buf = ctypes.create_string_buffer(256)
        n = self.L.mk_device_name(self.h, buf, 256)
        return buf.raw[:min(n, 256)].decode(errors="replace") if n > 0 else None

    def _err(self, what):
        return RuntimeError(f"{what}: {self.L.mk_last_error().decode(errors='replace')}")

    def chat_template(self):
        n = self.L.mk_chat_template(self.h, None, 0)
        buf = ctypes.create_string_buffer(n + 1)
        self.L.mk_chat_template(self.h, buf, n)
        return buf.raw[:n].decode()

    def tokenize(self, text, special=True, add_special=False, most=None, hold=None):
        """text -> token ids. special: the text of control tokens (<|im_start|>, ...) becomes those tokens, else plain text;
        add_special: the vocabulary's BOS / EOS where it adds them (llama_tokenize's parse_special / add_special;
        other than the defaults they need mk_tokenize2: ValueError without it). most: a text whose first pass counts
        more tokens is ContextOverflow(count, most) there, without the second pass (a prompt that cannot fit). hold: called
        with that count before the second pass makes room for the ids"""
        b = text.encode()
        if len(b) > 2 ** 31 - 1:  # (the C API takes the length as an int)
            raise BadRequest(f"a prompt text of {len(b):,} bytes: the tokenizer takes at most 2 GiB")
        if special and not add_special:
            def run(out, cap):
                return self.L.mk_tokenize(self.h, b, len(b), out, cap)
        elif self.tok_flags:
            def run(out, cap):
                return self.L.mk_tokenize2(self.h, b, len(b), out, cap, int(add_special), int(special))
        else:
            raise ValueError("parse_special false / add_special need a newer libqwen38mk (mk_tokenize2)")
        cap = min(len(b) + 16, TOKENIZE_IDS)  # (a longer text is tokenized twice: the first call returns its count)
        out = (ctypes.c_int * cap)()
        n = run(out, cap)
        if -2 ** 31 < n < 0:  # (-count: a longer buffer; INT_MIN: an error)
            if most is not None and -n > most:
                raise ContextOverflow(-n, most)
            if hold is not None:
                hold(-n)
            cap = -n
            out = (ctypes.c_int * cap)()
            n = run(out, cap)
        if n < 0:
            raise self._err("tokenize")
        return ints(out, n)

    def controls(self):
        """{text: id} of the vocabulary's control (and unknown) tokens: the ones whose text tokenize(special=False) keeps
        as text (user-defined ones such as <think> are tokens either way); {} without mk_token_attr. Read once, with
        longest_piece (_walk_vocab)."""
        if self._controls is None:
            self._walk_vocab()
        return self._controls

    def _walk_vocab(self):
        """one pass over the vocabulary for longest_piece, controls and is_eog: a mk_piece and a mk_is_eog call per token id
        and, with mk_token_attr, an attribute call (248,320 ids); a control token's text through piece()"""
        L, buf, most, controls, eog = self.L, ctypes.create_string_buffer(256), 0, {}, set()
        # (a loaded library's exports as function objects without argtypes, the handle as a c_void_p, the ids and sizes
        # as C ints: the same calls without ctypes converting each argument, ~0.3 us of the ~0.7 a call costs)
        lean = isinstance(L, ctypes.CDLL)
        piece, ends = (L["mk_piece"], L["mk_is_eog"]) if lean else (L.mk_piece, L.mk_is_eog)
        attr = (L["mk_token_attr"] if lean else L.mk_token_attr) if self.tok_flags else None
        h = ctypes.c_void_p(self.h) if lean else self.h
        for t in range(self.n_vocab):
            n = piece(h, t, buf, 256)
            most = max(most, -n if -2 ** 31 < n < 0 else n)  # (-size: longer than the buffer; INT_MIN: an error)
            if ends(h, t):
                eog.add(t)
            if attr is not None:
                a = attr(h, t)
                if a > 0 and a & 0x9:  # (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN)
                    text = self.piece(t).decode(errors="replace")
                    if text:
                        controls.setdefault(text, t)
        self._longest, self._controls, self._eog = most, controls, frozenset(eog)

    def piece(self, tok):
        p = self._pieces.get(tok)
        if p is None:
            buf = ctypes.create_string_buffer(256)
            n = self.L.mk_piece(self.h, tok, buf, 256)
            if -2 ** 31 < n < 0:  # (-size: a longer piece, read again into its size, as tokenize does; INT_MIN: an error)
                buf = ctypes.create_string_buffer(-n)
                n = self.L.mk_piece(self.h, tok, buf, -n)
            p = buf.raw[:max(n, 0)]
            if n >= 0:  # (an error, INT_MIN, is not kept: the next call asks the library again)
                self._pieces[tok] = p
        return p

    def longest_piece(self):
        """the byte length of the vocabulary's longest token piece, as piece() gives it (a control token's text too): the
        most text a token of tokenize() stands for. 0 without mk_n_vocab. Read once, with controls (_walk_vocab); no
        piece kept but the control tokens'."""
        if self._longest is None:
            self._walk_vocab()
        return self._longest

    def is_eog(self, tok):
        """from the vocabulary's end tokens, read once (_walk_vocab): a library call for each token would give the
        interpreter's lock away while the GPU waits for the next step; without mk_n_vocab it is that call"""
        if not self.n_vocab:
            return bool(self.L.mk_is_eog(self.h, tok))
        if self._eog is None:
            self._walk_vocab()
        return tok in self._eog

    def keep_warm(self, on=True):
        """on: keep the GPU's clocks up for MK_KEEP_WARM_S seconds from now (the engine stops the load before its next
        GPU work); off: stop now. Returns the window in seconds (0: off)."""
        return self.L.mk_keep_warm(self.h, 1 if on else 0) if self._warm else 0.0

    @contextlib.contextmanager
    def cancel_when(self, gone, every=0.05):
        """runs the block (a prefill call) next to a watcher thread that polls gone() every `every` seconds: once it
        returns True, the engine stops the prefill at its next chunk boundary (mk_cancel: a host flag) and the call
        raises PrefillCancelled, with the sequence at that boundary (an MK_EXACT engine) or back at the newest checkpoint
        the prefill neither saved nor evicted"""
        if not self._cancel or gone is None:
            yield
            return
        self.L.mk_cancel(self.h, 0)
        done = threading.Event()

        def watch():
            while not done.wait(every):
                if gone():
                    self.L.mk_cancel(self.h, 1)
                    return
        th = threading.Thread(target=watch, name="mk-cancel-watch", daemon=True)
        th.start()
        try:
            yield
        finally:
            done.set()
            th.join()
            self.L.mk_cancel(self.h, 0)

    def prefill_progress(self):
        """(done, total) positions of the running prefill's batched part, callable from any thread while it runs; None
        for a library without mk_prefill_progress"""
        if not self._progress:
            return None
        d, t = ctypes.c_int(), ctypes.c_int()
        self.L.mk_prefill_progress(self.h, ctypes.byref(d), ctypes.byref(t))
        return d.value, t.value

    def set_sampling(self, temp, top_p, top_k, min_p, seed):
        if self.L.mk_set_sampling(self.h, temp, top_p, top_k, min_p, seed) < 0:
            raise self._err("sampling")

    def set_penalty(self, presence, frequency):
        if self.L.mk_set_penalty(self.h, presence, frequency) < 0:
            raise self._err("penalty")

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        """cks: more checkpoint positions (absolute; the engine moves them onto its scan grid), ck_at stays exact.
        images: (pos, nx, ny, rows address) of each image the fed positions overlap (absolute positions)"""
        arr = c_ints(toks)
        if images:
            k = len(images)
            ca = (ctypes.c_int * max(len(cks), 1))(*cks)
            pos, nx, ny = ((ctypes.c_int * k)(*[im[j] for im in images]) for j in range(3))
            rows = (ctypes.c_void_p * k)(*[im[3] for im in images])
            r = self.L.mk_prefill_img(self.h, arr, len(toks), ca, len(cks), ck_at, pos, nx, ny, rows, k)
        elif self.pool and cks:
            ca = (ctypes.c_int * len(cks))(*cks)
            r = self.L.mk_prefill_cks(self.h, arr, len(toks), ca, len(cks), ck_at)
        else:
            r = self.L.mk_prefill_ck(self.h, arr, len(toks), ck_at)
        if r == -2:  # (mk_cancel)
            raise PrefillCancelled(self.L.mk_last_error().decode(errors="replace"))
        if r < 0:
            raise self._err("prefill")
        return r

    def step(self):
        out = (ctypes.c_int * 16)()
        n = self.L.mk_step(self.h, out, 16)
        if n < 0:
            raise self._err("decode")
        return list(out[:n])

    def step_ahead(self, left):
        """step for a reply that may still take `left` tokens, this cycle's included: unless they are used up or one of the
        cycle's ends the reply, the next cycle already runs when this returns (step_finish: the reply ended otherwise)"""
        out = (ctypes.c_int * 16)()
        n = self.L.mk_step_ahead(self.h, out, 16, left)
        if n < 0:
            raise self._err("decode")
        return list(out[:n])

    def step_finish(self):
        """the cycle step_ahead left running, if any, ends: its tokens stay in the sequence, uncounted"""
        if self.L.mk_step_finish(self.h) < 0:
            raise self._err("decode")

    def feed(self, at, toks):
        """goes on in the running reply with toks from position `at` of the sequence on, in place of what the model emitted
        there (inside its last cycle); returns the token the model goes on with"""
        r = self.L.mk_feed(self.h, at, c_ints(toks), len(toks))
        if r < 0:
            raise self._err("feed")
        return r

    def reset(self):
        self.L.mk_reset(self.h)

    def truncate(self, n):
        if self.L.mk_truncate(self.h, n) < 0:
            raise self._err("truncate")

    def sequence(self):
        n = self.L.mk_sequence(self.h, None, 0)
        out = (ctypes.c_int * max(n, 1))()
        self.L.mk_sequence(self.h, out, n)
        return ints(out, n)

    def committed(self):
        return self.L.mk_committed(self.h)

    def checkpoint_pos(self):
        return self.L.mk_checkpoint_pos(self.h)

    def rewind_to_checkpoint(self):
        return self.L.mk_rewind_to_checkpoint(self.h) == 0

    def checkpoints(self):
        if not self.pool:
            ck = self.checkpoint_pos()
            return [ck] if ck >= 0 else []
        n = self.L.mk_checkpoints(self.h, None, 0)
        out = (ctypes.c_int * max(n, 1))()
        self.L.mk_checkpoints(self.h, out, n)
        return list(out[:n])

    def rewind_to(self, pos):
        if not self.pool:
            return pos == self.checkpoint_pos() and self.rewind_to_checkpoint()
        return self.L.mk_rewind_to(self.h, pos) == 0

    def ck_pin(self, positions):
        """pins, for each position P, the checkpoint at the last position in (P - 32, P]: one there now, else the one the
        next prefill saves there (MKEngine::ck_pin). Pinned checkpoints are never evicted from the pool and are parked
        with the conversation (besides its newest --park-cks)"""
        arr = (ctypes.c_int * max(len(positions), 1))(*positions)
        if self.L.mk_ck_pin(self.h, arr, len(positions)) < 0:
            raise self._err("checkpoint pin")

    def pinned(self):
        """positions of the pinned checkpoints (ascending)"""
        n = self.L.mk_ck_pinned(self.h, None, 0)
        out = (ctypes.c_int * max(n, 1))()
        self.L.mk_ck_pinned(self.h, out, n)
        return list(out[:n])

    # ---- host store: side requests, parked conversations (MKEngine::store_budget, side_begin, park) ----
    def store_budget(self, nbytes):
        if self.L.mk_store_budget(self.h, nbytes) < 0:
            raise self._err("host store")

    def store_reserve(self, nbytes):
        """allocates the store's memory until nbytes are free, as far as its budget and the host's page-locked memory go
        (store_info's budget is lower afterwards when the latter ran out)"""
        if self.L.mk_store_reserve(self.h, nbytes) < 0:
            raise self._err("host store")

    def store_info(self):
        """{budget, allocated, used, parked, last_bytes, last_ms, side_ms, kv_token_bytes, side_park_bytes, side_park_ms}"""
        out = (ctypes.c_longlong * 10)()
        n = self.L.mk_store_info(self.h, out, 10)
        keys = ("budget", "allocated", "used", "parked", "last_bytes", "last_us", "side_us", "kv_token_bytes",
                "side_park_bytes", "side_park_us")
        d = dict(zip(keys, out[:n]))
        d["last_ms"], d["side_ms"] = d.pop("last_us", 0) / 1e3, d.pop("side_us", 0) / 1e3
        d["side_park_ms"] = d.pop("side_park_us", 0) / 1e3
        return d

    def kv_sizes(self):
        """bytes: (per KV token, the window rings, the recurrent state, one checkpoint)"""
        v = [ctypes.c_longlong() for _ in range(4)]
        self.L.mk_kv_sizes(self.h, *[ctypes.byref(x) for x in v])
        return tuple(x.value for x in v)

    def side_begin(self):
        """True: the sequence is kept aside (the engine looks reset); False: no room in the host store"""
        r = self.L.mk_side_begin(self.h)
        if r < 0:
            raise self._err("side request")
        return r == 0

    def side_end(self):
        """True: the kept sequence is back bit for bit; False: it was dropped (the store ran full: the engine is reset)"""
        r = self.L.mk_side_end(self.h)
        if r < 0:
            raise self._err("side request")
        return r == 1

    def side_end_park(self, max_cks):
        """side_end, with the side request's own conversation parked first: (kept back, its entry id or None). Kept back
        False: the kept sequence was lost (the store ran full) and the side request's conversation stays live"""
        pid = ctypes.c_int(0)
        r = self.L.mk_side_end_park(self.h, max_cks, ctypes.byref(pid))
        if r < 0:
            raise self._err("side request")
        return r == 1, pid.value or None

    def side_unpark(self, pid):
        """right after side_begin: the side request continues parked conversation pid (its entry is freed); False: no
        room in the host store for what that moves aside (nothing changed)"""
        r = self.L.mk_side_unpark(self.h, pid)
        if r < 0:
            raise self._err("side request")
        return r == 0

    def side_active(self):
        return self.L.mk_side_active(self.h) == 1

    def side_drop(self):
        self.L.mk_side_drop(self.h)

    def park(self, max_cks):
        """a snapshot of the sequence in the host store: its id, or None (no room)"""
        r = self.L.mk_park(self.h, max_cks)
        if r == -3:
            return None
        if r < 0:
            raise self._err("park")
        return r or None

    def unpark(self, pid):
        if self.L.mk_unpark(self.h, pid) < 0:
            raise self._err("restore")

    def park_drop(self, pid):
        self.L.mk_park_drop(self.h, pid)

    def park_need(self, max_cks):
        return self.L.mk_park_need(self.h, max_cks)

    # ---- a conversation's state in buffers of the caller (a bytearray; pid 0: the engine's own sequence, else a parked one) ----
    def _keep(self, r):
        if r < 0:
            raise self._err("saved conversation")
        return r

    def keep_desc(self):
        """the GPU, the KV format and the sizes a saved conversation depends on, as text"""
        buf = ctypes.create_string_buffer(4096)
        n = self._keep(self.L.mk_keep_desc(self.h, buf, 4096))
        return buf.raw[:min(n, 4096)].decode(errors="replace")

    def keep_rows(self, pid, a, b, buf):
        """KV rows a .. b - 1 into buf: their bytes"""
        out = (ctypes.c_char * len(buf)).from_buffer(buf)
        return self._keep(self.L.mk_keep_rows(self.h, pid, a, b, out, len(buf)))

    def keep_ck(self, pid, pos, buf):
        """the checkpoint at pos into buf: (its bytes, the MTP rows valid at it)"""
        out, mtp = (ctypes.c_char * len(buf)).from_buffer(buf), ctypes.c_int()
        return self._keep(self.L.mk_keep_ck(self.h, pid, pos, out, len(buf), ctypes.byref(mtp))), mtp.value

    def keep_spans(self, pid):
        """the conversation's images: (position, nx, ny)"""
        n = self._keep(self.L.mk_keep_spans(self.h, pid, None, 0))
        out = (ctypes.c_int * max(n, 1))()
        v = ints(out, min(n, self._keep(self.L.mk_keep_spans(self.h, pid, out, n))))
        return list(zip(v[::3], v[1::3], v[2::3]))

    def keep_put_rows(self, a, b, upto, buf, n):
        """after reset(), from row 0 on in order: rows a .. upto - 1 of the n bytes keep_rows(a, b) wrote"""
        self._keep(self.L.mk_keep_put_rows(self.h, a, b, upto, (ctypes.c_char * n).from_buffer(buf), n))

    def keep_put(self, toks, grids, mtp, buf, n):
        """then the tokens before the checkpoint, the images in them and the checkpoint: the engine is as after
        rewind_to(len(toks)) in that conversation"""
        flat = c_ints([x for g in grids for x in g])
        self._keep(self.L.mk_keep_put(self.h, c_ints(toks), len(toks), flat, len(grids), mtp,
                                      (ctypes.c_char * n).from_buffer(buf), n))

    # ---- parallel slots (--agents: SlotScheduler drives them from its thread) ----
    SLOT_PER = 16  # tokens a slot can emit in one cycle that the output arrays hold (1 + its drafts, at most MAXD)

    def slots_open(self, n, ctx):
        """opens n slots of ctx positions each (0: the most that fit, leaving MK_SLOT_RESERVE_MIB of the device memory
        free); returns a slot's positions"""
        r = self.L.mk_slots_open2(self.h, n, ctx, 0)
        if r < 0:
            raise self._err("parallel slots")
        return r

    def slot_begin(self, slot, toks, temp, top_p, top_k, min_p, seed, share=0):
        """slot <- the prompt and its sampling, reusing what the slot's sequence has (truncated at the divergence, else
        back to its newest checkpoint before it, else from scratch) or, further on, the beginning it shares with another
        slot; returns the reused tokens: slot_prefill feeds the rest. share: how many of its first tokens other prompts
        begin with too (0: not known), where that beginning's checkpoint is saved"""
        arr = c_ints(toks)
        r = self.L.mk_slot_begin2(self.h, slot, arr, len(toks), temp, top_p, top_k, min_p, seed, share, 0)
        if r < 0:
            raise self._err("slot prompt")
        return r

    def slot_match(self, slot, toks):
        """the tokens slot_begin would reuse at this moment (nothing changes)"""
        r = self.L.mk_slot_match(self.h, slot, c_ints(toks), len(toks))
        if r < 0:
            raise self._err("slot match")
        return r

    def slot_prefill(self, slot, budget):
        """feeds up to `budget` of the slot's prompt tokens; returns how many are left (0: the slot decodes from the next
        cycle on, which emits its first token). Budget 0: the rest is abandoned (the slot keeps what was fed).
        PrefillCancelled: mk_cancel (cancel_when) stopped it at a chunk boundary, where the slot stays with MK_EXACT
        (else: back at the newest checkpoint the call neither saved nor evicted; slot_sequence)"""
        r = self.L.mk_slot_prefill(self.h, slot, budget)
        if r == -2:
            raise PrefillCancelled(self.L.mk_last_error().decode(errors="replace"))
        if r < 0:
            raise self._err("slot prefill")
        return r

    def slot_feed(self, slot, at, toks):
        """feed for the slot's running reply; the model's next token comes from the slot's next slots_step, alone"""
        if self.L.mk_slot_feed(self.h, slot, at, c_ints(toks), len(toks)) < 0:
            raise self._err("slot feed")

    def slot_sequence(self, slot):
        """the slot's tokens as the engine holds them"""
        n = self.L.mk_slot_sequence(self.h, slot, None, 0)
        if n < 0:
            raise self._err("slot sequence")
        out = (ctypes.c_int * max(n, 1))()
        n = self.L.mk_slot_sequence(self.h, slot, out, n)
        if n < 0:
            raise self._err("slot sequence")
        return ints(out, n)

    def _slot_tokens(self, n, out, cnt):
        return [list(out[i * self.SLOT_PER:i * self.SLOT_PER + cnt[i]]) for i in range(n)]

    def slot_stats(self, slot):
        """(decode cycles, drafted tokens, accepted drafts) of the slot since slots_open"""
        c, d, a = ctypes.c_long(), ctypes.c_long(), ctypes.c_long()
        if self._slot_stats(self.h, slot, ctypes.byref(c), ctypes.byref(d), ctypes.byref(a)) < 0:
            raise self._err("slot stats")
        return c.value, d.value, a.value

    def slots_step(self, slots):
        """one engine cycle of the slots (one batched launch; a lone slot: the solo megakernel): the tokens each one
        emitted ([]: its context is full)"""
        n = len(slots)
        sa, out, cnt = (ctypes.c_int * n)(*slots), (ctypes.c_int * (n * self.SLOT_PER))(), (ctypes.c_int * n)()
        if self.L.mk_slots_step(self.h, sa, n, out, self.SLOT_PER, cnt) < 0:
            raise self._err("decode")
        return self._slot_tokens(n, out, cnt)
