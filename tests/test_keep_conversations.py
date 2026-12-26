"""Saved conversations (--keep-conversations, server/mk_srv_keep.py) without a GPU. The stub engine keeps the bytes of its KV
rows and checkpoints, each made from the tokens before it, and refuses to go on from bytes that are not its sequence's: a
follow-up after a restart resumes where the uninterrupted server does, on the same bytes. A save adds the new rows and one
checkpoint to files that never change, waits for the idle time, gives way to a request and keeps what it had written; the
folder's limit deletes the oldest; files that are cut, damaged, forged, of another build or of another server are never
used, and never fail a request. A random walk of turns, edits, parks, side requests, interrupted saves and restarts ends
it."""
import errno
import io
import json
import hashlib
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_engine_side as side  # noqa: E402  (its helpers; its test cases are not collected from here)
import test_env_docs as docs  # noqa: E402
import test_mk_server as base  # noqa: E402

TOOLS = base.TOOLS
MARK = "<|im_start|>assistant"
# engine variables that change no byte a save holds, or that mk_keep_desc has as the engine resolved them
NOT_IN_KEY = set("""
MK_KV MK_KV_ROW MK_KV_WIN MK_EXACT MK_NO_MTP MK_MTP MK_PF_CAP MK_PF_LASTW MK_LOUD
MK_AB_F32 MK_ATTN MK_ATTN_PV16 MK_ATTN_SPLIT MK_CUDAMALLOC MK_DATTN MK_IQ4NL_Q8 MK_K1 MK_K2 MK_K6 MK_K8_NT MK_PF_GLU_MIX MK_PF_HEAD
MK_REENC3 MK_RESERVE_EARLY MK_ROPE_WIN MK_LOAD_ASYNC MK_LOAD_GPURL MK_LOAD_IO MK_LOAD_PINBG MK_LOAD_POOL MK_LOAD_RQBG MK_LOADLOG
MK_AGENTS MK_CK_DEVICE MK_CK_SLOTS MK_COPY_ORACLE MK_DRAFT_Q4 MK_EMBD_DEVICE MK_FAULT MK_GSB MK_GSB_REPS MK_K8
MK_KEEP_WARM_LOAD MK_KEEP_WARM_S MK_L2_ATTN MK_L2_ATTN_CTX MK_L2_CK MK_L2_DN MK_L2_MTP MK_L2_MTP_KEEP MK_L2_MTP_R MK_L2_TOP
MK_MEMLOG MK_PAR_RMAX MK_PF_GAPS MK_PF_PARTS MK_PF_PROFILE MK_PF_SLOTS MK_PF_SYNC MK_POISON MK_POISON_LOG MK_POISON_SKIP MK_POLICY MK_PROFILE
MK_PROFILE_ALT MK_PROFILE_ALT_FILE MK_PROFILE_SEQ MK_PROF_DUMP MK_PROF_DUMP_FILE MK_PROF_DUMP_N MK_SLOT_CK MK_SLOT_RESERVE_MIB MK_SLOT_SHARE MK_SLOT_SPILL MK_SPEC_LOG_FILE
MK_STACK_LIMIT MK_STATE_WARM_MS MK_STORE_CHUNK_MIB MK_STORE_LIVE MK_TEST_SLOTS_FAIL_AT MK_VERBOSE MK_VOCAB_SERIAL
MK_VRAM_MARGIN MK_VRAM_OVERCOMMIT MK_WATCHDOG MK_WATCHDOG_SPIN MK_WDIGEST MK_DRAFT_SK MK_HEAD_SK MK_SK_DELAY""".split())


class KeepEngine(side._SideEngine):
    """base._StoreEngine with the bytes: a row is (the hash of the tokens up to it, who computed it), a checkpoint the hash of
    the tokens before it. A prefill checks every byte it goes on from. exact: no prefill goes on from a decoded row"""

    exact, keeps = True, True
    PT, STATE, CK = 40, 0, 72

    def __init__(self, pieces=("a", "b"), exact=True, **kw):
        super().__init__(list(pieces), **kw)
        self.exact, self.rows, self.ckd, self.state, self.spans, self.bytes_of = exact, [], {}, None, [], {}
        self.reads = 0

    @staticmethod
    def chain(toks):
        h, out = b"", []
        for t in toks:
            h = hashlib.blake2b(h + struct.pack("<q", t), digest_size=16).digest()
            out.append(h)
        return out

    def ck_bytes(self, seq, pos):
        return (self.chain(seq[:pos])[-1] * 5)[:self.CK]

    def prefill(self, toks, ck_at=-1, cks=(), images=()):
        start = min(self.dn_c, len(self.seq))
        want = self.chain(self.seq[:start])
        for p, h in enumerate(want):
            if self.rows[p][:16] != h or self.exact and self.rows[p][16:17] != b"p":
                raise AssertionError(f"the prefill from {start} goes on from row {p}, which is not the sequence's")
        if start and self.state != self.ck_bytes(self.seq, start) and (self.exact or self.state is not None):
            raise AssertionError(f"the prefill from {start} goes on from another state")
        n0, old = len(self.seq), list(self.cks)
        r = super().prefill(toks, ck_at, cks, images)
        if self.exact:  # (no checkpoint at the prompt's end: _SideEngine's)
            self.cks = [c for c in self.cks if c != n0 + len(toks) or c in old]
        full = self.seq[:-1]
        self.rows[start:] = [h + b"p" + bytes(23) for h in self.chain(full)[start:]]
        self.rows += [h + b"d" + bytes(23) for h in self.chain(self.seq + [1, 2, 3])[len(full):]]  # (the reply's)
        for c in self.cks:
            if c not in old:
                self.ckd[c] = self.ck_bytes(full, c)
        self.state = None
        self.spans = [s for s in self.spans if s[0] < start] + [im[:3] for im in images if im[0] >= start]
        return r

    def rewind_to(self, pos):
        ok = super().rewind_to(pos)
        if ok:
            self.state = self.ckd[pos]
            self.spans = [s for s in self.spans if s[0] < pos]
        return ok

    def reset(self):
        super().reset()
        self.state, self.spans = None, []

    # ---- what a park, an unpark and a side request move ----
    def _take(self):
        return list(self.rows), dict(self.ckd), list(self.spans)

    def _give(self, x):
        (self.rows, self.ckd, self.spans), self.state = (list(x[0]), dict(x[1]), list(x[2])), None

    def park(self, k):
        pid = super().park(k)
        if pid is not None:
            self.bytes_of[pid] = self._take()
        return pid

    def unpark(self, pid):
        super().unpark(pid)
        self._give(self.bytes_of.pop(pid))

    def park_drop(self, pid):
        super().park_drop(pid)
        self.bytes_of.pop(pid)

    def side_begin(self):
        self.kept_bytes = self._take()
        self.spans = []
        return super().side_begin()

    def side_end(self):
        ok = super().side_end()
        self._give(self.kept_bytes)
        return ok

    def side_end_park(self, k):
        r = super().side_end_park(k)
        self._give(self.kept_bytes)
        return r

    def side_unpark(self, pid):
        ok = super().side_unpark(pid)
        self._give(self.bytes_of.pop(pid))
        return ok

    # ---- Engine.keep_* ----
    def keep_desc(self):
        return "a stub GPU"

    def _of(self, pid):
        return (self.rows, self.ckd, self.spans) if pid == 0 else self.bytes_of[pid]

    def keep_rows(self, pid, a, b, buf):
        self.reads += 1
        d = b"".join(self._of(pid)[0][a:b])
        assert len(d) == (b - a) * self.PT <= len(buf)
        buf[:len(d)] = d
        return len(d)

    def keep_ck(self, pid, pos, buf):
        d = self._of(pid)[1][pos]
        buf[:len(d)] = d
        return len(d), pos

    def keep_spans(self, pid):
        return list(self._of(pid)[2])

    def keep_put_rows(self, a, b, upto, buf, n):
        if self.seq or n != (b - a) * self.PT or not a < upto <= b or a != (len(self.rows) if a else 0):
            raise RuntimeError("keep: rows out of place")
        d = bytes(memoryview(buf)[:n])
        self.rows[a:] = [d[i * self.PT:(i + 1) * self.PT] for i in range(upto - a)]

    def keep_put(self, toks, grids, mtp, buf, n):
        if self.seq or not 0 < len(toks) <= len(self.rows) or not 0 <= mtp <= len(toks) or any(t < 0 or t > 1 << 20 for t in toks):
            raise RuntimeError("keep: values out of range")
        self.seq, self.dn_c, self.cks = list(toks), len(toks), [len(toks)]
        self.ckd = {len(toks): bytes(memoryview(buf)[:n])}
        self.state, self.spans = self.ckd[len(toks)], [tuple(g) for g in grids]


class Http(base._Http):
    def __init__(self, mk, srv):
        self.httpd = mk.HTTPServer(("127.0.0.1", 0), mk.make_handler(srv))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()  # (a close waits this long)


class KeepCase(base._HttpCase):
    VERBOSE = True
    LONG = base.HostCacheTests.LONG
    follow_up = staticmethod(side.SideConversationTests.follow_up)

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="mk-keep-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.folder = self.dir / "saved"
        self.lib, self.model = self.dir / "lib.so", self.dir / "model.gguf"
        self.lib.write_bytes(b"a library")
        self.model.write_bytes(b"a model")
        for k, v in (("KEEP_MIN", 50), ("SEGMENT", 40 * 128)):  # (128 rows a file)
            p = mock.patch.object(self.mk, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.err = io.StringIO()
        self.synced = mock.Mock()  # (the disk's time is not the test's)
        for p in (mock.patch.object(sys, "stderr", self.err), mock.patch.object(self.mk, "CON", self.mk.Console()),
                  mock.patch.object(os, "fsync", self.synced)):
            p.start()
            self.addCleanup(p.stop)

    def log(self):
        return self.err.getvalue()

    def server(self, eng=None, thread=False, side_max=0, park_mib=4, idle=60, limit=None, **args):
        """a server on the folder; its saver only runs when the test calls save(srv), unless `thread`"""
        eng = eng or KeepEngine()
        srv = base._chat_server(self.mk, eng, 8192)
        srv.im_start, srv.asst_marker = ord("<"), tuple(map(ord, MARK))
        vars(srv.args).update(dict(ck_msgs=1, side_max=side_max, park_mib=park_mib, park_min=50, park_cks=2, lib=str(self.lib),
                                   model=str(self.model), keep_conversations=str(self.folder), keep_idle=idle, keep_mib=64), **args)
        srv.setup_store(srv.args)
        with mock.patch.object(self.mk.Keeper, "start", self.mk.Keeper.start if thread else lambda k: None):
            srv.setup_keep(srv.args)
        if srv.keep is not None:
            if limit is not None:
                srv.keep.max_bytes = limit
            self.addCleanup(srv.keep.stop)
        http_ = Http(self.mk, srv)
        self.addCleanup(http_.close)
        return srv, http_

    def chat(self, http_, msgs, **kw):
        status, data = http_.post({"messages": msgs, "tools": TOOLS, **kw})
        self.assertEqual(status, 200, (data, self.log()))
        return json.loads(data)

    @staticmethod
    def cached(r):
        return r["usage"]["prompt_tokens_details"]["cached_tokens"]

    @staticmethod
    def user(text):
        return [{"role": "user", "content": text}]

    def folders(self):
        return sorted(p for p in self.folder.iterdir() if p.is_dir())

    @staticmethod
    def save(srv):
        """a round of the saver, once the last request's handler has given the engine's lock back (its client has the reply
        a moment before)"""
        while srv.lock._held:
            time.sleep(0.001)
        srv.keep.round()

    def files(self, d=None):
        return {p.name: (p.stat().st_size, p.read_bytes()) for p in (d or self.folders()[0]).iterdir()}

    def saved_once(self, turns=1):
        """a conversation of some turns, saved, its server stopped: (its messages with the follow-up, what an uninterrupted
        server has cached for that)"""
        srv, http_ = self.server()
        msgs = self.user(self.LONG)
        for _ in range(turns):
            msgs = self.follow_up(msgs, self.chat(http_, msgs), "and more of it")
        self.save(srv)
        srv.keep.stop()
        return msgs, self.cached(self.chat(http_, msgs))


class RestartTests(KeepCase):
    def test_a_follow_up_after_a_restart_resumes_where_the_running_server_does(self) -> None:
        for exact in (True, False):
            with self.subTest(exact=exact):
                shutil.rmtree(self.folder, ignore_errors=True)
                srv, http_ = self.server(KeepEngine(exact=exact))
                a1 = self.user(self.LONG)
                a2 = self.follow_up(a1, self.chat(http_, a1))
                self.save(srv)
                srv.keep.stop()
                live = self.chat(http_, a2)
                eng = KeepEngine(exact=exact)
                srv2, http2 = self.server(eng)
                self.assertIn("saved conversations: 1 to go on with", self.log())
                r = self.chat(http2, a2)  # (KeepEngine checks the bytes it goes on from)
                self.assertGreater(self.cached(r), len(self.LONG))
                if exact:
                    self.assertEqual(self.cached(r), self.cached(live))
                self.assertIn(f"loaded {self.cached(r):,} tok from disk", self.log())
                self.assertEqual(srv2.counters()["keep_loads"], 1)
                a3 = self.follow_up(a2, r)
                self.assertGreater(self.cached(self.chat(http2, a3)), self.cached(r))  # (it goes on in memory)
                self.assertEqual(srv2.counters()["keep_loads"], 1)
                srv2.keep.stop()

    def test_a_save_adds_the_new_rows_and_one_checkpoint(self) -> None:
        srv, http_ = self.server()
        msgs, kept, sizes = self.user(self.LONG), {}, []
        for _ in range(5):
            msgs = self.follow_up(msgs, self.chat(http_, msgs), "x" * 90)
            before, pos0 = srv.keep.written, srv.live_kept.hi if srv.live_kept else 0
            self.save(srv)
            pos = max(srv.eng.checkpoints())
            files = self.files()
            manifest = files.pop("conversation.mkc")[0]
            self.assertEqual(srv.keep.written - before, (pos - pos0) * KeepEngine.PT + KeepEngine.CK + manifest)
            self.assertTrue(all(files[k] == v for k, v in kept.items() if k in files))  # (no file ever changes)
            self.assertTrue(all(k in files for k in kept if k[0] == "r"))
            kept, sizes = files, [*sizes, srv.keep.written - before]
            self.assertLessEqual(sum(k[0] == "c" for k in files), 3)
        self.assertLess(max(sizes[1:]), sizes[0] / 2)
        before = srv.keep.written
        srv.keep.epoch += 1
        self.save(srv)  # (nothing changed: nothing is written)
        self.assertEqual(srv.keep.written, before)
        self.assertEqual(srv.keep.done, srv.keep.epoch)
        self.assertIn("since the start)", self.log())

    def test_parked_conversations_are_saved_and_each_comes_back(self) -> None:
        srv, http_ = self.server()
        talks = [self.user(f"{k}: " + self.LONG) for k in "abc"]
        nexts = [self.follow_up(m, self.chat(http_, m)) for m in talks]
        self.assertEqual(len(srv.parked), 2)
        self.save(srv)
        srv.keep.stop()
        self.assertEqual(len(self.folders()), 3)
        srv2, http2 = self.server()
        for m in (nexts[1], nexts[0], nexts[2]):
            self.assertGreater(self.cached(self.chat(http2, m)), len(self.LONG), self.log())
        self.assertEqual(srv2.counters()["keep_loads"], 3)
        self.save(srv2)  # (each goes on in its own files)
        self.assertEqual(len(self.folders()), 3)
        self.assertEqual(sorted(len(c.saved.ids) for c in srv2.keep.convs.values()), sorted(
            [max(srv2.eng.checkpoints()), *(max(e.cks) for e in srv2.parked.values())]))

    def test_a_conversation_evicted_from_memory_comes_back_from_disk(self) -> None:
        srv, http_ = self.server()
        srv.args.park_mib = 0  # (nothing is parked: a new conversation replaces the live one)
        a1 = self.user("first: " + self.LONG)
        a2 = self.follow_up(a1, self.chat(http_, a1))
        self.save(srv)
        self.chat(http_, self.user("second: " + self.LONG))
        self.assertIsNone(srv.live_kept)  # (the second one has files of its own to come)
        self.save(srv)
        self.assertEqual(len(self.folders()), 2)
        self.assertGreater(self.cached(self.chat(http_, a2)), len(self.LONG))
        self.assertEqual(srv.counters()["keep_loads"], 1)

    def test_an_error_that_resets_the_engine_costs_no_saved_row(self) -> None:
        srv, http_ = self.server()
        a1 = self.user(self.LONG)
        a2 = self.follow_up(a1, self.chat(http_, a1))
        self.save(srv)
        srv.eng.reset()
        self.assertGreater(self.cached(self.chat(http_, a2)), len(self.LONG))

    def test_an_edited_history_resumes_at_an_earlier_checkpoint_and_rewrites_what_follows(self) -> None:
        srv, http_ = self.server()
        msgs = self.user(self.LONG)
        saves = []
        for k in range(3):
            msgs = self.follow_up(msgs, self.chat(http_, msgs), f"turn {k} " + "y" * 150)
            self.save(srv)
            saves.append(max(srv.eng.checkpoints()))
        srv.keep.stop()
        edited = json.loads(json.dumps(msgs))
        edited[4]["content"] = "another second turn " + "z" * 200  # (the user's message of the third prompt)
        srv2, http2 = self.server()
        r = self.chat(http2, edited)
        self.assertEqual(self.cached(r), saves[1], self.log())
        self.save(srv2)
        srv2.keep.stop()
        self.assertEqual(len(self.folders()), 1)  # (the conversation's own files, rewritten from there on)
        srv3, http3 = self.server()
        nxt = self.follow_up(edited, r)
        self.assertGreater(self.cached(self.chat(http3, nxt)), saves[1])

    def test_no_checkpoint_of_the_history_before_an_edit_stays(self) -> None:
        """saves at P1 < P2, an edit that resumes before P2 and writes past it, a save: a later prompt that shares the new history
        to a point after P2 must not get the old state at P2"""
        srv, http_ = self.server()
        msgs, saves = self.user(self.LONG), []
        for k in range(2):
            msgs = self.follow_up(msgs, self.chat(http_, msgs), f"turn {k} " + "y" * 200)
            self.save(srv)
            saves.append(max(srv.eng.checkpoints()))
        msgs[2]["content"] = "edited " + "z" * 900  # (the prompt after it resumes before P2)
        self.assertLess(self.cached(self.chat(http_, msgs)), saves[1])
        self.save(srv)
        self.assertGreater(max(srv.eng.checkpoints()), saves[1])
        self.assertEqual([c.pos for c in srv.live_kept.saved.cks], [saves[0], max(srv.eng.checkpoints())])
        srv.keep.stop()
        msgs[2]["content"] = "edited " + "z" * 800 + " and otherwise"
        srv2, http2 = self.server()
        self.assertEqual(self.cached(self.chat(http2, msgs)), saves[0])  # (KeepEngine checks the state it goes on from)

    def test_rows_a_request_rewrites_while_their_file_is_written_do_not_count(self) -> None:
        srv, http_ = self.server()
        msgs = self.user(self.LONG)
        msgs = self.follow_up(msgs, self.chat(http_, msgs), "one " * 60)
        self.save(srv)
        msgs = self.follow_up(msgs, self.chat(http_, msgs), "x")
        hi, put, seen = srv.live_kept.hi, srv.keep.put_file, []

        def put_file(path, data):
            if not seen:
                seen.append(path)
                msgs[2]["content"] = "two " * 300  # (the same conversation, its history edited: rows from hi on are new ones)
                seen.append(self.chat(http_, msgs))
            return put(path, data)
        srv.keep.put_file = put_file
        self.save(srv)
        self.assertEqual((len(seen), srv.live_kept.hi), (2, hi))
        srv.keep.put_file = put
        self.save(srv)
        srv.keep.stop()
        srv2, http2 = self.server()
        self.assertGreater(self.cached(self.chat(http2, self.follow_up(msgs, seen[1]))), hi)

    def test_a_new_conversation_with_the_same_beginning_leaves_the_files_alone(self) -> None:
        system = {"role": "system", "content": "You are an agent. " * 20}
        srv, http_ = self.server()
        a1 = [system] + self.user("a task " * 30)
        r = self.chat(http_, a1)
        self.save(srv)
        first = max(srv.eng.checkpoints())
        a2 = self.follow_up(a1, r)
        srv.keep.stop()
        before = self.files()
        srv2, http2 = self.server()
        srv2.keep.match = mock.Mock(wraps=srv2.keep.match)
        self.chat(http2, [system] + self.user("another task"))
        self.save(srv2)
        self.assertEqual(len(self.folders()), 2)
        self.assertIn(before, [self.files(d) for d in self.folders()])
        self.assertEqual(self.cached(self.chat(http2, a2)), first)

    def test_side_requests_and_low_priority_conversations_are_not_saved(self) -> None:
        srv, http_ = self.server(side_max=3000)
        a1 = self.user(self.LONG)
        a2 = self.follow_up(a1, self.chat(http_, a1))
        self.save(srv)
        conv = srv.live_kept
        self.chat(http_, self.user("a title for this: " + "w" * 100), tools=None)  # (a side request, its own talk parked)
        self.assertTrue(any(e.side for e in srv.parked.values()), self.log())
        self.assertIs(srv.live_kept, conv)
        self.save(srv)
        self.assertEqual(len(self.folders()), 1)
        self.assertGreater(self.cached(self.chat(http_, a2)), len(self.LONG))
        self.save(srv)
        self.assertEqual(len(self.folders()), 1)

    def test_images_are_saved_with_their_identity(self) -> None:
        def image(key, n=(4, 5)):
            return types.SimpleNamespace(n=n[0] * n[1], nx=n[0], ny=n[1], key=key, encode_s=0.1, rows=lambda: 0, v=None)
        def server(vision):
            with mock.patch.object(self.mk.Keeper, "vision_key", lambda k: vision):
                return self.server()[0]
        srv = server("encoder 1")
        head, tail = list(map(ord, "<user " + "h" * 60)), list(map(ord, " what is it? " * 9 + MARK))
        toks = head + [5] * 20 + tail
        images = [(len(head), image("cat"))]
        srv.load_prompt(toks, images)
        self.save(srv)
        srv.keep.stop()
        s = next(iter(srv.keep.convs.values())).saved
        self.assertEqual(s.spans, [(len(head), 4, 5, "cat")])
        more = toks + list(map(ord, "a cat<user and now?" + MARK))
        for vision, key, want in (("encoder 1", "cat", max(srv.eng.checkpoints())), ("encoder 1", "dog", 0), ("encoder 2", "cat", 0)):
            with self.subTest(vision=vision, key=key):
                srv2 = server(vision)
                self.assertEqual(srv2.load_prompt(more, [(len(head), image(key))])[1], want)
                srv2.keep.stop()
        self.assertIn("another projector or image setting", self.log())
        srv.img_spans = []  # (an image of unknown identity: the conversation is not saved)
        self.assertEqual(srv.keep_jobs(), [])


class SaverTests(KeepCase):
    def wait(self, what, s=10):
        end = time.monotonic() + s
        while not what():
            self.assertLess(time.monotonic(), end, self.log())
            time.sleep(0.01)

    def test_the_saver_waits_for_the_idle_time_after_the_last_request(self) -> None:
        srv, http_ = self.server(thread=True, idle=0.6)
        msgs = self.user(self.LONG)
        for _ in range(4):  # (each request restarts the time)
            msgs = self.follow_up(msgs, self.chat(http_, msgs))
            time.sleep(0.25)
            self.assertEqual(srv.keep.saves, 0)
        self.wait(lambda: srv.keep.saves == 1)
        self.assertGreaterEqual(time.monotonic() - srv.keep.last, 0.6)
        time.sleep(0.8)
        self.assertEqual(srv.keep.saves, 1)  # (nothing new, nothing saved)
        self.chat(http_, msgs)
        self.wait(lambda: srv.keep.saves == 2)

    def test_no_file_is_written_under_the_engine_s_lock(self) -> None:
        srv, http_ = self.server()
        self.chat(http_, self.user(self.LONG))
        put, held = srv.keep.put_file, []
        srv.keep.put_file = lambda path, data: (held.append(srv.lock._held), put(path, data))[1]
        self.save(srv)
        self.assertGreater(len(held), 5)
        self.assertGreaterEqual(self.synced.call_count, len(held))  # (each is on the disk before the manifest names it)
        self.assertFalse(any(held))
        self.assertGreater(srv.eng.reads, 4)  # (one engine copy per file, each under a hold of its own)

    def test_a_request_during_a_save_is_served_and_the_save_goes_on_later(self) -> None:
        srv, http_ = self.server()
        a1 = self.user(self.LONG)
        a2 = self.follow_up(a1, self.chat(http_, a1))
        put, n = srv.keep.put_file, [0]

        def put_file(path, data):
            n[0] += 1
            if n[0] == 3:
                a2[:] = self.follow_up(a2, self.chat(http_, a2))  # (the write runs on beside it)
            return put(path, data)
        srv.keep.put_file = put_file
        self.save(srv)
        self.assertEqual((n[0], srv.keep.saves), (3, 0))
        self.assertNotEqual(srv.keep.done, srv.keep.epoch)
        rows = {k: v for k, v in self.files().items() if k[0] == "r"}
        self.assertEqual(len(rows), 3)
        self.save(srv)
        self.assertEqual(srv.keep.saves, 1)
        self.assertEqual({k: v for k, v in self.files().items() if k in rows}, rows)  # (none of them written again)
        srv.keep.stop()
        srv2, http2 = self.server()
        self.assertGreater(self.cached(self.chat(http2, a2)), len(self.LONG))

    def test_a_conversation_replaced_and_asked_for_again_while_its_save_writes(self) -> None:
        for kind in ("r", "c", "conversation.new"):
            with self.subTest(kind):
                shutil.rmtree(self.folder, ignore_errors=True)
                srv, http_ = self.server(park_mib=0)
                a = self.user("a: " + self.LONG)
                a = self.follow_up(a, self.chat(http_, a), "more " * 60)
                self.save(srv)
                a = self.follow_up(a, self.chat(http_, a), "and more")
                put, seen = srv.keep.put_file, []

                def put_file(path, data):
                    if os.path.basename(path).startswith(kind) and not seen:
                        seen.append(path)
                        self.chat(http_, self.user("b: " + self.LONG))  # (nothing is parked: a leaves the engine)
                        a[-1]["content"] = "something else " * 9
                        seen.append(self.chat(http_, a))  # (and is asked for again, from the files as they are now)
                    return put(path, data)
                srv.keep.put_file = put_file
                self.save(srv)
                self.assertEqual(len(seen), 2)
                srv.keep.put_file = put
                self.save(srv)
                srv.keep.stop()
                srv2, http2 = self.server()
                r = self.chat(http2, self.follow_up(a, seen[1]))
                self.assertGreater(self.cached(r), len(self.LONG), self.log())
                srv2.keep.stop()

    def test_a_waiting_request_goes_before_the_saver(self) -> None:
        lock = self.mk.FifoLock()
        with lock.aside() as got:
            self.assertTrue(got)
            self.assertFalse(lock.locked())  # (not a request: no console line waits for it)
            with lock.aside() as again:
                self.assertFalse(again)
        order = []
        with lock:
            self.assertTrue(lock.locked())
            t = threading.Thread(target=lambda: lock.acquire(lambda: order.append("waits")) and order.append("request"))
            t.start()
            while not order:  # (until it waits: it asks whether its client is there)
                time.sleep(0.01)
            with lock.aside() as got:
                self.assertFalse(got)
        t.join(5)
        self.assertEqual(order[-1], "request")
        with lock.aside() as got:
            self.assertFalse(got)
        lock.release()
        with lock.aside() as got:
            self.assertTrue(got)
        next(lock._tickets)  # (a request whose turn it is, before its thread has woken)
        with lock.aside() as got:
            self.assertFalse(got)

    def test_a_failed_write_warns_once_and_serving_goes_on(self) -> None:
        srv, http_ = self.server()
        msgs = self.user(self.LONG)
        write = os.write

        def full(fd, data):
            if len(data) > 2000:
                write(fd, bytes(data[:1000]))
                raise OSError(errno.ENOSPC, "No space left on device")
            return write(fd, data)
        with mock.patch.object(os, "write", full):
            for _ in range(3):
                msgs = self.follow_up(msgs, self.chat(http_, msgs))
                self.save(srv)
                self.assertEqual(srv.keep.done, srv.keep.epoch)  # (tried again after the next request, not in a loop)
        self.assertEqual(self.log().count("No space left on device"), 1)
        self.assertEqual([p.name for d in self.folders() for p in d.iterdir()], [])  # (no cut file stays)
        self.chat(http_, msgs)
        self.save(srv)
        self.assertEqual(srv.keep.saves, 1)

    def test_a_nearly_full_disk_is_left_alone(self) -> None:
        srv, http_ = self.server()
        self.chat(http_, self.user(self.LONG))
        with mock.patch.object(shutil, "disk_usage", lambda p: types.SimpleNamespace(free=self.mk.DISK_SPARE)):
            self.save(srv)
        self.assertEqual(srv.keep.written, 0)
        self.assertIn("of the disk free", self.log())

    def test_an_engine_error_ends_the_saving_and_not_the_server(self) -> None:
        srv, http_ = self.server(thread=True, idle=0.05)
        srv.eng.keep_rows = mock.Mock(side_effect=RuntimeError("saved conversation: a CUDA error"))
        a1 = self.user(self.LONG)
        self.chat(http_, a1)
        srv.keep.thread.join(10)
        self.assertFalse(srv.keep.thread.is_alive())
        self.assertIn("conversations are not saved any more: RuntimeError: saved conversation: a CUDA error", self.log())
        self.chat(http_, a1)

    def test_the_folder_s_limit_deletes_the_oldest(self) -> None:
        srv, http_ = self.server(park_mib=4)
        one = None
        for k in range(4):
            self.chat(http_, self.user(f"{k}: " + self.LONG))
            self.save(srv)
            one = one or srv.keep.total()
            srv.keep.max_bytes = int(2.5 * one)
            self.assertLessEqual(srv.keep.total(), srv.keep.max_bytes)
        texts = ["".join(map(chr, c.saved.ids[:60])) for c in srv.keep.convs.values()]
        self.assertEqual(sorted(re.search(r"(\d): ", t)[1] for t in texts), ["2", "3"])
        self.assertEqual(len(self.folders()), 2)
        before = srv.keep.written
        srv.keep.epoch += 1
        self.save(srv)  # (those deleted are still parked: they do not come back to displace the others)
        self.assertEqual(srv.keep.written, before)

    def test_an_older_conversation_does_not_displace_a_newer_one(self) -> None:
        srv, http_ = self.server()
        for k in range(3):
            self.chat(http_, self.user(f"{k}: " + self.LONG))
        need = max(srv.eng.checkpoints()) * KeepEngine.PT + KeepEngine.CK
        srv.keep.max_bytes = int(1.5 * need)
        self.save(srv)  # (all three at once, the live one first)
        self.assertEqual(len(self.folders()), 1)
        self.assertIsNotNone(srv.live_kept.saved)
        self.assertNotIn("deleted the oldest", self.log())
        srv.keep.max_bytes = need // 2
        srv.keep.epoch += 1
        self.chat(http_, self.user("4: " + self.LONG))
        self.save(srv)
        self.save(srv)
        self.assertEqual(self.log().count("more than --keep-mib"), 1)

    def test_the_limit_counts_the_files_of_an_interrupted_save(self) -> None:
        srv, http_ = self.server()
        msgs = self.user(self.LONG)
        msgs = self.follow_up(msgs, self.chat(http_, msgs), "more " * 100)
        self.save(srv)
        self.chat(http_, msgs)
        put, n = srv.keep.put_file, []

        def put_file(path, data):
            n.append(len(data))
            srv.keep.epoch += len(n) == 2  # (as a request between two files)
            return put(path, data)
        srv.keep.put_file = put_file
        self.save(srv)
        self.assertEqual((len(n), srv.keep.saves), (2, 1))
        left = (max(srv.eng.checkpoints()) - srv.live_kept.hi) * KeepEngine.PT + KeepEngine.CK
        srv.keep.max_bytes = srv.keep.total() + left + n[0]  # (room for one of the two files written)
        self.save(srv)
        self.assertLessEqual(srv.keep.total(), srv.keep.max_bytes)
        self.assertEqual(srv.keep.saves, 1)
        srv.keep.max_bytes += n[1]
        srv.live_kept.left_at = None
        srv.keep.epoch += 1
        self.save(srv)
        self.assertEqual((srv.keep.saves, srv.keep.total()), (2, srv.keep.max_bytes))

    def test_the_limit_spares_a_conversation_in_use_whose_files_are_the_oldest(self) -> None:
        srv, http_ = self.server()
        a, b, c = (self.user(f"{k}: " + self.LONG) for k in "abc")
        for m in (a, b):
            self.chat(http_, m)
            self.save(srv)
        srv.keep.max_bytes = int(1.25 * srv.keep.total())
        self.chat(http_, c)
        self.chat(http_, a)  # (asked again: nothing new to save, its files stay the oldest)
        self.save(srv)
        texts = ["".join(map(chr, k.saved.ids[:60])) for k in srv.keep.convs.values()]
        self.assertEqual(sorted(re.search(r"([abc]): ", t)[1] for t in texts), ["a", "c"])

    def test_a_conversation_brought_back_from_memory_goes_on_in_its_files(self) -> None:
        srv, http_ = self.server()
        a = self.user("a: " + self.LONG)
        a = self.follow_up(a, self.chat(http_, a))
        self.save(srv)
        self.chat(http_, self.user("b: " + self.LONG))
        self.chat(http_, a)
        self.assertIn("unpark", [o[0] for o in srv.eng.ops])
        before = srv.keep.written
        self.save(srv)
        self.assertEqual(len(self.folders()), 2)
        self.assertLess(srv.keep.written - before, 1.5 * len(self.LONG) * KeepEngine.PT)  # (b, and what is new of a)

    def test_props_and_metrics_tell_what_was_written(self) -> None:
        srv, http_ = self.server()
        self.chat(http_, self.user(self.LONG))
        self.save(srv)
        info = srv.engine_info()["saved_conversations"]
        self.assertEqual((info["conversations"], info["saves"], info["loads"], info["idle_s"]), (1, 1, 0, 60))
        self.assertEqual(info["tokens"], [max(srv.eng.checkpoints())])
        self.assertNotIn(str(self.dir), json.dumps(info))
        m = base.HostCacheTests.metrics(self, http_)
        self.assertEqual(int(m["megakernel:save_bytes_written_total"]), srv.keep.written)
        self.assertEqual((m["megakernel:saves_total"], m["megakernel:save_loads_total"]), ("1", "0"))


class FolderTests(KeepCase):
    @unittest.skipIf(os.name == "nt", "POSIX modes (Windows: the folder's own access list)")
    def test_the_files_are_the_owner_s(self) -> None:
        old = os.umask(0)
        try:
            self.saved_once()
        finally:
            os.umask(old)
        self.assertEqual(self.folder.stat().st_mode & 0o777, 0o700)
        for d in self.folders():
            self.assertEqual(d.stat().st_mode & 0o777, 0o700)
            self.assertEqual({p.stat().st_mode & 0o777 for p in d.iterdir()}, {0o600})

    def test_a_second_server_on_the_folder_runs_without_it(self) -> None:
        msgs, _ = self.saved_once()
        srv, http_ = self.server()
        before = self.files()
        other, http2 = self.server()
        self.assertIsNone(other.keep)
        self.assertIn("another server uses the folder", self.log())
        self.assertEqual(self.cached(self.chat(http2, msgs)), 0)
        self.assertEqual(self.files(), before)
        self.assertGreater(self.cached(self.chat(http_, msgs)), 0)

    def test_a_crash_leaves_the_last_whole_save(self) -> None:
        msgs, want = self.saved_once()
        d = self.folders()[0]
        (d / "r000099.bin").write_bytes(b"rows of a save that did not end")
        (d / "conversation.new").write_bytes(b"half a manifest")
        half = self.folder / ("mk-" + "0" * 16)  # (a first save that did not end)
        half.mkdir()
        (half / "r000001.bin").write_bytes(b"rows")
        mine = self.folder / "mk-notes"  # (somebody's own folder, and a file: never touched)
        mine.mkdir()
        (mine / "r000001.bin").write_bytes(b"mine")
        (self.folder / "a.txt").write_bytes(b"mine")
        srv, http_ = self.server()
        self.assertFalse((d / "r000099.bin").exists())
        self.assertFalse(half.exists())
        self.assertTrue((mine / "r000001.bin").exists() and (self.folder / "a.txt").exists())
        self.assertEqual(self.cached(self.chat(http_, msgs)), want)

    def test_another_build_model_or_setting_is_ignored_with_one_line_and_kept(self) -> None:
        msgs, want = self.saved_once()
        d, before = self.folders()[0], self.files()
        for what, name in (("model", "model"), ("lib", "build"), ("env", "engine setting"),
                           ("desc", "GPU, cache format or exact-reuse setting")):
            with self.subTest(what=what):
                eng, env = KeepEngine(), {}
                old = (self.lib.read_bytes(), self.model.stat())
                if what == "model":
                    self.model.write_bytes(b"b model")
                elif what == "lib":
                    self.lib.write_bytes(b"another library")
                elif what == "env":
                    env = {"MK_EXACT_SEG": "8192"}
                else:
                    eng.keep_desc = lambda: "another GPU"
                self.err.truncate(0)
                with mock.patch.dict(os.environ, env):
                    srv, http_ = self.server(eng)
                self.assertIn(f"ignored 1 saved conversation of another {name}", self.log())
                self.assertEqual(self.cached(self.chat(http_, msgs)), 0)
                self.assertGreater(srv.keep.total(), 0)
                srv.keep.stop()
                self.assertEqual(self.files(d), before)
                self.lib.write_bytes(old[0])
                self.model.write_bytes(b"a model")
                os.utime(self.model, ns=(old[1].st_atime_ns, old[1].st_mtime_ns))
        with mock.patch.dict(os.environ, {"MK_PF_CAP": "1024", "MK_KEEP_WARM_S": "0"}):  # (these change no byte)
            srv, http_ = self.server()
        self.assertEqual(self.cached(self.chat(http_, msgs)), want)

    def damaged(self, name, change):
        """the folder as saved with one change: the server starts, and answers the follow-up from what is right"""
        shutil.rmtree(self.folder)
        shutil.copytree(self.dir / "good", self.folder)
        d = self.folders()[0]
        change(d)
        self.err.truncate(0)
        srv, http_ = self.server()
        try:
            r = self.chat(http_, self.msgs)  # (KeepEngine refuses wrong bytes: a 500 here)
            self.assertIn(self.cached(r), (0, self.want), name)
            again = self.chat(http_, self.follow_up(self.msgs, r))
            self.assertGreater(self.cached(again), len(self.LONG), name)
            self.save(srv)
            self.assertNotIn("Traceback", self.log())
        finally:
            srv.keep.stop()
            http_.close()
        return self.cached(r)

    def test_damaged_files_are_never_used(self) -> None:
        self.msgs, self.want = self.saved_once(turns=2)
        shutil.copytree(self.folder, self.dir / "good")
        self.assertEqual(self.damaged("unchanged", lambda d: None), self.want)
        for name in sorted(p.name for p in next((self.dir / "good").glob("mk-*/")).iterdir()):
            for what in ("flip", "cut", "empty", "longer", "missing", "zeros"):
                def change(d, name=name, what=what):
                    p = d / name
                    b = bytearray(p.read_bytes())
                    if what == "flip":
                        b[len(b) // 3] ^= 1
                    elif what == "cut":
                        b = b[:-7]
                    elif what == "empty":
                        b = b""
                    elif what == "longer":
                        b += b"\0" * 8
                    elif what == "zeros":
                        b[16:80] = bytes(64)
                    if what == "missing":
                        p.unlink()
                    else:
                        p.write_bytes(b)
                with self.subTest(file=name, what=what):
                    self.assertEqual(self.damaged(f"{name} {what}", change), 0)

    def test_forged_manifests_are_refused(self) -> None:
        """a manifest with a right digest and wrong values: nothing outside the folder is read, and no size or position
        reaches the engine unchecked"""
        self.msgs, self.want = self.saved_once(turns=2)
        shutil.copytree(self.folder, self.dir / "good")
        (self.dir / "r000001.bin").write_bytes(b"outside")
        digest, magic = self.mk.digest, self.mk.MAGIC

        def forge(edit):
            def change(d):
                b = (d / "conversation.mkc").read_bytes()
                size, = struct.unpack_from("<I", b, 8)
                h, ids = json.loads(b[12:12 + size]), b[12 + size:-16]
                out = edit(h, ids)
                h, ids = out if isinstance(out, tuple) else (h, ids)
                head = h if isinstance(h, bytes) else json.dumps(h).encode()
                b = magic + struct.pack("<I", len(head)) + head + ids
                (d / "conversation.mkc").write_bytes(b + bytes.fromhex(digest(b)))
            return change

        def put(path, value):
            def edit(h, ids):
                x = h
                for k in path[:-1]:
                    x = x[k]
                x[path[-1]] = value
            return edit
        edits = {f"{path} = {value!r}": put(path, value) for path, values in (
            (("n",), (0, -1, 10 ** 9, 1.5, "7", None, True, [])),
            (("rows", 0, 0), ("../r000001.bin", "r000001.bin/../../r000001.bin", "/etc/passwd", "", 5, None, "r000002.bin")),
            (("rows", 0, 1), (-1, 1, 10 ** 12, "0")), (("rows", 0, 2), (0, -5, 10 ** 8)), (("rows", 1, 3), (0, 10 ** 7, 1.0)),
            (("rows", 0, 4), (0, -1, 1 << 50, "x")), (("rows", 0, 5), (None, "", "00")), (("rows",), ([], None, {}, "ab", [[1]])),
            (("checkpoints", 0, 1), (0, -1, 10 ** 9)), (("checkpoints", -1, 2), (-1, 10 ** 9)), (("checkpoints", 0, 3), (0, 1 << 50)),
            (("checkpoints",), ([], 3)), (("spans",), ([[1, 2]], [[-4, 1, 1, "k"]], [[5, 1 << 30, 1 << 30, "k"]], [[5, 2, 2, 7]],
                                                      [[9, 2, 2, "k"], [10, 2, 2, "k"]], 4)),
            (("key",), (None, [], "x")), (("t",), ("now", -5, 1e300)), (("tools",), ("yes",)), (("vision",), (5,))) for value in values}
        edits["not JSON"] = lambda h, ids: (b"{", ids)
        edits["deep JSON"] = lambda h, ids: (b"[" * 200000, ids)
        edits["a list"] = lambda h, ids: ([1, 2], ids)
        edits["ids cut"] = lambda h, ids: (h, ids[:-4])
        edits["ids outside the vocabulary"] = lambda h, ids: (h, struct.pack("<i", -7) + ids[4:])
        edits["the last id too large"] = lambda h, ids: (h, ids[:-4] + struct.pack("<i", 1 << 30))
        for name, edit in edits.items():
            with self.subTest(name):
                self.assertIn(self.damaged(name, forge(edit)), (0, self.want))  # (a wrong image or tools flag may still load)
        self.assertEqual((self.dir / "r000001.bin").read_bytes(), b"outside")

    def test_a_manifest_reads_back_as_written(self) -> None:
        S = self.mk
        s = S.Saved([1, 2, 3], [(1, 1, 2, "k")], [S.Seg("r000001.bin", 0, 2, 2, 80, "aa"), S.Seg("r000002.bin", 2, 5, 3, 120, "bb")],
                    [S.Ck("c000003.bin", 3, 3, 72, "cc")], {"code": "x"}, "v", True, 12.5)
        b = s.dump()
        self.assertEqual(vars(S.Saved.load(b)), vars(s))
        for cut in range(0, len(b), 7):
            with self.assertRaises(ValueError):
                S.Saved.load(b[:cut])
        for k in range(len(b)):  # (any one byte)
            with self.assertRaises(ValueError):
                S.Saved.load(b[:k] + bytes([b[k] ^ 4]) + b[k + 1:])

    def test_only_the_files_of_the_manifest_that_was_matched_are_loaded(self) -> None:
        """a save that completes between the match and the load, or during it, may delete what the older manifest names"""
        self.saved_once()
        srv, _ = self.server()
        keep, conv = srv.keep, next(iter(srv.keep.convs.values()))
        self.assertTrue(keep.claim(conv, conv.saved))
        conv.writing = True
        self.assertFalse(keep.claim(conv, conv.saved))
        conv.writing = False
        self.assertFalse(keep.claim(conv, self.mk.Saved.load(conv.saved.dump())))
        keep.discard(conv)
        self.assertFalse(keep.claim(conv, conv.saved))

    def test_agents_and_old_libraries_say_why_nothing_is_saved(self) -> None:
        srv, _ = self.server(types.SimpleNamespace(**{"store": False}))
        self.assertIsNone(srv.keep)
        self.assertIn("lib.so has no mk_keep_rows (rebuild it)", self.log())
        s = object.__new__(self.mk.SlotServer)
        s.setup_keep(types.SimpleNamespace(keep_conversations="x"))
        self.assertIn("--keep-conversations ignored", self.log())

    def test_a_folder_that_cannot_be_made_is_a_warning(self) -> None:
        self.folder.write_bytes(b"a file")
        srv, http_ = self.server()
        self.assertIsNone(srv.keep)
        self.assertIn("warning: conversations are not saved", self.log())
        self.chat(http_, self.user("hi"))


class SettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mk = base._load_mk_server()

    def test_what_changes_an_image_s_rows_is_in_its_key(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for f in ("mmproj", "lib"):
                Path(d, f).write_bytes(f.encode())

            def key(env=None, backend="vit_cpu", **args):
                a = types.SimpleNamespace(**{"mmproj": os.path.join(d, "mmproj"), "vision_lib": os.path.join(d, "lib"), "image_max_tokens": 0, **args})
                srv = types.SimpleNamespace(args=a, vision=types.SimpleNamespace(backend=backend))
                with mock.patch.dict(os.environ, env or {}):
                    return self.mk.Keeper(srv, d, 60, 1).vision_key()
            keys = [key(), key({"MK_IMAGE_ALPHA": "drop"}), key(backend="libmtmd"), key(image_max_tokens=512), key(mmproj=os.path.join(d, "lib"))]
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(key(), keys[0])

    def test_every_engine_variable_is_in_the_key_or_changes_no_saved_byte(self) -> None:
        read = {n for n, w in docs.read_names().items() if re.match(r"[^/]+\.(cu|cuh|h|cpp)\b", w)}
        self.assertGreater(len(read), 80)
        key = set(self.mk.KEY_ENV)
        self.assertEqual(sorted(read - key - NOT_IN_KEY), [], "an engine variable that can change a prefilled row or a "
                         "checkpoint belongs in mk_srv_keep.KEY_ENV, any other in NOT_IN_KEY here")
        self.assertEqual(sorted((key | NOT_IN_KEY) - read), [])
        self.assertEqual(sorted(key & NOT_IN_KEY), [])

    def test_the_folder_option(self) -> None:
        f = self.mk.keep_folder
        self.assertEqual([f(x) for x in (None, "", "0")], [None] * 3)
        self.assertEqual(f("1"), self.mk.default_folder())
        self.assertTrue(os.path.isabs(f("some/where")))
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": os.path.join("X:", "local"), "XDG_CACHE_HOME": "/x/cache"}):
            self.assertIn("local" if os.name == "nt" else "cache", self.mk.default_folder())
        self.assertIsNone(self.mk.synced_by(self.mk.default_folder()))

    def test_a_synced_folder_is_told(self) -> None:
        root = os.path.join(os.path.abspath(os.sep), "Users", "me", "Cloud")
        with mock.patch.dict(os.environ, {"OneDrive": root}):
            self.assertEqual(self.mk.synced_by(os.path.join(root, "Documents", "x")), "OneDrive")
            self.assertIsNone(self.mk.synced_by(root + "y"))
        self.assertEqual(self.mk.synced_by(os.path.join("home", "Dropbox", "x")), "Dropbox")
        self.assertEqual(self.mk.synced_by(os.path.join("home", "OneDrive - Work", "x")), "OneDrive")

    def test_the_library_s_device_code_names_the_build(self) -> None:
        def elf(code, host):
            names = b"\0.text\0.nv_fatbin\0.shstrtab\0"
            body = [host, code, names]
            at, off, sec = 64, [], b"\0" * 64
            for b in body:
                off.append(at)
                at += len(b)
            for (name, b), o in zip(((1, host), (7, code), (18, names)), off):
                sec += struct.pack("<IIQQQQIIQQ", name, 1, 0, 0, o, len(b), 0, 0, 1, 0)
            head = b"\x7fELF\x02" + bytes(0x28 - 5) + struct.pack("<Q", at) + bytes(0x3A - 0x30) + struct.pack("<HHH", 64, 4, 3)
            return head + b"".join(body) + sec

        def pe(code, host):
            secs, at, out = b"", 512, b""
            for name, b in ((b".text", host), (b".nv_fatb", code)):
                secs += name.ljust(8, b"\0") + struct.pack("<IIII", 1, 4096, len(b), at) + bytes(16)
                at += len(b)
                out += b
            head = b"MZ" + bytes(0x3A) + struct.pack("<I", 64) + b"PE\0\0" + struct.pack("<HHIIIHH", 0x8664, 2, 0, 0, 0, 8, 0) + bytes(8)
            return (head + secs).ljust(512, b"\0") + out
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "lib")

            def of(b):
                p.write_bytes(b)
                return self.mk.device_code(p)
            for make in (elf, pe):
                a = of(make(b"kernels", b"host"))
                self.assertEqual(a, self.mk.digest(b"kernels"))
                self.assertEqual(a, of(make(b"kernels", b"another host")))
                self.assertNotEqual(a, of(make(b"kernelz", b"host")))
            for odd in (b"", b"x", b"MZ", b"\x7fELF\x02", b"MZ" + b"\xff" * 80, b"\x7fELF\x02" + b"\xff" * 80):  # (the whole file's)
                self.assertEqual(of(odd), self.mk.digest(odd))


class WalkTests(KeepCase):
    def test_a_random_walk_never_goes_on_from_wrong_bytes(self) -> None:
        self.loads = 0
        for seed in range(6):
            with self.subTest(seed=seed):
                self.walk(random.Random(seed), exact=seed % 3 != 2)
        self.assertGreater(self.loads, 20)

    def walk(self, rng, exact):
        shutil.rmtree(self.folder, ignore_errors=True)
        limit = rng.choice((1 << 30, 150_000))
        store = dict(side_max=rng.choice((0, 400)), park_mib=rng.choice((0, 1, 4)), limit=limit)
        srv, http_ = self.server(KeepEngine(exact=exact), **store)
        talks = [self.user(f"{k}: " + "word " * rng.randrange(20, 120)) for k in range(4)]
        loads = 0
        for step in range(70):
            k = rng.randrange(len(talks))
            what = rng.random()
            if what < 0.6:
                r = self.chat(http_, talks[k])
                talks[k] = self.follow_up(talks[k], r, "more " * rng.randrange(1, 40))
                if len(talks[k]) > 14:
                    talks[k] = self.user(f"{k}.{step}: " + "word " * rng.randrange(20, 120))
            elif what < 0.7 and len(talks[k]) > 2:  # (an edit of the history)
                j = rng.randrange(0, len(talks[k]), 2)
                talks[k][j] = {"role": "user", "content": f"edited {step} " * rng.randrange(1, 20)}
            elif what < 0.75:
                self.chat(http_, self.user(f"a title {step}"), tools=None, max_tokens=4)
            elif what < 0.9:  # (a save, sometimes with a request in the middle of it)
                put, at = srv.keep.put_file, rng.choice((0, 0, 1, 2, 5))
                n = [0]

                def put_file(path, data, put=put, n=n, at=at, k=k):
                    n[0] += 1
                    if n[0] == at:
                        for j in ([k], [k, (k + 1) % 4, k])[rng.randrange(2)]:
                            self.chat(http_, talks[j])
                    return put(path, data)
                srv.keep.put_file = put_file
                self.save(srv)
                srv.keep.put_file = put
                self.assertLessEqual(srv.keep.total(), limit)
            else:
                loads += srv.counters()["keep_loads"]
                srv.keep.stop()
                srv, http_ = self.server(KeepEngine(exact=exact), **store)
            trash, srv.keep.trash = srv.keep.trash, []
            for c in trash:
                if c.path not in srv.keep.convs:
                    srv.keep.remove(c.path)
            for path, c in srv.keep.convs.items():  # (every manifest's files are there)
                self.assertTrue(all(Path(path, f).exists() for f in c.saved.files()), self.log()[-3000:])
        self.assertNotIn("is ignored and deleted", self.log())
        self.assertNotIn("does not load", self.log())
        self.loads += loads + srv.counters()["keep_loads"]
        srv.keep.stop()


class SavesThatStopTests(KeepCase):
    """a save that ends between its row files and its manifest, files that go or cannot be read"""

    def second_turn(self, **kw):
        """(server, client, messages of the third turn): two turns, the first one saved"""
        srv, http_ = self.server(**kw)
        m = self.user(self.LONG)
        m = self.follow_up(m, self.chat(http_, m), "x" * 90)
        self.save(srv)
        self.assertEqual(srv.keep.saves, 1)
        return srv, http_, self.follow_up(m, self.chat(http_, m))

    def test_a_save_a_request_ended_after_its_last_rows_is_finished_later(self) -> None:
        srv, http_, m = self.second_turn(side_max=3000)
        newest, put, n = max(srv.eng.checkpoints()), srv.keep.put_file, []

        def put_file(path, data):
            n.append(path)
            if len(n) == 2:  # (the last new row file)
                self.chat(http_, self.user("a title: " + "w" * 100), tools=None, max_tokens=4)
            return put(path, data)
        srv.keep.put_file = put_file
        self.save(srv)
        self.assertEqual(srv.keep.saves, 1)
        srv.keep.put_file = put
        self.save(srv)
        self.save(srv)
        self.assertEqual(max(c.pos for c in srv.live_kept.saved.cks), newest)
        srv.keep.stop()
        _, http2 = self.server()
        self.assertEqual(self.cached(self.chat(http2, m)), newest)

    def test_a_save_whose_checkpoint_found_no_room_is_finished_later(self) -> None:
        srv, http_, _ = self.second_turn(side_max=3000)
        newest, put = max(srv.eng.checkpoints()), srv.keep.put_file

        def full(path, data):
            if os.path.basename(path)[0] == "c":
                raise OSError(28, "No space left on device")
            return put(path, data)
        srv.keep.put_file = full
        self.save(srv)
        srv.keep.put_file = put
        self.chat(http_, self.user("a title: " + "w" * 100), tools=None, max_tokens=4)
        self.save(srv)
        self.save(srv)
        self.assertEqual(max(c.pos for c in srv.live_kept.saved.cks), newest)

    def test_a_folder_deleted_while_the_server_runs_is_written_again(self) -> None:
        srv, http_, m = self.second_turn()
        shutil.rmtree(self.folders()[0])
        self.save(srv)
        srv.keep.stop()
        _, http2 = self.server()
        self.assertGreater(self.cached(self.chat(http2, m)), 0)

    def test_a_file_that_cannot_be_read_now_is_not_deleted(self) -> None:
        msgs, _ = self.saved_once()
        srv, http_ = self.server()
        real = open

        def locked(path, *a, **k):
            if str(path).endswith(".bin"):
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            return real(path, *a, **k)
        with mock.patch("builtins.open", locked):
            self.chat(http_, msgs)
        self.assertEqual((srv.keep.trash, len(self.folders())), ([], 1))


class FolderOptionTests(unittest.TestCase):
    def test_words_for_on_and_off_are_no_folders(self) -> None:
        keep = sys.modules["mk_srv_keep"]
        for v in (None, "", "0", "off", "no", "false", "OFF", " off", "0 "):
            self.assertIsNone(keep.keep_folder(v), repr(v))
        for v in ("1", "on", "yes", "true", "On ", "1 "):
            self.assertEqual(keep.keep_folder(v), keep.default_folder(), repr(v))
        self.assertEqual(keep.keep_folder(os.path.join(".", "off")), os.path.abspath("off"))


if __name__ == "__main__":
    unittest.main()
