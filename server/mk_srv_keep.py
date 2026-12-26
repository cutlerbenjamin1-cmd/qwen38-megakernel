"""Server's saved conversations (--keep-conversations): what a follow-up needs of the conversations in memory, on disk.

A conversation resumes at a checkpoint (Server.load_prompt), so a save is its token ids and KV rows before its newest
checkpoint, and that checkpoint: rows before a checkpoint never change while the conversation goes on, so the next save adds
the rows since and one checkpoint. Each conversation is a folder of files that are written once and never changed: rows
(r000001.bin, at most SEGMENT bytes, one engine copy), checkpoints (c000002.bin), and the manifest that names them with their
lengths and digests, replaced as a whole. A crash leaves the old manifest or the new one; files no manifest names are deleted.
Everything read back is untrusted: lengths, ranges and digests are checked before the engine gets a byte."""
import array
import collections
import concurrent.futures
import contextlib
import errno
import hashlib
import json
import os
import queue
import re
import secrets
import shutil
import struct
import threading
import time

from mk_log import CON, log, mib, plural, secs

SEGMENT = 64 << 20  # bytes of rows per file, and per engine copy: the engine's lock is held for one copy at a time
KEEP_MIN = 4096  # tokens: a shorter conversation is read again in about 2 s, its checkpoint alone is 174 to 288 MiB
KEEP_CKS = 3  # checkpoints on disk per conversation: the newest, and earlier saves' for a prompt whose history was edited
READERS = 4  # files read and checked at once by a load
DISK_SPARE = 2 << 30  # bytes a save leaves free on the disk
MAGIC, MAGIC_ANY = b"MKKEEP1\n", re.compile(rb"MKKEEP\d+\n")
MANIFEST, MANIFEST_NEW, LOCK = "conversation.mkc", "conversation.new", "mk.lock"
FOLDER, FILE = re.compile(r"mk-[0-9a-f]{16}"), re.compile(r"[rc]\d{6}\.bin")
HEAD_MAX, FILE_MAX = 16 << 20, 64 << 20  # bytes of a manifest's JSON, of a manifest
NEVER = 1 << 62

# The engine variables that can change a prefilled row or a checkpoint, by themselves (MK_KV, MK_KV_WIN, MK_EXACT and MK_LOUD are in
# mk_keep_desc as the engine resolved them). Not MK_PF_CAP: a row does not depend on the prefill chunk with exact reuse, and
# the engine picks the chunk by the memory free at the start. tests/test_keep_conversations.py: every other one is listed there
KEY_ENV = tuple("MK_ATTN_S8 MK_ATT_I8 MK_EXACT_SEG MK_EXACT_SPLIT MK_KV_EMU_SPEC MK_KV_WIN_ALL MK_MTP_KVC "
                "MK_MTP_Q4 MK_MTP_WIN MK_PFX MK_PF_BN MK_PF_Y1 MK_PREFILL MK_TEST_NAN_AT".split())
KEY_NAMES = {"code": "build", "engine": "GPU, cache format or exact-reuse setting", "model": "model", "mtp": "MTP file",
             "env": "engine setting"}

Seg = collections.namedtuple("Seg", "file a b upto n digest")  # rows a .. b - 1 in n bytes, of which a .. upto - 1 count
Ck = collections.namedtuple("Ck", "file pos mtp n digest")


def digest(data):
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def device_code(path):
    """a digest of the library's GPU code (.nv_fatbin; .nv_fatb in a DLL, whose names have 8 characters): the same for
    every build of the same kernels, whatever changed in the host code. A file without that section: of the whole file"""
    with open(path, "rb") as f:
        d = f.read()
    try:
        if d[:5] == b"\x7fELF\x02":
            at, = struct.unpack_from("<Q", d, 0x28)
            size, n, names = struct.unpack_from("<HHH", d, 0x3A)
            text, = struct.unpack_from("<Q", d, at + names * size + 0x18)
            for i in range(n):
                name, = struct.unpack_from("<I", d, at + i * size)
                if d[text + name:text + name + 11] == b".nv_fatbin\0":
                    off, length = struct.unpack_from("<QQ", d, at + i * size + 0x18)
                    return digest(d[off:off + length])
        elif d[:2] == b"MZ":
            pe, = struct.unpack_from("<I", d, 0x3C)
            n, opt = struct.unpack_from("<H", d, pe + 6)[0], struct.unpack_from("<H", d, pe + 20)[0]
            for i in range(n):
                o = pe + 24 + opt + 40 * i
                if d[o:o + 8] == b".nv_fatb":
                    length, off = struct.unpack_from("<II", d, o + 16)
                    return digest(d[off:off + length])
    except (struct.error, OverflowError):  # (a header that points outside the file)
        pass
    return digest(d)


def file_stamp(path):
    """a large file's size, time and first and last 4 MiB (not its path: a moved file is the same file)"""
    st = os.stat(path)
    with open(path, "rb") as f:
        h = hashlib.blake2b(f.read(4 << 20), digest_size=16)
        f.seek(max(0, st.st_size - (4 << 20)))
        h.update(f.read(4 << 20))
    return f"{st.st_size} {st.st_mtime_ns} {h.hexdigest()}"


def default_folder():
    """a folder of this user on this machine that no sync client or backup of the documents takes"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "qwen38-megakernel", "conversations")


def keep_folder(value):
    """--keep-conversations / MK_KEEP_CONVERSATIONS: None (off: unset, 0, off, no, false), the default folder (no value, 1,
    on, yes, true), a folder (one of these names: with ./ before it)"""
    value = (value or "").strip()
    if value.lower() in ("", "0", "off", "no", "false"):
        return None
    return default_folder() if value.lower() in ("1", "on", "yes", "true") else os.path.abspath(os.path.expanduser(value))


def synced_by(folder):
    """the sync client whose folder this one is in, or None"""
    f = os.path.normcase(os.path.abspath(folder))
    for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(k)
        if root and (f + os.sep).startswith(os.path.normcase(os.path.abspath(root)).rstrip("\\/") + os.sep):
            return "OneDrive"
    for part in re.split(r"[\\/]", folder):
        m = re.match(r"(OneDrive|Dropbox|Google Drive|iCloudDrive|Nextcloud)\b", part, re.I)
        if m:
            return m[1]
    return None


def sync(fd):
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno != errno.EINVAL:  # (a file system that cannot: the digests hold)
            raise


class Saved:
    """a manifest: the token ids before the newest checkpoint, the images that start in them (position, nx, ny, key), the
    files; key: what the bytes depend on (Keeper.key), vision: the same of the image rows (None: no images)"""

    def __init__(self, ids, spans, segs, cks, key, vision=None, tools=None, t=0.0):
        self.ids, self.spans, self.segs, self.cks = ids, spans, segs, cks
        self.key, self.vision, self.tools, self.t = key, vision, tools, t

    def files(self):
        return {x.file for x in (*self.segs, *self.cks)}

    def nbytes(self):
        return sum(x.n for x in (*self.segs, *self.cks))

    def dump(self):
        head = json.dumps({"n": len(self.ids), "spans": self.spans, "rows": self.segs, "checkpoints": self.cks, "key": self.key,
                           "vision": self.vision, "tools": self.tools, "t": self.t}).encode()
        b = MAGIC + struct.pack("<I", len(head)) + head + array.array("i", self.ids).tobytes()
        return b + bytes.fromhex(digest(b))

    @classmethod
    def load(cls, b):
        """ValueError: not a whole manifest, or one whose values do not fit together"""
        if len(b) < 28 or b[:8] != MAGIC or bytes.fromhex(digest(b[:-16])) != b[-16:]:
            raise ValueError("its manifest is damaged")
        size, = struct.unpack_from("<I", b, 8)
        if size > min(HEAD_MAX, len(b) - 28):
            raise ValueError("its manifest is damaged")
        try:
            h = json.loads(b[12:12 + size])
            n, spans = h["n"], [tuple(s) for s in h["spans"]]
            segs, cks = [Seg(*s) for s in h["rows"]], [Ck(*c) for c in h["checkpoints"]]
            key, vision, tools, t = h["key"], h["vision"], h["tools"], h["t"]
        except (TypeError, KeyError, ValueError, RecursionError):
            raise ValueError("its manifest does not parse") from None
        whole = [n, *(x for s in segs for x in (s.a, s.b, s.upto, s.n)), *(x for c in cks for x in (c.pos, c.mtp, c.n)),
                 *(x for s in spans for x in s[:3])]
        text = [*(x for f in (*segs, *cks) for x in (f.file, f.digest)), *(s[3] for s in spans if len(s) == 4)]
        ok = (all(type(x) is int and 0 <= x < 1 << 40 for x in whole) and all(type(x) is str for x in text)
              and all(len(s) == 4 for s in spans) and type(key) is dict and type(t) in (int, float) and 0 <= t < 1e12
              and (vision is None or type(vision) is str) and tools in (None, True, False)
              and all(FILE.fullmatch(f.file) for f in (*segs, *cks)) and len({f.file for f in (*segs, *cks)}) == len(segs) + len(cks)
              and n > 0 and len(b) == 28 + size + 4 * n and segs and cks)
        # (the rows follow each other from 0 to the newest checkpoint, which the token ids end at)
        ok = ok and [s.a for s in segs] == [0, *(s.upto for s in segs[:-1])] and all(s.a < s.upto <= s.b for s in segs)
        ok = ok and segs[-1].upto == n == cks[-1].pos and all(x.pos < y.pos for x, y in zip(cks, cks[1:])) and cks[0].pos > 0
        end = 0
        for p, nx, ny, _ in spans if ok else ():
            ok = ok and end <= p < n and 0 < nx < 1 << 20 and 0 < ny < 1 << 20
            end = p + nx * ny
        if not ok:
            raise ValueError("its manifest does not fit together")
        ids = array.array("i")
        ids.frombytes(b[12 + size:-16])
        return cls(ids.tolist(), spans, segs, cks, key, vision, tools, t)


class Conversation:
    """a conversation's folder: what its manifest says (saved; None: none yet) and, for the conversation in memory it belongs
    to, the files that still equal it: rows 0 .. hi - 1 in segs, its checkpoints cks. Requests lower them (cut), the saver
    adds to them"""

    def __init__(self, path, saved=None):
        self.path, self.saved, self.m, self.low = path, saved, threading.Lock(), NEVER
        self.next = 1 + max((int(f[1:7]) for f in saved.files()), default=0) if saved else 1
        self.left_at = None  # the position of a version that is not saved again (removed or refused for the folder's limit)
        self.writing = False  # (a save's last files are being written)
        self.restart()

    def restart(self, upto=NEVER):
        """the conversation in memory is the saved one, to `upto` (a cut there: rows a save copied before are not added)"""
        s = self.saved
        with self.m:
            self.segs, self.cks = (list(s.segs), list(s.cks)) if s else ([], [])
        self.cut(upto)

    @property
    def hi(self):
        segs = self.segs
        return segs[-1].upto if segs else 0

    def cut(self, start):
        """the rows from `start` on are written again"""
        with self.m:
            self.low = min(self.low, start)
            self.segs = [s._replace(upto=min(s.upto, start)) for s in self.segs if s.a < start]
            self.cks = [c for c in self.cks if c.pos <= start]

    def add(self, seg):
        """False: a request wrote rows of it since they were copied"""
        with self.m:
            if self.low < seg.upto:
                return False
            self.segs = self.segs + [seg]
            return True


class Job:
    """what a save reads: conversation pid of the engine (0: the live one), and where its Conversation is kept (holder.attr)"""

    def __init__(self, pid, holder, attr, seq, cks, spans, tools):
        self.pid, self.holder, self.attr, self.spans, self.tools = pid, holder, attr, spans, tools
        self.pos = max((p for p in cks if p <= len(seq)), default=0)
        self.ids = seq[:self.pos]

    @property
    def conv(self):
        return getattr(self.holder, self.attr)


class Keeper:
    """the folder of saved conversations and the thread that saves into it while no request runs"""

    def __init__(self, srv, folder, idle_s, max_bytes):
        self.srv, self.folder, self.idle_s, self.max_bytes = srv, folder, idle_s, max_bytes
        self.convs = {}    # path -> Conversation with a manifest this server can use
        self.others = {}   # path -> (time, bytes) of those of another build, model or setting: they count for the limit
        self.trash = []    # Conversations whose files go (the saver deletes)
        self.m = threading.Lock()  # convs, others, loading
        self.loading = None
        self.cv = threading.Condition()
        self.epoch = self.done = 0  # requests so far, and the one after which everything was saved
        self.last = time.monotonic()
        self.stopping = False
        self.thread = self.lock_file = None
        self.written = self.saves = self.loads = 0  # (since the start; written: bytes)
        self.key = self.vision = None
        self.row = self.ck_max = 0  # bytes of a token's rows, of a checkpoint

    # ---- the folder ----
    def open(self):
        """makes and locks the folder and reads its manifests: a RuntimeError or OSError says why it cannot be used"""
        srv, eng, a = self.srv, self.srv.eng, self.srv.args
        env = {k: os.environ[k] for k in KEY_ENV if os.environ.get(k)}
        mtp = "none" if getattr(a, "no_mtp", False) else getattr(a, "mtp", None) or os.environ.get("MK_MTP") or ""
        self.key = {"code": device_code(a.lib), "engine": digest(eng.keep_desc().encode()), "model": digest(file_stamp(a.model).encode()),
                    "mtp": digest(file_stamp(mtp).encode()) if os.path.isfile(mtp) else mtp or os.environ.get("MK_NO_MTP") or "",
                    "env": digest(json.dumps(env, sort_keys=True).encode()) if env else ""}
        self.vision = self.vision_key()
        self.row, _, _, self.ck_max = eng.kv_sizes()
        os.makedirs(os.path.dirname(self.folder), exist_ok=True)
        with contextlib.suppress(FileExistsError):
            os.mkdir(self.folder, 0o700)  # (the owner's alone; on Windows from Python 3.12.4 on, else as its parent folder)
        self.take_lock()
        self.scan()

    def vision_key(self):
        """what the rows of an image depend on besides its file (None: no projector)"""
        v, a = self.srv.vision, self.srv.args
        if v is None:
            return None
        lim = [getattr(a, k, None) for k in ("image_min_tokens", "image_max_tokens", "video_max_tokens", "video_fps")]
        lim.append(os.environ.get("MK_IMAGE_ALPHA", "").strip())  # (what a transparent picture's pixels become)
        return digest(json.dumps([file_stamp(a.mmproj), device_code(a.vision_lib), v.backend, lim]).encode())

    def take_lock(self):
        """one server per folder: two would delete each other's files"""
        fd = os.open(os.path.join(self.folder, LOCK), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise RuntimeError("another server uses the folder") from None
        self.lock_file = fd  # (held until the process ends, however it ends)

    def scan(self):
        differs = collections.Counter()
        for name in sorted(os.listdir(self.folder)):
            path = os.path.join(self.folder, name)
            if not FOLDER.fullmatch(name) or os.path.islink(path) or not os.path.isdir(path):
                continue
            try:
                sizes = {f.name: f.stat().st_size for f in os.scandir(path) if FILE.fullmatch(f.name)}
                try:
                    with open(os.path.join(path, MANIFEST), "rb") as f:
                        b = f.read(FILE_MAX)
                        t = os.fstat(f.fileno()).st_mtime
                except FileNotFoundError:  # (a first save that did not end)
                    self.remove(path)
                    continue
                if MAGIC_ANY.match(b) and b[:8] != MAGIC:  # (another version's)
                    self.others[path] = (t, sum(sizes.values()))
                    differs["format"] += 1
                    continue
                s = Saved.load(b)
                other = next((KEY_NAMES[k] for k in self.key if s.key.get(k) != self.key[k]), None)
                if s.spans and s.vision != self.vision:
                    other = other or "projector or image setting"
                if other:
                    self.others[path] = (t, sum(sizes.values()))
                    differs[other] += 1
                    continue
                if any(sizes.get(x.file) != x.n for x in (*s.segs, *s.cks)):
                    raise ValueError("a file of it is missing or cut")
                if any(x.n != self.row * (x.b - x.a) for x in s.segs) or any(not 0 < c.n <= self.ck_max for c in s.cks):
                    raise ValueError("its files do not have the engine's sizes")
                for f in set(sizes) - s.files():
                    os.unlink(os.path.join(path, f))
                self.convs[path] = Conversation(path, s)
            except ValueError as e:
                log(f"a saved conversation is ignored and deleted: {e} ({name})")
                self.remove(path)
            except OSError as e:
                log(f"a saved conversation cannot be read ({name}): {e.strerror or e}")
        if differs:
            log(f"ignored {plural(sum(differs.values()), 'saved conversation')} of another {', '.join(sorted(differs))} "
                f"({mib(sum(n for _, n in self.others.values()))}; the oldest go first when the folder is full)")

    @staticmethod
    def remove(path):
        """deletes a conversation's folder: the files this module writes, the manifest first (a removal cut short leaves a
        folder without one, which the next start deletes)"""
        with contextlib.suppress(OSError):
            names = os.listdir(path)
            for f in sorted(names, key=lambda f: f not in (MANIFEST, MANIFEST_NEW)):
                if f in (MANIFEST, MANIFEST_NEW) or FILE.fullmatch(f):
                    os.unlink(os.path.join(path, f))
            os.rmdir(path)

    def total(self):
        with self.m:
            return sum(c.saved.nbytes() for c in self.convs.values()) + sum(n for _, n in self.others.values())

    def info(self):
        """/props (host counters: any thread)"""
        with self.m:
            toks = [len(c.saved.ids) for c in self.convs.values()]
        return {"idle_s": self.idle_s, "max_mib": self.max_bytes >> 20, "conversations": len(toks), "tokens": toks,
                "files_mib": round(self.total() / 2**20, 1), "written_mib": round(self.written / 2**20, 1), "saves": self.saves,
                "loads": self.loads}

    # ---- requests (their thread, with the engine's lock) ----
    def poke(self):
        """a request ended"""
        with self.cv:
            self.last = time.monotonic()
            self.cv.notify_all()

    def release(self, conv):
        """the conversation in memory that conv belongs to is gone: what was never completed on disk goes too"""
        if conv is not None and conv.saved is None:
            self.discard(conv)

    def discard(self, conv):
        """its files go, unless a save of it completes meanwhile (run)"""
        with self.m:
            self.convs.pop(conv.path, None)
        with self.cv:
            self.trash.append(conv)
            self.cv.notify_all()

    def match(self, toks, spans, attached):
        """the saved conversation, not in memory, that this prompt can resume the latest: (Conversation, its manifest, the
        checkpoint, the tokens the prompt shares with it), or None"""
        with self.m:
            convs = [c for c in self.convs.values() if id(c) not in attached]
        best = None
        for c in convs:
            s = c.saved
            r = self.srv.resume_point(s.ids, NEVER, [k.pos for k in s.cks], [(p, nx * ny, key) for p, nx, ny, key in s.spans],
                                      toks, spans)
            if r[2] and (best is None or r[2] > best[2].pos):
                best = (c, s, next(k for k in s.cks if k.pos == r[2]), r[0])
        return best

    def read(self, conv, f, buffers):
        """a file's bytes in one of the buffers: its length first, then its digest"""
        buf = buffers.get() if buffers is not None else bytearray(f.n)
        try:
            with open(os.path.join(conv.path, f.file), "rb", buffering=0) as fh:
                view, at = memoryview(buf)[:f.n], 0
                if os.fstat(fh.fileno()).st_size != f.n:
                    raise ValueError(f"{f.file} has another length")
                while at < f.n:
                    k = fh.readinto(view[at:at + (16 << 20)])
                    if not k:
                        raise ValueError(f"{f.file} is cut")
                    at += k
            if digest(view) != f.digest:
                raise ValueError(f"{f.file} is damaged (its digest differs)")
            return buf
        except BaseException:
            if buffers is not None:
                buffers.put(buf)
            raise

    def claim(self, conv, saved):
        """the files of this manifest stay until load() ends; False: they went, or a save replaces it now"""
        with self.m:
            if self.convs.get(conv.path) is not conv or conv.saved is not saved or conv.writing:
                return False
            self.loading = conv
            return True

    def load(self, conv, s, ck):
        """the engine becomes the claimed conversation (its manifest s) as of its checkpoint ck, as Engine.rewind_to(ck.pos)
        leaves it; False: it could not, and the engine is reset. The files are read and checked by READERS threads, and go to
        the engine in order"""
        eng = self.srv.eng
        eng.reset()
        try:
            segs = collections.deque(x for x in s.segs if x.a < ck.pos)
            buffers, jobs = queue.SimpleQueue(), collections.deque()
            for _ in range(min(READERS + 1, len(segs))):
                buffers.put(bytearray(max(x.n for x in segs)))
            with concurrent.futures.ThreadPoolExecutor(READERS, "mk-keep-read") as pool:
                try:
                    last = pool.submit(self.read, conv, ck, None)
                    while segs or jobs:
                        while segs and len(jobs) <= READERS:
                            jobs.append((segs[0], pool.submit(self.read, conv, segs.popleft(), buffers)))
                        x, job = jobs.popleft()
                        buf = job.result()
                        eng.keep_put_rows(x.a, x.b, min(x.upto, ck.pos), buf, x.n)
                        buffers.put(buf)
                    grids = [g for g in s.spans if g[0] < ck.pos]
                    eng.keep_put(s.ids[:ck.pos], [g[:3] for g in grids], ck.mtp, last.result(), ck.n)
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
            self.loads += 1
            return True
        except (OSError, ValueError, RuntimeError, MemoryError) as e:
            eng.reset()
            log(f"#{self.srv.rid} the saved conversation of {len(s.ids):,} tok does not load: {e}: its prompt is read again")
            if isinstance(e, (ValueError, FileNotFoundError)):  # (the files are wrong; any other error says nothing about them)
                self.discard(conv)
            return False
        finally:
            self.loading = None

    # ---- the saver's thread ----
    def start(self):
        self.thread = threading.Thread(target=self.run, name="mk-keep", daemon=True)
        self.thread.start()

    def stop(self):
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        if self.thread is not None:
            self.thread.join()
        if self.lock_file is not None:
            os.close(self.lock_file)
            self.lock_file = None

    def wait_s(self):
        """seconds until a round is due (0: now), None: nothing to save"""
        if self.done == self.epoch:
            return None
        if self.srv.lock.locked():
            return 1.0
        return max(0.0, self.last + self.idle_s - time.monotonic())

    def run(self):
        while True:
            with self.cv:
                while not self.stopping and not self.trash:
                    t = self.wait_s()
                    if t == 0:
                        break
                    self.cv.wait(t)
                if self.stopping:
                    return
                trash, self.trash = self.trash, []
            for c in trash:
                if c.path not in self.convs:
                    self.remove(c.path)
            if self.wait_s() == 0:
                try:
                    self.round()
                except Exception as e:  # (the engine refused a copy, or a CUDA error reset it: no copies any more)
                    log(f"warning: conversations are not saved any more: {type(e).__name__}: {e}")
                    return

    @contextlib.contextmanager
    def engine(self, epoch):
        """with self.engine(epoch) as got: the engine's lock for one copy; False: a request has it, waits for it or ran since"""
        with self.srv.lock.aside() as got:
            yield got and self.epoch == epoch and not self.stopping

    def round(self):
        """saves every conversation in memory that changed, the live one first; stops at a request (the rows written so far
        count for the next round)"""
        epoch = self.epoch
        with self.engine(epoch) as got:
            if not got:
                return
            jobs = self.srv.keep_jobs()
        for i, job in enumerate(jobs):
            conv = job.conv
            if job.pos < KEEP_MIN or conv is not None and (conv.left_at == job.pos or
                                                                conv.saved and any(c.pos == job.pos for c in conv.cks)):
                continue  # (its rows alone do not count: a save that stopped before its checkpoint wrote them for nothing yet)
            try:
                if not self.save(job, epoch, [j.conv for j in jobs[:i]]):
                    return
            except (OSError, MemoryError) as e:
                why = getattr(e, "strerror", None) or str(e) or "out of memory"
                self.srv.warn_once("keep-write", f"a conversation of {job.pos:,} tok was not saved: {why} (in {self.folder}; "
                                                 f"told once, serving goes on)")
                break
        self.done = epoch

    def room(self, conv, need, newer):
        """room for `need` more bytes of conv within the folder's limit: other conversations go, the oldest first, but none of
        `newer`; False: there is none without them (nothing is deleted then)"""
        done = conv.saved.files() if conv.saved else ()
        more = sum(s.n for s in conv.segs if s.file not in done)  # (an interrupted save's files: no manifest names them yet)
        own = more + (conv.saved.nbytes() if conv.saved else 0)
        if own + need > self.max_bytes:
            self.srv.warn_once("keep-max", f"a conversation takes {mib(own + need)} on disk, more than --keep-mib "
                                           f"{self.max_bytes >> 20:,}: not saved")
            return False
        stay = [conv, *newer]
        if own + need + sum(c.saved.nbytes() for c in newer if c is not None and c.saved) > self.max_bytes:
            return False
        while self.total() + need + more > self.max_bytes:
            with self.m:
                old = [(c.saved.t, p) for p, c in self.convs.items() if c is not self.loading and all(c is not x for x in stay)]
                old += [(t, p) for p, (t, _) in self.others.items()]
                if not old:
                    return False
                path = min(old)[1]
                c = self.convs.pop(path, None)
                self.others.pop(path, None)
            if c is not None:  # (one that is in memory too is saved again when it changes, not to displace this one)
                c.left_at, c.saved = len(c.saved.ids), None
                c.restart()
            self.remove(path)
            log(f"deleted the oldest saved conversation{f' ({c.left_at:,} tok)' if c else ''}: the folder's limit is "
                f"{mib(self.max_bytes)} (--keep-mib)")
        return True

    def write(self, conv, kind, data):
        """a new file with these bytes, on the disk when it returns: (name, bytes, digest)"""
        name = f"{kind}{conv.next:06d}.bin"
        conv.next += 1
        self.put_file(os.path.join(conv.path, name), data)
        return name, len(data), digest(data)

    def put_file(self, path, data):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        try:
            try:
                view, at = memoryview(data), 0
                while at < len(view):
                    k = os.write(fd, view[at:at + (16 << 20)])
                    at += k
                    self.written += k
                sync(fd)
            finally:
                os.close(fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(path)
            raise

    def save(self, job, epoch, newer=()):
        """writes what the files lack of the job's conversation, then its manifest (newer: the Conversations that do not make
        room for it): False, a request came first"""
        t0, before, eng, pos = time.monotonic(), self.written, self.srv.eng, job.pos
        conv = job.conv
        if conv is None:
            conv = Conversation(os.path.join(self.folder, "mk-" + secrets.token_hex(8)))
            with self.engine(epoch) as got:
                if not got:
                    return False
                setattr(job.holder, job.attr, conv)
        elif not all(os.path.exists(os.path.join(conv.path, s.file)) for s in conv.segs):  # (somebody deleted its folder)
            with self.m:
                self.convs.pop(conv.path, None)
                conv.saved = None
            conv.restart()
        need = self.row * (pos - conv.hi) + self.ck_max
        if not self.room(conv, need, newer):
            conv.left_at = pos
            return True
        if shutil.disk_usage(self.folder).free < need + DISK_SPARE:
            raise OSError(f"{mib(need)} more would leave less than {mib(DISK_SPARE)} of the disk free")
        with contextlib.suppress(FileExistsError):
            os.mkdir(conv.path, 0o700)
        step = max(1, SEGMENT // self.row)
        buf = bytearray(self.row * min(step, pos - conv.hi))
        while conv.hi < pos:
            a = conv.hi
            b = min(a + step, pos)
            with self.engine(epoch) as got:
                if not got:
                    return False
                conv.low = NEVER
                n = eng.keep_rows(job.pid, a, b, buf)
            name, n, d = self.write(conv, "r", memoryview(buf)[:n])
            if not conv.add(Seg(name, a, b, b, n, d)):
                return False
        del buf
        buf = bytearray(self.ck_max)  # (its pages are touched here, not under the engine's lock)
        with self.engine(epoch) as got:
            if not got:
                return False
            conv.low = NEVER
            n, mtp = eng.keep_ck(job.pid, pos, buf)
            segs, cks = list(conv.segs), [c for c in conv.cks if c.pos < pos]
            conv.writing = True
        # (from here on the save completes beside a request: its bytes are all copied)
        try:
            while len(cks) >= KEEP_CKS:  # (the one whose neighbours are closest to each other)
                at = [0, *(c.pos for c in cks), pos]
                del cks[min(range(len(cks)), key=lambda i: at[i + 2] - at[i])]
            name, n, d = self.write(conv, "c", memoryview(buf)[:n])
            cks.append(Ck(name, pos, mtp, n, d))
            self.commit(conv, Saved(job.ids, job.spans, segs, cks, self.key, self.vision if job.spans else None, job.tools,
                                    time.time()))
        finally:
            conv.writing = False
        self.saves += 1
        self.srv.count(keep_saves=1)
        log(f"saved the conversation of {pos:,} tok: {mib(self.written - before)} written in {secs(time.monotonic() - t0)} "
            f"({mib(self.written)} since the start)")
        return True

    def commit(self, conv, saved):
        new = os.path.join(conv.path, MANIFEST_NEW)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(new)
        self.put_file(new, saved.dump())
        os.replace(new, os.path.join(conv.path, MANIFEST))
        if os.name != "nt":  # (the new names on the disk too; where a folder cannot be synced, the next start finds the old ones)
            for d in (conv.path, self.folder):
                with contextlib.suppress(OSError):
                    fd = os.open(d, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
        with self.m, conv.m:
            conv.saved, conv.left_at = saved, None
            conv.cks = [c for c in saved.cks if c.pos <= conv.low]
            used = saved.files() | {s.file for s in conv.segs}
            self.convs[conv.path] = conv
        for f in os.listdir(conv.path):
            if FILE.fullmatch(f) and f not in used:
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(conv.path, f))


class KeepMixin:
    keep = None  # Keeper (--keep-conversations), else nothing is saved
    live_kept = None  # the live conversation's Conversation (a parked one's: Parked.kept; None: not on disk)
    side_kept = None  # ... of the one kept aside while a side request runs

    def setup_keep(self, args):
        folder = getattr(args, "keep_conversations", None)
        if not folder:
            return
        if not getattr(self.eng, "keeps", False):
            log(f"conversations are not saved: {os.path.basename(args.lib)} has no mk_keep_rows (rebuild it)")
            return
        k = Keeper(self, folder, args.keep_idle, args.keep_mib << 20)
        try:
            k.open()
        except (OSError, RuntimeError) as e:
            log(f"warning: conversations are not saved: {folder}: {getattr(e, 'strerror', None) or e}")
            return
        sync = synced_by(folder)
        if sync:
            log(f"warning: {folder} is in a {sync} folder: the saved conversations (their token ids, gigabytes) are uploaded")
        have = [f"{len(c.saved.ids):,}" for c in k.convs.values()]
        log(f"saved conversations: {f'{len(have)} to go on with (tokens: {chr(32).join(have)})' if have else 'none yet'}, "
            f"{mib(k.total())} in {folder}; saved after {k.idle_s:g} s without a request, at most {args.keep_mib:,} MiB")
        self.keep = k
        k.start()

    def keep_jobs(self):
        """the conversations worth saving, the live one first, then the parked ones, the last parked first (not a side
        request's own, and none of low priority: likely never continued)"""
        eng, jobs = self.eng, []

        def add(pid, holder, attr, seq, cks, spans, tools):
            keys = {p: key for p, _, key in spans}
            job = Job(pid, holder, attr, seq, cks, [], tools)
            if job.pos >= KEEP_MIN:
                grids = [g for g in eng.keep_spans(pid) if g[0] < job.pos]
                if all(g[0] in keys for g in grids):  # (an image whose identity is not known: not saved)
                    job.spans = [(*g, keys[g[0]]) for g in grids]
                    jobs.append(job)
        if not self.live_low:
            add(0, self, "live_kept", eng.sequence(), eng.checkpoints(), self.img_spans, self.live_tools)
        for e in reversed((self.parked or {}).values()):
            if not e.side and not e.low:
                add(e.id, e, "kept", e.seq, e.cks, e.img_spans, e.tools)
        return jobs

    def keep_drop(self, conv):
        """the conversation in memory that conv belongs to is gone"""
        if self.keep is not None:
            self.keep.release(conv)

    def keep_release(self):
        """the live conversation leaves the engine without a copy in memory"""
        self.keep_drop(self.live_kept)
        self.live_kept = None

    def continues(self, toks, match, held):
        """the prompt goes on with the conversation it shares `match` tokens with, its history edited or not: it matches all
        `held` rows on disk, or past its own first reply (as Server.cache_switch tells an edit from a new conversation)"""
        k = self.first_reply(toks)
        return match >= held or k is not None and match >= k + len(self.asst_marker)

    def keep_switch(self, toks, spans):
        """before the prompt is matched against the engine's conversations: the saved one that it continues better than any in
        memory becomes the live one (which is parked). Reading rows from disk takes about a tenth of prefilling them"""
        keep, eng, a = self.keep, self.eng, self.args
        keep.epoch += 1
        seq = eng.sequence()
        if self.live_kept is not None:
            if not seq:  # (an error reset the engine: the files are what is left of the conversation)
                self.keep_release()
            else:
                self.live_kept.cut(len(seq))
        parked = list((self.parked or {}).values())
        best = keep.match(toks, spans, {id(c) for c in (self.live_kept, *(e.kept for e in parked)) if c is not None})
        if best is None:
            return
        conv, s, ck, match = best
        have = self.resume_point(seq, eng.committed(), eng.checkpoints(), self.img_spans, toks, spans)[2]
        have = max([have] + [self.resume_point(e.seq, e.committed, e.cks, e.img_spans, toks, spans)[2] for e in parked])
        if ck.pos - have < max(a.park_min, ck.pos // 8) or not keep.claim(conv, s):
            return
        if self.parked is not None and a.park_mib > 0:
            self.park_live(seq, "a saved conversation came back", low=self.live_low)
        self.keep_release()
        CON.status(f"#{self.rid} loading the saved conversation of {ck.pos:,} tok")
        t0 = time.monotonic()
        ok = keep.load(conv, s, ck)
        el = time.monotonic() - t0
        self.img_spans = [(p, nx * ny, key) for p, nx, ny, key in s.spans if p < ck.pos] if ok else []
        self.live_gen, self.live_tools, self.live_low = -1, s.tools if ok else None, ""
        self.cache_s += el
        if not ok:
            return
        self.count(keep_loads=1)
        self.cache_pre += f"loaded {ck.pos:,} tok from disk in {secs(el)}; "
        if self.continues(toks, match, len(s.ids)):  # (else a new conversation that shares its beginning: the files stay its own)
            conv.restart(ck.pos)
            self.live_kept = conv

    def keep_turn(self, toks, match, start):
        """the prompt's rows are written from `start` on, over the live conversation's"""
        conv = self.live_kept
        if conv is None:
            return
        if start < conv.hi and not self.continues(toks, match, conv.hi):
            self.keep_release()
        else:
            conv.cut(start)
