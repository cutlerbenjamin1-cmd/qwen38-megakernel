"""Server (setup and state; its methods are in the mk_srv_* mixins) and its --agents form, SlotServer."""
import collections
import contextlib
import itertools
import os
import re
import threading
import time

import mk_limits
from mk_chat import TEMPLATE_KWARGS
from mk_engine import Engine
from mk_errors import BadRequest, ContextOverflow
from mk_limits import env_int
from mk_log import CON, log, mib, one_line, plural, secs, vlog
from mk_media import VIDEO_PARTS, VideoDecoder, Vision, find_ffmpeg
from mk_slots import FifoLock, SLOT_OWN_CTX, SlotScheduler
from mk_srv_cache import CacheMixin, SIDE_STORE_MIB
from mk_srv_gen import GenerateMixin
from mk_srv_info import InfoMixin
from mk_srv_keep import KeepMixin
from mk_srv_prompt import MISS_MIN, PromptMixin
from mk_speed import CYCLE_FIT, FIT_MODEL_BYTES, SpeedAlarm
from mk_template import CHATML_TEMPLATE, TEMPLATE_EXAMPLE, LiteralTemplate, effort_high, make_template
from mk_think import CAP_AUTO_MOST, cap_text


class Server(CacheMixin, KeepMixin, InfoMixin, PromptMixin, GenerateMixin):
    vision = None   # Vision (--mmproj), else text only
    decoder = None  # VideoDecoder (an ffmpeg was found): video input with the vision encoder
    video_ok = False  # video input works in this process (mmproj loaded, frame-pair encoder, ffmpeg): /props
    img_spans = ()  # the images of the engine's sequence: (pos, n, key); replaced, never mutated
    stop_word = None  # the stop string that ended the last reply (None: it ended otherwise)
    context_full = False  # the last reply was cut by the context (finish "length", not by its max_tokens)
    last_prompt = (0, 0)  # the running request's prompt: (tokens, reused tokens), once it is processed
    reasoning_tokens = 0  # the last reply's tokens generated inside its thinking (a Response's reasoning_tokens)
    answer_tokens = 0  # the running (or last) reply's tokens of its answer (not thinking, not a tool call)
    rids = itertools.count(1)  # request numbers for the console
    rid = 0  # the running (or last) request's number: "#rid" on its console lines
    req = ("chat", None, 0.0)  # its (route, model field, start time), set by the handler when it gets the engine
    cache_note = ""  # how load_prompt matched the last prompt against the engine's sequence (the console's prompt line)
    # host cache (Engine.store): parked conversations by id, least recently parked first (None: no store); the running
    # side request's kept state (None: none) and whether its own prompt was processed (side_ready: its conversation can be
    # parked after it); the live sequence's generation prompt position (-1: none; a request whose prompt matches up to it
    # continues the live conversation)
    parked = None
    store_mib = 0
    side = None
    side_ready = False
    side_n = side_rows = 0  # the running side request's positions, and the kept sequence's rows it has store room for
    live_gen = -1
    live_end = 0  # the last token of the last prompt without a generation prompt (park_count)
    # whether the live conversation's last request had tools (None: unknown), and why the live conversation is parked
    # with low priority when another one replaces it ("": it is not); cache_switch decides next_low for the request it
    # runs, which becomes live_low once its prompt is processed
    live_tools = None
    live_low = next_low = ""
    # the parked conversation cache_switch marked low because the running request (no tools) replaced it: debris_finish
    # takes the mark back if the reply's answer is shorter than a summary's (None: no such mark)
    debris = None
    asst_marker = ()  # the tokens of "<|im_start|>assistant": where a prompt's first reply starts (Server.first_reply)
    control_ids = frozenset()  # the vocabulary's control tokens: their text stays out of replies (Server._generate)
    # (parked, bytes in use, bytes allocated, their token counts, how many are side requests' own, how many have low
    # priority): /metrics and /props read it
    store_gauge = (0, 0, 0, (), 0, 0)
    cache_pre = ""  # what the host cache did for the running request (before cache_note on the prompt line)
    cache_s = 0.0  # the seconds its parks and restores took (not prefill time: the prompt line's rate leaves them out)
    tick = (0, 0.0, 0.0, 0)  # the running reply's (prompt tokens, prompt ms, its start, generated tokens): timings_now
    # --agents (SlotServer): the slot scheduler (None: one request at a time on the engine's own sequence); the running
    # stream's progress callback (its handler sets it), slot job, slot sampling and wait for a free slot (seconds)
    sched = None
    on_progress = None
    job = None
    slot_sp = None
    queued_s = 0.0
    # --think-cap: mk_think.parse_cap's value (None: off), the id of </think> (-1: no such token; None: not looked up yet),
    # the running reply's mk_think.ThinkCap (None: its thinking is never cut)
    think_cap = None
    think_close = None
    think = None
    # what watches the card (mk_speed): the alarm on slow replies (None: off, or no fit for this card), the running reply's
    # CycleClock and then (ms per cycle, context, drafts per cycle), and the GPU's free memory in MiB as last read (None:
    # unknown), whose shortage was told
    speed = None
    timed = None
    vram_free, vram_told = None, False
    ahead = False  # step ahead: a step launches the next cycle before its tokens go out (the engine's own sequence)

    def __init__(self, args):
        self.args = args
        t0 = time.time()
        self.eng = Engine(args.lib, args.model, self.engine_ctx(args), args.draft, args.draft_vocab,
                          {"f16": 0, "q8": 1, "auto": -1}[args.kv], "none" if args.no_mtp else args.mtp)
        # (a -DMK_MAXD=16 library steps 16-row passes: a reply leaves more room at the context's end)
        ContextOverflow.RESERVE = max(ContextOverflow.RESERVE, getattr(self.eng, "reserve", 0))
        # --chat-template-file / --chat-template (read and checked in main) replace the GGUF's template everywhere it is
        # used: chat and Anthropic requests, /apply-template, token counts, /props; a GGUF without one gets ChatML
        src = getattr(args, "chat_template_src", None)
        self.template_src = src if src is not None else self.eng.chat_template()
        if not self.template_src:
            log("the GGUF has no chat template: using ChatML (as llama-server; --chat-template-file to give one)")
            self.template_src = CHATML_TEMPLATE
        self.template = make_template(self.template_src)
        # (rendered once now, as llama-server does at startup: a template that fails on a short conversation with the
        # configured kwargs fails every request like it, which the console tells before the first request's 400)
        kw = {k: v for k, v in (getattr(args, "chat_template_kwargs", None) or {}).items() if k in TEMPLATE_KWARGS}
        try:
            self.template.render(messages=TEMPLATE_EXAMPLE, add_generation_prompt=True, **kw)
        except Exception as e:
            log(f"warning: the chat template fails on a short conversation (system, user, assistant, user)"
                f"{' with --chat-template-kwargs' if kw else ''}: {type(e).__name__}: {one_line(e)}: requests like it get "
                "a 400 (--chat-template-file gives another template)")
        self.effort_high = effort_high(self.template)  # (a request's reasoning_effort high: render)
        # (fits_text: a token stands for at most this many bytes of a prompt's text; the tests' fake engines: no check)
        self.token_bytes = self.eng.longest_piece() if hasattr(self.eng, "longest_piece") else 0
        self.setup_specials(args)
        self.control_ids = frozenset(self.eng.controls().values())
        im = self.eng.tokenize("<|im_start|>")
        self.im_start = im[0] if len(im) == 1 else None  # checkpoint at the start of the generation prompt
        if self.im_start is not None:
            self.asst_marker = tuple(self.eng.tokenize("<|im_start|>assistant"))
        self.sys_role = self.eng.tokenize("system")  # (a prompt that opens with a system message: ck_pins)
        if getattr(args, "ck_pin", 0) and not getattr(self.eng, "ck_pins", False):
            log(f"pinned checkpoints off: {os.path.basename(args.lib)} has no mk_ck_pin (rebuild it): a new session "
                f"re-reads a client's system prompt once the cached conversation has grown or was parked")
        if args.mmproj:
            if not self.eng.images:
                raise RuntimeError(f"{args.lib} has no image input (mk_prefill_img): rebuild it")
            self.vision = Vision(args.vision_lib, args.mmproj, args.model, args.vision_threads, args.image_min_tokens,
                                 args.image_max_tokens, args.image_cache, args.vision_backend, args.video_cache,
                                 cache_mb=args.image_cache_mb, video_cache_mb=args.video_cache_mb)
            if self.vision.n_embd != self.eng.L.mk_n_embd():
                raise RuntimeError(f"mmproj rows of {self.vision.n_embd} for a model of {self.eng.L.mk_n_embd()}")
            ids = [self.eng.tokenize(t) for t in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>")]
            if any(len(i) != 1 for i in ids):
                raise RuntimeError("the vocabulary has no <|vision_start|> / <|vision_end|> / <|image_pad|> tokens")
            self.vis_start, self.vis_end, self.img_pad = (i[0] for i in ids)
            self.setup_video(args)
        self.warm_up()
        self.setup_store(args)
        self.model_id = os.path.basename(args.model)
        self.lock = FifoLock()
        self.warned = set()
        self.setup_slots(args)
        self.setup_keep(args)
        pin = getattr(self.eng, "pinned_mib", lambda: None)()  # (page-locked host memory; None: an older library)
        if pin is not None:
            more = f"; the host cache pins up to {self.store_mib:,} MiB more as it fills" if self.parked is not None else ""
            log(f"pinned host memory: {pin:,.1f} MiB{more}")
        drafts = f"{args.draft} drafts" if self.eng.has_mtp else "no drafts (no MTP layer)"
        exact = ", exact reuse" if self.eng.exact else ""
        self.setup_think_cap(args)
        self.ahead = env_int("MK_STEP_AHEAD", 1, 0) > 0 and self.sched is None and getattr(self.eng, "steps_ahead", False)
        self.speed = self.speed_alarm(args)
        self.t_start = time.time()
        self.vram_free = getattr(self.eng, "vram_free", lambda: None)()
        left = f", {self.vram_free:,} MiB of VRAM free" if self.vram_free is not None else ""
        log(f"ready in {time.time() - t0:.1f} s: {self.model_id}, {self.ctx_text()}, {drafts}{exact}{self.ready_media()}{left}")
        self.watch_vram(self.vram_free)
        CON.event("ready", model=self.model_id, ctx=args.ctx, slots=self.sched.n if self.sched is not None else 0,
                  drafts=args.draft if self.eng.has_mtp else 0, exact=bool(self.eng.exact), images=bool(self.vision),
                  video=bool(self.vision) and self.video_ok, gauges=self.gauges)
        self.warm_s = self.eng.keep_warm()  # (MK_KEEP_WARM_S: the first reply starts at full clocks too)

    def setup_specials(self, args):
        """--content-specials text (the default; env MK_CONTENT_SPECIALS): special-token text inside the request's
        messages and tools is tokenized as plain text (LiteralTemplate, tokenize_prompt); parse: as the special tokens,
        as llama-server does"""
        if getattr(args, "content_specials", "parse") != "text":
            log("special-token text in messages is tokenized as special tokens (--content-specials parse, as llama-server)")
            return
        controls = self.eng.controls()
        if not controls:
            log(f"special-token text in messages is tokenized as special tokens: {os.path.basename(args.lib)} has no "
                f"mk_tokenize2 / mk_token_attr (rebuild it)")
            return
        self.template = LiteralTemplate(self.template, controls, getattr(self, "template_src", None))

    def warm_up(self):
        """Runs one prefill and one decode cycle before the server listens.

        Loading allocates the weights and the KV cache, but the first kernel launches still need
        device memory of their own. When the context is too large for that, loading succeeds, /health
        answers, and then requests fail with a CUDA out-of-memory error. Warming up here moves that
        failure to startup.
        The prompt must be at least two tokens: only then does prefill take the batched path, whose
        kernels load on first use."""
        toks = self.eng.tokenize("Hello, how are you today?")
        assert len(toks) >= 2
        self.eng.prefill(toks)
        self.eng.step()
        self.eng.reset()
        if self.vision:
            self.vision.warm_up()

    def engine_ctx(self, args):
        """the positions of the engine's own sequence (SlotServer: the slots have their own)"""
        return args.ctx

    def ctx_text(self):
        """the context on the console's ready line"""
        return f"ctx {self.args.ctx:,}"

    def ready_media(self):
        """what the ready line says of the inputs beside text"""
        if not self.vision:
            return ""
        return (f", images{' and video' if self.video_ok else ''} on the CPU ({os.path.basename(self.args.mmproj)}, "
                f"{self.vision.backend}, {self.vision.n_threads} threads)")

    def speed_alarm(self, args):
        """the alarm on slow replies (MK_SLOW_PCT; 0: off), where CYCLE_FIT holds: this card, a model file no larger than the
        fit's, the q8_0 cache and its presets, passes of at most 8 rows, one conversation"""
        pct, name = env_int("MK_SLOW_PCT", 10, 0), getattr(self.eng, "gpu_name", lambda: None)()
        build = self.eng.build if isinstance(getattr(self.eng, "build", None), dict) else {}
        try:
            size = os.path.getsize(args.model)
        except OSError:
            return None
        fits = name in CYCLE_FIT and size <= FIT_MODEL_BYTES and args.kv == "q8" and build.get("maxd") == 8
        return SpeedAlarm(CYCLE_FIT[name], pct) if fits and pct and self.sched is None else None

    def setup_think_cap(self, args):
        """--think-cap, and the console's line on the cap in force"""
        cap = getattr(args, "think_cap", None)
        if cap is not None and not getattr(self.eng, "feeds", False):
            log(f"thinking cap: off: {os.path.basename(args.lib)} has no mk_feed (rebuild it)")
            return
        self.think_cap = cap
        what = {None: "off: a reply can spend its whole limit on its thinking (--think-cap auto or a number of tokens)",
                "auto": f"auto: a reply's thinking is cut when an eighth of its max_tokens is left, without a max_tokens after "
                        f"{CAP_AUTO_MOST:,} tokens at most (--think-cap N or off)"}
        log(f"thinking cap: {what.get(cap) or f'{cap_text(cap)}, or when an eighth of a reply is left; then it goes on with its answer'}")

    def setup_slots(self, args):
        """(SlotServer: opens the engine's parallel slots and starts their scheduler)"""

    def setup_store(self, args):
        """host memory for side requests and parked conversations (--side-max, --park-mib; an engine without the host
        store: neither)"""
        side, park = getattr(args, "side_max", 0), getattr(args, "park_mib", 0)
        if not getattr(self.eng, "store", False) or not (side > 0 or park > 0):
            if (side > 0 or park > 0) and not getattr(self.eng, "store", False):
                log(f"side requests / parked conversations off: {args.lib} has no host store (mk_park): rebuild it")
            return
        self.parked = collections.OrderedDict()
        self.store_mib = max(park, SIDE_STORE_MIB if side > 0 else 0)
        self.eng.store_budget(self.store_mib << 20)
        pt, rings, state, ck = self.eng.kv_sizes()
        log(f"host cache: side requests {f'up to {side:,} tok' if side > 0 else 'off'}, parked conversations "
            f"{f'up to {park:,} MiB' if park > 0 else 'off'}")
        vlog(f"host cache: at most {self.store_mib:,} MiB of host memory, allocated on first use; {args.park_cks} "
             f"checkpoints per parked conversation; {pt:,} B per token, {mib(state)} recurrent state, {mib(ck)} per checkpoint")
        if side > 0 and park > 0 and not self.side_keep():
            log(f"a side request's own conversation is not kept: {os.path.basename(args.lib)} has no mk_side_end_park "
                f"(rebuild it): its next turn is prefilled in full")

    def setup_video(self, args):
        """video input (input_video / video_url parts): needs the vision library's frame pairs (mkv_frames_load) and an
        ffmpeg (find_ffmpeg); without them video requests get a 400 and video_ok stays False"""
        if args.video_max_tokens and self.vision.backend != "vit_cpu":
            raise RuntimeError("--video-max-tokens needs the cpu vision backend (libmtmd resizes frames as images)")
        if not self.vision.frames_ok:
            log(f"video input off: {args.vision_lib} has no video frames (mkv_frames_load): rebuild it")
            return
        exe = find_ffmpeg(args.ffmpeg)
        if not exe:
            log("video input off: no ffmpeg (--ffmpeg / MK_FFMPEG, ffmpeg on PATH, or pip install imageio-ffmpeg)"
                if not (args.ffmpeg or os.environ.get("MK_FFMPEG")) else
                f"video input off: ffmpeg not found at {args.ffmpeg or os.environ.get('MK_FFMPEG')}")
            return
        dec = VideoDecoder(exe, getattr(args, "video_codecs", None))
        try:
            dec.check()
        except RuntimeError as e:
            log(f"video input off: {e}")
            return
        self.decoder, self.video_ok = dec, True
        self.vision.webp_exe = exe if mk_limits.IMAGE_WEBP else None
        ver = re.match(r"ffmpeg version (\S+)", dec.version)
        most = args.video_max_tokens or args.image_max_tokens
        vlog(f"video input: ffmpeg {ver.group(1) if ver else dec.version} ({exe}), {args.video_fps:g} fps, "
             f"{f'frames of at most {most:,} tokens' if most else 'frames at the image token limit'}, "
             f"{mk_limits.MAX_VIDEO_FRAMES} frames per request")


class PerRequest:
    """a Server attribute that belongs to the running request: in a SlotServer each request thread has its own (Server's
    class value until the thread sets one)"""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, srv, owner=None):
        if srv is None:
            return self
        return getattr(srv.local, self.name, getattr(Server, self.name))

    def __set__(self, srv, value):
        setattr(srv.local, self.name, value)


class NoLock(contextlib.nullcontext):
    """SlotServer.lock: requests do not take turns on the engine (the slot scheduler's thread runs it)"""

    @staticmethod
    def locked():
        return False

    @staticmethod
    def turn(gone=None):  # (FifoLock.turn's: a request waiting for a slot is dropped by the scheduler, SlotJob)
        return contextlib.nullcontext(True)


class SlotServer(Server):
    """--agents N: up to N requests are served at once, each in a parallel slot of the engine (SlotScheduler), with the
    reply it gets when it runs alone. Everything above the engine is Server's: the request threads render, tokenize,
    parse, stream and report as a request running alone does, with their per-request state of their own (PerRequest).
    What the slots cannot serve is refused with a 400 (images and video: slot prompts are token ids; the presence /
    frequency penalties: slots sample with temperature, top_p, top_k, min_p and seed); the features of the engine's
    one sequence (side requests, parked conversations, pinned checkpoints) are off."""

    stop_word = PerRequest()
    context_full = PerRequest()
    last_prompt = PerRequest()
    reasoning_tokens = PerRequest()
    answer_tokens = PerRequest()
    rid = PerRequest()
    req = PerRequest()
    tick = PerRequest()
    cache_note = PerRequest()
    cache_pre = PerRequest()
    on_progress = PerRequest()
    job = PerRequest()
    slot_sp = PerRequest()
    queued_s = PerRequest()
    think = PerRequest()

    def __init__(self, args):
        self.local = threading.local()
        if args.mmproj:
            log("--mmproj ignored: --agents serves text only (images and video need the server without --agents)")
            args.mmproj = None
        super().__init__(args)

    def engine_ctx(self, args):
        return SLOT_OWN_CTX

    def setup_store(self, args):
        """(no host cache: side requests and parked conversations move the engine's one sequence aside)"""

    def setup_keep(self, args):
        if getattr(args, "keep_conversations", None):
            log("--keep-conversations ignored: the slots' conversations are not saved (the server without --agents saves its own)")

    def setup_slots(self, args):
        if not getattr(self.eng, "slots", False):
            raise RuntimeError(f"--agents needs parallel slots: {os.path.basename(args.lib)} has no mk_slots_open2 "
                               f"(rebuild it)")
        args.ctx = self.eng.slots_open(args.agents, args.ctx)
        self.lock = NoLock()
        self.sched = SlotScheduler(self.eng, args.agents, args.ctx, self.asst_marker, self.watch_vram)
        s = self.sched
        kv = " ".join(f"{k}={os.environ[k]}" for k in ("MK_KV", "MK_KV_WIN") if os.environ.get(k))
        if s.mix:
            feed = f"{s.mix} rows of a waiting prompt ride along with each decode cycle"
        elif s.chunk:
            feed = f"a waiting prompt is fed {s.chunk} tokens at a time between the decode cycles"
        else:
            feed = "a waiting prompt is fed whole between two decode cycles (the other slots wait meanwhile)"
        if s.solo:
            feed += f", {s.solo} tokens at a time while no slot decodes"
        vlog(f"--agents {args.agents}: {plural(args.agents, 'slot')} of {args.ctx:,} positions each (q8 KV{', ' + kv if kv else ''}"
             f"{', MK_EXACT: prefill rows independent of the chunking' if self.eng.exact else ''}); {feed}; side requests, "
             f"parked conversations, pinned checkpoints and images are off; presence / frequency penalties are refused")

    def ctx_text(self):
        return f"{plural(self.args.agents, 'slot')} of {self.args.ctx:,} positions"

    def ready_media(self):
        return ", text only (no images, parking, side requests or presence / frequency penalties)"

    def status(self, text):
        pass

    def request_done(self):
        """(the keep-warm window is the slot scheduler's: armed when it goes idle)"""

    def busy(self):
        return self.sched.full()

    def processing(self):
        return self.sched.counts()[1]

    def counters(self):
        m = super().counters()
        m["deferred"] = self.sched.counts()[0]  # (requests waiting for a free slot)
        m["decode_cycles"] = self.sched.cycles  # (engine cycles of all slots together; the draft counts add each slot's)
        return m

    def eng_stats(self):
        """the running request's own (decode cycles, drafted, accepted) over the cycles it took, from its first on
        (SlotScheduler, from the engine's counters of its slot), or None (a library without them)"""
        job = self.job
        if job is None or job.spent is None:
            return None
        return job.seen or (0, 0, 0)

    def stats_base(self):
        return None if self.eng_stats() is None else (0, 0, 0)

    def props(self):
        p = super().props()
        p["total_slots"] = self.sched.n
        return p

    def engine_info(self):
        info = super().engine_info()
        waiting, running = self.sched.counts()
        s = self.sched
        info["agents"] = {"slots": s.n, "slot_ctx": self.args.ctx, "running": running, "waiting": waiting,
                          "prefill_mix_rows": s.mix, "prefill_chunk": s.chunk, "prefill_solo": s.solo, "cycles": s.cycles}
        return info

    def slots(self):
        """GET /slots: llama-server's fields for each slot, and its state in the scheduler"""
        spec = bool(getattr(self.eng, "has_mtp", True)) and bool(getattr(self.args, "draft", 0))
        return [{"id": k, "n_ctx": self.args.ctx, "is_processing": d["state"] != "idle", "speculative": spec, **d}
                for k, d in enumerate(self.sched.snapshot())]

    def render(self, body):
        for m in body.get("messages") or []:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", *VIDEO_PARTS) for p in c):
                raise BadRequest("image and video input are not available with --agents: the parallel slots take text "
                                 "prompts only (run the server without --agents for them)")
        return super().render(body)

    def sampling(self, body):
        temp, top_p, top_k, min_p, seed, pen, desc = self.sampling_params(body)
        for k, v in zip(("presence_penalty", "frequency_penalty"), pen):
            if v:
                raise BadRequest(f"{k} is not available with --agents: the parallel slots sample with temperature, "
                                 f"top_p, top_k, min_p and seed only")
        self.slot_sp = (temp, top_p, top_k, min_p, seed)
        return desc

    def start_reply(self, toks, max_new, images, gone, first_turn, asked, tools):
        job = self.job = self.sched.submit(toks, self.slot_sp, max_new, self.rid, self.think, self.system_end(toks))
        progress = self.on_progress
        if CON.view is not None:  # (a full-screen console: the prefill's progress on its screen too)
            rid, client = self.rid, progress

            def progress(cached, done, total):  # (called once the job has its slot)
                CON.event("prefill", rid, new=total - cached, pf_done=done - cached, pf_total=total - cached,
                          pf_el=time.time() - job.t_begin, slot=job.slot)
                if client is not None:
                    client(cached, done, total)
        tok, reused = job.prompt(gone, progress)
        self.queued_s = job.t_begin - job.t_submit
        # (Server.load_prompt's note, in the slot the scheduler chose: the engine's slot_begin truncates to the common
        # prefix when it can, else goes back to a checkpoint before it, else starts over)
        had = f"the prompt matches {job.match:,} of the {job.held:,} cached tok in slot {job.slot}"
        if reused > job.match:
            note = f"the first {reused:,} tok copied from another slot"
        elif not job.held:
            note = f"nothing cached in slot {job.slot}"
        elif not reused:
            note = f"CACHE MISS: {had}, no checkpoint before that" if job.match >= MISS_MIN else f"nothing reused: {had}"
        elif reused >= min(job.match, len(toks) - 1):
            note = f"{had}: continued from there"
        else:
            note = f"{had}: resumed at the checkpoint at {reused:,}"
        self.cache_note = note + (f", after {secs(self.queued_s)} in the queue" if self.queued_s >= 0.01 else "")
        return tok, reused, job.step
