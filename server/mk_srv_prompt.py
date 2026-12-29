"""Server's prompt path: rendering, tokenizing, checkpoints, prefill and its progress."""
import collections
import contextlib
import itertools
import re
import sys
import threading
import time
from array import array

import jinja2

import mk_limits
from mk_chat import MEDIA_MARKER, TEMPLATE_KWARGS, check_params, normalize_messages, request_marker, soft_switch
from mk_engine import TOKENIZE_IDS
from mk_errors import BadRequest, ContextOverflow, PrefillCancelled
from mk_log import CON, Notes, secs
from mk_media import VideoBytes
from mk_slots import common_prefix
from mk_template import LiteralTemplate, Prompt, joined_system, joins_system

PIN_MIN = 1024  # a shared prefix shorter than this is not pinned (Server.ck_pins: it is prefilled again in under ~0.5 s)
# a prompt whose shared prefix with the cached sequence is at least this long but reuses none of it: "CACHE MISS" on its
# prompt line (shorter ones share a chat template's opening, not work: "nothing reused")
MISS_MIN = 256
# Server.ck_positions: a first turn's last message of more than CK_TAIL_MIN tokens is taken for a text with a question behind
# it, and gets checkpoints CK_TAILS tokens before its end: the near one for a short question, the far one for a longer one
CK_TAILS, CK_TAIL_MIN = (256, 1024), 4096
CK_SLOTS = 8  # the engine's pool without MK_CK_SLOTS
CK_LEFT_MIN = 128  # a checkpoint where a prompt left the cached one saves the next one at least this many tokens
UTF8_SLICE = 1 << 20  # characters text_bytes encodes at a time
TOKEN_MEMO_BYTES = 32 << 20  # TokenMemo's bound (a 232k-token conversation's pieces take ~2 MB)


def text_bytes(text):
    """the UTF-8 length of text (a lone surrogate as the 3 bytes surrogatepass writes), encoded a slice at a time: no
    second copy of a long prompt"""
    if text.isascii():
        return len(text)
    return sum(len(text[i:i + UTF8_SLICE].encode("utf-8", "surrogatepass")) for i in range(0, len(text), UTF8_SLICE))


def spread(last, most):
    """at most `most` of the multiples 1 .. last, descending: the last two, then wider and wider gaps up to a bound, the
    smallest one that `most` allows; places that are left split the widest gaps. None: `most` is too small for that"""
    if last < 1 <= most:
        return []
    for bound in range(1, last + 1):
        for grow in (2, 3, 4):
            ks, gap = [last], 1
            while len(ks) <= most and ks[-1] > min(gap, bound):
                ks.append(ks[-1] - min(gap, bound))
                gap *= grow
            if len(ks) <= most:
                while len(ks) < min(most, last):
                    ends = ks[1:] + [0]
                    i = max(range(len(ks)), key=lambda i: ks[i] - ends[i])
                    ks.insert(i + 1, (ks[i] + ends[i]) // 2)
                return ks
    return None


def thinking_flag_error(kw):
    """what is wrong with chat_template_kwargs' enable_thinking or preserve_thinking (a request's, or
    --chat-template-kwargs'), else None. true and false are taken, and null, which the server reads as the key left out
    (drop_null_thinking; llama-server v1.0.0 refuses a string enable_thinking). Any other value would reach the template,
    where it fails Qwen3.8's tests `is true` and `is false`: an enable_thinking then turns thinking on without the
    reasoning effort's instruction, a prompt no boolean renders, and a preserve_thinking drops the earlier turns' thinking."""
    for key in ("enable_thinking", "preserve_thinking"):
        v = kw.get(key)
        if v is not None and not isinstance(v, bool):
            kind = ("a string" if isinstance(v, str) else "a number" if isinstance(v, (int, float)) else
                    "an array" if isinstance(v, list) else "an object")
            return f"{key} must be true, false or null, not {kind}"
    return None


def drop_null_thinking(kw):
    """kw (a chat_template_kwargs dict, changed in place) without the template's keys of null: null is the key left out,
    so the defaults under it decide (--chat-template-kwargs, and for thinking reasoning_effort none, a soft switch,
    Anthropic's thinking) and the template never sees a null, which it reads as thinking on without its effort line, as
    earlier thinking dropped, or as an effort it does not know"""
    for key in TEMPLATE_KWARGS:
        if key in kw and kw[key] is None:
            del kw[key]
    return kw


class TokenMemo:
    """the token ids of the prompt texts tokenized before (PromptMixin.tokenize_piece), by (text, parse_special): a
    conversation's next turn renders its whole prompt again, and only its new pieces reach the tokenizer. The least
    recently used go past TOKEN_MEMO_BYTES (their text, their ids and what an entry itself takes)"""

    ENTRY = 300  # bytes an entry holds besides its text and ids: the dict's node, two tuples, the array, the size

    def __init__(self, cap=TOKEN_MEMO_BYTES):
        self.cap, self.used, self.d, self.lock = cap, 0, collections.OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            hit = self.d.get(key)
            if hit is None:
                return None
            self.d.move_to_end(key)
        return list(hit[0])

    def put(self, key, ids):
        size = sys.getsizeof(key[0]) + 4 * len(ids) + self.ENTRY
        if size > self.cap // 4:  # (one text does not push out most of the others)
            return
        with self.lock:
            if key not in self.d:
                self.d[key] = array("i", ids), size
                self.used += size
            while self.used > self.cap:
                self.used -= self.d.popitem(last=False)[1][1]


class PromptMixin:
    effort_high = "high"  # what a request's reasoning_effort high is rendered with (mk_template.effort_high, at load)
    token_bytes = 0  # the byte length of the vocabulary's longest token piece (Engine.longest_piece, at load; 0: unknown)
    joins = None, False  # (a chat template, joins_system of it), asked at the first request with several system messages

    def prompt_tokens(self, body, hold=None):
        """the token count of the request's prompt (rendered with the chat template, images as their tokens), without
        generating: /v1/messages/count_tokens, /v1/chat/completions/input_tokens, /v1/responses/input_tokens. A request
        generate refuses before rendering is refused here too (check_params). hold(n): called for n more token ids held
        (the server's memory budget)"""
        check_params(body)
        text, _, media = self.render(body)
        if not media:
            return len(self.tokenize_prompt(text, media, count=True, hold=hold)[0])
        with self.lock:  # (the image cache belongs to the running request too)
            toks, images = self.tokenize_prompt(text, media, count=True, hold=hold)
            self.vision.release([im for _, im in images])
        return len(toks)

    def render(self, body):
        """(prompt text, thinking, image file bytes in prompt order: one MEDIA_MARKER in the text each; with any, the
        text is a Prompt whose media holds the text with the request's own marker instead, which tokenize_prompt splits
        at: the request's text may read MEDIA_MARKER too)"""
        kw = body.get("chat_template_kwargs") or {}
        if not isinstance(kw, dict):
            raise BadRequest("chat_template_kwargs must be an object")
        why = thinking_flag_error(kw)
        if why:
            raise BadRequest(f"chat_template_kwargs.{why}")
        kw = drop_null_thinking(dict(kw))
        # OpenAI's top-level field: its level wins over chat_template_kwargs' reasoning_effort, as in llama-server v1.0.0
        # (which sets the kwarg once the request's and the server's are merged); none turns thinking off unless the
        # kwargs turn it on
        eff = body.get("reasoning_effort")
        if isinstance(eff, str) and eff:
            if eff == "none":  # (as llama-server)
                kw.setdefault("enable_thinking", False)
            else:  # (Qwen3.8's templates know low / medium / xhigh; Unsloth's reads high as xhigh itself)
                if eff in ("max", "ultra"):  # (Codex offers them for its own models: the template's highest instead)
                    self.warn_once(f"effort-{eff}", f"reasoning effort {eff!r} is taken as 'xhigh' (the chat "
                                                    f"template's highest)")
                    eff = "xhigh"
                elif eff == "high" and self.effort_high != "high":  # (Codex's default; Qwen's original template's 400)
                    self.warn_once("effort-high", f"reasoning effort 'high' is taken as {self.effort_high!r}: the chat "
                                                  "template has no 'high' level")
                    eff = self.effort_high
                kw["reasoning_effort"] = {"minimal": "low"}.get(eff, eff)
        if "enable_thinking" not in kw:  # (Qwen3's soft switches, which Qwen3.8's template ignores: the request's own)
            soft = soft_switch(body.get("messages") or [])
            if soft is not None:
                self.warn_once("soft-switch", "a request's trailing /no_think or /think (last user message, else the "
                                              "system message) or an empty <think></think> after the last user text "
                                              "turns its thinking off / on (chat_template_kwargs and reasoning_effort "
                                              "none win)")
                kw["enable_thinking"] = soft
        media, notes = [] if self.vision else None, Notes()
        marker = request_marker() if self.vision else MEDIA_MARKER
        msgs = normalize_messages(body.get("messages") or [], media, notes, marker)
        if "<|channel|>" not in (getattr(self, "template_src", None) or ""):  # (llama-server's mapping: a template
            for m in msgs:  # without GPT-OSS's channels has no developer role, so OpenAI's newer name for system is one)
                if m.get("role") == "developer":
                    m["role"] = "system"
        if len(joined_system(msgs[:2])) < len(msgs[:2]):  # (several leading system messages: the template joins them slowly)
            if self.joins[0] is not self.template:
                self.joins = self.template, joins_system(self.template)
            if self.joins[1]:
                msgs = joined_system(msgs)
        ctx = dict(messages=msgs, add_generation_prompt=True)
        for key, msg in notes:
            self.warn_once(key, msg)
        if body.get("tools"):
            ctx["tools"] = body["tools"]
        for k, v in (getattr(self.args, "chat_template_kwargs", None) or {}).items():  # (--chat-template-kwargs: under them)
            kw.setdefault(k, v)
        for k in TEMPLATE_KWARGS:
            if k in kw:
                ctx[k] = kw[k]
        try:
            text = self.template.render(**ctx)
        except jinja2.exceptions.TemplateError as e:
            raise BadRequest(f"chat template: {e}")
        except Exception as e:  # (the template's own expressions failing on the request's data: a 400, as llama-server)
            raise BadRequest(f"chat template: {type(e).__name__}: {e}")
        thinking = text.endswith("<think>\n")
        n_img = sum(1 for d in media or [] if not isinstance(d, VideoBytes))
        if n_img > mk_limits.MAX_IMAGES:
            raise BadRequest(f"{n_img} images in one request: at most {mk_limits.MAX_IMAGES} (MK_MAX_IMAGES)")
        if n_img < len(media or []) and not self.video_ok:
            raise BadRequest("video input is not available: " + (
                "the server found no ffmpeg (--ffmpeg / MK_FFMPEG, ffmpeg on PATH, or pip install imageio-ffmpeg)"
                if self.vision is not None and self.vision.frames_ok else "the vision library has no video frames"))
        if media:
            if text.count(marker) != len(media):  # (a template that drops or repeats a message's content)
                raise BadRequest(f"the rendered prompt has {text.count(marker)} media markers for {len(media)} images / "
                                 "videos")
            shown = Prompt(text.replace(marker, MEDIA_MARKER))
            shown.lit, shown.media = getattr(text, "lit", None), (text, marker)
            text = shown
        return text, thinking, media or []

    def tokenize_prompt(self, text, media, gone=None, count=False, hold=None):
        """the prompt's token ids and its images [(pos, Vision.Image)]: each MEDIA_MARKER becomes <|vision_start|>, the
        image's rows (<|image_pad|> placeholders, nx * ny of them), <|vision_end|>; the text between is tokenized piece
        by piece, as mtmd_tokenize does. A video's marker becomes its parts (Vision.video: texts, and frames / frame
        pairs each like an image). gone (the client left) is asked before each image decodes and after each frame pair
        of a video, and stops the request with ClientGone. The images are pinned
        (Vision.image / video): the caller releases them. Special-token text from the request's content (a Prompt of
        LiteralTemplate) is tokenized as text (tokenize_text). count (the count routes): the text is counted whole, hold
        (prompt_tokens') called for its ids.
        Otherwise (a generation route) a text that cannot fit the context is refused (ContextOverflow) before it is
        tokenized when its UTF-8 bytes say so (fits_text), else after the tokenizer's first pass of a piece that counts
        more than ctx tokens (tokenize_text's most)."""
        most = None if count else self.args.ctx
        if most is not None:
            self.fits_text(text, len(media))
        lit = getattr(text, "lit", None)
        if not media:
            return self.tokenize_text(lit[0] if lit else text, lit, most, hold), []
        toks, images = [], []
        src, marker = getattr(text, "media", None) or (text, MEDIA_MARKER)
        segs = (lit[0] if lit else src).split(marker)  # (the same media markers: LiteralTemplate checked it)
        frames_left = mk_limits.MAX_VIDEO_FRAMES

        def add_image(im, j=None):  # (j: its slot in images, else appended)
            toks.append(self.vis_start)
            if j is None:
                images.append((len(toks), im))
            else:
                images[j] = (len(toks), im)
            toks.extend([self.img_pad] * im.n)
            toks.append(self.vis_end)
        try:
            for i, seg in enumerate(segs):
                if seg:
                    try:
                        toks += self.tokenize_text(seg, lit, most, hold)
                    except ContextOverflow as e:  # (that piece's count: the ones before it and the images add to it)
                        raise ContextOverflow(len(toks) + e.n_prompt, e.n_ctx, at_least=True) from None
                if i < len(media):
                    if isinstance(media[i], VideoBytes):
                        # Qwen3-VL's layout: frame pairs as images, each after its time text (tokenized on its own, as
                        # mtmd_tokenize does); its decode stops at the first frame pair whose image tokens alone (n so
                        # far) leave the prompt no room, refused as below
                        def room(n, n0=len(toks)):
                            if n0 + n + ContextOverflow.RESERVE >= self.args.ctx:
                                raise ContextOverflow(n0 + n, self.args.ctx, at_least=True)
                        v = self.vision.video(media[i], self.decoder, self.args.video_fps, self.args.video_max_tokens,
                                              frames_left, gone, room)
                        j = len(images)
                        images.extend((None, im) for im in v.images)  # (all pinned now: released below on an error)
                        frames_left -= v.n_frames
                        for part in v.parts:
                            if isinstance(part, str):
                                toks += self.eng.tokenize(part)
                            else:
                                add_image(part, j)
                                j += 1
                    else:
                        add_image(self.vision.image(media[i], gone))
                    if len(toks) + ContextOverflow.RESERVE >= self.args.ctx:  # (no more images decoded for it)
                        raise ContextOverflow(len(toks), self.args.ctx, at_least=True)
        except BaseException:
            self.vision.release([im for _, im in images])
            raise
        return toks, images

    def fits_text(self, text, n_media=0):
        """refuses (ContextOverflow: at least the tokens its bytes need) a prompt whose text alone cannot fit the
        context: a token stands for at most as many bytes of it as the vocabulary's longest token piece has
        (token_bytes; none known: no check), so a text of more than ctx times that many UTF-8 bytes (its media markers
        left out: each image is tokens of its own) has more than ctx tokens. A text of at most a quarter of that in
        characters (4 bytes each at most) is not counted."""
        per = self.token_bytes
        if not per or len(text) * 4 <= self.args.ctx * per:
            return
        n = text_bytes(text) - n_media * len(MEDIA_MARKER)
        if n > self.args.ctx * per:
            raise ContextOverflow(-(-n // per), self.args.ctx, at_least=True)

    def tokenize_text(self, text, lit=None, most=None, hold=None):
        """the token ids of rendered prompt text (a piece between media). With lit (Prompt.lit) the text comes from the
        prompt rendered with the request content's special-token texts as placeholders: it is split at the template's
        own control tokens (kept), and each piece between them is tokenized with its texts put back, as plain text where
        it has any (parse_special false: the piece is one run of text, as llama.cpp tokenizes the text between special
        tokens, so those texts never become control tokens). Pieces without any, and every prompt without such text
        in its content, are tokenized with control-token text parsed as special tokens (Engine.tokenize's default).
        most (a generation route: the context): a piece the tokenizer's first pass counts more tokens of is refused
        there (ContextOverflow: the count so far and that piece's, at least that many with lit), not tokenized again.
        hold: prompt_tokens'."""
        if not lit:
            lt = getattr(self, "template", None)
            if not isinstance(lt, LiteralTemplate):
                return self.tokenize_piece(text, True, most, hold)
            # (split at the template's control tokens as a lit prompt is, so its pieces are memoized: llama.cpp tokenizes
            # the text between special tokens on its own, the whole text's ids are its pieces')
            try:
                toks = self.tokenize_text(text, (text, {}, lt), most, hold)
            except ContextOverflow:  # (a piece past TOKENIZE_IDS ids that most refuses: the whole text's count)
                return self.tokenize_piece(text, True, most)
            if most is not None and len(toks) > max(most, TOKENIZE_IDS):  # (as the whole text's first pass refuses it)
                raise ContextOverflow(len(toks), most)
            return toks
        _, back, lt = lit
        # (the texts put back by a regex over the placeholders, as LiteralTemplate.render does: a piece that holds one is
        # a string of plane 16 characters, and str.translate of such a string takes a per-character path)
        put = re.compile("[" + "".join(re.escape(chr(c)) for c in back) + "]") if back else None
        toks, pos = [], 0
        for m in itertools.chain(lt.ctl_re.finditer(text), [None]):
            piece = text[pos:m.start() if m else len(text)]
            if piece:
                orig = put.sub(lambda p: back[ord(p.group())], piece) if put else piece
                try:
                    toks += self.tokenize_piece(orig, orig == piece, most, hold)
                except ContextOverflow as e:
                    raise ContextOverflow(len(toks) + e.n_prompt, e.n_ctx, at_least=True) from None
            if m:
                toks.append(lt.controls[m.group()])
                pos = m.end()
        return toks

    def tokenize_piece(self, text, special, most, hold=None):
        """Engine.tokenize(text), or (text, special=False); with most (Engine.tokenize's) for a text long enough for the
        tokenizer's second pass only (a shorter one's ids fit the first pass's buffer: TOKENIZE_IDS, at most 4 UTF-8
        bytes a character, 16 ids spare: most refuses none of those, the caller counts them). The ids of a text of at
        most TOKENIZE_IDS ids are kept in the server's TokenMemo. hold (prompt_tokens'): called for the ids, by
        Engine.tokenize before a second pass"""
        memo = self.__dict__.get("token_memo") or self.__dict__.setdefault("token_memo", TokenMemo())
        ids = memo.get((text, special))
        if ids is None:
            long = {k: v for k, v in (("most", most), ("hold", hold)) if v is not None}
            if long and len(text) * 4 + 16 > TOKENIZE_IDS:
                ids = self.eng.tokenize(text, special, **long)
            else:
                ids = self.eng.tokenize(text) if special else self.eng.tokenize(text, special=False)
            if len(ids) > TOKENIZE_IDS:
                return ids
            memo.put((text, special), ids)
        if hold is not None:
            hold(len(ids))
        return ids

    def ck_positions(self, toks, start, gen=-1, first_turn=False, left=0):
        """checkpoints for a prefill of toks[start:] besides the generation prompt (gen, -1: none): each message start and
        every --ck-every tokens (absolute positions; the engine keeps the most useful ones in its pool); left (0: none),
        where the prompt leaves the cached one, since the next prompt with the same beginning often leaves it there too;
        and in a first turn with a long last message (CK_TAIL_MIN), where no message starts between a text and the
        question behind it, the points CK_TAILS tokens before the message's end, for another question behind that text.
        They take places in the pool, and the engine would pay for them with points near the end, where longer questions
        and changes of the text resume: the multiples are thinned here instead (spread), so that all of them fit"""
        cks = set()
        every = self.args.ck_every
        if every > 0:
            cks.update(range((start // every + 1) * every, len(toks) - 1, every))
        if first_turn and every > CK_TAILS[-1]:
            end = gen if gen >= 0 else len(toks) - 1
            new = toks[start + 1:end]
            starts = new.count(self.im_start)
            msg = end - 1 - new[::-1].index(self.im_start) if starts else start
            if end - msg > CK_TAIL_MIN:
                # (1: the generation prompt's; left's)
                taken = 1 + len(CK_TAILS) + (starts if self.args.ck_msgs else 0) + (left - start >= CK_LEFT_MIN)
                ks = spread((end - CK_TAILS[-1] - 1) // every, self.env_number("MK_CK_SLOTS", CK_SLOTS) - taken)
                if ks is not None:
                    cks = {k * every for k in ks if k * every > start} | {end - t for t in CK_TAILS}
        if left - start >= CK_LEFT_MIN:
            cks.add(left)
        if self.args.ck_msgs and self.im_start is not None:
            cks.update(k for k in range(start + 1, len(toks) - 1) if toks[k] == self.im_start)
        return sorted(cks)

    def system_end(self, toks):
        """where the prompt's system block ends, tools included (the start of the first message after it); 0: it has none,
        or one of under PIN_MIN tokens"""
        role = getattr(self, "sys_role", None)
        if self.im_start is None or not role or toks[:1 + len(role)] != [self.im_start] + role:
            return 0
        end = next((k for k in range(1 + len(role), len(toks) - 1) if toks[k] == self.im_start), 0)
        return end if end >= PIN_MIN else 0

    def ck_pins(self, toks, lcp, spans):
        """checkpoints the engine pins for this prompt (--ck-pin; Engine.ck_pin: never evicted from the pool, parked with
        the conversation): the end of its system block (the start of the first message after it), which every session
        of the same client shares, tools included; and, when the prompt leaves the cached conversation (lcp) or a parked
        one inside that block, the point where it does: a client whose system prompt ends with per-session text (a date,
        a directory, a session id) shares up to there with its other sessions. That one comes first (it serves every
        session of the client). A prompt without a system message, or a prefix under PIN_MIN tokens: none."""
        end = self.system_end(toks) if getattr(self.args, "ck_pin", 0) and getattr(self.eng, "ck_pins", False) else 0
        if not end:
            return []
        left = [lcp]
        if lcp < end:
            for e in (self.parked or {}).values():
                if not e.side:
                    r = self.resume_point(e.seq, e.committed, e.cks, e.img_spans, toks, spans)
                    left.append(r[0] if r[1] is None else r[1])
        cut = max((x for x in left if PIN_MIN <= x < end), default=0)
        return [cut, end] if cut else [end]

    @contextlib.contextmanager
    def prefill_status(self, n_new):
        """the console's status line during a prefill call: the engine's progress (mk_prefill_progress), its rate and the
        time left, every 0.25 s from a watcher thread (nothing for a prefill shorter than that, or off a terminal)"""
        if not CON.tty():
            yield
            return
        stop, t0, rid = threading.Event(), time.monotonic(), self.rid
        prog = getattr(self.eng, "prefill_progress", None)

        def show():
            while not stop.wait(0.25):
                p, el = prog() if prog else None, time.monotonic() - t0
                CON.status(self.prefill_text(n_new, p, el))
                CON.event("prefill", rid, new=n_new, pf_done=p[0] if p else 0, pf_total=p[1] if p else 0, pf_el=el)
        th = threading.Thread(target=show, name="mk-status", daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()
            th.join()

    @contextlib.contextmanager
    def encode_progress(self, todo, cached, total):
        """the todo image encodes before the prefill of toks[cached:total]: a request's on_progress.alive(cached,
        total) (a stream's opening and keep-alive), when it has one and todo > 0, is called as they start and from a
        watcher thread every 0.5 s while they run (the encoder's C call releases the GIL). The watcher is joined before
        the prefill (prompt_progress), so the two never write to the client at once."""
        cb = getattr(getattr(self, "on_progress", None), "alive", None)
        if cb is None or not todo:
            yield
            return
        stop = threading.Event()

        def watch():
            while not stop.wait(0.5):
                cb(cached, total)
        cb(cached, total)
        th = threading.Thread(target=watch, name="mk-encode-progress", daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()
            th.join()

    @contextlib.contextmanager
    def prompt_progress(self, cached, total):
        """a stream's progress (self.on_progress set: its opening, keep-alive, return_progress): on_progress(cached,
        processed, total) when the prefill starts, from a watcher thread every 0.5 s while it runs (the engine's
        mk_prefill_progress; ctypes releases the GIL) and when it is done, as llama-server's prompt_progress events.
        The watcher is joined before the request thread goes on, so the two never write to the client at once."""
        cb = getattr(self, "on_progress", None)
        if cb is None:
            yield
            return
        prog, stop, seen = getattr(self.eng, "prefill_progress", None), threading.Event(), [cached]

        def watch():
            while not stop.wait(0.5):
                p = prog() if prog else None
                if p and p[1] > 0 and cached + p[0] > seen[0]:
                    seen[0] = cached + p[0]
                    cb(cached, seen[0], total)
        cb(cached, cached, total)
        th = threading.Thread(target=watch, name="mk-progress", daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()
            th.join()
        cb(cached, total, total)

    def timings_now(self):
        """timings_per_token: the timings of the reply so far (llama-server's fields)"""
        prompt_n, prompt_ms, t1, n_gen = self.tick
        ms = max((time.time() - t1) * 1e3, 1e-6)
        return {"prompt_n": prompt_n, "prompt_ms": prompt_ms, "predicted_n": n_gen, "predicted_ms": ms,
                "predicted_per_second": n_gen * 1e3 / ms}

    def prefill_text(self, n_new, prog, el):
        """prog: the engine's (done, total) of the batched part, or None (a library without it: elapsed time only)"""
        if prog and prog[1] > 0:
            done, total = prog
            s = f"#{self.rid} prefill {done:,} / {total:,} tok ({100 * done // total}%)"
            if done:
                rate = done / max(el, 1e-9)
                s += f", {rate:,.0f} tok/s, ~{secs((total - done) / rate)} left"
            return f"{s} | {secs(el)}"
        return f"#{self.rid} prefill {n_new:,} tok | {secs(el)}"

    def decode_text(self, n_gen, phase, steps, stepped, el):
        s = f"#{self.rid} decoding {n_gen:,} tok, {n_gen / max(el, 1e-9):.1f} tok/s"
        if steps:
            s += f", {stepped / steps:.1f} tok/cycle"
        ph = ", ".join(f"{k} {v:,}" for k, v in phase.items() if v)
        return s + (f" | {ph}" if ph else "") + f" | {secs(el)}"

    def load_prompt(self, toks, images=(), gone=None, first_turn=False, max_tokens=-1, tools=True):
        """brings the engine to `toks` processed, reusing what it has; returns (first token, reused count).
        images: [(pos, Vision.Image)] of the prompt. gone (the client left: () -> bool) is watched during the prefill,
        which then stops at a chunk boundary with PrefillCancelled (Engine.cancel_when). first_turn: the prompt has no
        earlier assistant reply; max_tokens: the request's (-1: none, 0: a cache pre-warm); tools: the request has tools
        (not tool_choice "none"); all three for cache_switch's side request rule"""
        eng = self.eng
        self.cache_pre, self.cache_s, seq = "", 0.0, None
        if self.keep is not None:  # (--keep-conversations: first, so that what it loads is the live conversation below)
            self.keep_switch(toks, [(p, im.n, im.key) for p, im in images])
        if self.parked is not None:  # (the host cache: --side-max / --park-mib)
            seq = self.cache_switch(toks, [(p, im.n, im.key) for p, im in images], first_turn, max_tokens, tools)
        if seq is None:
            seq = eng.sequence()
        lcp = min(common_prefix(seq, toks), len(toks) - 1)  # at least one token is fed (it produces the next one)
        match, img_cut = lcp, None
        # rewind checkpoint at the last <|im_start|> (the generation prompt): a follow-up turn re-renders this turn
        # from there (thinking mode: <think>\n\n</think> instead of <think>\n), so it must not sit at the prompt's end
        gen = -1
        if self.im_start is not None:
            for k in range(len(toks) - 1, -1, -1):
                if toks[k] == self.im_start:
                    gen = k
                    break
        # images: their rows' placeholder ids are alike, so the processed sequence matches only up to the first image
        # that is not the same image at the same position in both
        spans = [(p, im.n, im.key) for p, im in images]
        for p, _, _ in set(spans) ^ set(self.img_spans):
            if p < lcp:
                lcp, img_cut = p, p
        left = lcp if lcp < self.live_gen else 0  # (from there on the cached reply, which a follow-up turn leaves)

        def feed(start):  # prefill toks[start:] with the images it overlaps (encoded now, each once: Vision's cache)
            fed = [(p, im) for p, im in images if p + im.n > start]
            if any(im.encode_s is None for _, im in fed):
                # the CPU encodes leave the GPU idle (up to seconds): keep its clocks up until the prefill's first launch
                eng.keep_warm()
            imgs, armed = [], time.monotonic()
            todo, k = len({id(im) for _, im in fed if im.encode_s is None}), 0
            with self.encode_progress(todo, start, len(toks)):
                for p, im in fed:  # (a video's frame pairs encode for seconds to minutes: a client that left stops them)
                    if imgs and im.encode_s is None:
                        if gone is not None and gone():
                            raise PrefillCancelled(f"the client left during the image encodes ({len(imgs)} of "
                                                   f"{len(fed)} done)")
                        if time.monotonic() - armed > 30:  # (keep-warm re-armed through long encodes)
                            eng.keep_warm()
                            armed = time.monotonic()
                    if im.encode_s is None:
                        k += 1
                        CON.status(f"#{self.rid} encoding image {k} / {todo} on the CPU ({im.nx}x{im.ny} tok)")
                        CON.event("encode", self.rid, note=f"encoding image {k} / {todo} on the CPU ({im.nx}x{im.ny} tok)")
                    imgs.append((p, im.nx, im.ny, im.rows()))
            # (a side request saves the generation prompt's checkpoint only: where its own conversation's follow-up resumes)
            cks = self.ck_positions(toks, start, gen, first_turn, left) if self.side is None else []
            pins = self.ck_pins(toks, lcp, spans) if self.side is None else []
            if pins:
                eng.ck_pin(pins)
            with eng.cancel_when(gone), self.prefill_status(len(toks) - start), self.prompt_progress(start, len(toks)):
                if imgs:
                    return eng.prefill(toks[start:], gen, cks, imgs), start
                return eng.prefill(toks[start:], gen, cks), start

        def resume(start):  # feed(start); a client that left: an MK_EXACT engine holds the prompt up to where it stopped
            try:
                return feed(start)
            except PrefillCancelled:
                if eng.exact:  # (with its images, without its generation prompt: the next request resumes there)
                    n = len(eng.sequence())
                    self.img_spans = [s for s in spans if s[0] < n]
                    self.live_gen, self.live_tools, self.live_low = -1, tools, self.next_low
                raise

        self.img_spans = []  # (until the prefill succeeds)
        had = f"the prompt matches {match:,} of the {len(seq):,} cached tok" + (
            f" (to the image at {img_cut:,}, which differs)" if img_cut is not None else "")
        # exact reuse (an MK_EXACT engine, --exact-reuse): never append to the sequence. Its last prompt row and the
        # reply were processed by the decode kernels, whose arithmetic differs from the batched prefill's; restoring
        # the last checkpoint at or before the divergence (all of them sit inside earlier batched prefills, on the
        # absolute 32-token scan grid) and prefilling from there computes what a prefill from 0 computes, bit for bit.
        if seq and lcp >= eng.committed() and not eng.exact:
            self.keep_turn(toks, match, eng.committed())
            eng.truncate(lcp)
            self.cache_note = f"{had}: continued from there"
            r = feed(lcp)
        else:
            # the last checkpoint at or before the divergence (one inside a kept image: the image is fed again)
            ck = max((p for p in eng.checkpoints() if 0 < p <= lcp), default=0)
            if ck and eng.rewind_to(ck):
                self.keep_turn(toks, match, ck)
                self.cache_note = f"{had}: resumed at the checkpoint at {ck:,}"
                r = resume(ck)
            else:
                self.keep_turn(toks, match, 0)
                eng.reset()
                self.cache_note = ("nothing cached" if not seq else f"CACHE MISS: {had}, no checkpoint before that"
                                   if match >= MISS_MIN else f"nothing reused: {had}")
                r = resume(0)
        self.img_spans = spans
        self.live_gen, self.live_tools, self.live_low = gen, tools, self.next_low
        if gen < 0 and self.side is None:
            self.live_end = len(toks) - 1
        self.side_ready = self.side is not None
        self.cache_note = self.cache_pre + self.cache_note
        return r
