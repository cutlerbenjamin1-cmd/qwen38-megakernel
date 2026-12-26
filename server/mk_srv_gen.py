"""Server's replies: sampling parameters and the generation loop."""
import codecs
import random
import time

import mk_limits
from mk_chat import OutputParser, StopMatcher, check_params, own_tags, stop_strings
from mk_errors import BadRequest, ClientGone, ContextOverflow, PrefillCancelled
from mk_limits import FLT_MAX, TOPK_MAX
from mk_log import CON, log, one_line, plural, rlog, secs, vlog
from mk_media import VideoBytes
from mk_speed import VRAM_LOW, VRAM_OK, CycleClock, shares_vram
from mk_think import THINK_CLOSE, ThinkCap, cap_for

# prompt tokens below which the prompt line shows no rate: a few launches' latency (and with --agents the other slots'
# cycles in between), not a throughput, which would read as a slow prefill
RATE_MIN = 128
# vLLM's request fields for constrained output, in the names its versions have had
GUIDED_FIELDS = ("guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs")


class GenerateMixin:
    def sampling(self, body):
        """sets the request's sampling on the engine (sampling_params); returns it as text for the console"""
        temp, top_p, top_k, min_p, seed, pen, desc = self.sampling_params(body)
        self.eng.set_penalty(*pen)
        self.eng.set_sampling(temp, top_p, top_k, min_p, seed)
        return desc

    def sampling_params(self, body):
        """the request's sampling: (temp, top_p, top_k, min_p, seed, (presence, frequency penalty), text for the
        console), greedy (temperature <= 0) as the engine takes it.
        top_k: absent -> DEF_TOP_K; <= 0 ("off" for llama.cpp / OpenAI-style clients) -> TOPK_MAX, the engine's
        maximum; above TOPK_MAX -> TOPK_MAX with a one-time warning"""
        try:
            temp = float(body["temperature"] if body.get("temperature") is not None else mk_limits.DEF_TEMP)
            top_p = float(body["top_p"] if body.get("top_p") is not None else mk_limits.DEF_TOP_P)
            top_k = int(body["top_k"]) if body.get("top_k") is not None else mk_limits.DEF_TOP_K
            min_p = float(body["min_p"] if body.get("min_p") is not None else mk_limits.DEF_MIN_P)
            seed = body.get("seed")
            # (a seed is the engine's 64 bits, as ctypes passes it: the console line shows that value)
            seed = random.getrandbits(63) if seed is None or int(seed) < 0 else int(seed) % 2 ** 64
        except (TypeError, ValueError, OverflowError):
            raise BadRequest("temperature, top_p, top_k, min_p and seed must be numbers")
        if not all(abs(v) <= FLT_MAX for v in (temp, top_p, min_p)):  # (NaN would run as greedy, inf at its own meaning)
            raise BadRequest("temperature, top_p and min_p must be finite numbers")
        if top_k <= 0:
            top_k = TOPK_MAX
        elif top_k > TOPK_MAX:
            self.warn_once("top_k", f"top_k {top_k} -> {TOPK_MAX} (the megakernel samples from at most {TOPK_MAX} candidates)")
            top_k = TOPK_MAX
        # presence / frequency penalty, vLLM's semantics: tokens generated in this response so far (not the prompt)
        pen = []
        for k in ("presence_penalty", "frequency_penalty"):
            try:
                v = float(body.get(k) or 0)
            except (TypeError, ValueError, OverflowError):
                raise BadRequest(f"{k} must be a number")
            if not -2.0 <= v <= 2.0:
                raise BadRequest(f"{k} must be in [-2, 2]")
            pen.append(v)
        try:
            rep = float(body.get("repetition_penalty") or body.get("repeat_penalty") or 1.0)
        except (TypeError, ValueError, OverflowError):
            raise BadRequest("repetition_penalty must be a number")
        if rep != 1.0:
            self.warn_once("rep", "repetition_penalty is not supported by the megakernel and is ignored")
        for k in GUIDED_FIELDS:
            if body.get(k):
                self.warn_once(k, f"{k} (vLLM's constrained output) is not supported by the megakernel and is ignored: the "
                                  "reply is free text")
        if temp <= 0:
            temp, top_p, top_k, min_p = 0.0, 1.0, TOPK_MAX, 0.0
            desc = "greedy"
        else:
            desc = f"temp {temp:g} top_p {top_p:g} top_k {top_k} min_p {min_p:g}"
            if body.get("seed") is not None and int(body["seed"]) >= 0:
                desc += f" seed {seed}"
        if any(pen):
            desc += f" presence {pen[0]:g} frequency {pen[1]:g}"
        return temp, top_p, top_k, min_p, seed, tuple(pen), desc

    def start_reply(self, toks, max_new, images, gone, first_turn, asked, tools):
        """processes the prompt (load_prompt): (the reply's first token, the prompt tokens reused, the engine cycle: a
        function returning the next tokens, given how many the reply can still take: own_step). SlotServer: in a slot, by
        the slot scheduler's thread"""
        tok, reused = self.load_prompt(toks, images, gone, first_turn, asked, tools)
        return tok, reused, self.own_step if self.side is None else self.side_step

    def own_step(self, left=0):
        """the next engine cycle's tokens. left: how many tokens can still come before the reply ends or its thinking may be
        cut; with step ahead the cycle after this one runs meanwhile, unless this one uses them up"""
        return self.eng.step_ahead(left) if self.ahead else self.eng.step()

    def eng_stats(self):
        """the engine's (decode cycles, drafted, accepted) counters, or None. They move in its decode cycles only and
        restart at a reset (a full re-prefill in load_prompt): read after the prompt, the difference is the reply's"""
        return self.eng.stats() if getattr(self.eng, "stats", None) is not None else None

    def stats_base(self):
        """eng_stats as the reply's decode starts (SlotServer: zeros, its job counts from its own first cycle)"""
        return self.eng_stats()

    def think_for(self, thinking, limit, by_ctx, budget):
        """the running reply's ThinkCap (--think-cap), or None: it does not think, its limit comes first, or the cap is
        off. limit: its most tokens, by_ctx: the context's, not the request's own; budget: the request's thinking budget"""
        cap, why = cap_for(self.think_cap, limit, not by_ctx, budget)
        if budget is not None and self.think_cap is None:
            self.warn_once("thinking-budget", "a request's thinking budget (Anthropic thinking.budget_tokens) is not enforced "
                                              "with the thinking cap off: the reasoning ends when the model ends it, within "
                                              "max_tokens")
        if not thinking or cap is None or cap >= limit:
            return None
        if self.think_close is None:
            ids = self.eng.tokenize(THINK_CLOSE)
            self.think_close = ids[0] if len(ids) == 1 else -1
        return ThinkCap(self.eng, cap, why, limit, self.think_close, self.control_ids)

    def end_thinking(self, out, at):
        """the reply's next tokens `out`, the first of them at position `at` of the engine's sequence: where the thinking
        cap cuts inside them, those before the cut, the ones fed to end the thinking and the one the model goes on with
        (SlotScheduler._end_thinking: a slot's)"""
        cut = self.think.look(out)
        if cut is None:
            return out
        keep, ids = cut
        if self.side is not None:
            self.side_ahead(len(ids))
            self.side_n += keep - len(out) + len(ids) + 1
        return out[:keep] + ids + [self.eng.feed(at + keep, ids)]

    def status(self, text):
        """the console's status line for the running request (SlotServer: none, its requests run at once)"""
        CON.status(text)

    def request_done(self):
        """after each generation request, however it ended (the handler): the status line goes, the cycle that ran ahead of
        the reply's end finishes, the keep-warm window restarts"""
        CON.status("")
        if self.ahead:
            try:
                self.eng.step_finish()
            except RuntimeError as e:  # (this reply is out; the next request would fail for it)
                log(f"#{self.rid} the engine cycle past the reply's end failed: {e}: the next request prefills its prompt in full")
        self.watch_speed()
        self.watch_vram()
        self.eng.keep_warm()  # (MK_KEEP_WARM_S: the window restarts after every request)
        if self.keep is not None:
            self.keep.poke()

    def watch_speed(self):
        """after a reply: the console's warning when it and the long one before it decoded slower than this card should"""
        timed, self.timed = self.timed, None
        ms = timed[0].ms() if timed is not None else None
        if ms is None:
            return
        ctx, drafts = timed[1:]
        want = self.speed.expected(ctx, drafts)
        vlog(f"#{self.rid} {ms:.2f} ms per cycle at {ctx:,.0f} tok of context, {drafts:.2f} drafts: {want:.2f} expected")
        if self.speed.judge(ms, ctx, drafts):
            free = getattr(self.eng, "vram_free", lambda: None)()
            left = f", {free:,} MiB of VRAM are free" if free is not None else ""
            log(f"warning: #{self.rid} and the long reply before it decoded slowly: {ms:.1f} ms per engine cycle, {want:.1f} "
                f"expected here ({100 * ms / want - 100:+.0f}%{left}). Another program uses the GPU, the card runs at a lower "
                f"power limit or clock{', or its memory ran full and Windows moved part of the model to system RAM' if shares_vram() else ''}: "
                f"close what else uses the card, and restart the server if it stays slow")

    def watch_vram(self, free=None):
        """the console's warning when little memory of the GPU is free (now, or free MiB), where another program can push the
        engine's out: once, until there is room again"""
        free = getattr(self.eng, "vram_free", lambda: None)() if free is None else free
        self.vram_free = free
        if free is None or not shares_vram():
            return
        if free < VRAM_LOW and not self.vram_told:
            self.vram_told = True
            log(f"warning: only {free:,} MiB of VRAM are free. When another program takes more, Windows moves part of the engine's "
                f"memory to system RAM, and replies get many times slower without an error: close programs that use the card "
                f"(browsers, launchers, games), or start the server with a smaller context")
        elif free >= VRAM_OK:
            self.vram_told = False

    def generate(self, body, emit, gone=lambda: False):
        """runs one chat completion; emit(kind, payload) is called with ('reasoning'|'content', text) deltas, and in a
        stream (body["stream"]) with ('tool_call', delta.tool_calls[] entry) as the tool calls are generated.
        Returns (finish_reason, tool_calls, usage, timings). emit returning False, or gone() returning True (the client
        closed its connection; asked before the prefill, during it by a watcher thread (the prefill stops at its next
        chunk) and before each engine cycle) stops it with ClientGone."""
        check_params(body)
        self.answer_tokens = 0
        self.status(f"#{self.rid} preparing the prompt (template, tokens, media)")
        CON.event("prepare", self.rid)
        text, thinking, media = self.render(body)
        try:
            toks, images = self.tokenize_prompt(text, media, gone)
        except ClientGone:  # (Vision.image before a decode, Vision.video between its frame pairs)
            log(f"#{self.rid} the client disconnected while its images / video decoded")
            raise
        replied = False
        try:
            out = self._generate(body, emit, gone, thinking, toks, images, media)
            replied = True
            return out
        finally:
            if images:  # (the request's images stay pinned until here)
                self.vision.release([im for _, im in images])
            self.side_finish()  # (a side request: the cached sequence comes back, also after an error or a disconnect)
            self.debris_finish(replied)
            if self.job is not None:  # (--agents: its slot leaves the next cycle, if the reply did not end there)
                self.job.close()
                self.job = None

    def _generate(self, body, emit, gone, thinking, toks, images, media=()):
        max_new = next((body[k] for k in ("max_tokens", "max_completion_tokens", "n_predict") if body.get(k) is not None), -1)
        try:
            max_new = int(max_new)
        except (TypeError, ValueError, OverflowError):
            raise BadRequest("max_tokens must be an integer")
        if max_new == 0:  # (OpenAI's minimum is 1; Anthropic's 0, a cache pre-warm, comes as 1: anthropic_to_chat)
            raise BadRequest("max_tokens must be at least 1 (-1: up to the context)")
        asked = max_new
        limit = self.args.ctx - len(toks) - ContextOverflow.RESERVE
        if limit <= 0:
            raise ContextOverflow(len(toks), self.args.ctx)
        max_new = limit if max_new <= 0 else min(max_new, limit)
        by_ctx = not 0 < asked <= limit  # (the context, not max_tokens, is the reply's limit)
        # tool_choice "none": the tools stay in the prompt, calls are not parsed (returned as text), as llama-server does
        tools = (body.get("tools") or []) if body.get("tool_choice") != "none" else []
        route, model, t_req = self.req
        stopper = StopMatcher(stop_strings(body.get("stop")), "</think>" if thinking and route == "messages" else None)
        self.stop_word, self.context_full = None, False
        samp = self.sampling(body)
        rid = self.rid
        n_vid = sum(1 for d in media if isinstance(d, VideoBytes))
        what = [f"{len(toks):,} tok", plural(len(body.get("messages") or []), "message")]
        if tools:
            what.append(plural(len(tools), "tool"))
        if len(media) > n_vid:
            what.append(plural(len(media) - n_vid, "image"))
        if n_vid:
            what.append(plural(n_vid, "video"))
        how = ["thinking" if thinking else "no thinking"] + ([f"max_tokens {asked:,}"] if asked > 0 else [])
        rlog(f"#{rid} {route}{' stream' if body.get('stream') else ''}"
             f"{f' {str(model)[:48]!r}' if isinstance(model, str) and model else ''}: "
             f"{', '.join(what)} | {', '.join(how)} | {samp}")
        CON.event("request", rid, stream=bool(body.get("stream")), model=str(model)[:48] if isinstance(model, str) else "",
                  what=", ".join(what[1:] + how), tok=len(toks), queued=self.sched is not None)
        if gone():  # (it left while the request waited for the engine)
            log(f"#{rid} the client disconnected before its prompt was processed")
            raise ClientGone()
        self.status(f"#{rid} prefill")
        t0 = time.time()
        todo = {id(im): im for _, im in images if im.encode_s is None}  # (an image the request has twice encodes once)
        first_turn = not any(isinstance(m, dict) and m.get("role") == "assistant" for m in body.get("messages") or [])
        anth = route == "messages"
        think = self.think = self.think_for(thinking, max_new, by_ctx, body.get("thinking_budget") if anth else None)
        own_think = think if self.sched is None else None  # (--agents: the slot scheduler cuts)
        try:
            most = 0 if anth and body.get("prewarm") else asked  # (0: a cache pre-warm, for cache_switch)
            tok, reused, step = self.start_reply(toks, max_new, images, gone, first_turn, most, bool(tools))
        except PrefillCancelled as e:  # (e says what the engine kept of it)
            log(f"#{rid} the client disconnected during the prefill of {len(toks):,} tok: stopped after "
                f"{secs(time.time() - t0)} ({e})")
            raise ClientGone()
        t1 = time.time()
        t0 += self.queued_s  # (--agents: the wait for a free slot is not prompt time)
        st0 = self.stats_base()

        def spent():
            st1 = self.eng_stats() if st0 is not None else None
            d = tuple(b - a for a, b in zip(st0, st1)) if st0 and st1 else (0, 0, 0)
            self.count(decode_cycles=d[0], draft_tokens=d[1], draft_tokens_accepted=d[2])
            return d
        self.last_prompt = (len(toks), reused)  # (an Anthropic stream's message_start reports it)
        enc = [im.encode_s for im in todo.values() if im.encode_s is not None]
        n_new, enc_s = len(toks) - reused, sum(enc)
        pf_s = max(t1 - t0 - enc_s - self.cache_s, 1e-9)  # (image encodes, parks and restores: on the line, not prefill)
        line = (f"#{rid} prompt: {reused:,} cached + {n_new:,} prefilled in {secs(pf_s)}"
                + (f" = {n_new / pf_s:,.0f} tok/s" if n_new >= RATE_MIN else "") + f" | {self.cache_note}")
        if images:
            grids = sorted({f"{im.nx}x{im.ny}" for _, im in images})
            line += (f" | images: {len(images)} ({', '.join(grids[:3])}{', ...' if len(grids) > 3 else ''} tok grids), "
                     f"{len(enc)} encoded on the CPU in {secs(enc_s)}")
        self.status(f"#{rid} decoding")
        (log if "CACHE MISS" in self.cache_note else rlog)(line)  # (a miss is not routine)
        CON.event("prompt", rid, cached=reused, new=n_new, pf_s=pf_s, pf_rate=n_new / pf_s if n_new >= RATE_MIN else None,
                  note=self.cache_note, slot=self.job.slot if self.job is not None else None)
        # a stream gets the tool calls as they are generated (ToolCallParser's events). reasoning_format (OpenAI route; an
        # Anthropic reply has its thinking blocks): none -> the thinking stays in the content, deepseek-legacy -> both
        # (a stream: in the content only, as llama-server)
        fmt = "auto" if route == "messages" else body.get("reasoning_format") or getattr(self.args, "reasoning_format", "auto")
        inline = {"none": "only", "deepseek-legacy": "only" if body.get("stream") else "both"}.get(fmt)
        parser = OutputParser(thinking, tools, bool(body.get("stream")), body.get("parallel_tool_calls") is False, inline)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        n_gen, finish, pending, aborted, dropped = 0, "length", [tok], False, 0
        if own_think is not None:
            pending = self.end_thinking(pending, len(toks))
        # t_max_predict_ms (llama-server's): past it, the reply ends at the next token with a newline (finish "length")
        t_max, timed_out = float(body.get("t_max_predict_ms") or 0) / 1e3, False
        self.tick = (n_new, (t1 - t0) * 1e3, t1, 0)  # (timings_now)
        phase = {"thinking": 0, "answer": 0, "tool call": 0}  # generated tokens by the part of the reply they are in
        steps = stepped = 0  # engine cycles, the tokens they produced
        live, shown = CON.tty(), time.monotonic()
        # control tokens the model generates that do not end the reply (<|im_start|>, <|vision_pad|>, ...): their text
        # stays out of the reply, as llama-server's without --special, and stop strings still match it
        ctl, hidden = self.control_ids, []
        # a stream's keep-alive, for the time the parser holds text back (a call to a function that was not offered, a typed
        # value, up to its end). It writes from this thread, as emit does: between two events, never at once with one
        alive = getattr(self.on_progress, "alive", None)
        cut_told = False
        # (a side request's cycles copy the kept sequence's rows; without keep-warm the card's clocks still come up)
        clock = CycleClock(0 if self.warm_s else 100) if self.speed is not None and self.side is None else None
        while n_gen < max_new and not aborted:
            if think is not None and not cut_told and think.cut and n_gen + len(pending) > think.cut[0]:
                cut_told = True
                if own_think is None:  # (the slot's cycle came with the tokens fed and the one after them)
                    stepped -= think.cut[1] + 1
                self.count(thinking_cut=1)
                log(f"#{rid} its thinking was cut after {think.cut[0]:,} tok ({think.why}): it goes on with its answer")
            if not pending:
                if think is not None and parser.mode != "reasoning":
                    think.open = False
                if alive is not None:  # (a write that fails here: gone() is True)
                    alive(reused, len(toks))
                if gone():  # once per engine cycle: a closed connection stops the GPU work here
                    aborted = True
                    break
                left = max_new - n_gen
                if own_think is not None and own_think.open:
                    left = min(left, own_think.left())
                t_step = time.perf_counter() if clock is not None else 0.0
                pending = step(left)
                if clock is not None:
                    clock.add(t_step, time.perf_counter())
                if not pending:  # (--agents: the client left during the cycle (None), or the slot's context is full)
                    aborted = pending is None
                    break
                steps += 1
                stepped += len(pending)
                if own_think is not None:
                    pending = self.end_thinking(pending, len(toks) + n_gen)
                if live and time.monotonic() - shown >= 0.25:
                    shown = time.monotonic()
                    self.status(self.decode_text(n_gen, phase, steps, stepped, time.time() - t1))
                    CON.event("decode", rid, n_gen=n_gen, phase=dict(phase), steps=steps, stepped=stepped, el=time.time() - t1)
            t = pending.pop(0)
            n_gen += 1
            if self.eng.is_eog(t):
                finish = "stop"
                break
            mode0 = parser.mode
            self.tick = self.tick[:3] + (n_gen,)
            control = t in ctl
            if control:  # (decoded apart from the decoder, which may hold a character's first bytes)
                hidden.append(t)
                piece = self.eng.piece(t).decode(errors="replace")
            else:
                piece = dec.decode(self.eng.piece(t))
            for kind, delta in parser.feed(stopper.feed(piece, hidden=control)):
                if emit(kind, delta) is False:
                    aborted = True
                    break
            phase["thinking" if mode0 == "reasoning" else "tool call" if parser.mode in ("head", "tools") else "answer"] += 1
            if stopper.word is not None:
                # a stop string: the reply ends at it, and the tokens after this one (the rest of the cycle's accepted
                # drafts) are dropped. The engine's sequence keeps them, as after max_tokens: the next request finds
                # the divergence (load_prompt) and continues from the reply that was sent.
                finish, dropped = "stop", len(pending)
                break
            if t_max > 0 and "\n" in piece and time.time() - t1 > t_max:  # (the rest of the cycle: as after a stop)
                finish, dropped, timed_out = "length", len(pending), True
                break
        if aborted:  # (the engine's state is that of a reply cut by max_tokens: the next request reuses it as usual)
            spent()
            log(f"#{rid} the client disconnected after {n_gen:,} generated tok ({secs(time.time() - t1)}): stopped")
            raise ClientGone()
        # (bytes the decoder still holds start a character the reply was cut inside: dropped, not sent as U+FFFD)
        ended = finish == "stop" and stopper.word is None  # (by the model)
        for kind, delta in parser.feed(stopper.feed("", final=True), final=True, ended=ended):
            emit(kind, delta)
        self.stop_word = stopper.word
        # a reply cut by the context: at the context's limit when it is below max_tokens, or at an engine cycle with no
        # room left (the loop's other exit before max_new); "length", Anthropic's model_context_window_exceeded
        full = finish == "length" and not timed_out and (by_ctx or n_gen < max_new)
        self.reasoning_tokens, self.answer_tokens = phase["thinking"], phase["answer"]
        calls = parser.calls
        if body.get("parallel_tool_calls") is False:
            calls = calls[:1]  # (the first call only)
            if len(parser.calls) > 1:  # (never silent, as the dropped text below)
                log(f"#{rid} dropped {plural(len(parser.calls) - 1, 'complete tool call')} after the first "
                    "(parallel_tool_calls false)")
        if parser.late:
            n, k = parser.late, parser.late_before
            names = ", ".join(one_line(c["function"]["name"], 80) for c in parser.calls[:8]) + (", ..." if n > 8 else "")
            log(f"#{rid} the model ended its reply inside its thinking, right after "
                + (f"a complete call to {names}: " if n == 1 else f"{n} complete calls ({names}): ")
                + ("returned as tool calls" if len(calls) > 1 else "returned as a tool call" if n == 1 else
                   "the first returned as a tool call")
                + (f"; not returned, so not run: {plural(k, 'complete call')} right before" if k else ""))
        # (the arguments go out as parsed; the console names them, without their text)
        for keys, what, why in ((own_tags, "tool-call tags inside", "a text that quotes one"),
                                (parser.extra, "dropped a doubled </parameter> after", "a value that ends in the tag")):
            odd = [f"{one_line(c['function']['name'], 80)}.{one_line(k, 80)}" for c in calls for k in keys(c)]
            if odd:
                log(f"#{rid} {what} {plural(len(odd), 'returned argument')} ({', '.join(odd[:4])}"
                    f"{', ...' if len(odd) > 4 else ''}): a call the model wrote wrong, or {why}")
        rest = parser.unparsed()
        if hidden:  # (shown here, kept out of the reply)
            names = sorted({self.eng.piece(t).decode(errors="replace") for t in hidden})
            log(f"#{rid} left {plural(len(hidden), 'control token')} the model generated out of the reply's text: "
                f"{', '.join(names[:8])}{', ...' if len(names) > 8 else ''}")
        lost = parser.stray()
        if lost:  # (Qwen's template tells the model not to write after a call: rare, but never silent)
            log(f"#{rid} dropped {sum(map(len, lost)):,} chars of text the model wrote between or after its tool calls "
                f"(a reply carries the calls only)")
        shown = parser.unparsed(streamed=True) if body.get("stream") else rest
        if shown:
            emit("content", shown)
        # a call cut by max_tokens is text (a stream's client has it as a call it started, arguments incomplete), and the
        # reply ends with "length" (complete calls before it are still sent); so does one with complete calls and a call
        # that was started and never completed, however it ended: a client that runs the complete ones sees the cut
        broke = False
        if calls and not (rest and finish == "length"):
            broke = parser.broken > 0
            finish = "length" if broke else "tool_calls"
        self.context_full = full and finish == "length"
        t2 = time.time()
        dt = max(t2 - t1, 1e-9)
        # (one token is the prefill's: no decode rate)
        parts = [f"{n_gen:,} tok in {secs(dt)}" + (f" = {n_gen / dt:.1f} tok/s" if n_gen > 1 else "")]
        cycles, drafted, accepted = spent()
        if clock is not None and cycles:  # (judged in request_done, the reply out)
            self.timed = clock, len(toks) + n_gen / 2, drafted / cycles
        if steps:  # (MTP: each engine cycle verifies the drafts and keeps the accepted ones plus one token)
            spec = f"{stepped / steps:.2f} tok/cycle"
            if drafted > 0:
                spec += f", {100 * accepted / drafted:.0f}% of {drafted:,} drafts accepted"
            parts.append(spec)
        ph = ", ".join(f"{k} {v:,}" for k, v in phase.items() if v)
        if ph:
            parts.append(ph)
        parts.append(f"finish {finish}" + (f" ({plural(len(calls), 'call')})" if calls else "")
                     + (" (the context is full)" if self.context_full else "")
                     + (f" ({plural(parser.broken, 'started call')} not completed)" if broke else "")
                     + (f" (stop string; {dropped} tok of the cycle dropped)" if stopper.word is not None else "")
                     + (f" (t_max_predict_ms; {dropped} tok of the cycle dropped)" if timed_out else ""))
        if t_req:
            parts.append(f"request {secs(t2 - t_req)}")
        if cut_told:
            parts.append(f"thinking cut at {think.cut[0]:,}")
        rlog(f"#{rid} reply: " + " | ".join(parts))
        CON.event("reply", rid, n_gen=n_gen, phase=dict(phase), steps=steps, stepped=stepped, el=dt, drafted=drafted,
                  accepted=accepted, finish=finish)
        self.count(prompt_tokens=len(toks) - reused, prompt_tokens_reused=reused, prompt_seconds=t1 - t0,
                   tokens_predicted=n_gen, predicted_seconds=t2 - t1)
        usage = {"prompt_tokens": len(toks), "completion_tokens": n_gen, "total_tokens": len(toks) + n_gen,
                 "prompt_tokens_details": {"cached_tokens": reused},
                 "completion_tokens_details": {"reasoning_tokens": phase["thinking"]}}
        timings = {"prompt_n": len(toks) - reused, "prompt_ms": (t1 - t0) * 1e3, "predicted_n": n_gen,
                   "predicted_ms": (t2 - t1) * 1e3, "predicted_per_second": n_gen / max(t2 - t1, 1e-9)}
        if drafted > 0:  # (llama-server's fields, absent without drafts as there)
            timings.update(draft_n=drafted, draft_n_accepted=accepted)
        return finish, calls, usage, timings
