"""The server's full-screen console with made-up requests: no model, no GPU. For a look at the screen and for work on
it (server/mk_screen.py); it reports through mk_log as the server does.

    python scripts/console_demo.py [--agents N] [--seconds S] [--speed X]

Ctrl+C ends it (the log lines are then written to the terminal, as the server does)."""
import argparse
import itertools
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import mk_screen  # noqa: E402
from mk_limits import TOPK_MAX  # noqa: E402
from mk_log import CON, log, rlog, secs  # noqa: E402

RIDS = itertools.count(1)
SPEED = 1.0
ENGINE = threading.Lock()  # (without --agents: one request at a time)
STATE = {"cached": 0, "busy": 0}


def nap(s):
    time.sleep(s / SPEED)


def request(route="chat", stream=True, model="qwen3.8-27b", tok=5000, cached=0, messages=2, tools=11, thinking=True,
            reply=(40, 10, 30), rate=190.0, pf_rate=1900.0, finish="tool_calls", fail=None, slot=None):
    """one request from its arrival to its end, at the rates given; reply: its (thinking, answer, tool call) tokens"""
    rid = next(RIDS)
    agents = slot is not None
    waits = not agents and ENGINE.locked()
    if waits:
        rlog(f"#{rid} {route}: waiting for #{STATE['busy']} (the engine runs one request at a time)")
    CON.event("arrive", rid, route=route, waiting=waits)
    t_req = time.time()
    with (ENGINE if not agents else threading.Lock()):
        STATE["busy"] = rid
        how = "done"
        try:
            CON.event("prepare", rid)
            nap(0.05)
            if fail == "refused":
                log(f"#{rid} 400: top_k must be an integer")
                how = "refused"
                return
            what = [f"{messages} messages"] + ([f"{tools} tools"] if tools else []) + \
                   ["thinking" if thinking else "no thinking", "max_tokens 32,768"]
            rlog(f"#{rid} {route}{' stream' if stream else ''} {model!r}: {tok:,} tok, {', '.join(what)} | temp 1 top_p 0.95 "
                 f"top_k 20 min_p 0")
            CON.event("request", rid, stream=stream, model=model, what=", ".join(what), tok=tok, queued=agents)
            new, t0 = tok - cached, time.time()
            if agents:
                nap(0.3)
            while True:
                el = time.time() - t0
                done = min(int(el * SPEED * pf_rate), new)
                CON.event("prefill", rid, new=new, pf_done=done, pf_total=new, pf_el=el, slot=slot)
                if done >= new:
                    break
                nap(0.25)
            pf_s = max(time.time() - t0, 1e-3)
            note = ("nothing cached" if not cached else
                    f"the prompt matches {cached + 89:,} of the {cached + 90:,} cached tok: resumed at the checkpoint at {cached:,}")
            rlog(f"#{rid} prompt: {cached:,} cached + {new:,} prefilled in {secs(pf_s)}"
                 + (f" = {new / pf_s:,.0f} tok/s" if new >= 128 else "") + f" | {note}")
            CON.event("prompt", rid, cached=cached, new=new, pf_s=pf_s, pf_rate=new / pf_s if new >= 128 else None, note=note,
                      slot=slot)
            if fail == "gone":
                nap(0.6)
                log(f"#{rid} the client disconnected after 31 generated tok (0.21 s): stopped")
                how = "gone"
                return
            n_total, t1 = sum(reply), time.time()
            n = steps = 0
            while n < n_total:
                nap(0.25)
                n = min(int((time.time() - t1) * SPEED * rate) + 1, n_total)
                steps = max(int(n / 5.2), 1)
                ph = {"thinking": min(n, reply[0]), "answer": min(max(n - reply[0], 0), reply[1]),
                      "tool call": max(n - reply[0] - reply[1], 0)}
                CON.event("decode", rid, n_gen=n, phase=ph, steps=steps, stepped=n, el=time.time() - t1)
            el = max(time.time() - t1, 1e-3)
            drafted = steps * 7
            accepted = min(max(n_total - steps, 0), drafted)
            ph = dict(zip(("thinking", "answer", "tool call"), reply))
            rlog(f"#{rid} reply: {n_total:,} tok in {secs(el)} = {n_total / el:.1f} tok/s | {n_total / steps:.2f} tok/cycle, "
                 f"{100 * accepted / drafted:.0f}% of {drafted:,} drafts accepted | "
                 + ", ".join(f"{k} {v:,}" for k, v in ph.items() if v) + f" | finish {finish} | request {secs(time.time() - t_req)}")
            CON.event("reply", rid, n_gen=n_total, phase=ph, steps=steps, stepped=n_total, el=el, drafted=drafted,
                      accepted=accepted, finish=finish)
            STATE["cached"] = tok + n_total
        finally:
            CON.event("end", rid, how=how)


def main():
    global SPEED
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agents", type=int, default=0, help="the screen of --agents N: N requests at once")
    ap.add_argument("--seconds", type=float, default=0, help="end after this long (default: at Ctrl+C)")
    ap.add_argument("--speed", type=float, default=1.0, help="time runs this much faster")
    ap.add_argument("--die", type=float, default=0, help="after this long, end as the engine does on a stuck GPU: a line "
                                                       "on stderr and _exit, the screen not closed")
    args = ap.parse_args()
    SPEED = args.speed
    ctx = 41000 if args.agents else 232000
    screen = mk_screen.open_screen({"model": "Qwen3.8-27B-UD-Q4_K_XL31.gguf", "url": "http://127.0.0.1:8089", "ctx": ctx,
                                    "slots": args.agents})
    if screen is None:
        sys.exit("the full-screen console needs a terminal (stderr is not one, or it has no VT sequences)")
    with CON.lock:  # (as the server does: a line being written goes to one or the other whole)
        CON.view = screen
    t_end = time.time() + args.seconds if args.seconds else float("inf")
    if args.die:
        def die():
            os.write(2, b"[mk] FATAL: the GPU did not answer for 120 s (watchdog): exiting\n")
            os._exit(3)
        threading.Timer(args.die, die).start()
    rnd = random.Random(7)
    try:
        log("listening on http://127.0.0.1:8089 (503 until the model is loaded)")
        nap(1.5)
        os.write(2, b"[mk] KV cache: 232,000 positions, MK_KV K 5r V 5 + q8_0 window\n")  # (as the engine's library does)
        nap(1.5)
        os.write(2, b"[mk] loaded in 5.3 s: weights 16.8 GB on the GPU, 82 SMs\n")
        log("host cache: side requests up to 8,192 tok, parked conversations up to 8,192 MiB")
        store = {"parked": 0, "store_used": 0, "store_mib": 0 if args.agents else 8192}
        log(f"ready in 16.1 s: Qwen3.8-27B-UD-Q4_K_XL31.gguf, ctx {ctx:,}, 7 drafts, exact reuse")
        CON.event("ready", model="Qwen3.8-27B-UD-Q4_K_XL31.gguf", ctx=ctx, slots=args.agents, drafts=7, exact=True,
                  images=not args.agents, video=not args.agents, gauges=lambda: store)
        nap(2)
        if args.agents:
            k = 0
            while time.time() < t_end:
                ths = [threading.Thread(target=request, daemon=True, kwargs=dict(
                    tok=rnd.randrange(3000, 30000), cached=rnd.choice((0, 2500)), reply=(rnd.randrange(50, 900), rnd.randrange(20, 300), 0),
                    rate=rnd.uniform(110, 170), pf_rate=1500, finish="stop", slot=s)) for s in range(args.agents)]
                for th in ths:
                    th.start()
                    nap(0.7)
                for th in ths:
                    th.join()
                k += 1
                nap(1.5)
            return
        request(tok=5427, reply=(37, 1, 30), rate=188)
        side = threading.Thread(target=request, daemon=True, kwargs=dict(
            model="qwen3.8-27b-title", tok=629, messages=2, tools=0, thinking=False, reply=(0, 6, 0), rate=77, finish="stop"))
        side.start()
        nap(0.1)
        request(tok=5568, cached=5408, messages=4, reply=(18, 1, 33), rate=278)
        side.join()
        store.update(parked=1, store_used=310 << 20)
        request(tok=5656, cached=5536, messages=6, reply=(15, 1, 36), rate=243)
        request(fail="refused")
        log(f"warning: top_k 400 -> {TOPK_MAX} (the megakernel samples from at most {TOPK_MAX} candidates)")
        request(tok=22258, cached=5633, messages=8, reply=(420, 610, 0), rate=171, finish="stop")
        request(tok=23420, cached=22258, messages=10, fail="gone")
        tok = 23420
        while time.time() < t_end:
            nap(rnd.uniform(1, 4))
            grow = rnd.randrange(200, 6000)
            reply = (rnd.randrange(0, 600), rnd.randrange(1, 400), rnd.choice((0, 0, 35)))
            if tok + grow + sum(reply) > 0.9 * ctx:  # (the context is nearly full: a new conversation, nothing of it cached)
                tok, grow = 0, rnd.randrange(4000, 9000)
            request(tok=tok + grow, cached=tok, messages=rnd.randrange(10, 40), reply=reply, rate=rnd.uniform(120, 260),
                    finish="tool_calls" if reply[2] else rnd.choice(("stop", "stop", "length")))
            tok += grow + sum(reply)
    except KeyboardInterrupt:
        pass
    finally:
        with CON.lock:
            CON.view = None
        screen.close()


if __name__ == "__main__":
    main()
