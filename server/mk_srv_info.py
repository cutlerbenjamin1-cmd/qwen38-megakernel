"""Server's status views: counters, /props, /v1/models, /slots, /metrics."""
import os
import re
import threading
import time

import mk_limits
from mk_chat import MEDIA_MARKER
from mk_limits import MAX_STOP, WARN_KEYS, WARN_KEY_LEN, WARN_TEXT_LEN
from mk_log import log, one_line

# the MK_* variables /props shows (engine.env): the ones the server, the engine and the launchers read (tests/
# test_mk_server.py checks the list against the sources). Any other MK_* name is not shown (another program's token in
# the same shell is not this server's to publish); paths as file names (they hold the user's name and folders)
ENV_SHOWN = frozenset("""
MK_AB_F32 MK_AGENTS MK_ALLOW_HOSTS MK_API_KEY MK_ATTN MK_ATTN_PV16 MK_ATTN_S8 MK_ATTN_SPLIT MK_ATT_I8
MK_CHAT_TEMPLATE_FILE MK_CHAT_TEMPLATE_KWARGS MK_CK_DEVICE MK_CK_EVERY MK_CK_SLOTS MK_CONSOLE_LOG MK_CONTENT_SPECIALS
MK_COPY_ORACLE
MK_CORS_ORIGINS MK_CUDAMALLOC MK_DATTN MK_DRAFT MK_DRAFT_Q4 MK_DRAFT_SK MK_EMBD_DEVICE MK_EXACT MK_EXACT_REUSE MK_EXACT_SEG
MK_EXACT_SPLIT MK_FAULT MK_FFMPEG MK_GSB MK_GSB_REPS MK_HEAD_SK MK_HOST MK_IMAGE_ALPHA MK_IMAGE_CACHE_MB MK_IMAGE_MAX_PIXELS
MK_IMAGE_MAX_TOKENS MK_IMAGE_WEBP MK_IQ4NL_Q8 MK_K1
MK_K2 MK_K6 MK_K8 MK_K8_NT MK_KEEP_CONVERSATIONS MK_KEEP_IDLE_S MK_KEEP_MIB
MK_KEEP_WARM_LOAD MK_KEEP_WARM_S MK_KV MK_KV_EMU_SPEC MK_KV_ROW MK_KV_WIN MK_KV_WIN_ALL MK_L2_ATTN
MK_L2_ATTN_CTX MK_L2_CK MK_L2_DN MK_L2_MTP MK_L2_MTP_KEEP MK_L2_MTP_R MK_L2_TOP MK_LOADLOG MK_LOAD_ASYNC MK_LOAD_GPURL
MK_LOAD_IO MK_LOAD_PINBG MK_LOAD_POOL MK_LOAD_RQBG MK_LOOKUP MK_LOUD MK_MAX_BODY_MB MK_MAX_CONNECTIONS MK_MAX_IMAGES
MK_MAX_INFLIGHT_MB
MK_MAX_VIDEO_FRAMES MK_MEMLOG MK_MIN_P MK_MMPROJ MK_MODEL MK_MTP MK_MTP_KVC MK_MTP_Q4 MK_MTP_WIN MK_NO_MTP MK_PARK_MIB
MK_PAR_RMAX MK_PFX MK_PF_BN MK_PF_CAP MK_PF_CHUNK MK_PF_GAPS MK_PF_GLU_MIX MK_PF_HEAD MK_PF_LASTW MK_PF_MIX MK_PF_PARTS MK_PF_PROFILE
MK_PF_SLOTS MK_PF_SOLO MK_PF_SYNC
MK_PF_Y1 MK_PLAIN MK_POISON MK_POISON_LOG MK_POISON_SKIP MK_POLICY MK_PREFILL MK_PROFILE MK_PROFILE_ALT MK_PROFILE_ALT_FILE MK_PROFILE_SEQ
MK_PROF_DUMP MK_PROF_DUMP_FILE MK_PROF_DUMP_N MK_PYTHON MK_RC MK_REASONING_FORMAT MK_REENC3 MK_REQUEST_TIMEOUT_S MK_RESERVE_EARLY MK_ROPE_WIN
MK_SIDE_MAX MK_SK_DELAY MK_SLOW_PCT MK_SLOT_CK MK_SLOT_RESERVE_MIB MK_SLOT_SHARE MK_SLOT_SPILL MK_SPEC_LOG_FILE MK_STACK_LIMIT MK_STATE
MK_STATE_WARM_MS MK_STEP_AHEAD MK_STORE_CHUNK_MIB MK_STORE_LIVE MK_TEMP MK_TEST_NAN_AT MK_TEST_SLOTS_FAIL_AT MK_THINK_CAP MK_TIMEOUT_S MK_TOP_K MK_TOP_P MK_VERBOSE
MK_VIDEO_CACHE_MB MK_VIDEO_CODECS MK_VIDEO_FPS
MK_VIDEO_MAX_TOKENS MK_VOCAB_SERIAL MK_VRAM_MARGIN MK_VRAM_OVERCOMMIT MK_WATCHDOG MK_WATCHDOG_SPIN MK_WDIGEST
""".split())
ENV_PATHS = frozenset("MK_MODEL MK_MMPROJ MK_MTP MK_CHAT_TEMPLATE_FILE MK_FFMPEG MK_CONSOLE_LOG MK_SPEC_LOG_FILE "
                      "MK_PROF_DUMP_FILE MK_PYTHON MK_COPY_ORACLE MK_KEEP_CONVERSATIONS".split())
# shown as (set): the key, and the names of the user's machines and the origins of their web UIs (MK_HOST, the bind
# address, stays: it tells why a LAN client cannot connect)
ENV_SET = frozenset("MK_API_KEY MK_ALLOW_HOSTS MK_CORS_ORIGINS".split())


def file_name(p):
    """a path's last part (either separator: a Windows path on Linux too), else p"""
    return re.split(r"[\\/]", p.rstrip("\\/"))[-1] if isinstance(p, str) and p.rstrip("\\/") else p


def env_shown(environ):
    """engine.env of /props: ENV_SHOWN's variables as set, ENV_SET's as (set) (/props ends up in bug reports), path
    values as their file names"""
    return {k: "(set)" if k in ENV_SET and v else
            file_name(v) if k in ENV_PATHS or os.path.isabs(v) or re.match(r"[A-Za-z]:[\\/]", v) else v
            for k, v in sorted(environ.items()) if k in ENV_SHOWN}


class InfoMixin:
    def warn_once(self, key, msg):
        """a console warning, once per key; bounded, as a request's fields can be in the key and the text"""
        key = key[:WARN_KEY_LEN]
        if key not in self.warned and len(self.warned) < WARN_KEYS:
            self.warned.add(key)
            log("warning:", one_line(msg, WARN_TEXT_LEN))

    # ---- reporting: /props, /v1/models, /slots, /metrics ----
    METRICS = ("requests", "requests_bad", "requests_failed", "requests_cancelled", "deferred", "prompt_tokens",
               "prompt_tokens_reused", "prompt_seconds", "tokens_predicted", "predicted_seconds", "decode_cycles",
               "draft_tokens", "draft_tokens_accepted", "side_requests", "side_dropped", "side_kept", "side_resumed", "parks",
               "park_restores", "park_evictions", "keep_saves", "keep_loads", "thinking_cut")
    _mlock = threading.Lock()
    t_start = 0.0
    warm_s = 0.0

    def count(self, **kw):
        """adds to the counters of /metrics"""
        with self._mlock:
            m = self.__dict__.setdefault("metrics", dict.fromkeys(self.METRICS, 0))
            for k, v in kw.items():
                m[k] += v

    def counters(self):
        with self._mlock:
            return dict(self.__dict__.get("metrics") or dict.fromkeys(self.METRICS, 0))

    def gauges(self):
        """the host cache's numbers for a full-screen console (read from its thread, each frame)"""
        g = self.store_gauge
        return {"parked": g[0], "store_used": g[1], "store_mib": self.store_mib if self.parked is not None else 0}

    def busy(self):
        return self.lock.locked()

    def processing(self):
        """requests the engine works on (/metrics)"""
        return int(self.busy())

    def n_vocab(self):
        return getattr(self.eng, "n_vocab", 0)

    def env_number(self, key, default):
        """an integer setting from the environment as /props shows it (default when unset); main() checks only those it
        uses, so one that is no integer is shown as the default, with a one-time warning (not a 500 on every /props)"""
        v = os.environ.get(key) or default
        try:
            return int(v)
        except ValueError:
            self.warn_once(f"env-{key}", f"{key}={str(v)[:40]!r} is not an integer: /props shows {default}")
            return default

    def engine_info(self):
        """what the server knows for sure about its engine: arguments, environment, the library's own answers"""
        a, e, v = self.args, self.eng, self.vision
        g = lambda o, k, d=None: getattr(o, k, d)  # noqa: E731 (fake engines in the tests have fewer attributes)
        return {
            "build": g(e, "build"), "lib": os.path.basename(str(g(a, "lib", ""))),
            "n_ctx": a.ctx, "kv": g(a, "kv"),  # (the KV format asked for; "auto" is resolved inside the engine)
            "mtp": g(e, "has_mtp", True), "mtp_file": file_name(g(a, "mtp")),
            "draft_depth": g(a, "draft") if g(e, "has_mtp", True) else 0,
            "draft_vocab": os.path.basename(a.draft_vocab) if isinstance(g(a, "draft_vocab"), str) else None,
            "exact_reuse": bool(g(e, "exact", False)),
            "checkpoints": {"pool": bool(g(e, "pool", False)), "every": g(a, "ck_every"), "messages": bool(g(a, "ck_msgs")),
                            "pinned": bool(g(a, "ck_pin") and g(e, "ck_pins", False)),
                            "slots": self.env_number("MK_CK_SLOTS", 8)},
            "think_cap": "off" if self.think_cap is None else self.think_cap, "step_ahead": self.ahead,
            "vram_free_mib": self.vram_free,  # (every program's use counted; as read after the last request)
            "keep_warm_s": self.warm_s, "prefill_cancel": bool(g(e, "_cancel", False)),
            "pinned_host_mib": g(e, "pinned_mib", lambda: None)(),  # (page-locked host memory now; None: an older library)
            "host_cache": None if self.parked is None else {
                "budget_mib": self.store_mib, "side_max": g(a, "side_max"), "park_mib": g(a, "park_mib"),
                "park_min": g(a, "park_min"), "park_checkpoints": g(a, "park_cks"), "parked": self.store_gauge[0],
                "parked_tokens": list(self.store_gauge[3]), "parked_side": self.store_gauge[4],
                "parked_low": self.store_gauge[5],
                "side_conversations": bool(self.side_keep()), "used_mib": round(self.store_gauge[1] / 2**20, 1),
                "allocated_mib": round(self.store_gauge[2] / 2**20, 1)},
            "saved_conversations": None if self.keep is None else self.keep.info(),
            "vision": None if v is None else {
                "mmproj": os.path.basename(str(g(a, "mmproj", ""))), "backend": g(v, "backend"),
                "threads": g(v, "n_threads"), "image_min_tokens": g(a, "image_min_tokens"),
                "image_max_tokens": g(a, "image_max_tokens"), "image_cache": g(v, "cache_max")},
            "limits": {"max_body_mb": mk_limits.MAX_BODY_MB, "max_inflight_mb": mk_limits.MAX_INFLIGHT_MB,
                       "max_connections": mk_limits.MAX_CONNECTIONS, "request_timeout_s": mk_limits.REQUEST_TIMEOUT_S,
                       "max_images": mk_limits.MAX_IMAGES, "max_stop": MAX_STOP,
                       "image_max_pixels": self.env_number("MK_IMAGE_MAX_PIXELS", mk_limits.IMAGE_MAX_PIXELS)},
            "env": env_shown(os.environ),
            "busy": self.busy(), "uptime_s": round(time.time() - self.t_start, 1) if self.t_start else 0.0,
        }

    def props(self):
        """the fields of llama-server's GET /props that the server has, plus `engine` (engine_info)"""
        b = getattr(self.eng, "build", None) or {}
        params = {"temperature": mk_limits.DEF_TEMP, "top_k": mk_limits.DEF_TOP_K, "top_p": mk_limits.DEF_TOP_P,
                  "min_p": mk_limits.DEF_MIN_P, "seed": -1,
                  "presence_penalty": 0.0, "frequency_penalty": 0.0, "max_tokens": -1, "n_predict": -1, "stop": [],
                  "stream": False, "n_probs": 0}
        return {
            "default_generation_settings": {"n_ctx": self.args.ctx, "params": params},
            "total_slots": 1, "model_alias": self.model_id, "model_path": file_name(getattr(self.args, "model", None)),
            "modalities": {"vision": self.vision is not None, "video": bool(getattr(self, "video_ok", False)),
                           "audio": False},
            "media_marker": MEDIA_MARKER, "endpoint_slots": True, "endpoint_props": False, "endpoint_metrics": True,
            "chat_template": getattr(self, "template_src", None),
            "build_info": f"{b.get('commit', 'unknown')} {b.get('flags', '')}".strip() if b else "unknown",
            "is_sleeping": False, "engine": self.engine_info(),
        }

    def models(self):
        """GET /v1/models: the one model, with llama-server's meta where the server has it"""
        meta = {"n_ctx": self.args.ctx}
        try:
            meta["size"] = os.path.getsize(self.args.model)
        except (OSError, TypeError):
            pass
        if getattr(self.eng, "images", False):
            meta["n_embd"] = self.eng.L.mk_n_embd()
        if self.n_vocab():
            meta["n_vocab"] = self.n_vocab()
        caps = ["completion"] + (["multimodal"] if self.vision is not None else [])
        return {"object": "list",
                "data": [{"id": self.model_id, "object": "model", "created": int(self.t_start),
                          "owned_by": "megakernel", "meta": meta}],
                "models": [{"name": self.model_id, "model": self.model_id, "type": "model", "capabilities": caps,
                            "details": {"format": "gguf"}}]}

    def slots(self):
        """GET /slots: the one slot (the llama-server fields the server has)"""
        return [{"id": 0, "n_ctx": self.args.ctx, "is_processing": self.busy(),
                 "speculative": bool(getattr(self.eng, "has_mtp", True)) and bool(getattr(self.args, "draft", 0))}]

    def metrics_text(self):
        """GET /metrics: Prometheus text; llama-server's names (llamacpp:) where they mean the same, megakernel: else"""
        m = self.counters()
        cyc, drafted, accepted = m["decode_cycles"], m["draft_tokens"], m["draft_tokens_accepted"]
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Number of prompt tokens processed (prefilled; reused ones not).",
             m["prompt_tokens"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt process time", m["prompt_seconds"]),
            ("llamacpp:tokens_predicted_total", "counter", "Number of generation tokens processed.", m["tokens_predicted"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Predict process time", m["predicted_seconds"]),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s.",
             m["prompt_tokens"] / m["prompt_seconds"] if m["prompt_seconds"] else 0.0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s.",
             m["tokens_predicted"] / m["predicted_seconds"] if m["predicted_seconds"] else 0.0),
            ("llamacpp:requests_processing", "gauge", "Number of requests processing.", self.processing()),
            ("llamacpp:requests_deferred", "gauge", "Number of requests deferred.", m["deferred"]),
            ("megakernel:prompt_tokens_reused_total", "counter", "Prompt tokens reused from the engine's sequence.",
             m["prompt_tokens_reused"]),
            ("megakernel:decode_cycles_total", "counter", "Engine decode cycles (one verify + MTP draft each).", cyc),
            ("megakernel:draft_tokens_total", "counter", "MTP draft tokens produced.", drafted),
            ("megakernel:draft_tokens_accepted_total", "counter", "MTP draft tokens accepted.", accepted),
            ("megakernel:requests_total", "counter", "Generation requests received.", m["requests"]),
            ("megakernel:requests_bad_total", "counter", "Generation requests answered with a 4xx (but a message "
             "thread's routine 404).", m["requests_bad"]),
            ("megakernel:requests_failed_total", "counter", "Generation requests that failed (5xx).",
             m["requests_failed"]),
            ("megakernel:requests_cancelled_total", "counter", "Generation requests whose client disconnected.",
             m["requests_cancelled"]),
            ("megakernel:thinking_cut_total", "counter", "Replies whose thinking the thinking cap ended.", m["thinking_cut"]),
            ("megakernel:side_requests_total", "counter", "Side requests (the cached sequence kept in host memory).",
             m["side_requests"]),
            ("megakernel:side_requests_dropped_total", "counter", "Side requests after which the cached sequence was lost.",
             m["side_dropped"]),
            ("megakernel:side_conversations_parked_total", "counter", "Side requests whose own conversation was parked.",
             m["side_kept"]),
            ("megakernel:side_conversations_resumed_total", "counter",
             "Side requests that continued a parked side request's conversation.", m["side_resumed"]),
            ("megakernel:parks_total", "counter", "Conversations parked in host memory.", m["parks"]),
            ("megakernel:park_restores_total", "counter", "Parked conversations brought back.", m["park_restores"]),
            ("megakernel:park_evictions_total", "counter", "Parked conversations evicted (host memory budget).",
             m["park_evictions"]),
            ("megakernel:parked_conversations", "gauge", "Conversations parked in host memory now.", self.store_gauge[0]),
            ("megakernel:host_cache_bytes", "gauge", "Host memory in use by parked conversations.", self.store_gauge[1]),
            ("megakernel:saves_total", "counter", "Conversations saved to disk.", m["keep_saves"]),
            ("megakernel:save_loads_total", "counter", "Saved conversations loaded from disk.", m["keep_loads"]),
            ("megakernel:save_bytes_written_total", "counter", "Bytes written to disk for saved conversations.",
             self.keep.written if self.keep is not None else 0),
        ]
        return "".join(f"# HELP {n} {h}\n# TYPE {n} {t}\n{n} {v:g}\n" if isinstance(v, float) else
                       f"# HELP {n} {h}\n# TYPE {n} {t}\n{n} {v}\n" for n, t, h, v in rows)
