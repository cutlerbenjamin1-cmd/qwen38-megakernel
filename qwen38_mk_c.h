/* The C API of libqwen38mk.so / qwen38mk.dll (capi.cpp): the engine (MKEngine, qwen38_mk.h) and libllama's tokenizer
 * behind an opaque handle, for C callers and ctypes (server/mk_engine.py). Every export is declared here with its exact
 * signature; capi.cpp includes this header, so a definition that differs from its declaration does not compile.
 *
 * Version: mk_api_version() returns QWEN38_MK_API_VERSION of the header the library was built with. It changes when a
 * caller written for the old version would break: an export with another signature, a removed one, or a changed meaning
 * that caller relies on. A new export leaves it as it is (a caller looks a newer name up, e.g. with dlsym /
 * GetProcAddress, as mk_engine.py does with hasattr). The server refuses a library of another version; a library without
 * mk_api_version (older than it) is served with what its exports offer.
 *
 * Device: the engine is built on the CUDA device current in the thread that calls mk_new (device 0 unless the caller set
 * another). No later call selects a device: each runs on its calling thread's current device, so every call (mk_keep_warm
 * too, whose load starts on the device of the thread that first arms it) must come from a thread whose current device is
 * that one. Choose the GPU with CUDA_VISIBLE_DEVICES (e.g. CUDA_VISIBLE_DEVICES=1 for the second one), the supported way.
 *
 * Threads: one engine call at a time. While one runs, another thread may call only mk_cancel, mk_prefill_progress,
 * mk_stats2, mk_keep_warm(hp, 0) and the tokenizer (from mk_chat_template to mk_n_vocab below). The calls that only read
 * or set something (mk_committed, mk_checkpoint_pos, mk_checkpoints, mk_ck_pin, mk_ck_pinned, mk_park_need,
 * mk_set_sampling) are no exception: while a slot's state is in the engine they swap the engine's own sequence in and
 * out.
 *
 * Errors: a call that fails returns the value its comment names (mostly -1, NULL, INT_MIN for the tokenizer) and
 * mk_last_error() says why (per thread). A CUDA error inside a call that runs the engine's own sequence resets that
 * sequence (the next prompt is prefilled in full); a slot call fails its slots instead (mk_slots_open2), as does a
 * failure while a call puts away the slot the last slot call left in the engine. Nothing throws across the API.
 *
 * NULL: an array a call would read or fill (n or cap above 0) is refused like any other error, before the call does
 * anything; so is a null counter of mk_slot_stats. Allowed: a single value the caller does not want of mk_stats,
 * mk_kv_sizes and mk_prefill_progress, remain and id, and the out array of a call that returns a length
 * (mk_chat_template, mk_sequence, mk_slot_sequence, mk_checkpoints, mk_ck_pinned, mk_state_digest), which then only
 * counts. hp is always a handle mk_new gave. */
#ifndef QWEN38_MK_C_H
#define QWEN38_MK_C_H

#define QWEN38_MK_API_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

/* QWEN38_MK_API_VERSION of the library's build */
int mk_api_version(void);
/* why the last failed call of this thread failed (valid until this thread's next failing call; a -1 that means "none
 * there", as from mk_rewind_to or mk_park_drop, sets no message, so the text is then an earlier failure's) */
const char * mk_last_error(void);

/* ---- the engine ---- */
/* loads the model (ctx positions of KV cache, n_draft MTP drafts per cycle, draft_vocab: a file of int32 token ids or
 * NULL, kv_mode: 0 fp16, 1 q8_0, -1 auto); NULL on failure. mtp: the MTP layer's source, NULL / "" the model file (or
 * MK_NO_MTP / MK_MTP), a GGUF path, "none" (MKEngine's constructor) */
void * mk_new_mtp(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode, const char * mtp);
void * mk_new(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode);
/* open-jet's form: kv_ctx > 0 is the engine's own sequence's positions (parallel slots hold their own) */
void * mk_new2(const char * model, int ctx, int n_draft, const char * draft_vocab, int kv_mode, int kv_ctx);
/* frees the handle (NULL: nothing, as free(NULL)) */
void mk_free(void * hp);
/* 1: the engine has an MTP layer (drafting), 0: plain decoding (depth 0) */
int mk_has_mtp(void * hp);
/* 1 if the engine runs MK_EXACT (exact reuse) */
int mk_exact(void * hp);
/* the library's build as JSON: commit, flags (MKFLAGS), cuda, maxd (a number: the most tokens of one decode verify pass,
 * 8 or 16), arch (when nvcc says) */
const char * mk_build_info(void);

/* ---- the tokenizer ---- */
/* the GGUF's chat template: its length, up to cap bytes copied (-1: none) */
int mk_chat_template(void * hp, char * buf, int cap);
/* text -> token ids, special tokens parsed: the count (negative: -needed; INT_MIN: error) */
int mk_tokenize(void * hp, const char * text, int len, int * out, int cap);
/* mk_tokenize with llama_tokenize's add_special / parse_special */
int mk_tokenize2(void * hp, const char * text, int len, int * out, int cap, int add_special, int parse_special);
/* a token's llama_token_attr bits (-1: an id outside the vocabulary) */
int mk_token_attr(void * hp, int tok);
/* a token's bytes: the count (negative: -needed; INT_MIN: an id outside the vocabulary) */
int mk_piece(void * hp, int tok, char * buf, int cap);
int mk_is_eog(void * hp, int tok);
/* the vocabulary's size */
int mk_n_vocab(void * hp);
/* the width of an image row (the model's embedding size) */
int mk_n_embd(void);

/* ---- the engine's own sequence ---- */
/* temp 0: greedy; else llama.cpp's order top_k (1..32), top_p, min_p, temperature. For the cycles launched after it: one
 * that mk_step_ahead left running keeps the values it was launched with */
int mk_set_sampling(void * hp, float temp, float top_p, int top_k, float min_p, unsigned long long seed);
/* presence / frequency penalty of the engine's own sequence (never the slots) */
int mk_set_penalty(void * hp, float presence, float frequency);
/* the draft-depth policy "key=value,..." ("" or NULL: the default) */
int mk_set_policy(void * hp, const char * spec);
/* appends tokens to the sequence: the first generated token (negative: error; -2: mk_cancel stopped it) */
int mk_prefill(void * hp, const int * toks, int n);
/* mk_prefill with the rewind checkpoint at absolute position ck_at instead of the prompt's end */
int mk_prefill_ck(void * hp, const int * toks, int n, int ck_at);
/* mk_prefill with checkpoints at the absolute positions cks[0..ncks) (ck_exact: the one kept exact, or -1) */
int mk_prefill_cks(void * hp, const int * toks, int n, const int * cks, int ncks, int ck_exact);
/* mk_prefill_cks with nimg images: image i covers positions pos[i] .. pos[i] + nx[i] * ny[i] - 1 with the rows embd[i]
 * ([nx[i] * ny[i]][mk_n_embd()] fp32) */
int mk_prefill_img(void * hp, const int * toks, int n, const int * cks, int ncks, int ck_exact, const int * pos,
                   const int * nx, const int * ny, const float * const * embd, int nimg);
/* on 1: a prefill running on another thread (or the next one) stops at its next chunk boundary (-2); 0 clears it, and so
 * does every prefill call (mk_slot_prefill and a mixed step's chunk too) when it ends or is refused. With MK_EXACT and a
 * prefill that started on the 32-token grid (as from an empty sequence or a checkpoint, not after a decoded reply) the
 * sequence then holds the positions before that boundary (the engine's own also a checkpoint there), else it is back at
 * the newest checkpoint the call neither saved nor evicted: mk_sequence's length says where, and a prefill of the rest
 * goes on from it. A host flag: callable from any thread */
int mk_cancel(void * hp, int on);
/* the running prefill's progress: *done of the *total positions of its batched part (any thread) */
void mk_prefill_progress(void * hp, int * done, int * total);
/* one decode cycle: writes 1 .. n_draft + 1 tokens, returns the count (negative: error; a cap below n_draft + 1 is
 * refused before the step runs) */
int mk_step(void * hp, int * out, int cap);
/* mk_step for a reply that may still take `left` tokens, this cycle's included: when it returns fewer than that and none
 * of them ends the reply, it has also launched the next cycle, which runs while the caller hands these tokens out. The next
 * mk_step_ahead or mk_step returns that cycle's tokens, and any other call that needs the GPU or reads the sequence ends
 * it first, its tokens then in the sequence only (not in the counters either). So left ends where the caller may drop
 * tokens (mk_truncate, mk_feed), and a reply that ended is followed by mk_step_finish. An error of that launch is the next
 * call's. left <= 0: mk_step */
int mk_step_ahead(void * hp, int * out, int cap, int left);
/* ends the cycle that mk_step_ahead left running, if one does: 0, or -1 (it failed: the sequence is reset) */
int mk_step_finish(void * hp);
void mk_reset(void * hp);
/* drops emitted tokens beyond len positions */
int mk_truncate(void * hp, int len);
/* goes on in the running reply with these tokens instead of the model's own: drops what was emitted past len positions
 * (as mk_truncate), appends toks and returns the token that follows them (-1: error). Not a new prompt: the rows are the
 * decode kernel's (the same bits whatever the drafts), the penalties count the reply's tokens, the fed ones too, and hold
 * for the token returned; no checkpoint is saved. Tokens that cannot be fed (an id outside the vocabulary, no room in the
 * context) are refused with the reply as it was */
int mk_feed(void * hp, int len, const int * toks, int n);
/* the sequence so far (up to cap tokens): its length */
int mk_sequence(void * hp, int * out, int cap);
/* positions folded into the recurrent state */
int mk_committed(void * hp);
/* the last checkpoint's position (-1: none); restoring it: 0, or -1 */
int mk_checkpoint_pos(void * hp);
int mk_rewind_to_checkpoint(void * hp);
/* the checkpoints' positions (ascending, up to cap): their count */
int mk_checkpoints(void * hp, int * out, int cap);
/* restores the checkpoint at pos: 0, or -1 (none there) */
int mk_rewind_to(void * hp, int pos);
/* pins, for each position P of pos[0..n), the checkpoint at the last position in (P - 32, P]: how many were pinned */
int mk_ck_pin(void * hp, const int * pos, int n);
/* the pinned checkpoints' positions (ascending, up to cap): their count */
int mk_ck_pinned(void * hp, int * out, int cap);
/* test helper: 64-bit digests of the sequence state (up to cap words): their count */
int mk_state_digest(void * hp, unsigned long long * out, int cap);
/* test helper: the draft vocabulary's token ids as the device holds them (up to cap): their count */
int mk_draft_vocab(void * hp, int * out, int cap);
/* test helper: the rows the last mk_step verified and the drafts it made for the next one (MKEngine::last_cycle: info 37
 * ints; conf 16, rows [T][32][2], after a prefill [1][32][2], props [drafts][32][2] floats, each may be null) */
int mk_last_cycle(void * hp, int * info, float * conf, float * rows, float * props);

/* ---- conversation state in host memory: side requests, parked conversations ----
 * A conversation comes back (mk_unpark, mk_side_unpark, mk_side_end) as it was, so a prefill goes on from its end. An
 * engine loaded with MK_EXACT=1 and MK_STORE_LIVE=0 leaves its live recurrent state and window rings out of the copies:
 * mk_rewind_to one of its checkpoints, or mk_reset, comes first then (a prefill or step before that is an error) */
/* the host store's budget in bytes (0: off, the default) */
int mk_store_budget(void * hp, long long bytes);
/* allocates host-store chunks now until bytes are free (within the budget) */
int mk_store_reserve(void * hp, long long bytes);
/* out[0..9]: budget (after a page-locked allocation failed: what the store held then, for 5 minutes and while a side
 * request runs), allocated, used bytes, parked entries, the last side_end / park / unpark's bytes and microseconds, the
 * side request's copy-out microseconds, bytes per KV token, the last side_end_park's bytes and microseconds; the count
 * written (up to cap) */
int mk_store_info(void * hp, long long * out, int cap);
/* bytes per KV token, of the window rings, of the recurrent state, of one checkpoint */
void mk_kv_sizes(void * hp, long long * per_token, long long * rings, long long * state, long long * checkpoint);
/* 0 started, 1 no room in the host store (nothing changed), -1 error */
int mk_side_begin(void * hp);
/* 1 the kept sequence is back, 0 it was dropped (the store ran full; the engine is reset), -1 error */
int mk_side_end(void * hp);
/* mk_side_end with the side request's own conversation parked first: *id its entry (0: not parked) */
int mk_side_end_park(void * hp, int max_checkpoints, int * id);
/* right after mk_side_begin: continue parked conversation id: 0, 1 (no room: nothing changed), -1 (no such entry, or an
 * error: the side request is still empty and the kept sequence aside; a CUDA error drops both, mk_side_active is 0) */
int mk_side_unpark(void * hp, int id);
int mk_side_drop(void * hp);
int mk_side_active(void * hp);
/* parks a snapshot of the sequence: its id (> 0), 0 (empty sequence), -3 (no room in the store), -1 error */
int mk_park(void * hp, int max_checkpoints);
/* the engine becomes parked conversation id (the entry is freed): 0, or -1 (no such entry; an error part way leaves the
 * sequence empty and the entry parked); continue with a prefill */
int mk_unpark(void * hp, int id);
int mk_park_drop(void * hp, int id);
/* the bytes mk_park would take now (-1: error) */
long long mk_park_need(void * hp, int max_checkpoints);

/* ---- a conversation's state in the caller's buffers (the server's saved conversations) ----
 * What a prefill resumed at a checkpoint at position P reads: the KV rows before P and that checkpoint. id 0 is the
 * engine's own sequence, else a parked conversation. The calls that read leave the keep-warm load running. A side request
 * refuses them all */
/* what the bytes depend on besides the model, the library and the environment, as text (the GPU, the KV format, the
 * sizes): its length, up to cap bytes copied (-1: error) */
int mk_keep_desc(void * hp, char * buf, int cap);
/* KV rows a .. b - 1 into buf: the bytes written ((b - a) x mk_kv_sizes' per_token), or -1 */
int mk_keep_rows(void * hp, int id, int a, int b, char * buf, int cap);
/* the checkpoint at pos (at most mk_kv_sizes' checkpoint bytes): the bytes written, or -1; *mtp_valid belongs to it. With
 * exact reuse (MK_EXACT) one behind a reply's rows is refused: a prompt's rows are not the ones that decode writes */
int mk_keep_ck(void * hp, int id, int pos, char * buf, int cap, int * mtp_valid);
/* the images as (position, nx, ny), up to cap ints: the ints there are (-1: error) */
int mk_keep_spans(void * hp, int id, int * out, int cap);
/* the way back, after mk_reset: the rows from 0 on, in order. buf holds n bytes, rows a .. b - 1 as mk_keep_rows wrote
 * them, and rows a .. upto - 1 are taken: 0, or -1 */
int mk_keep_put_rows(void * hp, int a, int b, int upto, const char * buf, int n);
/* then the n tokens before the checkpoint, the images that start in them (nspans x (position, nx, ny)) and the
 * checkpoint's bytes: 0, and the engine is as after mk_rewind_to(n) in that conversation; or -1 (values out of range:
 * nothing changed). The bytes themselves are not checked: a caller that read them from a file compares a digest first */
int mk_keep_put(void * hp, const int * toks, int n, const int * spans, int nspans, int mtp_valid, const char * ck, int nck);

/* ---- parallel slots (open-jet's slot API) ---- */
/* n slots of ctx positions each (0: the most that fit): a slot's positions, or -1. A CUDA error fails the slots the
 * call ran on: mk_slot_prefill / mk_slots_step(_mixed) refuse them until mk_slot_begin2 starts them from scratch */
int mk_slots_open2(void * hp, int n, int ctx, int seg_tokens);
/* open-jet's form: seg_tokens 0 */
int mk_slots_open(void * hp, int n, int ctx);
/* slot <- the prompt (temp 0: greedy), reusing what it can: the reused count (or -1); mk_slot_prefill feeds the rest.
 * share_len: how many of its first tokens other prompts begin with too (a system prompt with its tools; 0: not known).
 * With MK_EXACT the state is kept there, and a prompt that begins the same in another slot starts from it. pin: ignored */
int mk_slot_begin2(void * hp, int slot, const int * toks, int n, float temp, float top_p, int top_k, float min_p,
                   unsigned long long seed, int share_len, int pin);
/* the tokens of this prompt that mk_slot_begin2 would reuse in the slot at this moment (or -1); nothing changes */
int mk_slot_match(void * hp, int slot, const int * toks, int n);
/* open-jet's form: share_len 0, pin 0 */
int mk_slot_begin(void * hp, int slot, const int * toks, int n, float temp, float top_p, int top_k, float min_p,
                  unsigned long long seed);
/* feeds up to budget prompt tokens: how many remain (0: ready; -1: error; -2: mk_cancel stopped it) */
int mk_slot_prefill(void * hp, int slot, int budget);
/* mk_feed for a slot whose reply runs (past its first token): 0, or -1; the token that follows comes from the next
 * mk_slots_step, which emits it alone */
int mk_slot_feed(void * hp, int slot, int len, const int * toks, int n);
/* one step of the n slots: out[i * per + j] the j-th token slot i emitted, counts[i] how many (0: its context is full).
 * per: when one of these slots could emit more tokens than that in this step, the call is refused (-1) before anything
 * runs. Nothing has changed then: call again with a larger buffer. 1 + the n_draft the engine was loaded with is always
 * enough */
int mk_slots_step(void * hp, const int * slots, int n, int * out, int per, int * counts);
/* slot pslot's next budget prompt tokens, then mk_slots_step; *remain the prompt tokens left, also when the step after
 * the chunk failed (-1: the chunk was refused or failed, or mk_cancel stopped it, which returns -1 here, not -2, and may
 * leave a part of it fed: mk_slot_sequence's length says how much). pslot may be among the slots: it steps once its
 * prompt is fed (counts 0 while *remain > 0). A per too small for the step is refused before the chunk is fed */
int mk_slots_step_mixed(void * hp, int pslot, int budget, const int * slots, int n, int * out, int per, int * counts,
                        int * remain);
/* the slot's decode cycles, drafted and accepted tokens since mk_slots_open2 (long: 32 bits on Windows) */
int mk_slot_stats(void * hp, int slot, long * cycles, long * drafted, long * accepted);
/* the slot's sequence (up to cap): its length */
int mk_slot_sequence(void * hp, int slot, int * out, int cap);
/* test helper: mk_state_digest of the slot's sequence (up to cap words): their count */
int mk_slot_digest(void * hp, int slot, unsigned long long * out, int cap);

/* ---- keep-warm, statistics ---- */
/* the memory of the calling thread's GPU, every program's use counted (free: the smaller of CUDA's and NVML's number, as CUDA's takes
 * memory that a Windows desktop is using for free): 0, or -1 */
int mk_device_mem(void * hp, long long * free_bytes, long long * total_bytes);
/* that GPU's name: its length, up to cap bytes copied (-1: error) */
int mk_device_name(void * hp, char * buf, int cap);
/* on 1: (re)starts the MK_KEEP_WARM_S window now; 0: stops the load. The window in seconds (0: off) */
double mk_keep_warm(void * hp, int on);
/* the engine's own sequence's decode cycles, drafted tokens and accepted drafts (long: 32 bits on Windows, mk_stats2) */
void mk_stats(void * hp, long * cycles, long * drafted, long * accepted);
/* 64-bit values: out[0] decode cycles, [1] drafted tokens, [2] accepted drafts (the engine's own sequence, since the
 * load or its last reset), [3] the last step's tokens verified, [4] its drafts for the next step, [5] its accepted
 * drafts, [6] the page-locked host memory the process holds through the library, bytes (the token table, the checkpoint
 * pool, the host store's chunks, the slots' checkpoints, ...), [7] lookup (copy) cycles, [8] their drafts, [9] those
 * accepted (counted in [0] to [2] too), [10] cycles that verified more than 8 tokens (the deep pass). Writes up to cap
 * values (a later version may append more): the count written (-1: error). Host values only (no GPU work, no wait):
 * callable from any thread */
int mk_stats2(void * hp, long long * out, int cap);

#ifdef __cplusplus
}
#endif

#endif
