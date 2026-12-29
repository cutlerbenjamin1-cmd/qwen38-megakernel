# Benchmark suite

The clients, items and scoring behind the server tables in [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md) (the full run
of 2026-12-27, with preset F's 262,144-token run) and the README: the same prompts, request parameters, item
selection, warm-up requests, timing fields and scoring rules. Point them at this engine's server or at llama.cpp's
`llama-server` (the comparison column) and the numbers are comparable with the published ones, within the
session-to-session spread described there. `qa_client.py` gives MMLU-Pro answers up to 4,096 tokens; the runs before
2026-11-29 gave them 1,024 (which cut about a third of them before they named a choice), so their MMLU-Pro rows and
totals do not compare.

No dataset is part of this repository. `fetch.py` downloads them on your machine, picks the items listed in
`items.json` and checks each one against the hash recorded there.

| File | What it is |
|---|---|
| `items.json` | the manifest: the source of each dataset (pinned where the host allows it), per set the id and upstream row of every item and the sha256 of its content; for the built items (needle-in-a-haystack prompts, `pf101k.txt`) the construction parameters and the hash of the finished prompt |
| `fetch.py` | downloads, selects, builds and checks the items |
| `speed_client.py` | decode (short prompts, and [a code line and a prose line](#the-code-line-and-the-prose-line) at every context depth), prefill, first token, follow-up turns, prompt edits, VRAM |
| `qa_client.py` | the 282 questions |
| `scratch_client.py` | the ~101.6k-token prompt read from scratch |
| `maxctx_client.py` | speed and accuracy at the largest context (262,144 tokens with preset D or F) |
| `parallel_client.py` | several agents at once: decode per request, first token on long contexts, a long prompt arriving while another request decodes (a port of open-jet's `bench/parallel_bench.py`) |
| `copy_client.py` | the copy suite: replies that copy their prompt (verbatim lines, a file with one edit, quote and explain, revert a diff), over the C API: tokens per cycle, ms per cycle, acceptance, wide and lookup cycles ([below](#the-copy-suite)) |
| `score.py` | scores the answers offline (HumanEval only with `--exec-humaneval`) |
| `summarize.py` | the tables |
| `prompts/pf38k.txt` | the 38k-token prompt: the first 100,000 bytes of an earlier version of this engine's `qwen38_mk.cu` |
| `prompts/a_tolerable_winter.txt` | the prose context: an original comic story, written for this benchmark (it is worth reading). The ~11.6k and ~38k contexts are its beginning |
| `common.py` | shared code |

Python 3.10 or later, standard library only, Linux or Windows. Every path is an argument; the defaults are relative to
this directory. Run the scripts that read downloaded data with `python -I`, so that no module is imported from the
current directory.

## 1. Get the data

```sh
python -I bench/suite/fetch.py            # into bench/suite/data (ignored by git); --data DIR for another place
python -I bench/suite/fetch.py --check    # later: check what is there, download nothing
```

About 470 MB of downloads (465 MB of them LongBench v2), 485 MB on disk; reading LongBench v2 takes ~4 GB of RAM for a
few seconds. The downloads stay under `data/raw/`, so a second run downloads nothing; delete `data/raw/` afterwards if
you need the space.

| Set | Items | Source |
|---|---|---|
| GSM8K | 50 | `openai/gsm8k`, test split |
| MMLU-Pro | 70 (5 per category) | `TIGER-Lab/MMLU-Pro`, test split |
| ARC-Challenge | 50 | `allenai/ai2_arc`, test split |
| MATH-500 | 40 (8 per level), and 10 level-5 problems asked with thinking on | `HuggingFaceH4/MATH-500` |
| HumanEval | 41 (every 4th task) | `openai/openai_humaneval` |
| needle in a haystack | 9 at ~32k / 64k / 100k tokens; 6 at ~190k / 248k / 261k | built from Project Gutenberg #2600 (War and Peace) |
| LongBench v2 | 12 that fit a 120k context; 6 at 125k-258k tokens | `THUDM/LongBench-v2` at revision `2b48e49`, `data.json` |
| `pf101k.txt` | the ~101.6k-token prompt | `prompts/pf38k.txt` followed by llama.cpp b10246's `src/llama-model.cpp` and `src/llama-vocab.cpp`, cut to 325,100 bytes |
| `oj100k.txt` | the parallel client's ~23k-token context | open-jet f246ff0's `src/**/*.py` in sorted order (the text its `parallel_bench.py` sends), cut to 100,000 characters |

The five small sets come from the Hugging Face dataset viewer's rows API, by row number. Each dataset is under its own
license and terms (see its page). The items were chosen once by seeded sampling, on 2026-10-13 (the full-context sets
on 2026-10-14); `fetch.py` does not sample again, it takes the rows the manifest names. The needle prompts are rebuilt
from the manifest's character offsets, so no tokenizer is needed; their token counts, measured with llama.cpp's
tokenizer on the model file, are in the manifest.

An item whose content differs from the manifest is an error that names it: the dataset changed upstream since the
published runs, and results on it would not be comparable. If that happens, open an issue.

If a download fails:

- **HTTP 429** from the rows API: it limits requests per minute; `fetch.py` waits and retries, which can take a few
  minutes.
- **`CERTIFICATE_VERIFY_FAILED`** on Windows: Python checks certificates against the roots Windows has already
  installed, and Windows installs some roots only when a program it trusts first needs them. Open the URL once in a
  browser (or `curl -I <url>`), then run `fetch.py` again.

## 2. Start a server

Each step needs its own server. With this engine, the launcher's defaults are the settings of the published runs (q8_0
KV cache, 7 drafts, exact reuse, side requests and parked conversations on, the engine's pick of the prefill chunk). The
VRAM rows are for the whole card, so nothing else should run on it.

| Step | Linux / WSL2 | Windows (`cmd`) |
|---|---|---|
| q8_0, 120k context | `scripts/serve.sh 8080 120000` | `scripts\serve.bat 8080 120000` |
| preset D, 120k context | `MK_KV='K*=6,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 120000` | `set MK_KV=K*=6,V*=5` and `set MK_KV_WIN=2048`, then `scripts\serve.bat 8080 120000` |
| preset F, 120k context | `MK_KV='K*=5r,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 120000` | `set MK_KV=K*=5r,V*=5` and `set MK_KV_WIN=2048`, then `scripts\serve.bat 8080 120000` |
| preset D, 262,144 tokens | `MK_KV='K*=6,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 262144` | as above with `262144` |
| preset F, 262,144 tokens | `MK_KV='K*=5r,V*=5' MK_KV_WIN=2048 scripts/serve.sh 8080 262144` | as above with `262144` |
| from-scratch prefill | add `MK_SIDE_MAX=0 MK_PARK_MIB=0` to the line of the configuration | `set MK_SIDE_MAX=0` and `set MK_PARK_MIB=0` as well |

The from-scratch step needs side requests and parking off: with them on, the short request the client sends to clear
the cache runs beside the cached conversation and keeps it, and the long prompt is then served from the cache.

The llama.cpp columns were measured with llama.cpp b13759's `llama-server` (2026-12-28), tuned (q8_0 KV cache, 4 MTP
drafts; no `--spec-type` without drafts), on the same model file:

```sh
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf --mmproj mmproj-BF16.gguf --no-mmproj-offload -ngl 99 -c 120000 -np 1 \
    -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 1024 --keep 4096 --spec-type draft-mtp --spec-draft-n-max 4 --jinja \
    --chat-template-kwargs '{"preserve_thinking": true}' --temp 1 --top-p 0.95 --presence-penalty 0.0 \
    --host 127.0.0.1 --port 8080
```

The published table has a second llama.cpp column with `--backend-sampling` added to this line.

llama-server honours `cache_prompt: false`, so the speed client's own from-scratch request is valid there. The published
row comes from the from-scratch step on both engines, each on a freshly started server.

The parallel step serves several agents at once, on unsloth's plain `Qwen3.8-27B-Q4_K_M.gguf` (upstream open-jet's
model). This engine: `python3 server/mk_server.py -m Qwen3.8-27B-Q4_K_M.gguf --agents 4 -d 7 --kv q8 --port 8080`.
Upstream, from an open-jet checkout at f246ff0 with its megakernel built: `python3 megakernel/server/mk_server.py -m
Qwen3.8-27B-Q4_K_M.gguf --agents 4 --port 8080`, and with `--lib <this engine's libqwen38mk.so> -d 7` added, open-jet's
server driving this engine. llama-server: `--parallel 4 -c 100000`, the context four 23k-token conversations need.

## 3. Run the steps

All clients take `--url` (default `http://127.0.0.1:8080`), `--label` (a name for the configuration, written into every
record) and `--out` (a JSON-lines file; records are appended). Times are for an RTX 3090 on 2026-11-29.

| Step | Server | Command | Time |
|---|---|---|---|
| speed | 120k (q8_0 or preset D) | `python -I bench/suite/speed_client.py --label q8 --out speed.jsonl` | ~7 min (llama-server ~12) |
| questions | 120k, started fresh | `python -I bench/suite/qa_client.py --label q8 --out qa.jsonl` | ~28 min |
| from-scratch prefill | 120k, side requests and parking off | `python -I bench/suite/scratch_client.py --label q8 --out scratch.jsonl` | ~2 min |
| full context | preset F at 262,144 | `python -I bench/suite/maxctx_client.py --label max_f --ctx 262144 --out max.jsonl` | ~37 min |
| parallel agents | `--agents 4`, Q4_K_M | `python -I bench/suite/parallel_client.py --label agents --n 4 --out parallel.jsonl`, then the same with `--n 1 --tests short,ctx,prose` | ~3 min |
| scores | none | `python -I bench/suite/score.py qa.jsonl max.jsonl --exec-humaneval --out scores.json` | seconds |
| tables | none | `python bench/suite/summarize.py speed.jsonl scratch.jsonl max.jsonl parallel.jsonl --scores scores.json` | seconds |

Repeat the speed, questions and from-scratch steps for each configuration with its own label (the published table: q8_0,
preset D and preset F). Use the same label for a configuration's speed and from-scratch runs: the summary takes the
from-scratch row from `scratch_client.py`'s record of that label. `qa_client.py` resumes an interrupted run (it skips
items already answered under the label), and takes set names to run only some sets. `--limit N` on `qa_client.py` and
`maxctx_client.py` asks only the first N items of each set: a quick check of a setup, not comparable with the published
totals. `speed_client.py --mode edit` repeats only the warm-up and the prompt-edit requests, and `--mode lines` only the
warm-up and the code and prose lines, for re-running those rows.

Each 120k server needs a 24 GB card (whole-card VRAM at idle on the reference machine on 2026-11-06: 21.2 GB with q8_0,
20.1 GB with preset D, 19.8 GB with preset F, 0.6 GB of it the desktop's); preset F's 262,144-token server reached 23.3
GB. `maxctx_client.py --ctx` must be the server's context: it decides which items fit (the smallest needle item needs
190,191 tokens).

### The code line and the prose line

With drafts, decode speed hangs on the text that is written (how many drafts hold) and, at depth, on the length of the
context. So each depth has two lines, and the kind of text is the same in the context and in the replies:

| Line | Context | Replies |
|---|---|---|
| code | the code of `pf38k.txt` / `pf101k.txt`: its first 30,000 characters (~11.6k tokens), 38k and 101.6k tokens | three coding tasks (a port to C, a port to Python with tests, a C++ header), one code block each |
| prose | `prompts/a_tolerable_winter.txt`, cut to the same number of tokens within 1% | three writing tasks about the story (a scene, two letters, a eulogy), continuous prose |

Each task gets 512 tokens: greedy at all three depths, and sampled (temperature 1.0, top_p 0.95, top_k 20, seed 11) at
38k and 101.6k. Thinking is off in both, because thinking text is prose about the task whatever the task is, so the code
line would not write code; decode with thinking is timed on the short prompts. A row is the mean of its three requests'
rates. The tasks ask for the same thing at every depth, and those of a line share their context, which is read once
(this engine reads again from a checkpoint near the text's end, about 300 tokens, so that a cached request gives the
bits of a fresh one).

**Which line is yours?** On this engine the greedy code line runs about 1.8 to 2.0 times as fast as the prose line at
the same depth, because 62% of the drafts hold in code and 37% in prose. An agent that edits files is near the code
line, a chat, a summary or a story near the prose line. Quote both lines together.

Every record has the drafts made and accepted (`draft_n`, `draft_acc`, from the server's `timings`), the tokens per
decode cycle that follow from them (`tok_per_cycle`: a reply of n tokens takes n - 1 - accepted cycles after its first),
and what was written: `code_share`, the part of the reply inside code blocks, and `think_share`, the part that is
thinking (both by characters). `summarize.py` prints them in a table of their own, so that a difference between the
lines explains itself.

The story is original: it was written for this benchmark, by an AI model, so the model under test cannot recite it,
which a famous novel would invite and which would make the drafts look too good. It is as hard as ordinary prose: behind
the first 11.6k tokens of the story and behind the same length of the Federal Reserve's Beige Books of September to
November 2026, which are newer than the model, three writing tasks each gave 2.46 and 2.48 tokens per cycle, with 37%
of the drafts accepted in both (q8_0, 7 drafts, greedy, 2026-12-26).

The rows "one reply about code" (`dec11k`, `dec38k`, `dec101k`; the "code context" rows of the published tables up to
2026-12-15) are one greedy reply of 200 to 256 tokens that explains the code in
the context. They compare with earlier runs, not with the two lines.

### HumanEval executes model-written code

Without `--exec-humaneval`, `score.py` does not run HumanEval and reports it as "not scored (needs --exec-humaneval)";
the totals then count the other sets only. With it, each completion, together with the task's tests, runs as a Python
program on your machine: a fresh temporary directory per task, `python -I`, 15 seconds (`--timeout`), and no other
isolation. Use a virtual machine or a container if that is not acceptable.

### Reading the results

`summarize.py` prints the published table's rows for each label (`--col LABEL=TITLE` to choose and name the columns),
the question totals and the full-context table, and writes them as JSON with `--out`.

- **Sessions.** The same build runs several percent faster or slower from one session to the next with GPU temperature
  and clocks. The speed client records nvidia-smi's temperature, clocks, fan and power at the start and the end of a
  pass (`--gpu none` turns VRAM and GPU records off, e.g. for a server on another machine). A label found in several
  files counts as several sessions, and each row shows the best one; give each run its own label unless that is what
  you want.
- **Re-runs.** `--sub LABEL:KEY[,KEY]=OTHER` takes some rows of a column from another label, e.g. a step re-run after
  something disturbed it. Keys: the row keys listed in `summarize.py`'s usage, `qa` (all question sets) or `qa.SET`.
  The 2026-11-12, 2026-11-29 and 2026-12-15 tables needed none; the 2026-10-20 one was made with
  `--sub D:edit_msg,edit_sys,qa.gsm8k,qa.mmlu_pro=D_rerun` and its from-scratch
  rows came from separate labels (`--sub q8:pf101k=q8_scratch`).
- **Question time** is measured on a server started fresh for the questions, for both engines. The runs up to 2026-12-15
  asked them on the server of the speed step, where this engine also parked and restored that step's long conversation.
- **Preset D's long-context decode rows** are not like-for-like with q8_0's: the replies differ from 2,048 tokens on,
  and with them the share of accepted drafts (see BENCHMARKS.md).
- **Parallel agents.** The `short` and `ctx` tests write code, as open-jet's do; `prose` is `ctx` with the story's first
  100,000 characters as the context and writing tasks. Totals are the sums of the per-request decode rates (open-jet's
  metric); beside them, the requests' tokens over the concurrent span (the first request's first content chunk to the
  last request's end), which also counts the time a request waits for the others to start or finish. The short test runs
  twice and the table shows the better pass. The ctx test's first tokens show whether the server kept each conversation
  (a server that keeps four 23k-token conversations answers each in a fraction of a second). In the stagger test the
  other request's rate counts its streamed chunks while the long prompt is processed, as open-jet's script does: one
  chunk per token on servers that stream token by token. Each request's header carries the run's start time, so nothing
  is reused across runs.

## The copy suite

`copy_client.py` measures decode on replies that copy their prompt, the workload of lookup drafts (`MK_POLICY` key
`copy`, [EXPERIMENTAL.md](../../docs/EXPERIMENTAL.md#lookup-drafts)). It drives the engine through the C API
(`libqwen38mk.so` or `qwen38mk.dll` built from this tree), not a server: it needs the cycles, the deep-pass cycles and
the lookup counters, which a reply's timings do not carry, and the token ids. Every request is greedy with thinking off,
on a fresh sequence, and every document is cut from `prompts/pf38k.txt`, so no download is needed.

| Test | Request | Out |
|---|---|---|
| `verbatim` | the file's first ~25k tokens, then "reproduce the first 60 lines" | ~1,080 tokens |
| `edit` | two files of ~1,024 tokens, each returned in full with one line inserted | ~1,030 tokens each |
| `quote` | a ~7.5k-token file, then "quote `main_control` verbatim, then explain it" | up to 1,536 tokens |
| `revert` | a ~1,024-token file after a three-hunk change, the change as a unified diff, then "return the file as it was" | ~1,024 tokens |
| `short` | the speed client's four short prompts (no copying: the regression rows) | 512 tokens each |
| `long` | the whole of `pf38k.txt` (~38k tokens) and the speed client's question | 256 tokens |

```sh
python3 -I bench/suite/copy_client.py <gguf> --label d7 --out copy.jsonl --draft 7 --record oracle.txt
python3 -I bench/suite/copy_client.py <gguf> --label d7_copy --out copy.jsonl --draft 7 --policy copy=1
MK_COPY_ORACLE=oracle.txt python3 -I bench/suite/copy_client.py <gguf> --label d7_oracle --out copy.jsonl --policy copy=1
python3 -I bench/suite/copy_client.py --table copy.jsonl
```

The first run also records each request's whole sequence (`--record`: prompt and reply ids, one line each). With
`MK_COPY_ORACLE` set to that file and `copy=1`, the lookup proposes each reply's own greedy continuation: the ceiling of
a perfect lookup, every draft accepted (`ctail=N` in `--policy` keeps N MTP drafts at the tail of such a cycle, for the
cost of the cycle after a copy ends). A deep-pass build (`-DMK_MAXD=16`) runs with `--draft 15`; `tier=0` in `--policy`
lets every MTP cycle take the 16-row pass.
`--table` prints per label and test the token-weighted tok/s, tokens per cycle, ms per cycle, draft acceptance, the
share of cycles that verified more than 8 tokens and of lookup cycles, then checks that every label gave each request
the same token ids (it exits with status 1 when one differs). With `--digest` (slow: an exactness run, not a timed one)
each request also records a digest per attention slot of the KV rows of its prompt and its reply's first 128 positions,
the MTP layer's slot included, and `--table` checks those too. Compare labels of one session, in A-B-A order, as for
the other tables.

The accuracy against llama.cpp's own distributions (KL divergence) is measured with the CLI, not the server: see
[BENCHMARKS.md](../../docs/BENCHMARKS.md#reproducing). The engine's parallel slots can also be checked and timed without
a server: `python3 bench/slots_bench.py <gguf> all` (batched output against each conversation alone, then decode speed
with 1 to 4 slots).
