#!/usr/bin/env bash
# The GPU checks of a build in one command (Linux / WSL2; the GPU to itself, ~95 min on an RTX 3090, most of it exactness):
#   scripts/gate.sh -m <gguf> --record DIR   run every check, keep the outputs in DIR as a reference
#   scripts/gate.sh -m <gguf> --ref DIR      run every check, and every output must equal DIR's
#   scripts/gate.sh -m <gguf>                run every check against the build itself only
# Each check prints ok / FAIL / skip; the exit status is 1 if any failed (2: bad arguments, a stale build, or an --out
# holding a recorded reference, or files but no earlier gate run's). A reference is kept only if all its checks passed
# (its MANIFEST says PASS), and it holds for the GPU, driver, model files and draft word list it was recorded with (the
# files by content, whatever their names): the token ids of a sampled run or a KL report are not portable to another
# GPU. The MANIFEST keeps the MK_* environment the gate inherited (--ref fails on another one) and the kind of build gated: release (make RELEASE=1, machine code only: what
# the packages ship) or default (also the PTX and line tables), from cuobjdump --list-ptx of the library (unknown
# without cuobjdump).
# Options: --out DIR (default gate-out; --record writes to its DIR), --legs LIST (default: all, see LEGS), --model2 <gguf>
# (a second model: the exactness checks of EX2, one more greedy run, tinv and the 4-slot checks), --draft-vocab FILE
# (default the tree's draft_vocab_32k.bin, which the packages ship), --kld-ref FILE (tools/llama_ref's reference: the kld leg),
# --capi FILE (default scripts/capi_checks.py) and --capi-cases "CASE ..." (default: the script's own), --python PY (with
# jinja2 for the server checks; default python3), --port N (the server checks, default 18190), --timeout S (per run),
# --kld-max-kl X / --kld-min-top P (the kld leg's bounds on mean KL and top-token agreement %, with or without --ref;
# defaults 0.002 / 98.0, for the gate's 13-sequence reference: 0.0011 - 0.0012 / 98.7% on q8_0, D and F).
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LEGS_ALL="benches exactness pfcap cli tinv slots capi kld"
MODEL=${MK_MODEL:-}; MODEL2=; REF=; REC=; O=gate-out; LEGS=$LEGS_ALL; KLD_REF=; PY=python3; PORT=18190; TO=1800
KLD_MAX_KL=0.002; KLD_MIN_TOP=98.0
DV=$REPO/draft_vocab_32k.bin
# (what another weight mix can break: other kernels per tensor type, so the ids at each depth, the prefill's chunks, a
# reused prompt and two slots at once)
EX2=(--legs "depth,chunks,server,agents2" --presets "q8,F")
CAPI=$REPO/scripts/capi_checks.py; CAPI_CASES=; ENV_DIFF=
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 2; }
die() { echo "gate: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
    case $1 in
        -m|--model|--model2|--draft-vocab|--record|--ref|--out|--legs|--kld-ref|--capi|--capi-cases|--python|--port|--timeout|--kld-max-kl|--kld-min-top)
            [ $# -ge 2 ] || die "option $1 needs a value" ;;
    esac
    case $1 in
        -m|--model) MODEL=$2; shift 2 ;;
        --model2) MODEL2=$2; shift 2 ;;
        --draft-vocab) DV=$2; shift 2 ;;
        --record) REC=$2; shift 2 ;;
        --ref) REF=$2; shift 2 ;;
        --out) O=$2; shift 2 ;;
        --legs) LEGS=${2//,/ }; shift 2 ;;
        --kld-ref) KLD_REF=$2; shift 2 ;;
        --capi) CAPI=$2; shift 2 ;;
        --capi-cases) CAPI_CASES=$2; shift 2 ;;
        --python) PY=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --timeout) TO=$2; shift 2 ;;
        --kld-max-kl) KLD_MAX_KL=$2; shift 2 ;;
        --kld-min-top) KLD_MIN_TOP=$2; shift 2 ;;
        -h|--help) usage ;;
        *) echo "unknown option $1"; usage ;;
    esac
done
[ -n "$MODEL" ] && [ -f "$MODEL" ] || die "no model file (-m <gguf> or MK_MODEL)"
[ -z "$MODEL2" ] || [ -f "$MODEL2" ] || die "no file $MODEL2"
[ -z "$KLD_REF" ] || [ -f "$KLD_REF" ] || die "no file $KLD_REF"
[ -f "$DV" ] || die "no draft word list $DV (--draft-vocab)"
[ -f "$CAPI" ] || die "no file $CAPI (--capi)"
[ -n "$REC" ] && [ -n "$REF" ] && die "--record and --ref exclude each other"
for l in $LEGS; do [[ " $LEGS_ALL " == *" $l "* ]] || die "unknown leg $l (legs: $LEGS_ALL)"; done
BIN=$REPO/qwen38_mk; LIB=$REPO/libqwen38mk.so
[ -x "$BIN" ] && [ -f "$LIB" ] || die "build qwen38_mk and libqwen38mk.so first (make)"
stale=$(find "$REPO" -maxdepth 1 \( -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' \) \( -newer "$BIN" -o -newer "$LIB" \) | head -3)
[ -z "$stale" ] || die "the binaries are older than $(printf '%s\n' "$stale" | sed 's|.*/||' | tr '\n' ' ')- run make"
# (the vision library, which exactness's image leg and tools/mkv_test load: against its own sources, when it is built)
VLIB=$REPO/libqwen38vision.so
if [ -f "$VLIB" ]; then
    stale=$(find "$REPO/vision" -maxdepth 1 \( -name 'mk_vision.*' -o -name 'vit_cpu.*' -o -name decode_limits.h \) -newer "$VLIB" | head -3)
    [ -z "$stale" ] || die "libqwen38vision.so is older than $(printf '%s\n' "$stale" | sed 's|.*/||' | tr '\n' ' ')- run make vision"
fi
if [ -n "$REC" ]; then
    O=$REC
    [ ! -e "$O" ] || [ -z "$(ls -A "$O")" ] || die "$O is not empty: a reference is recorded into a new directory"
fi
if [ -n "$REF" ]; then
    REF=$(cd "$REF" 2>/dev/null && pwd) || die "no reference directory"
    grep -q '^status: PASS' "$REF/MANIFEST" 2>/dev/null || die "$REF/MANIFEST is missing or not PASS: not a usable reference"
fi
mkdir -p "$O" && O=$(cd "$O" && pwd)
[ "$O" != "$REF" ] || die "--out is the reference directory"
[ ! -e "$O/MANIFEST" ] || die "$O holds a recorded reference (MANIFEST): give --out another directory"
# (the legs' folders of --out are deleted below: only in an earlier gate run's directory, or a new one)
[ -z "$(ls -A "$O")" ] || [ -e "$O/gate.log" ] || [ -e "$O/MANIFEST.run" ] ||
    die "$O is not empty and holds no gate run (gate.log): give --out a new directory"
for l in $LEGS_ALL; do rm -rf "${O:?}/$l"; done
rm -f "$O/gate.log" "$O/MANIFEST.run"
exec > >(tee "$O/gate.log") 2>&1
# (at the end the gate waits for tee, at most 5 s: the log is complete and its last lines come before the prompt)
TEE=$!
trap 'exec >&- 2>&-; for _ in $(seq 50); do kill -0 "$TEE" 2>/dev/null || break; sleep 0.1; done' EXIT

# a file's name, and its content without reading 17 GB: size and the SHA-256 of its first and last 16 MiB
fid() { echo "$(basename "$1") $(stat -c %s "$1") $({ head -c 16M "$1"; tail -c 16M "$1"; } | sha256sum | cut -c1-16)"; }
gpu=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)
# the MK_* environment the gate inherited, sorted (MK_MODEL: the model line; a variable whose name marks a secret, with
# one of the words below between its _, as MK_API_KEY and MK_CLIENT_KEY, is not written down), and the CAPI_* switches of scripts/capi_checks.py (they turn cases off)
secret='_(KEY|TOKEN|SECRET|PASS|PASSWORD|APIKEY|PASSWD|PWD|AUTH|CREDENTIALS?)_'
mkenv=
for v in $(compgen -e | LC_ALL=C sort); do
    [[ ($v == MK_* || $v == CAPI_*) && $v != MK_MODEL && ! _${v^^}_ =~ $secret ]] && mkenv+=" $v=${!v//$'\n'/\\n}"
done
# the kind of build gated (a release gates the build it packages)
kind="unknown (no cuobjdump)"
cuo=$(command -v cuobjdump || { [ -x /usr/local/cuda/bin/cuobjdump ] && echo /usr/local/cuda/bin/cuobjdump; })
if [ -n "$cuo" ]; then
    if lp=$("$cuo" --list-elf --list-ptx "$LIB" 2>/dev/null) && [[ $lp == *"ELF file"* ]]; then
        if [[ $lp == *"PTX file"* ]]; then kind="default (PTX + line tables)"; else kind="release (machine code only)"; fi
    else kind="unknown (cuobjdump could not read $(basename "$LIB"))"; fi
fi
{
    echo "head: $(git -C "$REPO" describe --always --dirty 2>/dev/null) ($(git -C "$REPO" branch --show-current 2>/dev/null))"
    echo "build: $(grep -ho '"[^"]*"' "$REPO/build/mk_build_info.h" 2>/dev/null | tr '\n' ' ')"
    echo "build kind: $kind"
    echo "binaries: $(sha256sum "$BIN" "$LIB" 2>/dev/null | sed 's# .*/# #' | paste -sd' ')"
    echo "gpu: $gpu"
    echo "model: $(fid "$MODEL")"
    [ -z "$MODEL2" ] || echo "model2: $(fid "$MODEL2")"
    echo "draft_vocab: $(fid "$DV")"
    [ -z "$KLD_REF" ] || echo "kld_ref: $(fid "$KLD_REF")"
    echo "legs: $LEGS"
    echo "env:$mkenv"
    echo "date: $(date -Is)"
} > "$O/MANIFEST.run"
echo "== gate $(date +%T): $REPO -> $O"
sed 's/^/   /' "$O/MANIFEST.run"
if [ -n "$REF" ]; then
    echo "== reference $REF"
    sed 's/^/   /' "$REF/MANIFEST"
    for k in model model2 draft_vocab kld_ref; do
        a=$(grep "^$k:" "$O/MANIFEST.run"); b=$(grep "^$k:" "$REF/MANIFEST")
        [ -n "$b" ] || [ $k != draft_vocab ] || echo "   NOTE: the reference does not say which draft word list it ran"
        # (by size and hash, its last two fields: one file can have two names)
        [ -z "$a" ] || [ -z "$b" ] || [ "$(awk '{ print $(NF - 1), $NF }' <<< "$a")" = "$(awk '{ print $(NF - 1), $NF }' <<< "$b")" ] ||
            die "the reference was recorded with another $k (${b#*: })"
    done
    [ "$(grep '^gpu:' "$REF/MANIFEST")" = "gpu: $gpu" ] || echo "   NOTE: recorded on another GPU / driver; a difference there may be the machine's"
    b=$(grep '^env:' "$REF/MANIFEST")
    if [ -z "$b" ]; then echo "   NOTE: the reference has no env: line (its MK_* environment is unknown)"
    elif [ "$b" != "env:$mkenv" ]; then b=${b#env:}; ENV_DIFF="here {${mkenv# }}, the reference {${b# }}"; fi
fi
mknames=$(compgen -e | LC_ALL=C sort | grep -E '^(MK_|CAPI_)' | grep -vx -e MK_MODEL -e MK_API_KEY | tr '\n' ' ')
[ -n "$REF" ] || [ -z "$mknames" ] || echo "   NOTE: the legs run with the inherited ${mknames}(compared with a reference only with --ref)"

NOK=0; NFAIL=0; NSKIP=0; FAILED=
ok() { echo "ok   $*"; NOK=$((NOK + 1)); }
fail() { echo "FAIL $*"; NFAIL=$((NFAIL + 1)); FAILED="$FAILED ${1%%:*}"; }
skip() { echo "skip $*"; NSKIP=$((NSKIP + 1)); }
[ -z "$ENV_DIFF" ] || fail "env: the inherited MK_* variables differ from the reference's: $ENV_DIFF"
# ref <name> <file>: the file must not be empty, and with --ref it must equal the reference's file of the same path. A
# check the reference did not run (its leg not recorded, or no such file in a PASS reference: recorded without --model2 /
# --kld-ref) is a skip.
ref() {
    [ -s "$2" ] || { fail "$1: empty output (${2#"$O"/})"; return; }
    [ -n "$REF" ] || return 0
    local rel=${2#"$O"/} leg=${2#"$O"/}; leg=${leg%%/*}
    if ! grep -q "^legs:.*\b$leg\b" "$REF/MANIFEST"; then skip "$1 reference: NOTE: leg $leg not recorded"
    elif [ ! -f "$REF/$rel" ]; then skip "$1 reference: NOTE: the reference did not run it (no $rel)"
    elif cmp -s "$2" "$REF/$rel"; then ok "$1 == reference"
    else fail "$1: differs from the reference ($rel)"; fi
}
run() { timeout -s KILL "$TO" "$@" < /dev/null; }

# the kernel benches' self-checks, no model (Makefile `check`: what each covers is noted there)
# (attn_bench's HASH lines: its outputs on fixed random data, which with --ref must equal the reference build's bit for bit)
leg_benches() {
    make -C "$REPO" check > "$O/benches/make_check.log" 2>&1
    local rc=$?
    grep -E 'CHECK|FAIL|T must|rror' "$O/benches/make_check.log" | sed 's/^/   /' | head -20
    [ $rc = 0 ] && ok "benches: make check" || fail "benches: make check exit $rc (benches/make_check.log)"
    grep '^HASH ' "$O/benches/make_check.log" > "$O/benches/attn_hash.txt"
    if [ $rc = 0 ] && [ -s "$O/benches/attn_hash.txt" ]; then ref "benches attn_bench outputs ($(wc -l < "$O/benches/attn_hash.txt") configs)" "$O/benches/attn_hash.txt"
    elif [ $rc = 0 ]; then fail "benches: no attn_bench HASH line in benches/make_check.log"; fi
    # the vision library's C API on the CPU (tools/mkv_test, the Makefile's note), when the build has the library
    if [ ! -f "$REPO/libqwen38vision.so" ]; then skip "benches: tools/mkv_test: no libqwen38vision.so (make vision)"
    elif make -C "$REPO" tools/mkv_test > "$O/benches/mkv_test.log" 2>&1 && run "$REPO/tools/mkv_test" "$O/benches" >> "$O/benches/mkv_test.log" 2>&1; then
        ok "benches: the vision library's checks (tools/mkv_test: $(grep -c '^ok' "$O/benches/mkv_test.log") ok)"
    else fail "benches: tools/mkv_test (benches/mkv_test.log)"; fi
}

# README's exact-output claims (scripts/exactness.py), and with --ref every result equal to the reference's run; with
# --model2 the checks of EX2 on it too
leg_exactness() {
    exactness_on exactness "$MODEL" run exactness.log
    if [ -n "$MODEL2" ]; then exactness_on "exactness m2" "$MODEL2" run_m2 exactness_m2.log "${EX2[@]}"
    else skip "exactness m2: no --model2"; fi
}
exactness_on() { # name, model, its results' folder, its log, more options
    local what=$1 run=$3 log=$O/exactness/$4 l
    local a=(-m "$2" --out "$O/exactness/$3" --port "$PORT" --draft-vocab "$DV")
    shift 4
    if [ -n "$REF" ]; then
        # (the second model's results: only a reference with --model2 has them)
        if grep -q '^legs:.*\bexactness\b' "$REF/MANIFEST" && { [ "$run" = run ] || grep -q '^model2:' "$REF/MANIFEST"; }; then
            a+=(--compare "$REF/exactness/$run")
        else skip "$what reference: NOTE: not recorded (results not compared)"; fi
    fi
    "$PY" "$REPO/scripts/exactness.py" "${a[@]}" "$@" > "$log" 2>&1 < /dev/null
    local rc=$?
    grep -E '^(PASS|FAIL)' "$log" | sed 's/^/   /'
    [ $rc = 0 ] && ok "$what: $(grep -c '^PASS' "$log") checks" || fail "$what: exit $rc (${log#"$O"/})"
    # a check the script could not run here (its SKIP lines: e.g. image without a vision projector), and results of this
    # run the reference has none of (checks added since it was recorded): notes, not failures
    while read -r l; do skip "$what ${l#SKIP }: NOTE"; done < <(grep '^SKIP ' "$log")
    if [ -n "$REF" ] && grep -q '^     (not compared: ' "$log"; then
        skip "$what reference: NOTE: results of one run only are not compared (${log#"$O"/}: not compared)"
    fi
}

# MK_EXACT=1 with a prefill cap below two staging slots (256) against the default cap: the same state digest and ids, on
# each cache (--kv q8: left to auto, this small a context picks fp16 and never reaches the q8 exact branch); D_long and
# F_long on a ~6k-token prompt, past the presets' 8-bit window (the engine's window line names it), so that the cap-256
# path also runs on their low-bit rows
leg_pfcap() {
    local d=$O/pfcap c k kv pe p n w
    head -c 9000 "$REPO/bench/suite/prompts/pf38k.txt" | head -n -1 > "$d/prompt.txt" # (whole lines)
    head -c 16000 "$REPO/bench/suite/prompts/pf38k.txt" | head -n -1 > "$d/prompt_long.txt"
    for k in q8 D F D_long F_long; do
        case $k in
            q8) kv=() ;;
            D | D_long) kv=("MK_KV=K*=6,V*=5" MK_KV_WIN=2048) ;;
            F | F_long) kv=("MK_KV=K*=5r,V*=5" MK_KV_WIN=2048) ;;
        esac
        p=$d/prompt.txt
        if [[ $k == *_long ]]; then p=$d/prompt_long.txt; kv+=(MK_VERBOSE=1); fi # (MK_VERBOSE: the window's load line)
        for c in default 256; do
            if [ $c = default ]; then pe=(); else pe=("MK_PF_CAP=$c"); fi
            env "${pe[@]}" ${kv[@]+"${kv[@]}"} MK_EXACT=1 timeout -s KILL "$TO" "$BIN" -m "$MODEL" -c 8192 --kv q8 -f "$p" --raw -n 32 --ids --digest \
                > "$d/${k}_cap_$c.out" 2> "$d/${k}_cap_$c.err" < /dev/null || { fail "pfcap $k: cap $c exit $? (pfcap/${k}_cap_$c.err)"; continue 2; }
            grep -h 'state digest' "$d/${k}_cap_$c.err" > "$d/${k}_cap_$c.digest"
        done
        if [[ $k == *_long ]]; then # (past the window: a prompt longer than the window's newest position)
            w=$(sed -n 's/.*KV recent window: the last [0-9]*\.\.\([0-9]*\) positions.*/\1/p' "$d/${k}_cap_default.err" | head -1)
            n=$(sed -n 's/^\[mk\] prompt \([0-9]*\) tok.*/\1/p' "$d/${k}_cap_default.err" | head -1)
            if [ -z "$w" ] || [ -z "$n" ] || [ "$n" -le "$w" ]; then
                fail "pfcap $k: a prompt of ${n:-?} tokens against an 8-bit window of the last ${w:-?} positions: no low-bit row is read (pfcap/${k}_cap_default.err)"
                continue
            fi
        fi
        # the cap took effect: the engine's warning for a cap below two staging slots (MK_EXACT), in that run only
        local capw='MK_EXACT with MK_PF_CAP 256: no staging slots'
        if ! grep -q "$capw" "$d/${k}_cap_256.err" || grep -q 'MK_EXACT with MK_PF_CAP [0-9]*: no staging slots' "$d/${k}_cap_default.err"; then
            fail "pfcap $k: the engine did not report the 256 cap (\"$capw\" in ${k}_cap_256.err only): nothing is compared"
        elif [ -s "$d/${k}_cap_default.digest" ] && grep -q '^IDS:' "$d/${k}_cap_default.out" && cmp -s "$d/${k}_cap_default.digest" "$d/${k}_cap_256.digest" \
            && cmp -s "$d/${k}_cap_default.out" "$d/${k}_cap_256.out"; then
            ok "pfcap $k: MK_EXACT state digest and ids at prefill cap 256 == the default cap ($(grep -o '[0-9a-f]\{16\}' "$d/${k}_cap_default.digest"))"
        else
            fail "pfcap $k: cap 256 differs from the default cap (or no digest / ids)"
        fi
        ref "pfcap $k ids" "$d/${k}_cap_default.out"
        ref "pfcap $k digest" "$d/${k}_cap_default.digest"
    done
}

# the CLI: sampled runs at 0 / 7 drafts, presence penalty, a draft-chain policy, greedy on --model2 (reference checks),
# and a context past the model's refused
leg_cli() {
    local d=$O/cli k
    local X=("$BIN" --draft-vocab "$DV" --ids --quiet --kv q8 -n 256)
    local S=(--temp 1 --top-p 0.95 --top-k 20 --seed 7 -p "Tell me a short story about a lighthouse keeper.")
    one() { # name, args...
        local k=$1; shift
        run "${X[@]}" "$@" > "$d/$k.out" 2> "$d/$k.err"
        local rc=$?
        if [ $rc != 0 ] || ! grep -q '^IDS:' "$d/$k.out"; then fail "cli $k: exit $rc / no ids (cli/$k.err)"; return; fi
        if [ -n "$REF" ]; then ok "cli $k: $(grep -ho 'decode .*' "$d/$k.err" | tail -1)"
        else skip "cli $k: ran, a reference check: compared only with --ref ($(grep -ho 'decode .*' "$d/$k.err" | tail -1))"; fi
        ref "cli $k" "$d/$k.out"
    }
    one smp_d0 -m "$MODEL" -d 0 "${S[@]}"
    one smp_d7 -m "$MODEL" -d 7 "${S[@]}"
    one pres_d7 -m "$MODEL" -d 7 "${S[@]}" --presence-penalty 1.0
    one chain2_d7 -m "$MODEL" -d 7 "${S[@]}" --policy chain=2
    if [ -n "$MODEL2" ]; then one m2_d7 -m "$MODEL2" -d 7; else skip "cli m2_d7: no --model2"; fi
    run "${X[@]}" -m "$MODEL" -c 262145 -n 8 -p hi > "$d/cap.out" 2> "$d/cap.err"
    local rc=$?
    if [ $rc != 0 ] && grep -q 'context length' "$d/cap.err" && ! [ -s "$d/cap.out" ]; then ok "cli: -c 262145 refused (exit $rc)"
    else fail "cli: -c 262145 not refused (exit $rc, cli/cap.err)"; fi
}

# greedy ids of the four bench prompts at 0, 4 and 7 drafts on the q8 cache (one process, --batch): identical per prompt,
# and the 4- and 7-draft runs must have drafted; with --model2 on it too
leg_tinv() {
    local d=$O/tinv i k mi
    local -a P
    mapfile -t P < <(grep -v '^\s*$' "$REPO/bench/prompts.txt")
    for mi in "" m2_; do
        local mf=$MODEL
        if [ -n "$mi" ]; then [ -n "$MODEL2" ] || { skip "tinv m2: no --model2"; continue; }; mf=$MODEL2; fi
        : > "$d/${mi}jobs.txt"
        for i in 0 1 2 3; do
            printf '%s' "${P[$i]}" > "$d/prompt_p$i.txt"
            for k in 0 4 7; do echo "-f '$d/prompt_p$i.txt' -d $k -o '$d/${mi}p${i}_d$k'" >> "$d/${mi}jobs.txt"; done
        done
        run "$BIN" -m "$mf" -n 512 --kv q8 -c 8192 --draft-vocab "$DV" --ids --quiet --batch "$d/${mi}jobs.txt" > "$d/${mi}batch.out" \
            2> "$d/${mi}batch.err" || { fail "tinv${mi:+ ${mi%_}}: exit $? (tinv/${mi}batch.err)"; continue; }
        for i in 0 1 2 3; do
            local p=$d/${mi}p$i nd=
            for k in 0 4 7; do grep '^IDS:' "${p}_d$k.out" > "${p}_d$k.ids" 2>/dev/null; done
            for k in 4 7; do grep -q 'accepted [0-9]*/[1-9][0-9]* drafts' "${p}_d$k.err" || nd+=" $k"; done
            if [ -n "$nd" ]; then
                fail "tinv ${mi}p$i: no drafts at depth$nd (${mi}p${i}_d*.err): nothing is compared"
            elif [ -s "${p}_d0.ids" ] && cmp -s "${p}_d0.ids" "${p}_d4.ids" && cmp -s "${p}_d0.ids" "${p}_d7.ids"; then
                ok "tinv ${mi}p$i: greedy ids identical at 0, 4, 7 drafts ($(grep -ho 'decode.*' "${p}_d7.err" | tail -1))"
            else
                fail "tinv ${mi}p$i: ids differ between draft depths (or none)"
            fi
            ref "tinv ${mi}p$i" "${p}_d0.ids"
        done
    done
}

# parallel slots over the C API (bench/slots_bench.py): batched == solo and prefix reuse (the repeat must reuse) at 4 and
# 2 slots; at 4 slots as `--agents` runs them (MK_EXACT=1, MK_PF_CAP=1024) on the 3.8k-5.7k-token prompts with an MTP
# window of 1024 positions, which they pass; a slot's 5.7k-token prompt prefilled in 256-token chunks between the others'
# steps (MK_EXACT=1; the served MK_PF_MIX chunk), on q8_0 and on preset F; 2 slots on preset F with its 2048-position
# window, as `--agents 2` serves it, on the long prompts (past the window: low-bit rows; the engine must report the
# window); sampled 4 / 2-slot outputs (reference checks)
leg_slots() {
    local d=$O/slots m
    sb() { # name, "VAR=value ..." or "", then slots_bench.py's arguments
        local k=$1 e=$2
        local -
        set -f # (no pathname expansion of $e: MK_KV values hold *)
        shift 2
        # shellcheck disable=SC2086
        env $e timeout -s KILL "$TO" "$PY" "$REPO/bench/slots_bench.py" "$@" --lib "$LIB" --draft-vocab "$DV" > "$d/$k.out" 2>&1 < /dev/null
    }
    same_as_solo() { # name, env, model, slot count or "stagger", then more slots_bench.py arguments
        local k=$1 e=$2 m=$3 mode=exact n=$4
        [ "$4" = stagger ] && mode=stagger && n=4
        shift 4
        if ! sb "$k" "$e" "$m" $mode --n $n --draft 7 "$@"; then fail "slots $k: $(grep -h RESULT "$d/$k.out") (slots/$k.out)"
        elif ! grep -q IDENTICAL "$d/$k.out"; then fail "slots $k: no IDENTICAL line: nothing compared (slots/$k.out)"
        else ok "slots $k: $(grep -c IDENTICAL "$d/$k.out") IDENTICAL$(grep -ho ', prefilled in .*' "$d/$k.out" | head -1)"; fi
    }
    same_as_solo exact4 "" "$MODEL" 4
    same_as_solo exact2 "" "$MODEL" 2
    same_as_solo exact4_win "MK_EXACT=1 MK_PF_CAP=1024 MK_MTP_WIN=1024" "$MODEL" 4 --long
    same_as_solo stagger MK_EXACT=1 "$MODEL" stagger --long --budget 256
    same_as_solo stagger_F "MK_VERBOSE=1 MK_EXACT=1 MK_KV=K*=5r,V*=5 MK_KV_WIN=2048" "$MODEL" stagger --long --budget 256
    same_as_solo exact2_F "MK_VERBOSE=1 MK_EXACT=1 MK_PF_CAP=1024 MK_KV=K*=5r,V*=5 MK_KV_WIN=2048" "$MODEL" 2 --long # (MK_VERBOSE: the window's load line)
    for m in stagger_F exact2_F; do
        grep -q 'KV recent window' "$d/$m.out" || fail "slots $m: the engine reports no KV window (slots/$m.out): the preset did not take effect"
    done
    for m in 4 2; do
        if sb "speed$m" "" "$MODEL" speed --n $m --nmin $m --draft 7 --temp 0.6; then
            grep -ho '\[outputs [0-9a-f]*\]' "$d/speed$m.out" > "$d/speed$m.hash"
            if [ -n "$REF" ]; then ok "slots speed$m: $(grep -ho '[0-9.]* tok/s total' "$d/speed$m.out") $(cat "$d/speed$m.hash")"
            else skip "slots speed$m: ran, a reference check: compared only with --ref ($(grep -ho '[0-9.]* tok/s total' "$d/speed$m.out"))"; fi
            ref "slots speed$m outputs" "$d/speed$m.hash"
        else
            fail "slots speed$m: exit $? (slots/speed$m.out)"
        fi
    done
    if [ -n "$MODEL2" ]; then same_as_solo m2_exact4 "" "$MODEL2" 4; else skip "slots m2_exact4: no --model2"; fi
}

# the C API checks (engine errors, roll-backs, penalties, policies): every case PASSes, or SKIPs where it cannot run;
# with --ref, a case that PASSed in the reference must not SKIP here (its "-- <case>: VERDICT" lines)
leg_capi() {
    local l=$O/capi/capi.log
    # shellcheck disable=SC2086
    run "$PY" "$CAPI" "$LIB" "$MODEL" "$DV" $CAPI_CASES > "$l" 2>&1
    local rc=$? nf np
    nf=$(grep -c '^FAIL' "$l"); np=$(grep -c '^PASS' "$l")
    grep -E '^FAIL' "$l" | sed 's/^/   /'
    local sum
    sum=$(grep -ho 'CAPI_CHECKS_DONE: .*' "$l" | sed 's/CAPI_CHECKS_DONE: //')
    if [ $rc != 0 ] || [ "$nf" != 0 ] || [ -z "$sum" ]; then fail "capi: exit $rc, $nf FAIL, $np PASS (capi/capi.log)"
    elif [[ $sum == "0 passed, 0 failed, "* ]]; then skip "capi: no case could run here (cases: $sum)"
    elif [ "$np" -gt 0 ]; then ok "capi: $np checks PASS (cases: $sum)"
    else fail "capi: no PASS line (capi/capi.log)"; fi
    [ -n "$REF" ] || return 0
    if ! grep -q '^legs:.*\bcapi\b' "$REF/MANIFEST" || [ ! -f "$REF/capi/capi.log" ]; then skip "capi reference: NOTE: no capi.log recorded"; return; fi
    local c v here lost='' gone=''
    while read -r c v; do
        [ "$v" = PASS ] || continue
        here=$(sed -n "s/^-- $c: \([A-Z]*\).*/\1/p" "$l" | head -1)
        if [ -z "$here" ]; then gone+=" $c"; elif [ "$here" = SKIP ]; then lost+=" $c ($(grep -h "^-- $c: " "$l" | head -1 | sed 's/^[^(]*//'))"; fi
    done < <(sed -n 's/^-- \([A-Za-z0-9_]*\): \([A-Z]*\).*/\1 \2/p' "$REF/capi/capi.log")
    if [ -n "$lost" ]; then fail "capi: PASSed in the reference, SKIPPED here:$lost"
    elif [ -n "$gone" ] && [ -z "$CAPI_CASES" ]; then fail "capi: PASSed in the reference, not run here:$gone"
    else ok "capi: every case that PASSed in the reference ran here$([ -z "$gone" ] || echo " (--capi-cases; not run here:$gone)")"; fi
}

# accuracy against llama.cpp (qwen38_mk --kld): each report within --kld-max-kl / --kld-min-top and, with --ref, equal to
# the reference's. The reference's sequences are ~2k tokens: inside preset D's 2,048-position 8-bit window, whose rows are
# those of an 8-bit cache in the row format (MK_KV_ROW=2), so D's report there must be that cache's; D and F with MK_KV_WIN=640 (the smallest step: the last 641..1280 positions at 8 bits)
# read their 6 / 5-bit rows for most keys, so those reports must differ from q8_0's
leg_kld() {
    [ -n "$KLD_REF" ] || { skip "kld: no --kld-ref"; return; }
    local d=$O/kld
    kld_one() { # name, VAR=value ...
        local k=$1
        shift
        env "$@" timeout -s KILL "$TO" "$BIN" -m "$MODEL" --kld "$KLD_REF" --score-path mixed --kv q8 > "$d/$k.out" 2> "$d/$k.err" < /dev/null \
            || { fail "${k/_/ }: exit $? (kld/$k.err)"; return 1; }
        local top kl
        top=$(sed -n 's/^top token agrees .*(\([0-9.]*\)%).*/\1/p' "$d/$k.out"); kl=$(sed -n 's/^KL(ref || this) *mean \([0-9.eE+-]*\) .*/\1/p' "$d/$k.out")
        if [ -n "$top" ] && [ -n "$kl" ] && awk -v t="$top" -v l="$kl" -v mt="$KLD_MIN_TOP" -v ml="$KLD_MAX_KL" 'BEGIN { exit !(t >= mt && l <= ml) }'; then
            ok "${k/_/ }: top token agrees $top% / mean KL $kl (bounds >= $KLD_MIN_TOP% / <= $KLD_MAX_KL)"
        else
            fail "${k/_/ }: top token agrees ${top:-?}% / mean KL ${kl:-?}: outside >= $KLD_MIN_TOP% / <= $KLD_MAX_KL (kld/$k.out)"
        fi
        ref "${k/_/ } report" "$d/$k.out"
    }
    kld_one kld || return
    kld_one kld_rows MK_KV_ROW=2 || return
    kld_one kld_D "MK_KV=K*=6,V*=5" MK_KV_WIN=2048 || return
    if cmp -s "$d/kld_rows.out" "$d/kld_D.out"; then ok "kld D: inside its 8-bit window, the report is the 8-bit row format's"
    else fail "kld D: inside its 8-bit window, the report differs from the 8-bit row format's (kld/kld_D.out)"; fi
    local k
    for k in "D640 K*=6,V*=5" "F640 K*=5r,V*=5"; do
        set -- $k
        kld_one "kld_$1" "MK_KV=$2" MK_KV_WIN=640 || return
        if ! grep -q 'KV recent window: the last 641\.\.1280 positions' "$d/kld_$1.err"; then fail "kld $1: no 641..1280-position window in kld/kld_$1.err"
        elif cmp -s "$d/kld.out" "$d/kld_$1.out"; then fail "kld $1: the report is q8_0's: no low-bit row was read"
        else ok "kld $1: past the window (641..1280 positions at 8 bits), the report differs from q8_0's"; fi
    done
}

T0=$(date +%s)
for l in $LEGS; do
    mkdir -p "$O/$l"
    echo "== $l $(date +%T)"
    "leg_$l"
done
status=PASS
[ $NFAIL = 0 ] || status=FAIL
if [ $((NOK + NFAIL)) = 0 ]; then status=FAIL FAILED=" nothing was checked"; fi
echo "== $(date +%T), $(( ($(date +%s) - T0) / 60 )) min: $NOK ok, $NFAIL FAIL, $NSKIP skipped"
if [ -n "$REC" ]; then
    { cat "$O/MANIFEST.run"; echo "status: $status"; } > "$O/MANIFEST"
    [ $status = PASS ] && echo "reference recorded: $O" || echo "NOT a usable reference (a check failed): $O/MANIFEST says FAIL"
fi
if [ $status = PASS ]; then echo "GATE PASS"; exit 0; fi
echo "GATE FAIL:$FAILED"
exit 1
