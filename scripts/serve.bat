@echo off
REM Serve Qwen3.8-27B through the megakernel's OpenAI-compatible server (native Windows).
REM Usage: scripts\serve.bat [port] [ctx] [up to 7 more words for server\mk_server.py, e.g. --think-cap 16384]
REM Defaults as scripts/serve.sh: port 8080, 120,000 tokens of context, q8_0 KV cache, 7 MTP drafts, exact reuse on, images
REM on when the mmproj file and qwen38vision.dll exist. Settings (environment):
REM   MK_MODEL            the GGUF (default %USERPROFILE%\models\Qwen3.8-27B-UD-Q4_K_XL.gguf)
REM   MK_MMPROJ           the vision projector (default: mmproj-BF16.gguf next to the model; MK_MMPROJ=off turns images off)
REM   MK_IMAGE_MAX_TOKENS tokens per image (default: the mmproj's, 4096)
REM   MK_IMAGE_CACHE_MB   host memory for the images kept between turns (default 2048: images on, up to 32 of them,
REM                       20 KB a token once encoded, ~40 MB for a 1080p screenshot, 80 MB at 4096 tokens)
REM   MK_VIDEO_FPS        video input (input_video parts, with the mmproj; needs ffmpeg: on PATH, MK_FFMPEG, or
REM                       pip install imageio-ffmpeg): frames sampled per second (default 2, Qwen3-VL's)
REM   MK_VIDEO_MAX_TOKENS tokens per video frame pair (default: the image limit); fewer fit longer clips
REM   MK_FFMPEG           the ffmpeg executable (or its directory) for video input and WebP pictures
REM   MK_HOST             listen address (default 127.0.0.1; 0.0.0.0 for other machines on the LAN: set MK_API_KEY too)
REM   MK_ALLOW_HOSTS      host names clients use besides localhost, IP addresses and MK_HOST (comma-separated; * = any)
REM   MK_CORS_ORIGINS     web origins whose pages may call the server (comma-separated; see scripts/serve.sh)
REM   MK_API_KEY          require this key on every request but a GET or HEAD of /health (/v1/health) and an OPTIONS
REM                       (CORS preflight); clients send it as their API key; default none
REM   MK_DRAFT            MTP drafts per cycle (default 7)
REM   MK_LOOKUP=1         lookup (copy) drafts, the server's --lookup (default off; see scripts/serve.sh)
REM   MK_EXACT_REUSE=0    turn exact reuse off (see scripts/serve.sh)
REM   MK_SIDE_MAX         side requests up to this many prompt tokens (default 8192; 0 = off; see scripts/serve.sh)
REM   MK_PARK_MIB         host memory for parked conversations (default 8192 MiB; 0 = off; see scripts/serve.sh)
REM   MK_KEEP_CONVERSATIONS=1   conversations go on after a restart: saved to disk while idle (default off; see scripts/serve.sh)
REM   MK_CK_EVERY         a DeltaNet checkpoint every N prompt tokens (default 4096; 0 = off; see scripts/serve.sh)
REM   MK_PF_CAP           prefill chunk tokens (default: the engine picks by the memory left beside the cache, see
REM                       scripts/serve.sh; with MK_EXACT_REUSE=0 1024 above 96k context, 512 above 240k with your own
REM                       MK_KV)
REM   MK_KV, MK_KV_WIN    low-bit KV cache, preset D: set MK_KV=K*=6,V*=5 and MK_KV_WIN=2048 (docs/CONFIGURATION.md: the
REM                       others); above 176k context, unless set: preset F (MK_KV=K*=5r,V*=5, MK_KV_WIN=2048)
REM   MK_KEEP_WARM_S      seconds the engine keeps the GPU's clocks up after each request (default 120, 0 = off)
REM   MK_WATCHDOG_SPIN=0  the engine's waits for the GPU sleep instead of spinning: frees the CPU core they hold at
REM                       100% while it generates, for ~1% fewer tok/s on Windows (docs/CONFIGURATION.md)
REM   MK_DRAFT_Q4=0       the draft head reads lm_head instead of its Q4_K copy (saves 90 MiB; the copy is on
REM                       by default, off above 240k context with your own MK_KV)
REM   MK_MTP              the MTP draft layer from a separate GGUF of the same model (e.g. an mtp-*.gguf)
REM   MK_NO_MTP=1         no MTP layer: plain decoding, depth 0 (also automatic for a model file without one)
REM   MK_CHAT_TEMPLATE_FILE  a Jinja chat template file used instead of the GGUF's (--chat-template-file, as llama-server)
REM   MK_CHAT_TEMPLATE_KWARGS  defaults under every request's chat_template_kwargs: set "MK_CHAT_TEMPLATE_KWARGS={"enable_thinking": false}"
REM   MK_TEMP, MK_TOP_P, MK_TOP_K, MK_MIN_P  sampling of a request that sends none (--temp / --top-p / --top-k / --min-p;
REM                       defaults 1.0 / 0.95 / 20 / 0); values a request sends win
REM   MK_THINK_CAP        cut a reply's thinking after this many tokens and let it answer (the server's --think-cap): a
REM                       number, auto (default) or off; a number and auto also cut when an eighth of its max_tokens is left
REM   MK_CONTENT_SPECIALS special-token text inside messages: text (default) or parse (as llama-server; see scripts/serve.sh)
REM   MK_REASONING_FORMAT auto (default) or deepseek (the thinking as reasoning_content), none (left in the content),
REM                       deepseek-legacy
REM   MK_MAX_BODY_MB, MK_MAX_IMAGES, MK_IMAGE_MAX_PIXELS, MK_MAX_VIDEO_FRAMES
REM                       request limits: body size (default 128 MB), images per request (32), pixels per image
REM                       (100,000,000; checked before decoding), video frames per request (256)
REM   MK_MAX_INFLIGHT_MB, MK_MAX_CONNECTIONS
REM                       request bodies in memory at once (default 256 MB), open connections (256): past them a 503
REM   MK_TIMEOUT_S        seconds a connection may make no progress before it closes (default 600, 0 = never)
REM   MK_REQUEST_TIMEOUT_S seconds a request may take to arrive before its connection closes (default 300, 0 = no limit)
REM   MK_PYTHON           Python with jinja2 (default: .venv\Scripts\python.exe in the folder above scripts\ if it exists,
REM                       else python.exe from PATH; a name without a folder is looked up on PATH only, never in the
REM                       current folder)
REM   MK_VERBOSE=1        the console's details too: the engine's load steps, the host cache's parks and evictions (-v)
REM   MK_PLAIN=1          the console as log lines, not the full-screen view a terminal gets (--plain)
setlocal
REM started by a double-click, an error would close the window with its message: it waits for a key, 10 minutes at most
REM (timeout.exe returns at once where input is not a console, so a program that starts this file never hangs on it)
call :clicked
if errorlevel 1 goto :serve
call :serve
set "MK_RC=%ERRORLEVEL%"
if "%MK_RC%"=="0" exit /b 0
echo(
echo the server did not start or ended with an error ^(exit code %MK_RC%^): its message is above
"%SystemRoot%\System32\timeout.exe" /t 600
exit /b %MK_RC%

:serve
setlocal
set "HERE=%~dp0.."
set "PORT=%~1"
if "%PORT%"=="" set PORT=8080
set "CTX=%~2"
if "%CTX%"=="" set CTX=120000
if not defined MK_MODEL set "MK_MODEL=%USERPROFILE%\models\Qwen3.8-27B-UD-Q4_K_XL.gguf"
if not defined MK_PYTHON if exist "%HERE%\.venv\Scripts\python.exe" set "MK_PYTHON=%HERE%\.venv\Scripts\python.exe"
if not defined MK_PYTHON set "MK_PYTHON=python"
if not defined MK_HOST set "MK_HOST=127.0.0.1"
if not defined MK_DRAFT set "MK_DRAFT=7"
REM (the leading 1: for /f skips a line that starts with its eol character; delayed expansion: a value's own quotes and
REM operators are only text)
setlocal EnableDelayedExpansion
set "NUM=1!PORT!!CTX!!MK_DRAFT!"
set "NUM=!NUM:"=x!"
for /f "delims=0123456789" %%A in ("!NUM!") do (
    echo the port, the context and MK_DRAFT must be whole numbers: "!PORT!" "!CTX!" "!MK_DRAFT!"
    exit /b 2
)
REM (these are compared as text below, where a quote inside one would end the comparison)
for %%V in (MK_KV_WIN MK_EXACT_REUSE MK_DRAFT_Q4) do if defined %%V (
    set "NUM=!%%V:"=!"
    if not "!NUM!"=="!%%V!" (
        echo %%V holds a quote character
        exit /b 2
    )
)
endlocal
REM (a leading 0 would make the comparisons below read the context as octal)
for /f "tokens=* delims=0" %%A in ("%CTX%") do set "CTX=%%A"
if not defined CTX set "CTX=0"
REM cmd runs a bare "python" from the current folder before PATH: a name without a folder is looked up on PATH here
REM (:findpy), with .exe unless it ends in one of PATHEXT's extensions
set "PYB=1"
if not "%MK_PYTHON:\=%"=="%MK_PYTHON%" set "PYB="
if not "%MK_PYTHON:/=%"=="%MK_PYTHON%" set "PYB="
if not "%MK_PYTHON::=%"=="%MK_PYTHON%" set "PYB="
set "PYN=%MK_PYTHON%"
set "PXT=%PATHEXT%"
if not defined PXT set "PXT=.COM;.EXE;.BAT;.CMD"
if defined PYB for %%P in ("%MK_PYTHON%") do (
    set "PYN=%%~P.exe"
    for %%X in (%PXT:;= %) do if /i "%%~xP"=="%%X" set "PYN=%%~P"
)
if defined PYB call :findpy
set "PXT=" & set "PL=" & set "PW=" & set "PD="
if not defined MK_PYTHON (
    echo no "%PYN%" on PATH: install Python 3.10+ or set MK_PYTHON to its full path
    exit /b 1
)
if not exist "%HERE%\qwen38mk.dll" (
    echo missing "%HERE%\qwen38mk.dll": run build.ps1 ^(see README^)
    exit /b 1
)
if not exist "%MK_MODEL%" (
    echo missing model "%MK_MODEL%" ^(set MK_MODEL^)
    exit /b 1
)
REM above 176k, q8_0's KV cache does not fit a 24 GB card beside the desktop (~181k beside a 0.65 GB one; the engine
REM refuses a cache that does not fit). Unless MK_KV is set: preset F, which fits the full 262,144. With your own MK_KV
REM above 240k: the draft head on lm_head (90 MiB less, the same output)
set "KVF="
set "KVS="
if %CTX% GTR 176000 if not defined MK_KV (
    set "MK_KV=K*=5r,V*=5"
    if not defined MK_KV_WIN set "MK_KV_WIN=2048"
    set "KVF=1"
    set "KVS= (preset F)"
)
if %CTX% GTR 240000 if not defined KVF if not defined MK_DRAFT_Q4 set "MK_DRAFT_Q4=0"
REM without exact reuse a prompt's rows depend on the prefill chunk: 1024 above 96k, 512 above 240k with your own MK_KV.
REM With it the engine picks the chunk by the memory left beside the cache
if "%MK_EXACT_REUSE%"=="0" if %CTX% GTR 240000 if not defined KVF if not defined MK_PF_CAP set "MK_PF_CAP=512"
if "%MK_EXACT_REUSE%"=="0" if %CTX% GTR 96000 if not defined MK_PF_CAP set "MK_PF_CAP=1024"
set "XR=--exact-reuse"
set "XS=on"
if "%MK_EXACT_REUSE%"=="0" (
    set "XR="
    set "XS=off"
)
if not defined MK_MMPROJ for %%M in ("%MK_MODEL%") do set "MK_MMPROJ=%%~dpMmmproj-BF16.gguf"
set "VS=off"
set "VA="
if /i not "%MK_MMPROJ%"=="off" if exist "%MK_MMPROJ%" if exist "%HERE%\qwen38vision.dll" (
    set "VS=on the CPU"
    set VA=--mmproj "%MK_MMPROJ%" --image-cache 32
)
if defined VA if defined MK_IMAGE_MAX_TOKENS set VA=%VA% --image-max-tokens "%MK_IMAGE_MAX_TOKENS%"
if defined VA if defined MK_VIDEO_FPS set VA=%VA% --video-fps "%MK_VIDEO_FPS%"
if defined VA if defined MK_VIDEO_MAX_TOKENS set VA=%VA% --video-max-tokens "%MK_VIDEO_MAX_TOKENS%"
if not defined MK_PF_CAP (set "PFC=by the free memory") else (set "PFC=%MK_PF_CAP%")
set "CT="
set "CTS="
if defined MK_CHAT_TEMPLATE_FILE set CT=--chat-template-file "%MK_CHAT_TEMPLATE_FILE%"
if defined MK_CHAT_TEMPLATE_FILE set "CTS=, chat template %MK_CHAT_TEMPLATE_FILE%"
set "SA="
REM (unquoted set: each value stays inside its own quotes, so cmd takes no character of it as an operator)
if defined MK_TEMP set SA=%SA% --temp "%MK_TEMP%"
if defined MK_TOP_P set SA=%SA% --top-p "%MK_TOP_P%"
if defined MK_TOP_K set SA=%SA% --top-k "%MK_TOP_K%"
if defined MK_MIN_P set SA=%SA% --min-p "%MK_MIN_P%"
if defined MK_THINK_CAP set SA=%SA% --think-cap "%MK_THINK_CAP%"
set "DQ="
if "%MK_DRAFT_Q4%"=="0" set "DQ=, draft head on lm_head"
set "KVT=q8_0"
if defined MK_KV set "KVT=q8_0 + MK_KV=%MK_KV%"
if defined MK_KV if defined MK_KV_WIN set "KVT=%KVT% (window %MK_KV_WIN%)"
REM (delayed expansion: a path's "&" or ")" is printed, not run)
setlocal EnableDelayedExpansion
echo megakernel: !MK_MODEL!, ctx !CTX!, KV !KVT!!KVS!, !MK_DRAFT! MTP drafts!DQ!, prefill chunk !PFC!, exact reuse !XS!, images !VS!!CTS!, http://!MK_HOST!:!PORT!
endlocal
REM the full-screen console keeps its log in this file and removes it when it closes. The engine ends the process itself
REM on a stuck GPU or a CUDA error, with the terminal still in the screen: then the file is left, the terminal is given
REM back here and the log (the engine's last lines in it) is shown; a file you named yourself is kept
set "OWNLOG="
if not defined MK_CONSOLE_LOG set "OWNLOG=1"
if defined OWNLOG set "MK_CONSOLE_LOG=%TEMP%\mk-server-%RANDOM%%RANDOM%.log"
"%MK_PYTHON%" "%HERE%\server\mk_server.py" -m "%MK_MODEL%" --host "%MK_HOST%" --port %PORT% -c %CTX% --kv q8 -d %MK_DRAFT% %XR% %VA% %CT%%SA% %3 %4 %5 %6 %7 %8 %9
set "MK_RC=%ERRORLEVEL%"
if not exist "%MK_CONSOLE_LOG%" exit /b %MK_RC%
REM (the child cmd's last line is the escape character; its banner lines come before it)
for /f %%E in ('echo prompt $E^| "%ComSpec%"') do set "ESC=%%E"
<nul set /p "=%ESC%[0m%ESC%[?7h%ESC%[?25h%ESC%[?1049l"
type "%MK_CONSOLE_LOG%"
if defined OWNLOG del "%MK_CONSOLE_LOG%"
echo [mk-server] the server ended without closing its console (exit code %MK_RC%): its log is above
exit /b %MK_RC%

REM 0 when Explorer started this file by a double-click, which runs cmd.exe /c ""<this file>" " (the blank: its empty
REM argument list); a program or a shell that runs the file writes no such blank, or adds arguments
:clicked
setlocal
set "SELF=%~f0"
setlocal EnableDelayedExpansion
set "RUN=!CMDCMDLINE!"
set "RUN=!RUN:*/c =!"
set "CLICK=""!SELF!" ""
if /i "!RUN!"=="!CLICK!" exit /b 0
exit /b 1

REM MK_PYTHON: PYN in the first absolute PATH folder that holds it. cmd's own search (for's ~$PATH: modifier) takes an
REM empty or relative PATH entry as the current folder; a PATH of over 6,000 characters (too long for the walk's line;
REM over 8,191 cmd expands it as empty) gets that search all the same
:findpy
set "MK_PYTHON="
if not defined PATH exit /b 0
set "PL=%PATH:~6000,1%"
if defined PL goto :findpy_cmd
set "PW=%PATH:"=%"
if not defined PW goto :findpy_cmd
for %%D in ("%PW:;=" "%") do if not defined MK_PYTHON call :onpath "%%~D"
exit /b 0
:findpy_cmd
for %%P in ("%PYN%") do set "MK_PYTHON=%%~$PATH:P"
exit /b 0

REM the argument: a PATH folder; MK_PYTHON becomes its PYN if it is absolute (X:\..., X:/... or \\...) and holds one
:onpath
set "PD=%~1"
if not defined PD exit /b 0
if not "%PD:~1,2%"==":\" if not "%PD:~1,2%"==":/" if not "%PD:~0,2%"=="\\" exit /b 0
if not "%PD:~-1%"=="\" if not "%PD:~-1%"=="/" set "PD=%PD%\"
if exist "%PD%%PYN%" if not exist "%PD%%PYN%\" set "MK_PYTHON=%PD%%PYN%"
exit /b 0
