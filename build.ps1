# Windows build (the Makefile's targets with MSVC 2022 + nvcc): qwen38mk.dll (server engine), qwen38_mk.exe (CLI),
# qwen38vision.dll (CPU image encoder), tools\*.exe. The engine is compiled with the same nvcc flags as the Makefile.
#   .\build.ps1                         everything, the served configuration
#   .\build.ps1 -Targets vision         only the vision library + its tools (no CUDA compile)
#   .\build.ps1 -Release                the packages' build (scripts\package_release.ps1 refuses any other)
#   .\build.ps1 -Dev -Targets engine    the developer build, the Makefile's `make dev`: decode for one sequence and prefill, the
#                                       weight types of UD-Q4_K_XL v3.1 only; never packaged
# -Llama: llama.cpp built with CMake (BUILD_SHARED_LIBS=ON; default ..\llama.cpp). -Cuda: the CUDA toolkit (default
# $env:CUDA_PATH). -Arch: e.g. sm_86 (default: the first GPU's compute capability). -Release: the engine's machine code
# only, as the Makefile's RELEASE=1 (no PTX copy of the device code, which names this folder's files), and source file names
# (__FILE__, asserts) without this folder or llama.cpp's (/d1trimfile). -LineInfo: the Makefile's LINEINFO=1. -Serial: the two
# device modules one after the other, for a machine without the RAM for both (docs/BUILDING.md).
param(
    [string] $Llama = (Join-Path $PSScriptRoot "..\llama.cpp"),
    [string] $Cuda = $env:CUDA_PATH,
    [string] $Arch = "",
    [string] $MkFlags = "",
    [ValidateSet("all", "engine", "vision", "tools")] [string[]] $Targets = @("all"),
    [switch] $Release,
    [switch] $Dev,
    [switch] $LineInfo,
    [switch] $Serial
)
if ($Dev) { $MkFlags = "$MkFlags -DMK_DEV=1".Trim() }
$ErrorActionPreference = "Stop"
# (the caller's folder comes back at the end, also after an error)
Push-Location $PSScriptRoot
trap { Pop-Location; break }
$Llama = (Resolve-Path $Llama).Path
if (-not $Cuda -or -not (Test-Path (Join-Path $Cuda "bin\nvcc.exe"))) { throw "CUDA toolkit not found (pass -Cuda or set CUDA_PATH)" }
$nvcc = Join-Path $Cuda "bin\nvcc.exe"
$want = { param($t) $Targets -contains "all" -or $Targets -contains $t }

# MSVC 2022 environment (CUDA 13.2 does not support VS 2026's compiler yet)
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw "Visual Studio 2022 (Build Tools) with the C++ x64 tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
# (vcvars64.bat runs vswhere.exe from PATH)
$env:PATH = (Split-Path $vswhere) + ";" + $env:PATH
cmd /c "`"$vcvars`" >NUL && set" | ForEach-Object { if ($_ -match "^([^=]+)=(.*)$") { Set-Item "env:$($Matches[1])" $Matches[2] } }

if (-not $Arch) {
    # sm_86 without nvidia-smi, or when it prints no compute capability (no driver)
    $cc = $null
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try { $cc = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1 } catch { }
    }
    $Arch = if ("$cc" -match "^\s*(\d+)\.(\d+)\s*$") { "sm_" + $Matches[1] + $Matches[2] } else { "sm_86" }
}
$Arch = "sm_" + ($Arch -replace "^sm_", "")
$nvccVer = (& $nvcc --version) -join " "
if ($nvccVer -match "release (\d+)\.(\d+)," -and ([int]$Matches[1] -lt 13 -or ([int]$Matches[1] -eq 13 -and [int]$Matches[2] -lt 2))) {
    Write-Warning "$nvcc is CUDA $($Matches[1]).$($Matches[2]); the engine is built and tested with CUDA 13.2 (docs/BUILDING.md)"
}
# the device code's architectures (the default: also the PTX) and the host compiler's __FILE__ strings
$linkArch = if ($Release) { @("-gencode", "arch=compute_$($Arch -replace '^sm_', ''),code=$Arch") } else { @("-arch=$Arch") }
$nvArch = if ($LineInfo -and -not $Release) { $linkArch + "-lineinfo" } else { $linkArch }
$trim = if ($Release) { @("-Xcompiler", "/d1trimfile:$PSScriptRoot", "-Xcompiler", "/d1trimfile:$Llama") } else { @() }

$llInc = @("-I$Llama\include", "-I$Llama\ggml\include")
$llLib = @("$Llama\build\src\llama.lib", "$Llama\build\ggml\src\ggml-base.lib")
foreach ($f in $llLib) { if (-not (Test-Path $f)) { throw "missing ${f}: build llama.cpp first (README, Windows)" } }
$hostFlags = "/EHsc,/MD,/O2,/std:c++17,/D_CRT_SECURE_NO_WARNINGS,/D_CRT_NONSTDC_NO_WARNINGS,/wd4996"
$cl = @("/nologo", "/O2", "/EHsc", "/MD", "/std:c++17", "/D_CRT_SECURE_NO_WARNINGS", "/D_CRT_NONSTDC_NO_WARNINGS", "/wd4068")
if ($Release) { $cl += @("/d1trimfile:$PSScriptRoot", "/d1trimfile:$Llama") }

function Run([string] $exe, [string[]] $a, [string] $errFile = "") {
    Write-Host "> $exe $($a -join ' ')" -ForegroundColor DarkGray
    # (the exit code decides: under Stop, a warning on stderr is a terminating error once the output is redirected)
    $eap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        # with errFile: stdout and stderr both to the file (nvcc reports compile errors on stdout, ptxas -v on stderr), as
        # UTF-8 without a BOM like make's (Windows PowerShell's *> writes UTF-16), a line as it arrives
        if ($errFile) {
            $path = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($errFile)
            $w = New-Object System.IO.StreamWriter($path, $false, (New-Object System.Text.UTF8Encoding($false)))
            try { & $exe @a 2>&1 | ForEach-Object { $w.WriteLine("$_") } } finally { $w.Close() }
        } else { & $exe @a }
    } finally {
        $ErrorActionPreference = $eap
    }
    if ($LASTEXITCODE -ne 0) {
        if ($errFile) { Get-Content -Encoding UTF8 $errFile | Where-Object { $_ -match "error" } | Select-Object -First 20 }
        throw "$exe failed ($LASTEXITCODE)$(if ($errFile) { ", see $errFile" })"
    }
}

# exports of a C API: every extern "C" function defined at column 0 whose name starts with the prefix
function Write-Def([string] $src, [string] $prefix, [string] $dll, [string] $out) {
    $names = Select-String -Path $src -Pattern "^[A-Za-z_][\w\s\*]*?\b($prefix\w*)\s*\(" -AllMatches |
        ForEach-Object { $_.Matches[0].Groups[1].Value } | Sort-Object -Unique
    @("LIBRARY $dll", "EXPORTS") + ($names | ForEach-Object { "    $_" }) | Set-Content -Encoding ascii $out
}

function Copy-LlamaDlls([string] $dir) {
    Get-ChildItem "$Llama\build\bin\*.dll" | Where-Object { $_.Name -match "^(llama|ggml.*|mtmd)\.dll$" } |
        ForEach-Object { Copy-Item $_.FullName $dir -Force }
}

New-Item -ItemType Directory -Force build_win | Out-Null
# the executables' application manifest (Windows 10 1903 and later; older Windows ignores it): the process's ANSI code
# page is UTF-8, so that their arguments (model and image paths, -p prompts), file opens and getenv take any character,
# as llama.cpp's file opens (UTF-8) expect; and paths longer than MAX_PATH where Windows allows them (LongPathsEnabled).
# Linked into qwen38_mk.exe and tools\*.exe; not into the DLLs, which run in their host's process (its code page)
Set-Content -Encoding ascii "build_win\exe.manifest" @(
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
    '<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">',
    '  <application xmlns="urn:schemas-microsoft-com:asm.v3">',
    '    <windowsSettings>',
    '      <activeCodePage xmlns="http://schemas.microsoft.com/SMI/2019/WindowsSettings">UTF-8</activeCodePage>',
    '      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>',
    '    </windowsSettings>',
    '  </application>',
    '</assembly>')
$exeManifest = @("/MANIFEST:EMBED", "/MANIFESTINPUT:build_win\exe.manifest")
if (& $want "engine") {
    Run "cl.exe" ($cl + @("/c", "compat_win32.cpp", "/Fobuild_win\compat_win32.obj"))
    # (-Xcudafe: no #177 / #550 unused-local warnings, which the front end in MSVC mode prints per template instance, a
    # thousand lines the Linux build does not have; diagnostics only, the same machine code. One number per -Xcudafe:
    # nvcc splits an -X value at its commas into separate options)
    $nvBase = @("-O3", "-std=c++17") + $nvArch + @("-Xptxas", "-dlcm=cg", "-Xptxas", "-v", "-Xcompiler", $hostFlags) + $trim +
              @("-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=550") +
              ($MkFlags -split "\s+" | Where-Object { $_ }) + $llInc
    # an object is rebuilt unless it is newer than its sources (the Makefile's lists) and was built with these flags by this
    # nvcc: a change on the host side does not redo the device modules' compiles
    $nvVersion = & $nvcc --version | Select-Object -Last 1
    # -Behind: nvcc runs beside this script, whose Wait-Cu takes the result; its stderr (ptxas -v) goes to $log, its stdout to $log.out
    function Build-Cu([string] $src, [string[]] $deps, [string] $log, [switch] $Behind) {
        $name = [IO.Path]::GetFileNameWithoutExtension($src)
        $obj, $stamp = "build_win\$name.obj", "build_win\$name.flags"
        $nv = $nvBase + @("-c", $src, "-o", $obj)
        $built = ($nv -join " ") + " | " + $nvVersion
        $newest = (Get-Item (@($src) + $deps) | Measure-Object -Property LastWriteTime -Maximum).Maximum
        $fresh = (Test-Path $obj) -and (Test-Path $stamp) -and ((Get-Content $stamp -Raw).Trim() -eq $built) -and
                 ((Get-Item $obj).LastWriteTime -gt $newest)
        if ($fresh) {
            Write-Host "$name.obj is up to date"
            return
        }
        Remove-Item $stamp -ErrorAction SilentlyContinue
        $t0 = Get-Date
        if ($Behind) {
            Write-Host "> $nvcc $($nv -join ' ')" -ForegroundColor DarkGray
            $quoted = $nv | ForEach-Object { if ($_ -match "\s") { "`"$_`"" } else { $_ } }
            $p = Start-Process $nvcc $quoted -NoNewWindow -PassThru -RedirectStandardError $log -RedirectStandardOutput "$log.out"
            $null = $p.Handle # (without it ExitCode stays empty)
            return @{ Process = $p; Src = $src; Log = $log; Stamp = $stamp; Built = $built; T0 = $t0 }
        }
        Run $nvcc $nv $log
        Set-Content -Encoding ascii $stamp $built
        Write-Host ("$src compiled in {0:n0} s" -f ((Get-Date) - $t0).TotalSeconds)
    }
    function Wait-Cu($c) {
        if (-not $c) { return } # (its object was up to date)
        $c.Process.WaitForExit()
        if ($c.Process.ExitCode -ne 0) {
            Get-Content -Encoding UTF8 $c.Log, "$($c.Log).out" | Where-Object { $_ -match "error" } | Select-Object -First 20
            throw "$($c.Src) failed ($($c.Process.ExitCode)), see $($c.Log) and $($c.Log).out"
        }
        Set-Content -Encoding ascii $c.Stamp $c.Built
        Write-Host ("$($c.Src) compiled in {0:n0} s" -f ((Get-Date) - $c.T0).TotalSeconds)
    }
    # the device code and its launchers, and the parallel slots' decode kernel, a module of its own that a developer build does not
    # have; ptxas register / spill reports for every phase function go to ptxas.log and ptxas_slots.log (as with make)
    $gpuHdr = @("mk_shared.cuh", "mk_launch.h", "qwen38_mk.h", "gguf.h", "compat_win32.h", "wv.cuh", "sketch.cuh", "kvrow.cuh", "attn_row.cuh", "mtp_attn.cuh")
    $slots = if (-not $Dev) { Build-Cu "qwen38_slots.cu" ($gpuHdr + "qwen38_mk.cu") "ptxas_slots.log" -Behind }
    try {
        if ($Serial) { Wait-Cu $slots; $slots = $null }
        Build-Cu "qwen38_mk.cu" ($gpuHdr + @("prefill.cuh", "prefill_gemm.cuh", "prefill_attn.cuh", "prefill_row.cuh", "wv_dev.cuh")) "ptxas.log"
        Wait-Cu $slots
    } finally {
        if ($slots -and -not $slots.Process.HasExited) { taskkill /T /F /PID $slots.Process.Id | Out-Null } # (nvcc's children too)
    }
    # the host side, same flags (the shared definitions must agree)
    $hostSrc = @("engine.cu", "ck_pool.cu", "loader.cu", "prefill_host.cu", "state_files.cu", "host_store.cu", "lanes.cu", "sketch.cu")
    $hostHdr = @("engine_impl.h", "sketch.h", "env_num.h", "mk_shared.cuh", "mk_launch.h", "qwen38_mk.h", "gguf.h", "load_checks.h", "compat_win32.h", "loader.cuh", "wv_host.cuh", "host_pin.h",
                 "byte_ranges.h", "copy_index.h", "watchdog.h", "card_mem.h")
    foreach ($s in $hostSrc) { Build-Cu $s $hostHdr "" }
    $engineObj = @("build_win\qwen38_mk.obj") + $(if (-not $Dev) { "build_win\qwen38_slots.obj" }) + ($hostSrc | ForEach-Object { "build_win\" + [IO.Path]::GetFileNameWithoutExtension($_) + ".obj" })
    Write-Def "capi.cpp" "mk_" "qwen38mk.dll" "build_win\qwen38mk.def"
    # the build's commit and engine flags for capi.cpp's mk_build_info (the server's /props)
    $commit = "unknown"
    try {
        $c = (& git rev-parse --short=12 HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and $c) {
            $commit = $c.Trim()
            & git diff --quiet HEAD -- 2>$null
            if ($LASTEXITCODE -ne 0) { $commit += "-dirty" }
        }
    } catch { }
    Set-Content -Encoding ascii "build_win\mk_build_info.h" @("#define MK_BUILD_COMMIT `"$commit`"",
        "#define MK_BUILD_FLAGS `"$(($MkFlags -split '\s+' | Where-Object { $_ }) -join ' ')`"")
    $link = @("-O3", "-std=c++17") + $linkArch + @("-Xcompiler", $hostFlags) + $trim + $llInc
    # /EHc-: libllama's extern "C" API throws C++ exceptions, and under nvcc's -EHsc MSVC drops capi.cpp's catches around
    # its calls (/EHs does not undo the c; cl warns D9025)
    Run $nvcc ($link + @("-Xcompiler", "/EHc-", "-shared", "-Ibuild_win", "capi.cpp") + $engineObj + @("build_win\compat_win32.obj") +
               $llLib + @("-Xlinker", "/DEF:build_win\qwen38mk.def", "-o", "qwen38mk.dll"))
    Run $nvcc ($link + @("main.cu") + $engineObj + @("build_win\compat_win32.obj") + $llLib +
               @("-Xlinker", $exeManifest[0], "-Xlinker", $exeManifest[1], "-o", "qwen38_mk.exe"))
    Copy-LlamaDlls $PSScriptRoot
}
if (& $want "tools") {
    foreach ($t in @("vocab_freq", "llama_ref")) {
        Run "cl.exe" ($cl + @("/I$Llama\include", "/I$Llama\ggml\include", "tools\$t.cpp", "/Fobuild_win\$t.obj",
                              "/Fetools\$t.exe", "/link") + $exeManifest + $llLib)
    }
    Copy-LlamaDlls (Join-Path $PSScriptRoot "tools")
}
if (& $want "vision") {
    $vinc = @("/I$Llama\include", "/I$Llama\ggml\include", "/I$Llama\tools\mtmd", "/I$Llama\vendor")
    $vlib = @("$Llama\build\tools\mtmd\mtmd.lib", "$Llama\build\src\llama.lib", "$Llama\build\ggml\src\ggml.lib",
              "$Llama\build\ggml\src\ggml-base.lib")
    # vit_cpu: AVX2 / FMA in its own object (the DLL still loads on older CPUs, which then use libmtmd); MSVC's default
    # /fp:precise does not contract a * b + c into FMAs, which keeps the preprocessing's arithmetic llama.cpp's
    Run "cl.exe" ($cl + $vinc + @("/arch:AVX2", "/fp:precise", "/c", "vision\vit_cpu.cpp", "/Fobuild_win\vit_cpu.obj"))
    Run "cl.exe" ($cl + @("/c", "vision\win32.cpp", "/Fobuild_win\vision_win32.obj"))
    Write-Def "vision\mk_vision.cpp" "mkv_" "qwen38vision.dll" "build_win\qwen38vision.def"
    Run "cl.exe" ($cl + $vinc + @("/LD", "vision\mk_vision.cpp", "build_win\vit_cpu.obj", "build_win\vision_win32.obj",
                                  "/Fobuild_win\mk_vision.obj", "/Feqwen38vision.dll", "/link", "/DEF:build_win\qwen38vision.def") + $vlib)
    Run "cl.exe" ($cl + @("/Ivision", "vision\mkv_cli.cpp", "/Fobuild_win\mkv_cli.obj", "/Fetools\mkv_cli.exe", "/link") + $exeManifest +
                  @("qwen38vision.lib"))
    Run "cl.exe" ($cl + $vinc + @("tools\vision_ref.cpp", "/Fobuild_win\vision_ref.obj", "/Fetools\vision_ref.exe", "/link") + $exeManifest +
                  $vlib)
    Copy-LlamaDlls $PSScriptRoot
    Copy-Item qwen38vision.dll tools -Force
    Copy-LlamaDlls (Join-Path $PSScriptRoot "tools")
}
Write-Host "build done ($Arch$(if ($Release) { ', release' }), MKFLAGS '$MkFlags')" -ForegroundColor Green
Pop-Location
