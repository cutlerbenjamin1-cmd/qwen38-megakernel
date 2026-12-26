# Package a Windows release (zip + sha256, its line in the output folder's SHA256SUMS.txt) from a finished
# build.ps1 -Release of this tree (all targets).
#   .\scripts\package_release.ps1 -Version v2026.10.22 [-Llama ..\llama.cpp] [-Out dist] [-Cuda <toolkit>]
# Bundles the Visual C++ runtime from the Visual Studio 2022 redistributable folder, so the package runs on a PC without
# Visual Studio or the VC++ redistributable installed. -Cuda: the toolkit build.ps1 used (default $env:CUDA_PATH), for
# cuobjdump and BUILD_INFO's CUDA version.
param(
    [Parameter(Mandatory = $true)] [string] $Version,
    [string] $Llama = (Join-Path $PSScriptRoot "..\..\llama.cpp"),
    [string] $Out = (Join-Path $PSScriptRoot "..\dist"),
    [string] $Cuda = $env:CUDA_PATH
)
$ErrorActionPreference = "Stop"
# (the caller's folder comes back at the end, also after an error; a trap holds for its whole script, the lines before
# the Push-Location too)
$pushed = $false
trap { if ($pushed) { Pop-Location }; break }
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Llama = (Resolve-Path $Llama).Path
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
if (-not $Cuda -or -not (Test-Path (Join-Path $Cuda "bin\cuobjdump.exe")) -or -not (Test-Path (Join-Path $Cuda "bin\nvcc.exe"))) {
    throw "CUDA toolkit with nvcc and cuobjdump not found (pass -Cuda or set CUDA_PATH: the one build.ps1 used)"
}
Push-Location $Root
$pushed = $true

$binRoot = @("qwen38mk.dll", "qwen38_mk.exe", "qwen38vision.dll", "llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "mtmd.dll")
$binTools = @("llama_ref.exe", "vocab_freq.exe", "mkv_cli.exe", "vision_ref.exe")
foreach ($f in $binRoot) { if (-not (Test-Path $f)) { throw "missing ${f}: run build.ps1 first" } }
foreach ($f in $binTools) { if (-not (Test-Path "tools\$f")) { throw "missing tools\${f}: run build.ps1 first" } }
$info = Get-Content "build_win\mk_build_info.h"
$commit = ($info | Select-String '^#define MK_BUILD_COMMIT "(.*)"').Matches[0].Groups[1].Value
$flags = ($info | Select-String '^#define MK_BUILD_FLAGS "(.*)"').Matches[0].Groups[1].Value
$head = (git rev-parse --short=12 HEAD).Trim()
if ($commit -ne $head) { throw "the build is of '$commit', HEAD is ${head}: run build.ps1 again" }
if (@(-split $flags) -contains "-DMK_DEV=1") { throw "a developer build (build.ps1 -Dev) is never packaged: it has one model file's weight types and no parallel slots" }
# scripts\l2_sweep.py times the L2 prefetch budgets, which only a -DMK_L2_TUNE=1 build reads: in that build's package only
$l2 = @(if (@(-split $flags) -contains "-DMK_L2_TUNE=1") { "scripts/l2_sweep.py" })
# the text files below are copied from the working tree: each must be the commit's (not edited since, and no untracked
# or ignored file among them)
$src = @("server/*.py", "scripts/serve.bat", "scripts/exactness.py") + $l2 + @("docs", "README.md", "LICENSE",
         "THIRD_PARTY_NOTICES.md", "requirements.txt", "draft_vocab_32k.bin", "qwen38_mk_c.h")
$diff = @(git status --porcelain --untracked-files=all --ignored -- @src)
if ($LASTEXITCODE -ne 0) { throw "git status failed ($LASTEXITCODE)" }
if ($diff.Count) { $diff | ForEach-Object { Write-Host $_ }; throw "files to package are not the commit's (git status, above)" }
# llama.cpp's DLLs run on other PCs: a GGML_NATIVE build is compiled for this PC's CPU (docs\BUILDING.md, "Prebuilt
# packages", has the portable configure line)
$cache = Join-Path $Llama "build\CMakeCache.txt"
$native = @(if (Test-Path $cache) {
    Get-Content $cache | Where-Object { $_ -match "^GGML_NATIVE:" } | ForEach-Object { "$(($_ -split '=', 2)[1])".Trim() }
})
# (CMake's false constants; any other value is true)
if ($native.Count -and $native[0] -notmatch "^(0|OFF|NO|FALSE|N|IGNORE|NOTFOUND|.*-NOTFOUND)?$") {
    throw ("llama.cpp in $Llama is a GGML_NATIVE=$($native[0]) build, compiled for this PC's CPU only: configure it " +
           "portable and build it again (docs\BUILDING.md, Prebuilt packages)")
}
# (the package takes llama.cpp's DLLs from this folder, where build.ps1 copied them: they must be that build's)
foreach ($f in $binRoot | Where-Object { $_ -match "^(llama|ggml.*|mtmd)\.dll$" }) {
    $built = Join-Path $Llama "build\bin\$f"
    if (-not (Test-Path $built) -or (Get-FileHash $f).Hash -ne (Get-FileHash $built).Hash) {
        throw "$f is not the one in $Llama\build\bin: run build.ps1 again (it copies llama.cpp's DLLs), or pass its -Llama"
    }
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
    Select-Object -First 1
if (-not $vs) { throw "Visual Studio 2022 (Build Tools) with the C++ x64 tools not found" }
$redist = Get-ChildItem (Join-Path $vs "VC\Redist\MSVC") -Directory | Where-Object { Test-Path "$($_.FullName)\x64\Microsoft.VC143.CRT" } |
    Sort-Object { [version]$_.Name } -ErrorAction SilentlyContinue | Select-Object -Last 1
if (-not $redist) { throw "Visual Studio 2022 redistributable folder (VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT) not found" }
$vcrt = @("$($redist.FullName)\x64\Microsoft.VC143.CRT\msvcp140.dll", "$($redist.FullName)\x64\Microsoft.VC143.CRT\vcruntime140.dll",
          "$($redist.FullName)\x64\Microsoft.VC143.CRT\vcruntime140_1.dll", "$($redist.FullName)\x64\Microsoft.VC143.OpenMP\vcomp140.dll")
foreach ($f in $vcrt) { if (-not (Test-Path $f)) { throw "missing $f" } }

# the GPU code the build holds (build.ps1 -Arch: the first GPU's, unless given)
$cuobjdump = Join-Path $Cuda "bin\cuobjdump.exe"
$archs = (& $cuobjdump --list-elf "qwen38mk.dll" | Select-String -AllMatches 'sm_\d+[a-z]?' | ForEach-Object { $_.Matches.Value } |
          Sort-Object -Unique) -join "-"
if (-not $archs) { throw "no GPU code found in qwen38mk.dll (cuobjdump --list-elf)" }
# machine code only (build.ps1 -Release): the default build's PTX copy of the device code, never compiled for a GPU the
# engine accepts, adds 63 MB and names this tree's files inside the compressed fatbinary
foreach ($f in "qwen38mk.dll", "qwen38_mk.exe") {
    if (@(& $cuobjdump --list-ptx $f | Where-Object { $_ -match "^PTX file" }).Count) {
        throw "$f holds PTX (a default build): package a build.ps1 -Release build"
    }
}
$gpuNote = if ($archs -eq "sm_86") { " (compute capability 8.6; 8.9 runs it, tried on an RTX 4090)" } else { "" }

$name = "qwen38-megakernel-$Version-windows-x64-$($archs -replace '_', '')"
$stage = Join-Path $Out $name
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
foreach ($d in @("tools", "licenses", "server", "scripts")) { New-Item -ItemType Directory -Force (Join-Path $stage $d) | Out-Null }
Copy-Item $binRoot $stage
Copy-Item ($binTools | ForEach-Object { "tools\$_" }) "$stage\tools"
# the tools load the same DLLs from their own folder
Copy-Item ($binRoot | Where-Object { $_ -match "\.dll$" -and $_ -ne "qwen38mk.dll" }) "$stage\tools"
Copy-Item $vcrt $stage
Copy-Item $vcrt "$stage\tools"
Copy-Item "server\*.py" "$stage\server"
Copy-Item (@("scripts\serve.bat", "scripts\exactness.py") + $l2) "$stage\scripts"
Copy-Item -Recurse "docs" $stage
Copy-Item @("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements.txt", "draft_vocab_32k.bin", "qwen38_mk_c.h") $stage
Copy-Item "$Llama\LICENSE" "$stage\licenses\llama.cpp-LICENSE"
Get-ChildItem "$Llama\licenses" -File -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName "$stage\licenses\llama.cpp-$($_.Name)" }
# text files as UTF-8 without a BOM (Windows PowerShell's Set-Content -Encoding utf8 writes one), CRLF lines
function Write-Lines([string] $dst, [string[]] $lines) {
    [IO.File]::WriteAllLines($dst, $lines, (New-Object Text.UTF8Encoding $false))
}
function Write-Tail([string] $src, [string] $start, [string] $dst) {
    $lines = Get-Content -Encoding UTF8 $src
    $i = -1
    for ($k = 0; $k -lt $lines.Count; $k++) { if ($lines[$k].StartsWith($start)) { $i = $k; break } }
    if ($i -lt 0) { throw "license text not found in $src" }
    Write-Lines $dst ($lines[$i..($lines.Count - 1)])
}
Write-Tail "$Llama\vendor\stb\stb_image.h" "This software is available under 2 licenses" "$stage\licenses\stb_image-LICENSE"
Write-Tail "$Llama\vendor\miniaudio\miniaudio.h" "This software is available as a choice of the following licenses" "$stage\licenses\miniaudio-LICENSE"
# llamafile's tinyBLAS, compiled into ggml-cpu: its MIT notice is the comment at the top of sgemm.cpp, up to "// SOFTWARE."
$sgemm = @(Get-Content -Encoding UTF8 "$Llama\ggml\src\ggml-cpu\llamafile\sgemm.cpp")
$i = [array]::IndexOf($sgemm, "// SOFTWARE.")
if ($i -lt 0 -or $sgemm[0] -notmatch "^// Copyright .*Mozilla Foundation") { throw "no MIT notice at the top of sgemm.cpp" }
Write-Lines "$stage\licenses\llamafile-sgemm-LICENSE" ($sgemm[0..$i] | ForEach-Object { $_ -replace "^// ?", "" })

# every DLL a binary imports is in its folder of the package or a system DLL (dumpbin /dependents)
$dumpbin = Get-ChildItem (Join-Path $vs "VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe") -ErrorAction SilentlyContinue |
    Sort-Object { [version]$_.Directory.Parent.Parent.Parent.Name } | Select-Object -Last 1
if (-not $dumpbin) { throw "dumpbin.exe not found under $vs\VC\Tools\MSVC" }
$sys = Join-Path $env:SystemRoot "System32"
$missing = @()
foreach ($f in Get-ChildItem $stage -Recurse -File -Include "*.dll", "*.exe") {
    $deps = @(& $dumpbin.FullName /nologo /dependents $f.FullName | ForEach-Object { if ($_ -match "^\s+(\S+\.dll)\s*$") { $Matches[1] } })
    if ($LASTEXITCODE -ne 0) { throw "dumpbin /dependents $($f.FullName) failed ($LASTEXITCODE)" }
    foreach ($d in $deps) {
        # (api-ms-win-* / ext-ms-win-*: API sets, which Windows resolves itself)
        if ($d -match "^(api|ext)-ms-" -or (Test-Path (Join-Path $f.DirectoryName $d)) -or (Test-Path (Join-Path $sys $d))) { continue }
        $missing += "$($f.FullName.Substring($stage.Length + 1)) needs $d"
    }
}
if ($missing.Count) { $missing | ForEach-Object { Write-Host $_ }; throw "dependency check failed: DLLs neither in the package nor in System32 (above)" }

$nvccOut = @(& (Join-Path $Cuda "bin\nvcc.exe") --version)
$nvccVer = $nvccOut | Select-Object -Last 1
# the driver needs to support the toolkit's CUDA version (the runtime is linked statically)
if (($nvccOut -join " ") -notmatch "release (\d+\.\d+),") { throw "no CUDA version in nvcc --version" }
$cudaVer = $Matches[1]
$llamaTag = (git -C $Llama describe --tags 2>$null)
# llama.cpp's configuration, as package_release.sh writes it
$llamaCfg = if (Test-Path $cache) {
    (Get-Content $cache | Where-Object { $_ -match "^GGML_(CUDA|NATIVE|AVX2|AVX512|OPENMP):" } | ForEach-Object { $_ -replace ":BOOL", "" }) -join " "
} else { "(no build\CMakeCache.txt)" }
# (built: the commit's time, as on the zip's entries, so that a package of the same commit and build is the same bytes)
Write-Lines "$stage\BUILD_INFO.txt" @(
    "qwen38-megakernel $Version, Windows x64",
    "commit     $commit (https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel/tree/$commit)",
    "MKFLAGS    $flags",
    "GPU code   $($archs -replace '-', ', ')$gpuNote",
    "CUDA       $nvccVer",
    "compiler   MSVC $($redist.Name) (Visual Studio 2022)",
    "llama.cpp  $llamaTag (https://github.com/ggml-org/llama.cpp/tree/$llamaTag), $llamaCfg",
    "needs      Windows 10 / 11 x64, an NVIDIA driver with CUDA $cudaVer support, an x86-64 CPU with AVX2",
    "built      $(git log -1 --format=%cI HEAD)"
)
Write-Lines "$stage\QUICKSTART.txt" @(
    "qwen38-megakernel: Qwen3.8-27B on one 24 GB NVIDIA GPU, with an OpenAI / Anthropic / OpenAI Responses compatible server.",
    "",
    "1. Python 3.10+:   python -m venv .venv",
    "                   .venv\Scripts\pip install -r requirements.txt huggingface_hub",
    "2. The model:      .venv\Scripts\hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir %USERPROFILE%\models",
    "3. Run (cmd, or a double-click): http://127.0.0.1:8080 with 120k context",
    "                   scripts\serve.bat",
    "   or with a port and a context (262144 is the full context, on preset F, which serve.bat picks above 176k):",
    "                   scripts\serve.bat 8080 262144",
    "   A model elsewhere, before serve.bat:",
    "                   set MK_MODEL=D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf",
    "",
    "Client settings: docs\CLIENTS.md. Every setting: docs\CONFIGURATION.md. What is in this package and what it needs:",
    "BUILD_INFO.txt, THIRD_PARTY_NOTICES.md."
)

# no file names the build machine's folders (this tree, llama.cpp's, the profile folder; with \, with / and as PTX writes
# them, \\; as bytes or UTF-16, in any case), the engine binaries' device code included: it sits compressed in their
# fatbinary, so it is extracted (cuobjdump -xelf) and searched too
$latin1 = [Text.Encoding]::GetEncoding(28591)
$forms = @()
foreach ($p in @($Root, $Llama, $env:USERPROFILE, $HOME) | Where-Object { $_ } | ForEach-Object { $_.TrimEnd("\", "/") } |
         Where-Object { $_.Length -gt 3 } | Sort-Object -Unique) {
    foreach ($t in @($p, $p.Replace("\", "/"), $p.Replace("\", "\\"))) {
        $forms += [pscustomobject]@{ Path = $p; Text = $t.ToLowerInvariant() }
        $forms += [pscustomobject]@{ Path = $p; Text = $latin1.GetString([Text.Encoding]::Unicode.GetBytes($t.ToLowerInvariant())) }
    }
}
$dev = Join-Path ([IO.Path]::GetTempPath()) ("mk-package-" + [guid]::NewGuid().ToString("N"))
$leaks = @()
try {
    foreach ($f in "qwen38mk.dll", "qwen38_mk.exe") {
        $d = New-Item -ItemType Directory -Force (Join-Path $dev $f)
        Push-Location $d
        try { & $cuobjdump -xelf all (Join-Path $stage $f) | Out-Null } finally { Pop-Location }
        if ($LASTEXITCODE -ne 0 -or -not (Get-ChildItem $d -File)) { throw "no device code extracted from $f (cuobjdump -xelf all)" }
    }
    foreach ($f in @(Get-ChildItem $stage -Recurse -File) + @(Get-ChildItem $dev -Recurse -File)) {
        $text = $latin1.GetString([IO.File]::ReadAllBytes($f.FullName)).ToLowerInvariant()
        foreach ($q in $forms) {
            if ($text.IndexOf($q.Text, [StringComparison]::Ordinal) -ge 0) { $leaks += "$($f.FullName) names $($q.Path)"; break }
        }
    }
} finally { Remove-Item -Recurse -Force $dev -ErrorAction SilentlyContinue }
if ($leaks.Count) { $leaks | ForEach-Object { Write-Host $_ }; throw "build paths in the package (above)" }

# entries named with "/" (Compress-Archive on Windows PowerShell 5.1 writes "\", which unzip on Linux / macOS keeps as
# part of one flat file name), in name order, each with the commit's time (in UTC: a zip entry's time has no zone), so
# that the same files give the same bytes
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zip = Join-Path $Out "$name.zip"
if (Test-Path $zip) { Remove-Item $zip }
$when = [DateTimeOffset]::FromUnixTimeSeconds([long](git log -1 --format=%ct HEAD))
$archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
try {
    Get-ChildItem $stage -Recurse -File | Sort-Object FullName | ForEach-Object {
        $entry = $archive.CreateEntry("$name/" + $_.FullName.Substring($stage.Length + 1).Replace("\", "/"),
                                      [IO.Compression.CompressionLevel]::Optimal)
        # (before the entry is written: its time is fixed from then on)
        $entry.LastWriteTime = $when
        $in = [IO.File]::OpenRead($_.FullName)
        try { $w = $entry.Open(); try { $in.CopyTo($w) } finally { $w.Dispose() } } finally { $in.Dispose() }
    }
} finally { $archive.Dispose() }
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
"$hash  $name.zip" | Set-Content -Encoding ascii "$zip.sha256"
# one checksum file for the release's packages (package_release.sh adds the tarball's line to the same file), LF lines
# as sha256sum writes them
$sums = Join-Path $Out "SHA256SUMS.txt"
$lines = @(if (Test-Path $sums) { Get-Content $sums | Where-Object { $_ -and (-split $_)[1] -ne "$name.zip" } }) + "$hash  $name.zip"
[IO.File]::WriteAllText($sums, (($lines | Sort-Object { (-split $_)[1] }) -join "`n") + "`n")
Write-Host ("{0} ({1:n0} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)) -ForegroundColor Green
Pop-Location
