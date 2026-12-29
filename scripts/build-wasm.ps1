<#
.SYNOPSIS
Builds folo-wasm (docs/WASM.md) into apps\studio\public\folo-wasm (PS 5.1 & PS 7).
#>
[CmdletBinding()]
param([string]$Out, [switch]$Dev, [switch]$Locked)
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $root 'apps\studio\public\folo-wasm' }
$target = 'wasm32-unknown-unknown'

if (Get-Command rustup -ErrorAction SilentlyContinue) {
    if ((& rustup target list --installed) -notcontains $target) { & rustup target add $target; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
}

$m = [regex]::Match((Get-Content -Raw (Join-Path $root 'Cargo.lock')), 'name = "wasm-bindgen"\r?\nversion = "([^"]+)"')
if (-not $m.Success) { throw 'build-wasm.ps1: wasm-bindgen is not in Cargo.lock' }
$want = $m.Groups[1].Value

$candidates = @('wasm-bindgen') + $(if ($env:FOLO_TOOLS) { Join-Path $env:FOLO_TOOLS 'bin\wasm-bindgen.exe' })
$bindgen = $candidates | ForEach-Object { (Get-Command $_ -ErrorAction SilentlyContinue).Source } | Where-Object { $_ } | Select-Object -First 1
$installHint = "cargo install wasm-bindgen-cli --version $want --locked"
if (-not $bindgen) { throw "build-wasm.ps1: wasm-bindgen not found; install it with: $installHint" }
$have = ((& $bindgen --version) -split ' ')[1]
if ($have -ne $want) { throw "build-wasm.ps1: $bindgen is $have but Cargo.lock has wasm-bindgen $want; install the matching CLI: $installHint" }

$env:RUSTFLAGS = (($env:RUSTFLAGS, '-C target-feature=+simd128') -join ' ').Trim()
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
$args = @('build', '--manifest-path', (Join-Path $root 'Cargo.toml'), '--target', $target, '-p', 'folo-wasm') + $(if ($Locked) { '--locked' }) + $(if (-not $Dev) { '--release' })
& cargo @args
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$wasm = Join-Path $targetDir "$target\$(if ($Dev) { 'debug' } else { 'release' })\folo_wasm.wasm"

New-Item -ItemType Directory -Force $Out | Out-Null
& $bindgen --target web --out-dir $Out $wasm
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ((-not $Dev) -and (Get-Command wasm-opt -ErrorAction SilentlyContinue)) {
    $bg = Join-Path $Out 'folo_wasm_bg.wasm'
    & wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals -o $bg $bg
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
Write-Host "folo-wasm ($(if ($Dev) { 'dev' } else { 'release' })) -> $Out"
Get-ChildItem $Out | Format-Table Name, Length -AutoSize
