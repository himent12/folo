# Rebuild the Windows icon from the same SVG used for Studio's favicon.
# Run npm ci in web/ first. For all artwork, run npm run artwork there.
param([string]$Out = (Join-Path $PSScriptRoot "..\assets\folo.ico"))
$ErrorActionPreference = "Stop"
node (Join-Path $PSScriptRoot "..\..\..\web\scripts\artwork.mjs") --ico-out $Out
if ($LASTEXITCODE -ne 0) { throw "Could not render FOLO icon" }
