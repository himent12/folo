# Both the headless renderer and the off-screen window checks use the same (scenario, width, height) list.
param([string[]]$Scenarios)

$compact = @(
    "overview", "overview+empty", "overview+lost", "run-live", "run-live+light", "run-live+charts-focus",
    "dataset", "playground", "playground+compare", "label-job", "label-job+review", "bench", "bench+score-key", "bench-external", "bench-compare", "runs-compare", "run-done", "world", "world+empty", "world+frame-error", "models", "new-run",
    "settings+cloud", "settings+cloud+trouble", "cloud-connect", "cloud-connect+remote", "cloud-connect+colab",
    "new-run+cloud", "run-cloud+syncing", "run-cloud+training", "run-cloud+silent"
)
$wide = @("overview", "overview+empty", "run-live", "model", "settings+cloud", "run-cloud+training",
          "playground+compare", "label-job", "world")

foreach ($s in $Scenarios) { ,@($s, 1280, 800) }
foreach ($s in $compact) { if ($Scenarios -contains $s) { ,@($s, 960, 620) } }
foreach ($s in $wide) { if ($Scenarios -contains $s) { ,@($s, 1680, 1050) } }
