# Alternate benchmark binaries on Windows with priority/affinity and report background core load & peak working set.
param(
    [string]$Runs,
    [int]$Rounds = 3,
    [int]$Threads = 0,
    [string]$Affinity = "",
    [string]$Priority = "High",
    [string]$Env = "",
    [string]$ExeArgs = "--bench"
)

function Idle {
    $c = Get-CimInstance Win32_PerfRawData_PerfOS_Processor -Filter "Name='_Total'"
    return @([double]$c.PercentProcessorTime, [double]$c.Timestamp_Sys100NS)
}

if ($Threads -gt 0) { $env:RAYON_NUM_THREADS = "$Threads" }
foreach ($e in ($Env.Split(';') | Where-Object { $_ })) {
    $k, $v = $e.Split('=', 2); Set-Item "env:$k" $v
}
$cpus = [Environment]::ProcessorCount
for ($r = 1; $r -le $Rounds; $r++) {
    foreach ($run in ($Runs.Split(';') | Where-Object { $_ })) {
        $label, $exe = $run.Split('=', 2)
        $psi = [System.Diagnostics.ProcessStartInfo]@{ FileName = $exe; Arguments = $ExeArgs; UseShellExecute = $false; RedirectStandardOutput = $true }
        $i0 = Idle; $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $p = [System.Diagnostics.Process]::Start($psi)
        try {
            $p.PriorityClass = $Priority
            if ($Affinity) { $p.ProcessorAffinity = [IntPtr][Convert]::ToInt64($Affinity, 16) }
        } catch {}
        $read = $p.StandardOutput.ReadToEndAsync(); $peak = 0
        while (-not $p.WaitForExit(100)) { try { $p.Refresh(); $peak = [Math]::Max($peak, $p.PeakWorkingSet64) } catch {} }
        $p.WaitForExit(); $wall = $sw.Elapsed.TotalSeconds; $i1 = Idle
        $own = $p.TotalProcessorTime.TotalSeconds / $wall
        $busy = [Math]::Max(0.0, $cpus * (1.0 - ($i1[0] - $i0[0]) / ($i1[1] - $i0[1])) - $own)
        Write-Output ("=== round {0} {1} (threads {2}, affinity {3}, {4})" -f $r, $label, $Threads, $Affinity, $Priority)
        Write-Output $read.Result.TrimEnd()
        Write-Output ("busy: others {0:F1} cores, this run {1:F1} cores, wall {2:F1} s, peak working set {3:F0} MB" -f $busy, $own, $wall, ($peak / 1MB))
    }
}
