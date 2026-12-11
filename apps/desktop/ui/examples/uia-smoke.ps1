# Manual check from apps/desktop. Only the sandboxed command launches the demo.
# Some UIA clients activate windows even when FOLO_UI_OFFSCREEN is set.
param([Parameter(Mandatory)][string]$Exe)
$ErrorActionPreference = "Stop"
$binary = (Resolve-Path -LiteralPath $Exe).Path
$check = {
    $ErrorActionPreference = "Stop"
    . .\tools\drive.ps1
    Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, WindowsBase

    function Get-DemoControls {
        $root.FindAll([System.Windows.Automation.TreeScope]::Children,
            [System.Windows.Automation.Condition]::TrueCondition)
    }
    function Find-DemoControl([string]$Name) {
        $deadline = [DateTime]::UtcNow.AddSeconds(6)
        do {
            try {
                $control = Get-DemoControls | Where-Object { $_.Current.Name -eq $Name } | Select-Object -First 1
                if ($control) { return $control }
            } catch [System.Windows.Automation.ElementNotAvailableException] {
                # Navigation replaced a node while the client was walking the old tree.
                if ($process.HasExited) { throw "Demo exited" }
            }
            Start-Sleep -Milliseconds 35
        } while ([DateTime]::UtcNow -lt $deadline)
        throw "Missing control $Name"
    }
    function Get-DemoInvoke($Control) {
        $Control.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern)
    }

    $tmp = if ($env:FOLO_TEST_TMP) { $env:FOLO_TEST_TMP } else { [IO.Path]::GetTempPath() }
    $dir = [IO.Directory]::CreateDirectory((Join-Path $tmp ("folo-uia-" + [guid]::NewGuid()))).FullName
    try {
        $info = New-Object System.Diagnostics.ProcessStartInfo
        $info.FileName = $env:FOLO_UIA_BINARY
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.EnvironmentVariables.Remove("FOLO_UI_OFFSCREEN")
        $info.EnvironmentVariables.Remove("FOLO_UI_PLATFORM")
        $info.EnvironmentVariables["FOLO_HOME"] = $dir
        $info.EnvironmentVariables["FOLO_DESKTOP_STATE"] = "$dir\desktop.json"
        $info.Arguments = "--mock --width 1280 --height 900"
        $process = [System.Diagnostics.Process]::Start($info)
        $hwnd = Wait-FoloWindow $process
        if ($hwnd -eq [IntPtr]::Zero) { throw "No demo window" }
        $root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($root.Current.ProcessId -ne $process.Id) { throw "Unexpected window" }

        $settings = Find-DemoControl "Settings"
        if ($settings.Current.ControlType -ne [System.Windows.Automation.ControlType]::Hyperlink) {
            throw "Expected Settings link"
        }
        $bounds = $settings.Current.BoundingRectangle
        if ($bounds.Width -le 0 -or $bounds.Height -le 0) { throw "Empty bounds" }
        $settings.SetFocus()
        $deadline = [DateTime]::UtcNow.AddSeconds(3)
        while (-not $settings.Current.HasKeyboardFocus -and [DateTime]::UtcNow -lt $deadline) {
            Start-Sleep -Milliseconds 35
        }
        if (-not $settings.Current.HasKeyboardFocus) { throw "Missing keyboard focus" }

        $prior = Get-DemoInvoke (Find-DemoControl "New run")
        $prior.Invoke()
        $close = Find-DemoControl "Close (Esc)"
        if (Get-DemoControls | Where-Object { $_.Current.Name -eq "Settings" }) { throw "Unblocked background" }
        try { $prior.Invoke(); throw "Stale action accepted" }
        catch [System.Windows.Automation.ElementNotAvailableException] {}
        (Get-DemoInvoke $close).Invoke()
        (Get-DemoInvoke (Find-DemoControl "Settings")).Invoke()

        $disabled = Find-DemoControl "Open in browser"
        if ($disabled.Current.IsEnabled) { throw "Disabled button enabled" }
        try { (Get-DemoInvoke $disabled).Invoke(); throw "Disabled action accepted" }
        catch [System.Windows.Automation.ElementNotEnabledException] {}
        $switch = Find-DemoControl "Start a local server automatically"
        $pattern = $switch.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern)
        $before = $pattern.Current.ToggleState
        $pattern.Toggle()
        $deadline = [DateTime]::UtcNow.AddSeconds(4)
        while ($pattern.Current.ToggleState -eq $before -and [DateTime]::UtcNow -lt $deadline) {
            Start-Sleep -Milliseconds 35
        }
        if ($pattern.Current.ToggleState -eq $before) { throw "Toggle failed" }
        "PASS Windows UI Automation navigation, focus, bounds, dialog, stale and disabled actions, toggle"
    } catch {
        "FAIL $_"
        throw
    } finally {
        Stop-Folo $process
        if ((Split-Path $dir -Parent) -eq [IO.Path]::GetFullPath($tmp).TrimEnd('\') -and
            (Split-Path $dir -Leaf) -like 'folo-uia-*') {
            Remove-Item -LiteralPath $dir -Recurse -Force
        }
    }
}
$tmp = if ($env:FOLO_TEST_TMP) { $env:FOLO_TEST_TMP } else { [IO.Path]::GetTempPath() }
$log = Join-Path $tmp ("folo-uia-" + [guid]::NewGuid() + ".log")
try {
    & .\tools\sandbox-run.ps1 -Command $check.ToString() -TimeoutS 45 -Log $log -Env @{ FOLO_UIA_BINARY = $binary }
} finally {
    if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log }
}
exit $LASTEXITCODE
