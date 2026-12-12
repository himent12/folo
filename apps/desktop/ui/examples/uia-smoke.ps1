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
        $match = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::NameProperty, $Name)
        $deadline = [DateTime]::UtcNow.AddSeconds(6)
        do {
            try {
                $control = $root.FindFirst([System.Windows.Automation.TreeScope]::Children, $match)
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

    function Get-DemoValue($Control) {
        $Control.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
    }
    function Wait-DemoState([scriptblock]$Test, [string]$Failure) {
        $deadline = [DateTime]::UtcNow.AddSeconds(5)
        do {
            if (& $Test) { return }
            Start-Sleep -Milliseconds 35
        } while ([DateTime]::UtcNow -lt $deadline)
        throw $Failure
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
        $info.Arguments = "--scenario run-live --width 1280 --height 900"
        $process = [System.Diagnostics.Process]::Start($info)
        $hwnd = Wait-FoloWindow $process
        if ($hwnd -eq [IntPtr]::Zero) { throw "No demo window" }
        $root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($root.Current.ProcessId -ne $process.Id) { throw "Unexpected window" }

        $chart = Find-DemoControl "Training charts"
        $chart.SetFocus()
        $readout = Get-DemoValue $chart
        Wait-DemoState { $chart.Current.HasKeyboardFocus -and $readout.Current.Value -match "epoch .*mAP50" } "Chart focus or readout missing"
        if (-not $readout.Current.IsReadOnly) { throw "Chart is writable" }
        (Get-DemoInvoke (Find-DemoControl "Overview")).Invoke()
        Wait-DemoState { (Find-DemoControl "Overview").Current.ItemStatus -eq "Current page" } "Overview unavailable"
        $settings = Find-DemoControl "Settings"
        if ($settings.Current.ControlType -ne [System.Windows.Automation.ControlType]::Hyperlink) {
            throw "Expected Settings link"
        }
        $bounds = $settings.Current.BoundingRectangle
        if ($bounds.Width -le 0 -or $bounds.Height -le 0) { throw "Empty bounds" }
        $settings.SetFocus()
        Wait-DemoState { $settings.Current.HasKeyboardFocus } "Missing keyboard focus"

        $prior = Get-DemoInvoke (Find-DemoControl "New run")
        $prior.Invoke()
        $null = Find-DemoControl "Close (Esc)"
        if (Get-DemoControls | Where-Object { $_.Current.Name -eq "Settings" }) { throw "Unblocked background" }
        try { $prior.Invoke(); throw "Stale action accepted" }
        catch [System.Windows.Automation.ElementNotAvailableException] {}
        $name = Find-DemoControl "Run name"
        if ($name.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit -or
            $name.GetSupportedPatterns() -contains [System.Windows.Automation.ValuePattern]::Pattern) {
            throw "Expected private run name"
        }
        $architecture = Find-DemoControl "Architecture"
        $architecture.SetFocus()
        $choice = Get-DemoValue $architecture
        Wait-DemoState { $architecture.Current.HasKeyboardFocus -and $choice.Current.Value -match "^FOLO v[12]$" } "Architecture missing"
        if (-not $choice.Current.IsReadOnly) { throw "Unexpected direct selection edit" }
        $dataset = Find-DemoControl "Training dataset"
        $menu = $dataset.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern)
        $menu.Expand()
        Wait-DemoState { $menu.Current.ExpandCollapseState -eq "Expanded" } "Menu did not open"
        if ((Get-DemoValue $dataset).Current.Value -notmatch "^\d+ of \d+, selected$") { throw "Missing anonymous dataset position" }
        $menu.Collapse()
        Wait-DemoState { $menu.Current.ExpandCollapseState -eq "Collapsed" } "Menu did not close"

        $epochs = Find-DemoControl "Epochs"
        $epochs.SetFocus()
        $value = Get-DemoValue $epochs
        if ($value.Current.IsReadOnly -or -not $epochs.Current.IsEnabled) { throw "Expected writable epochs" }
        $value.SetValue("75")
        Wait-DemoState { $epochs.Current.HasKeyboardFocus -and $value.Current.Value -eq "75" } "Numeric edit failed"
        $slider = (Find-DemoControl "Epochs slider").GetCurrentPattern([System.Windows.Automation.RangeValuePattern]::Pattern)
        Wait-DemoState { $slider.Current.Value -eq 75 } "Slider did not follow edit"
        if ($slider.Current.IsReadOnly -or $slider.Current.SmallChange -ne 5) { throw "Wrong slider metadata" }
        $slider.SetValue(85)
        Wait-DemoState { $value.Current.Value -eq "85" } "Edit did not follow slider"
        (Get-DemoInvoke (Find-DemoControl "Close (Esc)")).Invoke()
        (Get-DemoInvoke (Find-DemoControl "New run")).Invoke()
        $replacement = Get-DemoValue (Find-DemoControl "Epochs")
        try { $value.SetValue("25"); throw "Stale edit accepted" }
        catch [System.Windows.Automation.ElementNotAvailableException] {}
        if ($replacement.Current.Value -eq "25") { throw "Stale edit reached replacement" }
        (Get-DemoInvoke (Find-DemoControl "Close (Esc)")).Invoke()
        (Get-DemoInvoke (Find-DemoControl "Playground")).Invoke()
        $conf = Find-DemoControl "Confidence"
        $conf.SetFocus()
        $range = $conf.GetCurrentPattern([System.Windows.Automation.RangeValuePattern]::Pattern)
        $range.SetValue(0.42)
        Wait-DemoState { $conf.Current.HasKeyboardFocus -and [Math]::Abs($range.Current.Value - 0.42) -lt 0.001 } "Confidence update failed"
        (Get-DemoInvoke (Find-DemoControl "Settings")).Invoke()

        $disabled = Find-DemoControl "Open in browser"
        if ($disabled.Current.IsEnabled) { throw "Disabled button enabled" }
        try { (Get-DemoInvoke $disabled).Invoke(); throw "Disabled action accepted" }
        catch [System.Windows.Automation.ElementNotEnabledException] {}
        $switch = Find-DemoControl "Start a local server automatically"
        $pattern = $switch.GetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern)
        $before = $pattern.Current.ToggleState
        $pattern.Toggle()
        Wait-DemoState { $pattern.Current.ToggleState -ne $before } "Toggle failed"
        "PASS Windows UI Automation navigation, focus, bounds, private edits, dropdown, choices, range, chart, stale and disabled actions, toggle"
    } catch {
        "FAIL $_ at $($_.InvocationInfo.ScriptLineNumber)"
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
