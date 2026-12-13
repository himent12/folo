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
    function Focus-DemoChart([string]$Name) {
        # A new window can scroll to the requested chart while its first controls
        # are still attaching. Reacquire only during initial focus. All readout
        # and navigation assertions below use the same retained provider.
        $deadline = [DateTime]::UtcNow.AddSeconds(6)
        do {
            try {
                $control = Find-DemoControl $Name
                $control.SetFocus()
                Wait-DemoState { $control.Current.HasKeyboardFocus } "No keyboard focus on $Name"
                return $control
            } catch [System.Windows.Automation.ElementNotAvailableException] {
                if ($process.HasExited) { throw "Demo exited" }
            }
        } while ([DateTime]::UtcNow -lt $deadline)
        throw "Chart replaced while focusing $Name"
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

        foreach ($toggle in @("Collapse sidebar", "Expand sidebar")) {
            $live = Find-DemoControl "Training run"
            $infoText = Get-DemoValue $live
            if ($live.Current.ControlType -ne [System.Windows.Automation.ControlType]::Hyperlink -or
                -not $infoText.Current.IsReadOnly -or
                $infoText.Current.Value -notmatch '^epoch \d+ of \d+, \d+% complete, .+ left$' -or
                $live.Current.ItemStatus -notmatch '^epoch \d+ of \d+, \d+% complete, .+ left$') {
                throw "Training link or progress missing before $toggle"
            }
            $null = Get-DemoInvoke $live
            (Get-DemoInvoke (Find-DemoControl $toggle)).Invoke()
            if ($toggle -eq "Collapse sidebar") { $null = Find-DemoControl "Expand sidebar" }
            else { $null = Find-DemoControl "Collapse sidebar" }
        }
        $chart = Focus-DemoChart "Training charts"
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
        if ((Get-DemoValue $dataset).Current.Value -notmatch "^\d+ of \d+, selected, \d+ images, \d+ training, \d+ validation, \d+ classes$") { throw "Missing dataset description" }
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
        $modelValue = (Get-DemoValue (Find-DemoControl "Model")).Current.Value
        if ($modelValue -notmatch "^\d+ of \d+, selected, folo2?-[nsmlx], \d+ pixels, (NMS|end-to-end)(, mAP \d+\.\d+)?$") { throw "Missing model description" }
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
        Stop-Folo $process

        $info.Arguments = "--scenario model+pr-focus --width 1280 --height 900"
        $process = [System.Diagnostics.Process]::Start($info)
        $hwnd = Wait-FoloWindow $process
        if ($hwnd -eq [IntPtr]::Zero) { throw "No chart window" }
        $root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($root.Current.ProcessId -ne $process.Id) { throw "Unexpected chart window" }
        $pr = Focus-DemoChart "Precision and recall"
        $cursor = Get-DemoValue $pr
        [FoloDrive]::Key($hwnd, 0x24, 0)
        Wait-DemoState { $cursor.Current.Value -match '^Recall 0\.00\. All classes precision \d\.\d{3}\.' } "Missing precision reading"
        [FoloDrive]::Key($hwnd, 0x27, 0)
        Wait-DemoState { $cursor.Current.Value -match '^Recall 0\.01\.' } "Precision reading did not follow navigation"
        $curve = Find-DemoControl "Class curve 1"
        if ((Get-DemoValue $curve).Current.Value -notmatch '^AP50 .+, AP50 to 95 .+, precision .+, recall .+\. Not pinned\.$') { throw "Missing class metrics" }
        (Get-DemoInvoke $curve).Invoke()
        Wait-DemoState { (Find-DemoControl "Class curve 1").Current.ItemStatus -match '\. Pinned\.$' } "Class curve did not pin"
        Stop-Folo $process

        $info.Arguments = "--scenario model+matrix-focus --width 1280 --height 900"
        $process = [System.Diagnostics.Process]::Start($info)
        $hwnd = Wait-FoloWindow $process
        if ($hwnd -eq [IntPtr]::Zero) { throw "No model window" }
        $root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($root.Current.ProcessId -ne $process.Id) { throw "Unexpected model window" }
        $grid = Focus-DemoChart "Confusion matrix"
        $cell = Get-DemoValue $grid
        if (-not $cell.Current.IsReadOnly -or $grid.Current.HelpText -notmatch "Rows are actual classes") { throw "Unexpected matrix pattern or help" }
        # The harness only sends keys to the process window on this private desktop.
        [FoloDrive]::Key($hwnd, 0x27, 0)
        Wait-DemoState { $cell.Current.Value -match '^Actual class 1, predicted class 1\. [0-9,]+, [0-9]+%' } "Matrix count or share missing"
        [FoloDrive]::Key($hwnd, 0x27, 0)
        Wait-DemoState { $cell.Current.Value -match '^Actual class 1, predicted class 2\.' } "Matrix readout did not follow navigation"
        Stop-Folo $process

        $info.Arguments = "--scenario label-job+image-error --width 1280 --height 900"
        $process = [System.Diagnostics.Process]::Start($info)
        $hwnd = Wait-FoloWindow $process
        if ($hwnd -eq [IntPtr]::Zero) { throw "No labeling window" }
        $root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($root.Current.ProcessId -ne $process.Id) { throw "Unexpected labeling window" }
        $retry = Find-DemoControl "Retry image"
        if ((Find-DemoControl "Add box").Current.IsEnabled -or (Find-DemoControl "Approve & next").Current.IsEnabled) {
            throw "Unavailable image allowed editing or approval"
        }
        [FoloDrive]::Key($hwnd, 0x41, 0)
        (Get-DemoInvoke $retry).Invoke()
        Wait-DemoState { (Find-DemoControl "Add box").Current.IsEnabled -and (Find-DemoControl "Approve & next").Current.IsEnabled } "Retry did not restore image controls"
        # The first frame can still be attaching the image and its review controls.
        Wait-DemoState {
            try {
                $row = Find-DemoControl "Annotation 1"
                $box = Get-DemoValue $row
                if ($box.Current.Value -notmatch "^Class \d+, \d+\u00d7\d+ pixels, not selected$" -or
                    -not $box.Current.IsReadOnly) { throw "Incorrect annotation readout" }
                (Get-DemoInvoke $row).Invoke()
                $true
            } catch [System.Windows.Automation.ElementNotAvailableException] { $false }
        } "Could not select annotation"
        Wait-DemoState { (Find-DemoControl "Annotation 1").Current.ItemStatus -match ", selected$" } "Selection failed"
        $nextClass = if ((Find-DemoControl "Annotation 1").Current.ItemStatus -match "^Class 2,") { 1 } else { 2 }
        $oldClass = Get-DemoInvoke (Find-DemoControl "Class $nextClass")
        (Get-DemoInvoke (Find-DemoControl "Annotation 2")).Invoke()
        Wait-DemoState { (Find-DemoControl "Annotation 2").Current.ItemStatus -match ", selected$" } "Second annotation not selected"
        try { $oldClass.Invoke(); throw "Stale class action accepted for a different annotation" }
        catch [System.Windows.Automation.ElementNotAvailableException] {}
        (Get-DemoInvoke (Find-DemoControl "Annotation 1")).Invoke()
        Wait-DemoState { (Find-DemoControl "Annotation 1").Current.ItemStatus -match ", selected$" } "Reselection failed"
        $selected = Get-DemoInvoke (Find-DemoControl "Annotation 1")
        (Get-DemoInvoke (Find-DemoControl "Class $nextClass")).Invoke()
        Wait-DemoState { (Find-DemoControl "Annotation 1").Current.ItemStatus -match "^Class $nextClass," } "Reclassification failed"
        try { $selected.Invoke(); throw "Stale annotation action accepted" }
        catch [System.Windows.Automation.ElementNotAvailableException] {}
        "PASS Windows UI Automation navigation, focus, bounds, private edits, dropdowns, choices, range, chart, class curves, matrix navigation, image retry, annotation editing, stale and disabled actions, toggle"
    } catch {
        "FAIL $_ at $($_.InvocationInfo.ScriptLineNumber) ($($_.Exception.GetBaseException().GetType().Name))"
        throw
    } finally {
        Stop-Folo $process
        if ((Split-Path $dir -Parent) -eq [IO.Path]::GetFullPath($tmp).TrimEnd('\') -and
            (Split-Path $dir -Leaf) -like 'folo-uia-*') {
            Remove-Item -LiteralPath $dir -Recurse -Force
        }
    }
}

# Dot-sourcing loads the client for the isolated process without starting another sandbox.
if ($MyInvocation.InvocationName -eq ".") { return }
$tmp = if ($env:FOLO_TEST_TMP) { $env:FOLO_TEST_TMP } else { [IO.Path]::GetTempPath() }
$log = Join-Path $tmp ("folo-uia-" + [guid]::NewGuid() + ".log")
try {
    # Pass only the entry point. Encoding the whole client exceeds the Windows command-line limit.
    $run = {
        . $env:FOLO_UIA_CLIENT -Exe $env:FOLO_UIA_BINARY
        & $check
    }
    # Isolated desktops can spend two seconds per UIA action waiting for input idle.
    & .\tools\sandbox-run.ps1 -Command $run.ToString() -TimeoutS 150 -Log $log -Env @{
        FOLO_UIA_BINARY = $binary
        FOLO_UIA_CLIENT = $PSCommandPath
    }
} finally {
    if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log }
}
exit $LASTEXITCODE
