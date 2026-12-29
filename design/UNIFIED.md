# One look: what Studio and Desktop share, screen by screen

FOLO Studio (`apps/studio/`) and FOLO Desktop (`apps/desktop/`) grew up in separate design rounds. They share `tokens.json`,
but each made its own choices about layout, charts and status, so the same run looked like two products. This file
is the one design both apps are built against. For every place where they differed it names the version that won
and why. `README.md` (this folder) stays the reference for tokens, type and colour; `apps/studio/DESIGN_DIRECTION.md` and
`apps/desktop/DIRECTION.md` keep each app's detail and must not contradict this file.

Both apps support labeling and comparisons. Studio also has phone layouts and an in-browser runtime. Desktop
has native window controls and local file access. Use the same type, spacing and colour roles for those features.

Sizes are logical px. "Both" means both apps change; otherwise the app named after the arrow changes.

## 1. Shell

| Part | The one look | From | Changes |
|---|---|---|---|
| Sidebar | 232 wide, `bg.panel`, the logo lockup at the top | both | none |
| Nav rows | 36 high, 44 for touch. Workspace holds Overview, Datasets, Runs and Models. Tools holds Benchmarks, Playground, Labeling, World Models and RL | both | A bar, accent icon and semibold label on `accent.muted` mark the current section |
| Nav icons | Use the paths in `artwork.json` for both sidebars and the palette destinations | both | The same 18 px symbols when collapsed |
| Runs badge | The number of training and queued runs at the right end of the Runs row: lime text on `accent.muted`, 20 high | Desktop | → Studio |
| Live run | A shortcut above Settings shows the run name, percentage and progress rail, plus time remaining where available. The collapsed sidebar keeps the percentage and rail | both | Opens the run from any screen |
| Foot | One connection link with the source and version, plus a collapse button where available | both | Show the connection state in compact mode too |
| Top bar | 48 px, 56 px for tablet touch. Breadcrumbs on nested pages, search, shortcuts and theme controls on the right | both | Desktop keeps the native window controls |
| New run | The lime primary of Overview and Runs, and a palette command. Never in the top bar | Desktop | → Studio |

Studio uses an icon sidebar at 768–1279 px. Phones keep the title and back action in the top bar and use a
bottom tab bar for navigation.

## 2. Parts every screen uses

**Page header.** Use a semibold title and a single line of current facts in `text.secondary`, separated by " · ".
Studio uses `2xl` type for the title. Place actions at the right, with at most one lime primary. When a filter or
search narrows a list, show the count under the table ("3 of 10 runs").

**Detail header.** The name, then its status badge on the same line, then one meta line. Actions at the right.
*From Desktop → Studio* (its badge sat on a row above the title). A server id (`run_7d1e`) is not in the header:
it is in the Config panel's header. Rare or destructive actions sit in a "…" menu where the app has one
(Studio); Desktop keeps them as secondary buttons.

**Status.** One glyph per state, the shape carrying the meaning so colour is never the only cue: queued a hollow
ring, running a ringed lime dot, completed a check, failed a cross, stopped a square. Use the status hue on the
glyph and a medium-weight label beside it. Studio also colours live, completed and failed labels. Detail headers
put the pair in a 20 px pill with the corresponding muted fill.

**Outcome line.** A run or entry that failed, was stopped, or finished with a warning explains itself in one
callout under the header: the cause, the server's words, what to do. A run that completed without a problem shows
no callout: its facts are the KPI tiles and its next steps are the header's buttons (Open model is the primary).
*Callout from both; no completed banner from Desktop → Studio.*

**Panel.** Use `bg.panel`, a 1 px edge, radius `lg` and a 16 px body. The header is at least 44 px in Studio and
40 px on Desktop. Use a semibold `md` title, an optional `sm` qualifier, controls at the right and a hairline
below the header.

**KPI strip.** One panel cut into tiles by hairlines. A tile: its label in `sm` `text.secondary`, the value in
`2xl` (24) 600, its unit and the secondary part of the value ("img/s", "/ 100", the "m" and "s" of a duration) in
`sm` `text.tertiary` on the value's baseline, one caption line in `sm` `text.secondary`. The slash of a pair
("0.849 / 0.762") sits between two full-size values, in `text.tertiary`. At most one tile per page holds a `3xl`
(32) value outside the live Overview, where the four training figures share a scale. Keep facts visible in full.

**Tables.** Standard single-line rows are 40 px in Studio and 36 px on Desktop. Use `sm` `text.secondary` for
headers, with a chevron for sortable columns. The
first column is the row's name in `text.primary` 500. Numbers are tabular and right-aligned: the one a list is
ranked by in `text.primary` 500, the rest in `text.secondary`. A second fact gets its own column, never a second
line. A name is never cut while a less important column has room: when a table does not fit its width, whole
columns leave, the least important first, and their facts stay in the row's tooltip and on the detail page.
*Both already said this; the screens in §4 that still had two-line rows change.*

**Progress.** A 2 px rail, lime only while the run is live, `text.tertiary` otherwise, then "42 / 100" with
spaces. *Rail from Studio → Desktop (its table bars were 4 px); spacing from Desktop → Studio.*

**Segmented control and tabs.** A segmented control (a filter, a view option) is one outlined track, 28 high;
its items in `sm` regular, the chosen one `text.primary` 500 on a raised fill with a hairline, a count after a
label in `text.tertiary`. *From Desktop → Studio.* A page's sections (Images / Statistics, Leaderboard / Plan /
Loops) are underline tabs with their counts. *From Studio → Desktop* (its benchmark page used a segmented
control for sections).

**Buttons.** Use 28 px height by default and larger targets for page actions and touch. Secondary actions use a
raised fill and a hairline. The primary uses `accent.solid` with `accent.on` for its label.

**Names and identifiers.** An architecture (`folo-s`) is a name: sans, like a run's or a model's name. Mono is
for paths, file names, server ids, commands and logs. *From Desktop → Studio* (it set architectures in mono, which
put a second typeface into every table).

## 3. Charts

**Colour.** A run's charts use the series hues, the same hue for the same quantity everywhere: mAP50-95 sky with
the page's one area fill, mAP50 amber dashed; precision magenta, recall teal dashed; learning rate neutral; loss
as in `README.md` (total ink, box amber, cls violet dashed, dfl teal dotted). *From Desktop → Studio* (its single
run charts were ink only). In a comparison hue still belongs to the run (Studio's Compare), and precision-recall
curves keep the rule below.

**Marks.** The best epoch is a hollow ring in `text.primary` on its series; the legend says "○ best 0.656 @ 41".
While a run is live, the end of a chart's first series (mAP50-95, total loss, precision, the learning rate) is a
filled lime dot, one per chart; every other series ends in a dot of its own hue. A completed run's lines all end
in a dot of their hue, a stopped run's in a square, a failed run's in a cross. So lime on a chart always means
now. *From Studio → Desktop* (it drew the best as a lime dot, which read as the live point).

**Y axis.** A 0–1 metric runs from 0 to its highest value plus headroom, with 3 to 5 round gridlines, never a
fixed 0–1 with the top third empty; an axis zoomed under 0.25 says so. *From Studio → Desktop.* Ticks are `xs`
Geist, tabular.

**X axis.** Studio links the epoch across the run charts so the same inspection point updates all readouts.
Desktop keeps the cursor in one chart. The four charts form one Tab stop, with ← / → for epochs and ↑ / ↓ for
charts. During training, **All N** shows the planned schedule with the remaining region shaded. **So far** fits
the available measurements. Studio starts on So far in Overview and All N on the run page.

**Frame.** The panel header holds the title and, at the right, a qualifier ("per epoch", "log scale"). The legend
row under it is the readout: the latest values at rest, the cursor's while inspecting. Events ("close mosaic",
"failed during epoch 3") are labels in one band over the plot: the cross at a failed line's end says that it
failed, the label says in which epoch. The plot is an inset well (`bg.inset`). Loss lines are named at their ends
where there is room (Studio's direct labels). *Both.*

**Precision-recall.** Every class a thin context line, the mean in ink, a hovered or pinned class in its class
hue. One rule at 3 classes and at 80. *From Studio → Desktop* (it drew every class in its hue).

**Confusion matrix.** Use one luminance ramp, the share in each cell, "Most confused" and "Most missed" lists
beside it, and a Row % / Counts switch in the header. Studio chooses light or dark label ink against the active
palette's ramp for both the matrix and benchmark heatmaps. In Desktop, page the two axes separately,
keep **Missed** and the false-positive row visible and show exact values above the grid. Row percentages
always use the full row, including classes on other pages. Studio keeps column labels and the current
reading in view as the rows scroll. A ranked error opens the exact cell, including rare classes that
usually belong to **Other**. The **Other** diagonal breaks out correct predictions and mistakes between
grouped classes. The background row gives the share of false detections. In Desktop, use matching class
numbers in the curve table, matrix readout and accessibility descriptions. Arrow keys keep control of
the reading until the pointer moves or a new cell is selected. Phones start with ranked lists.
**Back to lists** returns focus to the original row.

## 4. Screens

**Overview.** An empty workspace offers a first dataset and a guided path to training. Both apps show the
same local photo with a **Show boxes** switch for its three example annotations. Keep the next action beside
the photo on wide screens. Studio offers demo data explicitly when the server is unavailable.

On a live workspace, put the run name, badge, dataset, architecture, device and Open run action in one header
above a progress rail. The header and rail are 56 and 4 px in Studio, 52 and 3 px on Desktop. Four metrics
(Epoch, mAP50-95, Throughput, Time left) form a 2 × 2 block beside the validation chart, or a row above it
at smaller widths. Place machine meters where the server provides them. Studio also shows active labeling,
benchmark and loop jobs. Below, pair Recent runs with Best models by evaluation dataset, followed by Datasets.

**Runs.** Columns: Run, Architecture, Dataset, Status, Progress, Best mAP50-95, Trend, Duration, Created. The
trend is a 96 × 20 sparkline of mAP50-95, neutral, with a lime end dot while live. Studio's compare checkboxes
remain visible and brighten on hover, focus or selection. On a narrow window whole columns leave before a
name is cut (§2, Tables): Trend and Duration first, then Created, the architecture and dataset last. *Single-line
rows and columns from Desktop → Studio; the trend from Studio → Desktop.*

**Run.** Header as §2. Then, top to bottom:
1. One KPI strip of five tiles: Epoch (with the progress rail), mAP50-95 (the change against the last epoch, the
   best), Precision / Recall, Throughput (with its sparkline), Time left (Duration when the run has ended).
   Studio phones put time and elapsed duration on one line. Desktop moves secondary actions below the title
   in compact windows. While inspecting a Desktop chart, show the epoch for that chart and label adjacent
   readings as the latest values.
2. Validation mAP (three fifths) beside Training loss (two fifths), plots 220 high.
3. Precision / Recall beside Learning rate, in the same three fifths and two fifths so the gap between the
   panels runs straight down, plots 140 high. Studio's Learning rate panel has an LR / Throughput switch, which
   keeps the throughput history its old metric tab showed.
4. Validation samples (two thirds) beside Per class (one third): Both / Predicted / Truth and the epoch picker
   in the samples' header, and the confidence slider there too where it fits (otherwise in the line under the
   header, beside the key); the per-class table with each class's change since the last epoch.
5. Logs (two thirds, with the level filter) beside Config (one third, the server id and Copy command in its
   header).

Rows 2 to 5 stack on a narrow window (Studio below its 1024 px tier, Desktop below 1120 px). On a phone the page is
the KPI tiles, Validation mAP and Training loss, then Studio's section picker with the rest. *Rows 1 to 3 from
Desktop → Studio (its KPI tabs and single chart go); rows 4 and 5 from Studio → Desktop (it had a samples strip, a
full-width log and a three-column config, and no per-class table).*

**Datasets.** A card shows a 2 × 2 mosaic with boxes, name, image and class counts, format and a class-balance
strip. In Studio, a four-card grid uses pairs when space permits. A Grid / List selector on tablets and larger
screens offers a compact table without downloading the mosaics. Keep search, format filters and the chosen view
when returning from a dataset.

**Dataset.** Header: the name, the format tag, one meta line (path, splits, classes, when added). Then the tabs
with their counts ("Images 2,400", "Statistics · 3 findings"). Images: one toolbar (the split filter with
counts, the class picker, the result count; Boxes and the S / M / L size at the right) and the grid straight
under it. Statistics: the health line, the KPI strip, class balance, the two histograms. *From Studio → Desktop*
(its KPI strip sat above the tabs and pushed the images down; its class chips row does not hold 80 classes; its
size slider becomes S / M / L). Desktop keeps Fit / Fill.

**Models.** Rows grouped under a 32 px head per evaluation dataset, since scores rank only on the same data; the
best of a group carries a "best" or "joint best" label before its score. Columns include Model, Architecture, Classes, Size,
mAP50-95, mAP50, Source run, Created. *Grouping and single-line rows from Studio → Desktop (its rows were two
lines, ungrouped); the shorter column list from Desktop → Studio (Params, GFLOPs and Started from are on the
model's page).*

**Model.** Header as §2 (Export, and Try in Playground as the primary). A KPI strip of five tiles: mAP50-95 at `3xl`
and twice the width, mAP50, Precision / Recall, Parameters (GFLOPs as its caption), File size. Then one
Precision-recall panel: the plot on the left seven twelfths and the per-class table on the right five (Class, AP50,
AP50-95, Precision, Recall, and Instances where the app has the counts), the table being the plot's legend: hovering
a row isolates its curve, a click pins it. Where the panel is too narrow for both (under about 1100 px in Studio,
940 px in Desktop) the table goes under the plot rather than squeeze it. Then the confusion matrix panel (§3). Then
Details, a full-width panel of facts in three columns (architecture, input size, how it was trained, where its
weights came from, what it was evaluated on, its id, its measured and reference latency). *Strip and the
plot-with-its-legend panel from Desktop → Studio (its separate Per class panel and sticky Details rail go); the
wider class table, the curve colours, the matrix and the Details facts from Studio → Desktop.*
Offer a confidence threshold only if validation found a useful operating point. When every F1 score
is zero, explain why there is no recommendation and keep **Try in Playground** available. When the
global threshold is useful, classes with no correct detections inherit it. Apply this rule to imported
validation results too. Keep explicit manual overrides intact. In Desktop, **Try in Playground**
keeps the current settings. The precision–recall panel offers a separate action to apply best F1 or calibrated cutoffs.

**Benchmarks.** The list shows the benchmark, image source, image and class counts, conditions, entries,
leader and date. Studio keeps the source name and kind together in the Images from column and omits a redundant
kind for generated scenes. In compact rows the source can wrap. The leaderboard aligns confidence intervals on
one scale. Phones retain a numeric mAP50–95 and 95% interval. Desktop pairs them in one column.
Both clients show the total out of 100 and individual axes from 0 to 1. Changing the baseline preserves
series colors and line patterns. Studio comparison plots support pointer, touch and keyboard readouts.
Show how many boxes each entry graded when the samples differ. Plot calibration error directly, with
smaller values indicating closer agreement between confidence and accuracy.

**Playground.** One screen without scrolling at 1280 × 800. Header: title, one line, Open image. Left: the image
panel, as tall as the window allows, its 40 px header holding the file, the timing, the count shown and the zoom
controls. Right, a 320 px rail in this order: Model and Run on; Thresholds (Confidence, and Overlap and Max
detections where the model uses them, their explanations as tooltips); the Labels / Scores / Ground truth switches;
Detections (class, size, a confidence bar and its value; Studio's Classes filter and JSON as further tabs of this
section; selecting a row selects its box); Timing. Studio docks zoom below the image on phones and below both
images in comparison mode. Keep A/B captions outside the image and the split handle inside the stage, even
at 0% and 100%. Measure the split across the visible image, excluding the gutters. Keep both panes aligned
when panning by keyboard or pointer. Show signed detection counts in neutral ink. More boxes can mean
more false positives. Keep the inspected model’s name and confidence setting beside its results.
In Desktop, **Inspect** in either pane opens that model’s detections and focuses the first result.
Keep the overlay toggles and the **Setup** and **Results** shortcuts above the scrolling comparison controls.
*Arrangement from Desktop →
Studio (its model picker sat in the page header, and the detections table under the image made the page two screens
long).* Studio's phone layout keeps the bottom sheet, a labeled Replace action by the image and one Export
menu for PNG and JSON. Selected boxes have handles and a halo so adjacent labels can stay legible.

**Settings.** Keep the settings themselves in a centred column up to 880 px wide. In Studio, sticky section links
sit in a left rail at 1280 px and above, a scrollable strip on tablets and a section picker on phones.
Desktop pins a Jump to row above the sections offered by the server. Each section is a panel with
row labels and descriptions opposite their controls. Appearance includes Dark / Light / System, a theme per mode
with colour swatches in Studio, and custom themes (Studio imports files, Desktop reads a folder).
Measured throughput is a table (Device, Architecture,
Image size, Batch, Precision, the figure, its range where measured, Source, Updated) with Training / Inference
in the panel's header.

**New run.** Each app keeps its own container: Studio a page with the sticky summary rail, Desktop a dialog.
Both use the shared fields, segmented controls and buttons. Desktop keeps the model, image size, batch and
compute target visible while the form scrolls.

**Labeling and World Models.** Keep progress, the selected item and the next action visible while editing boxes
or inspecting episodes. Use the same horizon measurements in World Models run and evaluation reports, and
align branch previews to the same step. On touch screens, Studio lets a swipe scroll until the user chooses
**Draw**. Both apps protect the draft and pause editing and approval while an image is unavailable.
Require a fresh key press for each approval. In Desktop, **Add box** focuses the canvas for arrow-key edits. Shortcuts keeps help nearby and
compact windows have jumps between review and agent controls. In Studio, the World Playground shows when
the live frame has keyboard focus. Escape moves focus to Keyboard controls. Both apps label the last good
image with its own step if the next frame fails to load. Reset clears the image. Both apps can retry the same
frame without sending another action. Label the reciprocal of the latest step latency **Est. steps/s**.

**RL.** Both apps organize the RL workspace around the same flow: selecting or registering a base model (detector,
world model, Omni, or prior RL policy), generating procedural environments with a coding agent (Claude Code, Codex, or
Antigravity) or picking built-in/saved environments with visual previews, launching multi-environment RL training with a
live SSE progress/metrics monitor, and managing saved `.folo` policies.

## 5. What does not change

- Both apps read their palette and radii from `tokens.json`. Detection geometry stays square.
- Studio's tiers (`README.md`, Layout tiers) and its phone concepts.
- What each screen can do. This is a change of look and arrangement; no action, field or fact is removed from
  an app except where §4 says where it moved.
