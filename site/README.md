# FOLO docs site

A static documentation site generated from the repository's Markdown: `docs/*.md` and `README.md` (the landing page).
The Markdown stays the single source of truth; nothing here is copied by hand, and the
site is rebuilt from it on every build. It is not deployed anywhere yet: build it and serve it locally.

```sh
cd site
npm ci
npm run dev        # http://localhost:5173, regenerates and reloads when a source Markdown file changes
npm run build      # the static site in site/dist
npm run preview    # serves site/dist on http://localhost:4173
npm run check      # TypeScript, every link/anchor/image in Markdown & llms.txt, and orphaned docs (in memory)
npm run check:detectors # after build, test the interactive comparison with installed Chrome
npm run check:charts # check all figure labels in installed Chrome (Geist, system-ui and Arial)
npm run shoot      # screenshots of the built site into site/shots (installed Chrome via playwright-core)
```

`site/dist` is plain static files with relative URLs, so any static file server works too (for example
`python -m http.server -d dist`), from any folder or subpath.

The site workflow runs both browser checks after building. Runners without Chrome install Playwright's headless
Chromium. To use it locally, run `npx playwright-core install --only-shell chromium` here and set
`FOLO_SHOOT_BROWSER=chromium` for the two checks.

## Compare detectors offline

On the built site, choose **Save an offline copy (HTML)** under the interactive chart.
To get the same file from GitHub, sign in and open the latest successful
[site build on main](https://github.com/himent12/folo/actions/workflows/site.yml?query=branch%3Amain+event%3Apush).
Under **Artifacts**, [download](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)
`folo-detectors`, unzip the archive and open `folo-detectors.html` in your browser.

To build it yourself, run `npm ci` and `npm run build` here, then open `dist/folo-detectors.html`.
Share that one file to keep the interactive plot, sortable table and both exports from the
benchmark guide. It follows the system theme, uses local fonts and works without a network connection.
The link to the full [methodology](../docs/BENCHMARKS.md#current-detector-downloads) opens GitHub.

## What it does
- **Pages.** Every `docs/*.md` becomes a page at `<name>/` (`docs/AGENT_COOKBOOK.md` → `agent-cookbook/`). The sidebar
  groups and labels are in `scripts/config.ts` (`NAV`); a doc missing from `NAV` fails the build.
- **Landing page.** The generator uses the title, opening paragraph, example paragraph and standalone image in
  `README.md` for the hero. Keep them in that order. It also uses the highlights,
  "Why FOLO: the numbers" (from docs/BENCHMARKS.md and docs/OMNI.md), "World models" (docs/WORLD.md),
  the quickstart, Studio and Desktop with the first screenshot in each section, agent setup, the docs index
  (with the README's docs table as blurbs) and project status.
  Renaming one of those README headings fails the build rather than silently dropping a section.
- **Links.** Relative links are written for GitHub (`../docs/CLI.md#onnx-export`). The generator resolves each one
  against the repository: a page becomes its site URL and its `#anchor` is checked against that page's headings
  (GitHub-style ids, github-slugger); any other existing file or folder links to GitHub; anything else is an error.
  Plain mentions of a page in prose or inline code (`docs/MODEL.md`) become links too. Path case is checked exactly,
  so a link that only works on Windows fails here as well.
- **Images per theme.** A `<picture>` with a dark `<source>` and a light `<img>` (how the README's charts and logo
  follow GitHub's theme) becomes one image per theme, shown by the site's own theme, so the switch in the top bar
  changes the charts too. The README figures include a narrow source for screens up to 639 px wide.
  The browser picks that size within each theme, even when the site overrides the system theme.
- **Detector comparisons.** [The benchmark guide](../docs/BENCHMARKS.md#compare-detectors) and
  the expandable download comparison on the landing page show a plot and a sortable data table.
  Readers can switch score, cost, YOLO26 head and FOLO edge refinement. The initial view compares
  FOLO v2 with refinement against YOLO26’s default end-to-end head. Differences compare FOLO with
  YOLO26 at the same model size. Select any detector to compare all rows against it. Save the current
  plot as SVG or all metrics for the four displayed configurations as CSV.
  The table offers the same information by keyboard.
  The site embeds only the [scores and costs](../tools/charts/data.json) and [timing summaries](../bench/baselines/README.md#matched-prediction-latency)
  in those pages. The static picture remains available without JavaScript and in print.
- **Search.** A prebuilt index (`search.json`, one entry per H2/H3 section) is fetched on first use and searched in
  the browser; no service. Open it with `/` or Ctrl+K (⌘K), move with ↑ ↓, open with Enter.
- **Reading aids.** A per-page table of contents that tracks the section being read (inline and collapsible below
  1200 px), copy buttons on code blocks, heading anchor links that copy the section URL with toast feedback, build-time
  highlighting (shiki), previous / next links, links to the GitHub source file and raw Markdown copy, and roadmap
  status markers for `- [x]` / `- [~]` / `- [ ]`.
- **For agents.** `llms.txt` (the repository's llms.txt with its links pointed at the site), `llms-full.txt` (every
  page's Markdown in one file) and the raw Markdown of each page at `md/<repository path>`.
- **Theme.** Colours, type, spacing, radii and motion come from `design/tokens.json`, the tokens Studio and Desktop
  use, generated into CSS variables at build time (`scripts/tokens.ts`; the same variable names as Studio). With no
  saved choice the site follows the system's light or dark setting; the top-bar button cycles between system, light and
  dark and remembers it.
  Fonts are the self-hosted Geist and Geist Mono from `design/fonts`. Highlighting colours use the tokens' status
  `text` colours (and `--chart-text-5` for functions) on dark `--bg-inset` and light `--bg-app` code surfaces, meeting
  WCAG AA across both themes.
- **Layout.** Three columns from 1200 px, no side table of contents below that, and below 960 px the sidebar becomes
  a drawer. Every control has a visible focus ring, there is a skip link, and wide tables and code blocks become
  keyboard-scrollable regions with directional edge cues when they overflow.

## Where things are
```
scripts/standalone.ts   export the comparison to a self-contained HTML file
scripts/detectors.ts  compact detector scores, costs and CPU timing summaries at build time
scripts/check-detectors.ts  exercise all score/cost pairs, controls, SVG, CSV and fallback without a server
src/detectors.ts      comparison controls, sorting, reference deltas and CSV export
src/figure.ts         self-contained SVG export of the selected comparison and its values
src/scatter.ts        responsive plot with directly labeled models
src/styles/detectors.css  layout, controls, marks and print fallback for both versions
scripts/check-charts.ts   check the generated SVG labels for clipping and overlap in Chrome
scripts/config.ts     sources, sidebar groups (NAV), URL scheme
scripts/generate.ts   Markdown -> .gen/ (pages, search.json, llms*.txt, media); throws on any broken link
scripts/markdown.ts   markdown-it setup: heading ids, highlighting, copy buttons, tables, status markers
scripts/links.ts      link and image resolution and checking
scripts/media.ts      intrinsic image sizes (PNG, JPEG, WebP), so every <img> gets width and height
scripts/landing.ts    the landing page from README.md
scripts/layout.ts     the HTML shell (top bar, sidebar, table of contents, search dialog)
scripts/tokens.ts     design/tokens.json -> CSS variables and @font-face rules
scripts/check.ts      `npm run check`
scripts/shoot.ts      `npm run shoot`
src/main.ts           the client: theme switch, mobile navigation, search, contents tracking, copy buttons
src/search.ts         search over the prebuilt index (search.json), loaded on first use
src/styles/           base, layout (the shell and its tiers), prose (rendered Markdown), landing, search
vite.config.ts        runs the generator; .gen/ is Vite's root, dist/ the output
```
`.gen/`, `dist/` and `shots/` are generated and ignored by git.

CI's `site` workflow (`.github/workflows/site.yml`, docs/CI.md) runs on every pull request and push to `main` (with no
`paths` filter): it runs `bash tools/file-size.sh`, `node tools/charts/render.mjs --check`, `npm ci && npm run check &&
npm run build`, `npm run check:charts`, and `npm run check:detectors`, and uploads `site/dist/folo-detectors.html` as
the `folo-detectors` artifact on pushes to `main`.

## Adding a page
1. Write the Markdown file under `docs/`. Its H1 is the page title and its first
   paragraph the page description. Links are relative, GitHub-style, with the exact path case.
2. Add it to `NAV` in `scripts/config.ts` under the right group with a short sidebar label; the build fails while a
   doc is missing from `NAV`.
3. Link it from the Docs table of the root `README.md` (the landing page's docs index) and from `docs/README.md`,
   the docs grouped by task, and give it its entry in `llms.txt`.
4. Run `npm run check` here: it fails on a broken link, anchor or image.

Related: the [root README](../README.md), [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md), and
[design/README.md](../design/README.md) for the tokens the site's theme is generated from.
