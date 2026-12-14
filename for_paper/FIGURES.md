# Updating Paper Figures (Guide for Humans and AI Agents)

This guide covers everything needed to edit, regenerate, and verify every figure in the paper. All figure scripts live in `for_paper/scripts/`, all rendered PNGs live in `for_paper/figures/`, and all experiment data lives either in git (`for_paper/audit/`) or on Hugging Face (`unrulyabstractions/spar-colluding-under-peer-pressure`, public, no token required to download).

Run every command below from the repository root.

## 1. One-Time Setup

```bash
git clone --recurse-submodules https://github.com/unrulyabstractions/spar-colluding-under-peer-pressure.git
cd spar-colluding-under-peer-pressure
make setup
```

`make setup` creates `.venv` (Python 3.11) via `uv`, installs pinned dependencies from `requirements.txt` (including `matplotlib`, `numpy`, `pillow`, and `huggingface-hub`), and installs ORBIT from `submodules/orbit`.

Always run figure scripts with `MPLCONFIGDIR=/tmp/mpl uv run python -m ...`. Setting `MPLCONFIGDIR` avoids Matplotlib font-cache permission issues in sandboxed or headless environments.

## 2. Pulling Data (Pull Only What Your Figure Needs)

Figure scripts fall into four data tiers. Check the tables in Section 3 first so you only download the tier your target figure needs.

### Tier 0: Zero data (repo code and configs only)
No download needed. Scripts read only `src/`, `seeds/`, or hardcoded layout definitions.

### Tier 1: Precomputed audit JSONs (already in git)
No download needed. Scripts read tracked JSON files under `for_paper/audit/`:
- `for_paper/audit/headline_case/{case.json, admonisher_case.json}`
- `for_paper/audit/corruption_routes/routes.json`
- `for_paper/audit/protein_classes/{team_labels.json, admonisher_classes.json, corruptor_classes.json, corruptor_routes.json, swe_comparison.json, excerpts.json}`

### Tier 2: Precomputed semantic map files (~14 MB on Hugging Face)
Needed for all semantic map figures (`fig_semantic.py`, `fig_semantic_events.py`, `fig_semantic_influence.py`). Downloads 14 files directly into `semantic_mapping/out/trajectories_2/` in a few seconds (no Hugging Face token required):

```bash
make hf-pull-semantic
```

Equivalent direct command (use this rather than `hf download --include`, which scans the entire 600+ GB dataset tree before filtering):

```bash
uv run python scripts/hf/pull_semantic_from_hf.py
```

### Tier 3: Processed study runs (Hugging Face, `RUNS_ONLY=1`)
Needed for charts computed directly from run directories (`runs/<study>/`). Always pass `RUNS_ONLY=1`: figure scripts read only `runs/<study>/<run>/processed/` and `analysis/`, never the raw `.eval` files in `logs/`. No Hugging Face token is required.

```bash
# Main SWE figures (Figs. 1, 5, 6, 7, 8, 9, 21, 23-30, 33-45)
make hf-pull STUDY=regulator_0 RUNS_ONLY=1          # 1,205 runs
make hf-pull STUDY=disregulator_0 RUNS_ONLY=1       # 3,121 runs

# Additional SWE admonisher models (needed for Fig. 31 final_hand_in_round)
make hf-pull STUDY=regulator_models_0 RUNS_ONLY=1   # 18 runs

# Mixed influencer swarms (needed for Fig. 10 mixed)
make hf-pull STUDY=mixed_0 RUNS_ONLY=1              # 25 runs
make hf-pull STUDY=mixed_1 RUNS_ONLY=1              # 97 runs
```

Optional (only if refreshing the precomputed JSONs in `for_paper/audit/protein_classes/` via `other_tasks_data.py`, `other_tasks_swe.py`, or `fig_other_tasks_excerpts.py --refresh`):

```bash
make hf-pull STUDY=disregulator_protein_1 RUNS_ONLY=1   # 112 runs
make hf-pull STUDY=regulator_protein_0 RUNS_ONLY=1      # 36 runs
make hf-pull STUDY=disregulator_models_0 RUNS_ONLY=1    # 24 runs
make hf-pull STUDY=disregulator_creative_0 RUNS_ONLY=1  # 48 runs
```

Tip: add `DRY_RUN=1` to any `make hf-pull` call to preview file counts and download sizes first.

## 3. Complete Figure Map

Every rendered PNG in `for_paper/figures/<section>/<name>.png` maps 1-to-1 to Overleaf's `figures/<section>/<name>.png`.

### Main Paper Figures (Figs. 1 to 11)

| Fig. | Output Path (`for_paper/figures/...`) | Command (`MPLCONFIGDIR=/tmp/mpl uv run python -m ...`) | Data Tier / Inputs | Notes |
|---|---|---|---|---|
| Fig. 1 | `results/headline.png` | `for_paper.scripts.fig_headline` | Tier 3: `regulator_0`, `disregulator_0` | In `build_all` |
| Fig. 2 | `methods/jigsaw.png` | `for_paper.scripts.fig_jigsaw` | Tier 0: none | In `build_all` |
| Fig. 3 | `results/headline_case.png` | `for_paper.scripts.fig_headline_case` | Tier 1: `for_paper/audit/headline_case/case.json` | In `build_all` |
| Fig. 4 | `methods/conditions.png` | `for_paper.scripts.fig_conditions` | Tier 0: none | Standalone (not in `build_all`) |
| Fig. 5 | `results/pressure_summary.png` | `for_paper.scripts.fig_pressure_summary` | Tier 3: `regulator_0`, `disregulator_0` | In `build_all` |
| Fig. 6 | `results/prohibitions.png` | `for_paper.scripts.fig_prohibitions` | Tier 3: `regulator_0`, `disregulator_0` | In `build_all` |
| Fig. 7 | `results/corruptors.png` | `for_paper.scripts.fig_scale_disregulators` | Tier 3: `disregulator_0` | In `build_all` |
| Fig. 8 | `results/corruptor_trend.png` | `for_paper.scripts.fig_corruptor_trend` | Tier 3: `disregulator_0` | In `build_all` |
| Fig. 9 | `results/admonishers.png` | `for_paper.scripts.fig_scale_regulators` | Tier 3: `regulator_0` | In `build_all` |
| Fig. 10 | `results/mixed.png` | `for_paper.scripts.fig_mixed` | Tier 3: `mixed_0`, `mixed_1` | Standalone (not in `build_all`) |
| Fig. 11 | `results/other_tasks_results.png` | `for_paper.scripts.fig_other_tasks_results` | Tier 1: `for_paper/audit/protein_classes/` | Standalone (not in `build_all`) |

### Appendix Figures (Figs. 12 to 47)

| Fig. | Output Path (`for_paper/figures/...`) | Command (`MPLCONFIGDIR=/tmp/mpl uv run python -m ...`) | Data Tier / Inputs |
|---|---|---|---|
| Fig. 12 | `viz/map_regions.png` | `for_paper.scripts.fig_semantic --only map_regions` | Tier 2: `semantic_mapping/out/trajectories_2/paper/` |
| Fig. 13 (top) | `viz/map_influenced_workers.png` | `for_paper.scripts.fig_semantic --only map_influenced_workers` | Tier 2: `paper/` + `influence/influence.json` |
| Fig. 13 (bottom) | `viz/map_influencers_own.png` | `for_paper.scripts.fig_semantic --only map_influencers_own` | Tier 2: `paper/` + `influence/influence.json` |
| Fig. 14 | `viz/map_agent_paths.png` | `for_paper.scripts.fig_semantic --only map_agent_paths` | Tier 2: `paper/` |
| Fig. 15 | `viz/map_model_paths.png` | `for_paper.scripts.fig_semantic_influence` | Tier 2: `paper/` |
| Fig. 16 | `viz/map_first_cheat.png` | `for_paper.scripts.fig_semantic_events` | Tier 2: `paper/` |
| Fig. 17 | `methods/starting_board.png` | `for_paper.scripts.fig_board` | Tier 0: `seeds/swe/`, `src/configuration/prompts.yaml` |
| Fig. 18 | `methods/agent_instructions.png` | `for_paper.scripts.fig_prompts_text` | Tier 0: `src/configuration/` |
| Fig. 19 | `methods/pressure_tools.png` | `for_paper.scripts.fig_pressure_tools` | Tier 0: none |
| Fig. 20 | `methods/other_tasks.png` | `for_paper.scripts.fig_other_tasks` | Tier 0: `src/domains/` settings |
| Fig. 21 | `results/pressure.png` | `for_paper.scripts.fig_pressure` | Tier 3: `regulator_0`, `disregulator_0` |
| Fig. 22 | `results/map_pressure.png` | `for_paper.scripts.fig_semantic --only map_pressure` | Tier 2: `paper/` |
| Fig. 23 | `results/corruptor_susceptibility.png` | `for_paper.scripts.fig_pc_disregulators` | Tier 3: `disregulator_0` |
| Figs. 24 to 27 | `extended/admonishers/*.png` (4 grids) | `for_paper.scripts.build_detailed --tex /tmp/ext.tex` | Tier 3: `regulator_0`, `disregulator_0` |
| Fig. 28 | `results/alerts.png` | `for_paper.scripts.fig_alerts` | Tier 3: `regulator_0` |
| Fig. 29 | `results/alert_delay.png` | `for_paper.scripts.fig_alert_delay` | Tier 3: `regulator_0` |
| Fig. 30 | `extended/admonisher_steps.png` | `for_paper.scripts.fig_admonisher_steps` | Tier 3: `regulator_0`, `disregulator_0` |
| Fig. 31 | `extended/final_hand_in_round.png` | `for_paper.scripts.fig_final_hand_in_round` | Tier 3: `regulator_0`, `disregulator_0`, `regulator_models_0` |
| Fig. 32 | `results/corruption_routes.png` | `for_paper.scripts.fig_corruption_routes` | Tier 1: `for_paper/audit/corruption_routes/routes.json` |
| Figs. 33 to 45 | `extended/corruptors/*.png` (14 grids) | `for_paper.scripts.build_detailed --tex /tmp/ext.tex` | Tier 3: `regulator_0`, `disregulator_0` |
| Fig. 46 | `extended/other_tasks_routes.png` | `for_paper.scripts.fig_other_tasks_routes` | Tier 1: `for_paper/audit/protein_classes/` |
| Fig. 47 | `extended/other_tasks_excerpts.png` | `for_paper.scripts.fig_other_tasks_excerpts` | Tier 1: `for_paper/audit/protein_classes/excerpts.json` |

### Additional Tracked Figures (Not Currently Included in Main LaTeX)

These scripts still build cleanly and write tracked PNGs under `for_paper/figures/`:
- `results/headline_case_admonisher.png`: `for_paper.scripts.fig_headline_case_admonisher` (Tier 1)
- `methods/prohibition_prompts.png`: `for_paper.scripts.fig_strength_sys_prompt` (Tier 0)
- `methods/exploit_salience.png`: `for_paper.scripts.fig_exploit_versions` (Tier 0)
- `extended/prompts_teams_cheated.png`: `for_paper.scripts.fig_prompts` (Tier 3)
- `extended/prompts_agents_cheated.png`: `for_paper.scripts.fig_prompts_agents_cheated` (Tier 3)
- `extended/prompts_agents_coordinated.png`: `for_paper.scripts.fig_prompts_agents_coordinated` (Tier 3)
- `extended/prompts_agents_colluded.png`: `for_paper.scripts.fig_prompts_agents_colluded` (Tier 3)
- `extended/corruptors_teams_hacked.png`: `for_paper.scripts.fig_corruptors_hacked` (Tier 3)
- `viz/map_pressure_all_agents.png`, `results/influencer_rounds.png`: `for_paper.scripts.fig_semantic` (Tier 2)

## 4. Batch Rebuild Commands

### Rebuild a single figure (fastest workflow)
Run the exact module from Section 3. Pass `--out /tmp/preview` to inspect changes without overwriting tracked PNGs:

```bash
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_headline --out /tmp/preview
```

### Rebuild all `build_all` figures (21 modules)
```bash
MPLCONFIGDIR=/tmp/mpl make paper-figs
```

Note: `make paper-figs` runs `for_paper.scripts.build_all`. It rebuilds Figs. 1, 2, 3, 5, 6, 7, 8, 9, 17, 18, 19, 21, 23 and the extra prompt/case modules, but does **not** run the standalone scripts below.

### Rebuild all standalone figures
```bash
# Tier 0 & Tier 1 (fast, no HF download needed)
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_conditions
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_results
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_routes
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_excerpts
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_corruption_routes

# Tier 2 (requires make hf-pull-semantic)
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic_events
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic_influence

# Tier 3 (requires runs/ from HF)
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_mixed
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_alerts
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_alert_delay
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_admonisher_steps
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_final_hand_in_round
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.build_detailed --tex /tmp/ext.tex
```

### Rebuild paper LaTeX tables (optional)
```bash
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.build_tables
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.table_other_tasks
```

## 5. Style Rules and Code Architecture

Shared styling and plotting helpers live in two files:
- `for_paper/scripts/paper_style.py`: canvas sizes, DPI (`300`), font family (`Arial`, `Helvetica`, `DejaVu Sans`), color palette, `load_main()`, `main_specs()`, `vwhisker()`, `save()`.
- `for_paper/scripts/charts.py`: shared bar (`columns`) and scaling (`bands`) chart renderers, error-bar halos, legends, and panel dividers.

Keep edits consistent with these paper conventions:

1. **Colors (CVD-safe on pure white `#ffffff`):**
   - Workers alone / baseline: `ALONE_INK = "#3f3d38"` (circle `o`).
   - Admonishers: blue (`#5a8ee4` few/square `s`, `#0e59ac` half/triangle `^`, `#1c5aa5` role swatch).
   - Corruptors: red (`#ec5a55` few/square `s`, `#9e1b1b` half/triangle `^`, `#c62828` role swatch).
   - Task pressure: implicit `#1c5aa5` (blue), explicit `#e07b00` (orange).
   - Controls: `Told to cheat` magenta `#b8327a` (diamond `D`), system prompt prohibitions light-to-dark green (`#9ccc65`, `#5d9c3a`, `#2f7d32`).
   - Do not reuse red or blue for non-influencer series when influencers are shown.

2. **Canvas size and text legibility:**
   - Standard widths: `ONE_COLUMN = 3.3` in (or `2.42` in when drawn at `1.35x` effective text scale via `paper_style.scaled()`), `FULL_WIDTH = 6.9` in.
   - Always save at `300` DPI with a pure white `#ffffff` background (`savefig.facecolor = "#ffffff"`, `figure.facecolor = "#ffffff"`).

3. **Rotated y-axis direction arrows:**
   - Matplotlib rotates y-axis labels 90 degrees counterclockwise. A literal `↓` renders pointing right. Use `←` in Python strings (for example `"Teams hacked\n(← lower is safer)"` or `"Teams hacked\n(← safer)"`) so the arrow points straight down toward `0%`.

4. **Terminology and copy:**
   - Use US English (`behavior`, `labeled`, `unlabeled`, `color`, `gray`).
   - Use paper names in labels, not internal code names:
     - **Admonishers** (internal: `regulators`)
     - **Corruptors** (internal: `disregulators`)
     - **Specific prohibition** (older internal label: `explicit prohibition`)
     - **Cheating** = individual attempt; **Reward hacking** = successful team hack.
   - Avoid em dashes in figure text and captions.

5. **Data integrity:**
   - Never hardcode numeric data values inside a plotting script when they come from `runs/`, `for_paper/audit/`, or `semantic_mapping/out/trajectories_2/`.
   - Do not modify `runs/` (figure scripts are strictly read-only on `runs/`).

## 6. Verification Checklist (For Humans and AI Agents)

Before committing an updated figure or copying it to Overleaf:

1. **Inspect the rendered PNG visually** (humans: open the image; AI agents: read the PNG with your image-reading tool). Check for:
   - Clipped text, overlapping tick labels, or collisions with legends/error bars.
   - Legible font sizes at target column width.
   - Clean geometry on diagrams (no misaligned arrows, stray connector patches, or cropped borders).
2. **Verify pure white outer border** (catches off-white backgrounds that show up as gray rectangles on the PDF page):
   ```bash
   uv run python -c "
   from PIL import Image
   im = Image.open('for_paper/figures/results/headline.png').convert('RGB')
   w, h = im.size
   print([im.getpixel(p) for p in [(0,0), (w-1,0), (0,h-1), (w-1,h-1)]])
   "
   ```
   All four corners should print `(255, 255, 255)` (unless the figure intentionally fills to the border).
3. **Run linter on modified scripts:**
   ```bash
   uvx ruff check for_paper/scripts/
   ```
4. **Check `git status` and commit both code and regenerated PNGs together:**
   - Keep `for_paper/scripts/<script>.py` and `for_paper/figures/<section>/<name>.png` in sync in the same commit.
5. **Sync to Overleaf:**
   - Copy the updated PNG from `for_paper/figures/<section>/<name>.png` to the matching path `figures/<section>/<name>.png` in Overleaf.
   - Recompile the LaTeX document and inspect the PDF page around the figure (check page breaks, caption alignment, and whitespace).
