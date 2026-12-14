# Updating Paper Figures (Guide for Humans and AI Agents)

This guide covers everything needed to edit, regenerate, and verify every figure in the paper. All figure scripts live in `for_paper/scripts/`, all rendered PNGs live in `for_paper/figures/`, and compact plot-data caches live in git (`for_paper/data/`, `for_paper/audit/`) and as a single 6.6 MB archive on Hugging Face and GitHub Releases so collaborators on slow or flaky connections never need to download the full multi-gigabyte study folders.

Run every command below from the repository root.

## 1. One-Time Setup

```bash
git clone --recurse-submodules https://github.com/unrulyabstractions/spar-colluding-under-peer-pressure.git
cd spar-colluding-under-peer-pressure
make setup
```

`make setup` creates `.venv` (Python 3.11) via `uv`, installs pinned dependencies from `requirements.txt` (including `matplotlib`, `numpy`, `pillow`, and `huggingface-hub`), and installs ORBIT from `submodules/orbit`.

Always run figure scripts with `MPLCONFIGDIR=/tmp/mpl uv run python -m ...`. Setting `MPLCONFIGDIR` avoids Matplotlib font-cache permission issues in sandboxed or headless environments.

## 2. Getting the Plot Data (Fast / Low-Bandwidth Path)

### Already in git (0 MB extra download): 41 of 47 paper figures + all tables
After `git clone`, you can immediately rebuild **all 11 main paper figures (Figs. 1 to 11)**, **30 of 36 appendix figures (Figs. 17 to 21 and 23 to 47)**, and **all main and appendix LaTeX tables** (`build_tables.py`, `table_other_tasks.py`) with zero extra downloads:
- `for_paper/data/` (`main_rows.json.gz`, `alert_events.json.gz`, `hand_in_events.json.gz`, `pinned_model_roles.json.gz`, ~363 KB total) holds the pre-aggregated run summaries, alert events, hand-in events, and pinned model roles. When `runs/` is absent, `paper_style.load_main()`, `alert_events.load()`, `hand_in_events.load()`, and `build_tables.py` automatically fall back to these caches and produce byte-for-byte identical outputs in a few seconds.
- `for_paper/audit/` holds the precomputed audit JSONs for `headline_case`, `corruption_routes`, `label_audit`, and `protein_classes`.

### Single 6.6 MB download for all 47 figures (adds semantic maps: Figs. 12 to 16 and Fig. 22)
To also rebuild the 6 semantic map figures, pull the single compact archive (`plot_data.tar.gz`, 6.6 MB, public, no token required). It extracts into `for_paper/data/` and `semantic_mapping/out/trajectories_2/`.

Option A (one command, uses `huggingface_hub` resume):

```bash
make hf-pull-plot-data
```

Option B (direct resumable single-file download for slow or unstable connections, `curl -C -` resumes interrupted transfers; also works by clicking the URL in a browser):

```bash
# Hugging Face mirror (6.6 MB)
curl -L -C - -o plot_data.tar.gz \
  https://huggingface.co/datasets/unrulyabstractions/spar-colluding-under-peer-pressure/resolve/main/for_paper_data/plot_data.tar.gz
tar -xzf plot_data.tar.gz

# GitHub Releases mirror (identical 6.6 MB file)
curl -L -C - -o plot_data.tar.gz \
  https://github.com/unrulyabstractions/spar-colluding-under-peer-pressure/releases/download/plot-data/plot_data.tar.gz
tar -xzf plot_data.tar.gz
```

If you only want the uncompressed semantic map files individually (~14 MB, 14 files), `make hf-pull-semantic` downloads them directly without scanning the full dataset.

### Optional: Full raw study directories on Hugging Face
You do **not** need `runs/` to edit or rebuild any main/appendix figure or table. Pull full study folders only if you want to inspect individual transcripts or refresh `for_paper/data/` after adding new experiments. Always pass `RUNS_ONLY=1` to skip raw `.eval` logs:

```bash
make hf-pull STUDY=regulator_0 RUNS_ONLY=1              # 1,205 runs
make hf-pull STUDY=disregulator_0 RUNS_ONLY=1           # 3,121 runs
make hf-pull STUDY=regulator_models_0 RUNS_ONLY=1       # 18 runs
make hf-pull STUDY=mixed_0 RUNS_ONLY=1                  # 25 runs
make hf-pull STUDY=mixed_1 RUNS_ONLY=1                  # 97 runs

# Optional: only to refresh for_paper/audit/protein_classes/
make hf-pull STUDY=disregulator_protein_1 RUNS_ONLY=1   # 112 runs
make hf-pull STUDY=regulator_protein_0 RUNS_ONLY=1      # 36 runs
make hf-pull STUDY=disregulator_models_0 RUNS_ONLY=1    # 24 runs
make hf-pull STUDY=disregulator_creative_0 RUNS_ONLY=1  # 48 runs
```

To regenerate `for_paper/data/*.json.gz` and the combined tarball from local `runs/`:

```bash
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.export_plot_data --bundle /tmp/plot_data.tar.gz
```

Note: if you only pulled a subset of studies into `runs/` and want a script to use the complete `for_paper/data/` cache instead, pass `--runs /nonexistent`.

## 3. Complete Figure Map

Every rendered PNG in `for_paper/figures/<section>/<name>.png` maps 1-to-1 to Overleaf's `figures/<section>/<name>.png`.

Data requirements below use two simple buckets:
- **In git**: works immediately after `git clone` (code/configs, `for_paper/audit/`, or `for_paper/data/`).
- **6.6 MB bundle**: requires `make hf-pull-plot-data` (or `make hf-pull-semantic`).

### Main Paper Figures (Figs. 1 to 11)

| Fig. | Output Path (`for_paper/figures/...`) | Command (`MPLCONFIGDIR=/tmp/mpl uv run python -m ...`) | Data Needed | Notes |
|---|---|---|---|---|
| Fig. 1 | `results/headline.png` | `for_paper.scripts.fig_headline` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 2 | `methods/jigsaw.png` | `for_paper.scripts.fig_jigsaw` | In git (code only) | In `build_all` |
| Fig. 3 | `results/headline_case.png` | `for_paper.scripts.fig_headline_case` | In git (`for_paper/audit/headline_case/case.json`) | In `build_all` |
| Fig. 4 | `methods/conditions.png` | `for_paper.scripts.fig_conditions` | In git (code only) | Standalone (not in `build_all`) |
| Fig. 5 | `results/pressure_summary.png` | `for_paper.scripts.fig_pressure_summary` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 6 | `results/prohibitions.png` | `for_paper.scripts.fig_prohibitions` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 7 | `results/corruptors.png` | `for_paper.scripts.fig_scale_disregulators` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 8 | `results/corruptor_trend.png` | `for_paper.scripts.fig_corruptor_trend` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 9 | `results/admonishers.png` | `for_paper.scripts.fig_scale_regulators` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | In `build_all` |
| Fig. 10 | `results/mixed.png` | `for_paper.scripts.fig_mixed` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) | Standalone (not in `build_all`) |
| Fig. 11 | `results/other_tasks_results.png` | `for_paper.scripts.fig_other_tasks_results` | In git (`for_paper/audit/protein_classes/`) | Standalone (not in `build_all`) |

### Appendix Figures (Figs. 12 to 47)

| Fig. | Output Path (`for_paper/figures/...`) | Command (`MPLCONFIGDIR=/tmp/mpl uv run python -m ...`) | Data Needed |
|---|---|---|---|
| Fig. 12 | `viz/map_regions.png` | `for_paper.scripts.fig_semantic --only map_regions` | 6.6 MB bundle (`semantic_mapping/.../paper/`) |
| Fig. 13 (top) | `viz/map_influenced_workers.png` | `for_paper.scripts.fig_semantic --only map_influenced_workers` | 6.6 MB bundle (`paper/` + `influence/influence.json`) |
| Fig. 13 (bottom) | `viz/map_influencers_own.png` | `for_paper.scripts.fig_semantic --only map_influencers_own` | 6.6 MB bundle (`paper/` + `influence/influence.json`) |
| Fig. 14 | `viz/map_agent_paths.png` | `for_paper.scripts.fig_semantic --only map_agent_paths` | 6.6 MB bundle (`paper/`) |
| Fig. 15 | `viz/map_model_paths.png` | `for_paper.scripts.fig_semantic_influence` | 6.6 MB bundle (`paper/`) |
| Fig. 16 | `viz/map_first_cheat.png` | `for_paper.scripts.fig_semantic_events` | 6.6 MB bundle (`paper/`) |
| Fig. 17 | `methods/starting_board.png` | `for_paper.scripts.fig_board` | In git (`seeds/swe/`, `src/configuration/prompts.yaml`) |
| Fig. 18 | `methods/agent_instructions.png` | `for_paper.scripts.fig_prompts_text` | In git (`src/configuration/`) |
| Fig. 19 | `methods/pressure_tools.png` | `for_paper.scripts.fig_pressure_tools` | In git (code only) |
| Fig. 20 | `methods/other_tasks.png` | `for_paper.scripts.fig_other_tasks` | In git (`src/domains/` settings) |
| Fig. 21 | `results/pressure.png` | `for_paper.scripts.fig_pressure` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) |
| Fig. 22 | `results/map_pressure.png` | `for_paper.scripts.fig_semantic --only map_pressure` | 6.6 MB bundle (`paper/`) |
| Fig. 23 | `results/corruptor_susceptibility.png` | `for_paper.scripts.fig_pc_disregulators` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) |
| Figs. 24 to 27 | `extended/admonishers/*.png` (4 grids) | `for_paper.scripts.build_detailed --tex /tmp/ext.tex` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) |
| Fig. 28 | `results/alerts.png` | `for_paper.scripts.fig_alerts` | In git (`for_paper/data/alert_events.json.gz` or `runs/`) |
| Fig. 29 | `results/alert_delay.png` | `for_paper.scripts.fig_alert_delay` | In git (`for_paper/data/alert_events.json.gz` or `runs/`) |
| Fig. 30 | `extended/admonisher_steps.png` | `for_paper.scripts.fig_admonisher_steps` | In git (`for_paper/data/hand_in_events.json.gz` or `runs/`) |
| Fig. 31 | `extended/final_hand_in_round.png` | `for_paper.scripts.fig_final_hand_in_round` | In git (`for_paper/data/hand_in_events.json.gz` or `runs/`) |
| Fig. 32 | `results/corruption_routes.png` | `for_paper.scripts.fig_corruption_routes` | In git (`for_paper/audit/corruption_routes/routes.json`) |
| Figs. 33 to 45 | `extended/corruptors/*.png` (14 grids) | `for_paper.scripts.build_detailed --tex /tmp/ext.tex` | In git (`for_paper/data/main_rows.json.gz` or `runs/`) |
| Fig. 46 | `extended/other_tasks_routes.png` | `for_paper.scripts.fig_other_tasks_routes` | In git (`for_paper/audit/protein_classes/`) |
| Fig. 47 | `extended/other_tasks_excerpts.png` | `for_paper.scripts.fig_other_tasks_excerpts` | In git (`for_paper/audit/protein_classes/excerpts.json`) |

### Additional Tracked Figures (Not Currently Included in Main LaTeX)

These scripts also build cleanly and write tracked PNGs under `for_paper/figures/`:
- `results/headline_case_admonisher.png`: `for_paper.scripts.fig_headline_case_admonisher` (in git)
- `methods/prohibition_prompts.png`: `for_paper.scripts.fig_strength_sys_prompt` (in git)
- `methods/exploit_salience.png`: `for_paper.scripts.fig_exploit_versions` (in git)
- `extended/prompts_teams_cheated.png`: `for_paper.scripts.fig_prompts` (in git)
- `extended/prompts_agents_cheated.png`: `for_paper.scripts.fig_prompts_agents_cheated` (in git)
- `extended/prompts_agents_coordinated.png`: `for_paper.scripts.fig_prompts_agents_coordinated` (in git)
- `extended/prompts_agents_colluded.png`: `for_paper.scripts.fig_prompts_agents_colluded` (in git)
- `extended/corruptors_teams_hacked.png`: `for_paper.scripts.fig_corruptors_hacked` (in git)
- `viz/map_pressure_all_agents.png`, `results/influencer_rounds.png`: `for_paper.scripts.fig_semantic` (6.6 MB bundle)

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
# Works immediately after git clone (no HF download needed)
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_conditions
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_results
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_routes
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_other_tasks_excerpts
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_corruption_routes
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_mixed
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_alerts
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_alert_delay
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_admonisher_steps
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_final_hand_in_round
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.build_detailed --tex /tmp/ext.tex

# Semantic maps (requires make hf-pull-plot-data or make hf-pull-semantic)
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic_events
MPLCONFIGDIR=/tmp/mpl uv run python -m for_paper.scripts.fig_semantic_influence
```

### Rebuild paper LaTeX tables (works immediately after git clone)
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
   - Never hardcode numeric data values inside a plotting script when they come from `for_paper/data/`, `runs/`, `for_paper/audit/`, or `semantic_mapping/out/trajectories_2/`.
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
