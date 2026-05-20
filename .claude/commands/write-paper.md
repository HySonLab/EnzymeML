---
description: Write or revise a scientific paper for journal/conference submission. Orchestrates the paper-writer agent with bio-research for literature and experiment-analyst for results.
argument-hint: <venue> [--section intro|methods|results|discussion|all] [--mode draft|revise|figures-only]
---

Write a publication-ready scientific manuscript for the EnzymeForge project.

## Arguments

1. `{venue}` — **Required.** Target venue, one of:
   - `nature-methods` — Nature Methods (Letter, 3000 words)
   - `bioinformatics` — Bioinformatics Oxford (Original Paper, 7 pages)
   - `nar` — Nucleic Acids Research (Methods, 8 pages)
   - `plos-compbio` — PLOS Computational Biology (Research Article)
   - `genome-biology` — Genome Biology (Method)
   - `protein-science` — Protein Science (Full Article)
   - `neurips` / `icml` / `iclr` — ML conference (8-9 pages)
   - `ismb` — ISMB/ECCB (7 pages, Bioinformatics track)

2. `{--section}` — Optional. Write only a specific section:
   - `intro` — Introduction only
   - `methods` — Methods only
   - `results` — Results + figures only
   - `discussion` — Discussion only
   - `all` — Full manuscript **[default]**

3. `{--mode}` — Optional. Operation mode:
   - `draft` — Write new manuscript from scratch **[default]**
   - `revise` — Revise existing `paper/main.tex` based on reviewer comments
   - `figures-only` — Generate/regenerate figures without rewriting text

## Pre-flight Checks

Before launching agents, verify:

1. **Results exist**: Check that `reports/ablation_sweep_standard/` has completed rows
2. **Analysis outputs exist**: Check `reports/` for per-EC breakdowns, attention analysis, etc.
3. **Paper directory**: Create `paper/` if it doesn't exist; if it exists and mode is `draft`, confirm overwrite with user

```bash
# Quick pre-flight
ls reports/ablation_sweep_standard/*/metrics.json 2>/dev/null | wc -l
ls reports/ablation_sweep_mechsplit/*/metrics.json 2>/dev/null | wc -l
ls paper/ 2>/dev/null && echo "paper/ exists — confirm overwrite for draft mode"
```

## Orchestration Pipeline

### Phase 1: Gather Context (parallel)

Launch up to 3 agents in parallel:

**Agent 1: `experiment-analyst`** — Collect and analyze all sweep results
```
Analyze all completed sweep results for both standard and mechsplit splits.
I need a comprehensive results summary for writing a paper.
Focus on: main comparison numbers, ablation contributions, per-EC patterns.
Output the full metrics tables and component contribution analysis.
```

**Agent 2: `bio-research`** — Gather Related Work references
```
Search for the latest papers (2023-2026) on:
1. Enzyme function prediction (EC number prediction)
2. Protein function prediction with multimodal features
3. Mechanism-based evaluation splits for protein ML
4. Active site prediction and its use in function prediction
5. Cofactor-aware protein models

Find 15-20 papers for a comprehensive Related Work section.
Include CLEAN, ProteInfer, DeepFRI, GraphEC, ESM-2, GearNet, AlphaFill.
```

**Agent 3: `Explore`** — Inventory all available figures and analysis outputs
```
Thoroughly search reports/ for all analysis outputs that could become paper figures:
- reports/ablation_sweep_*/
- reports/per_ec_breakdown/
- reports/attention_analysis*/
- reports/convergent_evolution/
- reports/forgeas_residue_auc/
- reports/fair_comparison*/
- Any PNG/PDF figures already generated
List each file with its contents/purpose.
```

### Phase 2: Paper Writing (paper-writer agent)

After Phase 1 completes, launch the `paper-writer` agent with all gathered context:

```
Write a {section} for submission to {venue}.
Mode: {mode}

## Experiment Results
{paste experiment-analyst output}

## Literature for Related Work
{paste bio-research output}

## Available Analysis Outputs
{paste Explore output}

## Project Context
Read CLAUDE.md for full architecture, baselines, and current status.

## Instructions
- Venue: {venue}
- Section(s): {section}
- Mode: {mode}
- Create all figure scripts in paper/scripts/
- Generate all figures to paper/figures/
- Write manuscript to paper/main.tex
- Write supplementary to paper/supplement.tex
- Create paper/references.bib with all citations
- Create paper/Makefile for compilation
```

### Phase 3: Quality Assurance

After Phase 2 completes:

1. **Compile the manuscript**:
```bash
cd paper && make || latexmk -pdf main.tex
```

2. **Run figure generation scripts**:
```bash
for script in paper/scripts/fig*.py; do python "$script"; done
```

3. **Check word/page count**:
```bash
texcount paper/main.tex
```

4. **Verify all citations resolve**:
```bash
grep -o '\\cite{[^}]*}' paper/main.tex | sort -u > /tmp/cited.txt
grep -o '@[a-z]*{[^,]*' paper/references.bib | sed 's/@[a-z]*{//' | sort -u > /tmp/bibed.txt
comm -23 /tmp/cited.txt /tmp/bibed.txt  # Missing from .bib
```

### Phase 4: Summary

Present the user with:
- Paper title and abstract
- List of all files created
- Word/page count vs. venue limit
- List of figures with thumbnails (read the generated PNGs)
- Any TODOs or gaps that need user input
- Compilation status

## Revision Mode (--mode revise)

When revising:

1. Read the existing `paper/main.tex` and `paper/supplement.tex`
2. Read reviewer comments (user provides as text or file path)
3. For each reviewer point:
   - Classify as: factual correction, additional experiment needed, writing improvement, or disagreement
   - Draft the response
   - Make the corresponding change in the manuscript (track changes with `\added{}` and `\deleted{}` if using `changes` package)
4. Create `paper/response_to_reviewers.tex` with point-by-point responses

## Figures-Only Mode (--mode figures-only)

When regenerating figures:

1. Read existing `paper/main.tex` to understand what figures are needed
2. Read all results from `reports/`
3. Generate/update all figure scripts in `paper/scripts/`
4. Run all scripts to produce PDFs and PNGs
5. Report which figures were created/updated

## Usage Examples

```
/write-paper bioinformatics
/write-paper nature-methods --section results --mode draft
/write-paper bioinformatics --mode revise
/write-paper neurips --mode figures-only
/write-paper bioinformatics --section methods
```
