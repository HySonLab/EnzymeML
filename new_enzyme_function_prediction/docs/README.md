# Enzyme Function Prediction: Literature Review & Future Directions (2024-2026)

## Overview

This folder contains a comprehensive survey of 20 recent papers (2024-2026) on enzyme function prediction, organized to inform both the writing of the EnzymeForge paper and the planning of next-generation features. The central finding is that **cofactor features work because they localize near catalytic active sites** -- and that direct active site annotations (M-CSA, catalytic residue masking) are a more reliable and interpretable signal source than cofactor proximity. Three implementation directions are proposed: active site focus, 3Di structural alphabets, and homolog consensus mining.

## Key Finding

EnzymeForge's cofactor encoding from AlphaFill provides a proxy for catalytic context: cofactors bind in or near active sites, so cofactor features implicitly encode active-site geometry. However, this proxy is **incomplete** (not all enzymes have cofactors; AlphaFill coverage is ~60%) and **noisy** (cofactor placement depends on template quality). Direct active site annotations from M-CSA and UniProt catalytic residue records are available for >90% of characterized enzymes and provide a cleaner, more interpretable signal.

## Contents

| File | Description |
|------|-------------|
| [literature_review.md](literature_review.md) | Full 20-paper analysis organized by 7 approach categories |
| [paper_positioning.md](paper_positioning.md) | 5-axis landscape analysis and EnzymeForge positioning strategy |
| [implementation_directions.md](implementation_directions.md) | 3 selected directions with impact tables, ablation matrix, and BibTeX |
| [forgeas_design.md](forgeas_design.md) | **ForgeAS** — locked design for the unified active-site predictor that inherits from Squidly, GraphEC-AS, and SCREEN. Implements Direction 1 (Exp 4). |

## Scope

- **Time range:** 2024-2026 (with select foundational works from 2023)
- **Papers surveyed:** 20 primary + supplementary references
- **Focus:** Methods that go beyond or complement cofactor-based features for EC number prediction
- **Constraint:** Data and analysis only -- no implementation code

---

*Last updated: 2026-04-02*
