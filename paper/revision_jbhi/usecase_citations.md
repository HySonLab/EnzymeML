# Biomedical use case and related-work citations (draft)

Scope: new file only; paper/references.bib untouched. BibTeX in `usecase_refs.bib` (keys end in `uc`). Existing keys to reuse instead of adding: `yang2024care` (CARE), `hua2024reactzyme` (ReactZyme), `yu2023enzyme` (CLEAN), `sanderson2023proteinfer` (ProteInfer). Crossref confirmed these four DOIs (10.52202/079017-0101, 10.52202/079017-0832, 10.1126/science.adf2465, 10.7554/elife.80942) match titles and venues, so no new entries were made for them.

Verification method: (1) Crossref `/works/<DOI>`: DOI resolves; title, first authors, year, venue and volume/pages match the bib entry. (2) Claim text checked against abstract or full text found by web search or the PMC full text. "Medium" means the supporting wording was seen on an aggregator page, not the publisher page.

## Application A: annotating enzymes from pathogen or microbiome genomes (about 126 words)

Many enzymes in pathogen and gut-microbiome genomes have no experimentally assigned function: UniProtKB held about 246 million records in release 2024_04, and only a curated subset is reviewed [uniprot2025uc]. About one third of bacterial protein-coding genes cannot be annotated with a function [price2018uc]. Annotation transferred by homology can be wrong: misannotation is documented in enzyme superfamilies [schnoes2009uc], and at least 78% of sequences in one EC class were judged misannotated [rembeza2021uc]. Sequence-based EC prediction can rank candidate catalytic classes for such genes and so prioritise assays. Performance on sequences distant from the training data is the stated focus of the CARE benchmark [yang2024care], and language-model predictors can outperform BLASTp when the training set lacks homologues [capela2025uc]. EC prediction does not confirm activity, substrate specificity or essentiality.

## Application B: drug-metabolising enzymes and off-target metabolism (about 104 words)

Human drug metabolism is dominated by few enzymes: about a dozen CYP1--3 enzymes are responsible for 70--80% of drugs in clinical use [zanger2013uc]. Microbial enzymes add a second route: 76 human gut bacteria were screened against 271 oral drugs, many drugs were chemically modified, and the responsible microbial gene products were identified by genetics and mass spectrometry [zimmermann2019uc]. EC prediction can flag which uncharacterised microbiome proteins belong to catalytic classes that plausibly act on xenobiotics, narrowing candidates for testing. It cannot predict which drug an enzyme transforms, the metabolite formed, reaction kinetics, or the effect of human genetic variants, so calls need biochemical validation.

Note on the share of entries lacking experimental annotation: the UniProt 2025 paper gives about 246 million UniProtKB records (release 2024_04) and describes Swiss-Prot entries as summarising experimentally verified or computationally predicted information, so "reviewed" is not equivalent to "experimental". The paper gives no total count of Swiss-Prot entries; the only reviewed-entry figure in the text (231,709) counts reviewed records carrying Rhea reaction annotation. I therefore did not compute a percentage. The UniProt statistics web page lists a Swiss-Prot count of 576,073 in a snapshot whose release I could not date, so I did not use it. UniProt is also pruning TrEMBL in 2026 (about 253M to about 141M accessions, per an EFI notice, not a citable paper), so any fixed percentage is release-dependent; state the release if one is added.

## Claim to source to verification

| # | Claim | Source key | Status |
|---|---|---|---|
| 1 | UniProt release 2024_04 has about 246 million UniProtKB records | uniprot2025uc (10.1093/nar/gkae1010) | Verified: Crossref match; sentence found in PMC full text |
| 2 | Reviewed entries are curator-evaluated; may be experimental or predicted | uniprot2025uc | Verified: PMC text (PMC11701636) |
| 3 | About one third of bacterial protein-coding genes cannot be annotated | price2018uc (10.1038/s41586-018-0124-0) | Verified: Crossref match; abstract on nature.com |
| 4 | Misannotation of molecular function documented in enzyme superfamilies | schnoes2009uc (10.1371/journal.pcbi.1000605) | Verified at title level: Crossref match; abstract not read, no number quoted |
| 5 | At least 78% of sequences in EC 1.1.3.15 inferred misannotated | rembeza2021uc (10.1371/journal.pcbi.1009446) | Verified: Crossref abstract. One EC class only; paragraph A says "one EC class" |
| 6 | CARE evaluates out-of-distribution generalisation of EC classification and retrieval | yang2024care (existing key) | Verified: arXiv 2406.15669 abstract; Crossref DOI match |
| 7 | LLM predictors outperform BLASTp when training set lacks homologues | capela2025uc (10.1186/s12859-025-06081-9) | Verified: BMC Bioinformatics article text; the same paper reports BLASTp marginally ahead overall and complementary |
| 8 | About a dozen CYP1-3 enzymes metabolise 70-80% of drugs in clinical use | zanger2013uc (10.1016/j.pharmthera.2012.12.007) | Medium: Crossref match; figure seen in the review's abstract text as reproduced on ResearchGate, not on the publisher page |
| 9 | 76 gut bacteria x 271 oral drugs; many drugs modified; gene products identified by genetics plus mass spectrometry | zimmermann2019uc (10.1038/s41586-019-1291-3) | Verified: Crossref match; abstract text on several indexes |
| 10 | EC prediction ranks candidates; cannot confirm activity, specificity, kinetics or variant effects | none (statement of method limits) | Not a literature claim; no cite required |

## Related-work gaps raised by the reviewer

| Topic | Use | Key | Status |
|---|---|---|---|
| EC classification and retrieval benchmark with identity-stratified (<30%, 30-50%) and other OOD splits | Closest prior benchmark; MechSplit differs by being entry-disjoint and reporting cluster-bootstrap intervals (state this; no superiority claim) | yang2024care | Verified (existing key) |
| Enzyme-reaction benchmark | Cite alongside CARE | hua2024reactzyme | Verified by Crossref (existing key) |
| Benchmarking EC prediction methods | EC-Bench: unified framework covering homology, deep-learning and language-model methods | ecbench2025uc (10.1101/2025.06.25.661207) | Verified by Crossref and abstract; bioRxiv preprint |
| EC prediction across identity thresholds | PLM versus BLAST across identity thresholds and EC levels | sathyamoorthy2026uc (10.64898/2026.03.31.715487) | Verified by Crossref and abstract; 2026 bioRxiv preprint, not peer reviewed; only the abstract was read and none of its numbers are quoted |
| PLM versus BLASTp for EC prediction | Peer-reviewed evidence that BLASTp stays competitive and complementary | capela2025uc | Verified |
| Unknown-function proteins as a persistent problem | Optional background | niehaus2015uc (10.1104/pp.15.00959) | Verified at title level only; Crossref lists an ahead-of-print record (no volume), so complete volume/pages from the journal before use |

## Rejected or not used

| Candidate | Reason |
|---|---|
| 10.1021/tx500501h, recalled as a Rendic and Guengerich survey of P450 enzymes | Rejected: Crossref returns a different paper (Liu et al., hepatotoxicity prediction with ToxCast). The DOI was recalled from memory and was wrong |
| 10.1093/nar/gkh837, recalled as Galperin and Koonin on conserved hypothetical proteins | Rejected: Crossref returns an RNA-folding paper (Huck). Same cause |
| UniProt 2023 paper (10.1093/nar/gkac1052) | Verified but superseded by the 2025 paper; not added |
| CAFA papers (10.1186/s13059-019-1835-8, 10.1186/s13059-016-1037-6) | Metadata verified by Crossref; no claim text checked and CAFA scores GO terms, not EC; not added |
| Javdan et al. 2020 Cell (10.1016/j.cell.2020.05.001); Bileschi et al. 2022 (10.1038/s41587-021-01179-w) | Metadata verified by Crossref; no specific claim verified, so not added to the bib |
| Zhang and Freddolino 2023 bioRxiv (10.1101/2023.11.14.567021) | Verified, but about GO prediction search tools, not EC OOD evaluation; not added |
| Web pages (X post, tutorial site, EFI notice, UniProt statistics page) | Not citable sources here; used only for context on the UniProt 2025-2026 reorganisation |

## Gaps not resolved

- No peer-reviewed paper found that evaluates EC prediction with an entry-disjoint split comparable to MechSplit; the closest are CARE (identity-based) and the two preprints. Write "to our knowledge" only after the authors run their own search.
- The share of UniProt entries lacking experimental function annotation has no single citable figure in the UniProt 2025 paper (see note above).
- The drug-metabolism paragraph rests on two sources; no source on EC-prediction-guided annotation of gut-microbiome drug-metabolising enzymes was found.
