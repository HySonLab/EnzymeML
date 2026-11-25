# Cheaha commands: AlphaFill template leakage (M6) and homology-matched control (M1c)

Status: UNTESTED. The two scripts were written on the laptop checkout, where the
required data (AlphaFill outputs, clean_records.pkl, per-protein prediction
files, BLAST+) are absent. Run the blocks in order. Each script stops and
prints what it found when a file layout differs from what it assumes; send that
output back instead of editing the scripts. All outputs are new files under
reports/jbhi_revision/.

Assumed repo path on Cheaha: $HOME/Documents/ai-researcher/EnzymeML (recorded
from an earlier session; if the first block fails, the path is stale).

## Block 1. Machine: Cheaha login node (needs internet for the SIFTS download)

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
git log -1 --oneline
ls scripts/jbhi_leakage_alphafill.py scripts/jbhi_homology_matched_split.py
mkdir -p reports/jbhi_revision/homology_matched
wget -O reports/jbhi_revision/pdb_chain_enzyme.tsv.gz https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_enzyme.tsv.gz
ls -l reports/jbhi_revision/pdb_chain_enzyme.tsv.gz
```

If the scripts are missing, copy them from the laptop checkout first (they are
new, untracked files there). If the download is blocked, supply the SIFTS file
by another route; the script only needs a file with columns PDB and EC_NUMBER.

## Block 2. Machine: Cheaha login node. Locate raw AlphaFill outputs (read-only search)

```bash
find $HOME/Documents/ai-researcher/EnzymeML/data -maxdepth 4 -iname "*alphafill*"
find $HOME/Documents/ai-researcher/EnzymeML/data -maxdepth 3 -type d
```

The repo contains no code that stores AlphaFill transplant sources (the cached
all_cofactors.pkl holds only the 21-d descriptor), so the raw per-protein
AlphaFill files must be found by hand. Set AF_DIR in the next block to the
directory the search shows. The path used below is a guess.

## Block 3. Machine: Cheaha login node. Probe the AlphaFill file layout (no analysis)

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
export AF_DIR=$HOME/Documents/ai-researcher/EnzymeML/data/alphafill
$HOME/.conda/envs/enzymeml_venv_3.10/bin/python scripts/jbhi_leakage_alphafill.py --alphafill-dir $AF_DIR --pdb2ec reports/jbhi_revision/pdb_chain_enzyme.tsv.gz --split mechsplit --probe-only
```

Expected if the layout matches: file counts, matched test ids, and "N sources"
for three files. Exit code 2 or 3 means the layout was not as assumed.

## Block 4. Machine: Cheaha login node. AlphaFill leakage, MechSplit test set

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
export AF_DIR=$HOME/Documents/ai-researcher/EnzymeML/data/alphafill
$HOME/.conda/envs/enzymeml_venv_3.10/bin/python scripts/jbhi_leakage_alphafill.py --alphafill-dir $AF_DIR --pdb2ec reports/jbhi_revision/pdb_chain_enzyme.tsv.gz --split mechsplit --out-prefix reports/jbhi_revision/alphafill_leakage_mechsplit
$HOME/.conda/envs/enzymeml_venv_3.10/bin/python scripts/jbhi_leakage_alphafill.py --alphafill-dir $AF_DIR --pdb2ec reports/jbhi_revision/pdb_chain_enzyme.tsv.gz --split standard --out-prefix reports/jbhi_revision/alphafill_leakage_standard
cat reports/jbhi_revision/alphafill_leakage_mechsplit_summary.txt
cat reports/jbhi_revision/alphafill_leakage_standard_summary.txt
```

Outputs: alphafill_leakage_{mechsplit,standard}_per_protein.csv and
alphafill_leakage_{mechsplit,standard}_summary.txt (one line each).

## Block 5. Machine: Cheaha compute node (interactive allocation; BLAST of 6,309 plus 541 queries)

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
module load BLAST+/2.12.0-gompi-2020b
export PATH=$HOME/.conda/envs/enzymeml_venv_3.10/bin:$PATH
$HOME/.conda/envs/enzymeml_venv_3.10/bin/python scripts/jbhi_homology_matched_split.py blast --out-dir reports/jbhi_revision/homology_matched --threads 8
wc -l reports/jbhi_revision/homology_matched/standard_hits.tsv reports/jbhi_revision/homology_matched/mechsplit_hits.tsv
```

Writes standard_hits.tsv and mechsplit_hits.tsv (qseqid sseqid bitscore evalue
pident, no header) plus FASTA and BLAST database files in that folder. The
MechSplit training list defaults to train_mechsplit.txt; if the models were
trained on train_mechsplit_expanded.txt, add `--mech-train train_mechsplit_expanded.txt`
here and in Block 6 (this is unverified).

## Block 6. Machine: Cheaha compute node or login node (CPU only; needs the per-protein *_pred.npz files in reports/ground_truth)

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
$HOME/.conda/envs/enzymeml_venv_3.10/bin/python scripts/jbhi_homology_matched_split.py analyze --out-dir reports/jbhi_revision/homology_matched --n-boot 2000
ls -l reports/jbhi_revision/homology_matched
```

Outputs in reports/jbhi_revision/homology_matched/: *_best_hit_per_protein.csv,
mechsplit_homology_matched_test_ids.txt, accuracy_by_homology_stratum.csv.
Intervals are cluster bootstrap over target-EC clusters, exclude run-to-run
variance, and are uncorrected for multiplicity.

## Block 7. Machine: Cheaha login node. Hand the results back

```bash
cd $HOME/Documents/ai-researcher/EnzymeML
git status --short reports/jbhi_revision
```

Only new files should appear. Commit them selectively.
