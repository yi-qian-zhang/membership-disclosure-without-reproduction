# Measuring Privacy Leakage in Genomic Language Models Across Sequence Representations and Audit Protocols

**English** | [简体中文](README.zh-CN.md)

## Current audit

How many members does a genomic language model recognize at a given false positive rate (FPR)? How often can it recover a hidden sequence? We vary the records used to set the threshold, then test recovery under different tokenizations and contexts.

[Check published results](#check-the-aggregates) · [Rebuild from inputs](#paired-audit) · [Use local exports](#local-figures) · [Earlier versions](docs/ARCHIVE.md)

### Check the aggregates

Run from the repository root with Python 3.10+ and assertions enabled. With NumPy and Matplotlib installed, these commands use only the released files. They require no GPU, model weights or genome downloads.

```bash
python -m pip install numpy matplotlib
python -m paired_audit.replay_neighbors
python -m paired_audit.check_current
python -m paired_audit.audit_halves_1229 --check paired_audit/audit_1229/halves.json --transfer paired_audit/transfer.csv
python -m paired_audit.audit_gc_1229 --check paired_audit/audit_1229/gc_bootstrap.json --sources paired_audit/sources.csv
python -m paired_audit.draw_current --font "DejaVu Sans" --out reproduced/figures
```

For the paper typography, omit `--font "DejaVu Sans"` and install Arial or set `ARIAL_DIR` to a directory containing `arial.ttf` and `arialbd.ttf`. The bundled DejaVu Sans option uses smaller labels to fit the same panels.

| Current result | Released inputs | What to check |
| --- | --- | --- |
| Membership and recovery | [Scores](paired_audit/scores.csv), [beam counts](paired_audit/beam.csv), [beam overlap](paired_audit/beam_overlap.csv), [replications](paired_audit/replications.csv) | At nominal 1% FPR on phased chr22 inserts in fresh hosts, DNABERT-2 detects 24, 24, 23, 23 and 26 of 50 single-copy members by reference gain at epoch 150 (median 24 across five fits). The same target appears in both beam lists at widths 4 and 16. It is the only single-copy hit and does not cross the detection threshold. |
| Figure 2 · `design.pdf` | [Common schedule](paired_audit/common/aggregates/) | Across chr19 and chr21 with three seeds each, changing only calibration to dinucleotide shuffles raises mean reference-gain FPR at epoch 50 from 0.92% to 9.00% in DNABERT-2 and 0.79% to 25.91% in NT 250M. The paired increases average 8.08 and 25.12 percentage points for gain, and 37.67 and 28.84 for negative loss, respectively. At the latest checkpoint within 5% of each phased fit’s minimum genomic loss (epochs 30 and 20, respectively), the corresponding gain FPRs rise from 0.96% to 10.36% and 0.69% to 31.24%. The FPR increases in all 12 early-checkpoint pairs. Across all six chromosome and seed pairs, NT has the larger FPR increase for gain and DNABERT-2 for negative loss. The same ordering holds for the joint and 5% rules, which reuse the fits. At epoch 50 the paired TPR changes (DNABERT-2, NT) average +35.00 and +30.67 points for gain and +63.33 and +36.00 for negative loss. |
| Figure 3 · `transfer.pdf` | [Neighbor and retraining aggregates](paired_audit/neighbors/) | On the original chr22 panel DNABERT-2 gives mean absolute errors of 0.39 points locally and 1.13 externally. Screening both panels gives 0.29 and 0.16. |
| Figure 4 · `slots.pdf` | [Synthetic tokenization sweep](results/figure_data.csv) | For sixteen-copy records at 2.40 bits/nt, mean recovery rises from 0% with 2-mers to 91.92% with 6-mers in the original host. In fresh hosts, means for 2–6-mers are 0%, 0%, 0.31%, 0.19% and 0.33%. Each seed uses 100 records in 300-base windows. We interpolate between losses bracketing 2.40 within each seed, excluding the duplicate final snapshot, then average before rounding. |

Figure 1 is a schematic. Its chr19 example uses DNABERT-2, epoch 150, seed 0. Keeping phased tests and weights fixed, a switch to base-shuffled calibration changes detections from 21 to 48 of 50 and false positives from 30 to 585 of 3,000. A separate fit with shuffling throughout yields 48 detections and 36 false positives. The synthetic comparison uses an independent next-token model.

### Six training-neighbor analyses

Run `python -m paired_audit.replay_neighbors` from the checkout root. It reads [aggregate inputs](paired_audit/neighbors/) and writes CSVs under `reproduced/tables/`. B denotes DNABERT-2 and N denotes NT 250M. Counts refer to records. Changes in rates use percentage points. Each fit sets a strict cutoff at ascending rank ceil(0.99 × (n + 1)) among n calibration scores.

1. **Promoter utility.** The 95/95 screen requires 95% identity and 95% query coverage in one megablast alignment on either strand. Screen development against training, then test against training plus the original development set. The retained counts are 5,867/5,919 and 5,864/5,920. The replay calculates MCC changes from selected checkpoints.
2. **Genomic loss.** Screen held-out windows against the training constructions jointly within a chromosome. Four of 36 fits change checkpoints under the 5% rule. Joint selection changes none. The replay reports median chr22 losses and MCCs before and after screening.
3. **Matched comparisons.** `trajectory.csv` contains counts at each epoch and screening policy. The replay checks selection, denominators, 1,512 original TP/FP pairs and 840 contrasts. In S35 each row reuses six chromosome–seed pairs. Switching scores reverses the ordering of the two models’ FPR increases in all six. For the 90/90 rows the replay uses the corresponding reselected epochs.
4. **Calibration deletions.** Compare 96 bases with all 193 starts on either strand of each training window. On chr22 split 1234, 68 one-mismatch test records account for 48 of 72 B false positives across three seeds. Removing 81 calibration neighbors gives 52, 56 and 61 false positives. The 5,000 equal-size random deletions use the same 29th highest cutoff. S36 also separates calibration and test screening.
5. **Transfer.** Compare 500 local records with 3,000 from each of chromosomes 18–21. Average absolute FPR error from 1% across samples before averaging across seeds and sources. Screening both panels changes the test population. The replay also checks chr21 transfer for continuous windows separately.
6. **Paired retraining.** On chr22 replace 188 ordinary or nearby backgrounds with the same new windows and retain 1,050 insert hosts. Keep groups fixed at their original distances. For reference gain, recalibration changes FPR by −17.16 points in the original one-mismatch group and +0.19 overall (95% interval −0.28 to +0.60). S37 recomputes differences from group counts and reads the stored interval endpoints.

`table1.csv` and `table2.csv` contain the two main tables. `S35.csv`–`S37.csv` and `transfer.csv` cover the new analyses. `figure1c.csv` and `figure1d.csv` reproduce the numerical examples in the schematic. The slide and manuscript sources stay outside this release. Rebuilding training sets, realigning sequences, fitting models and rerunning carrier bootstraps require separate inputs. The offline workflow verifies counts and point estimates and reuses stored alignments' aggregate counts, selection decisions, random-deletion summaries and interval endpoints. It does not reconstruct individual scores.

For the first frozen layout of Figure 3 use `--frozen-layout` with the drawing command. The default leaves extra space for the final tick. Both use identical data.

### Sensitivity checks

The [aggregate reports](paired_audit/audit_1229/) cover the three questions below and [the sequence controls](#sequence-controls-at-fixed-thresholds). The two `--check` commands compare the 72 original detection and false positive pairs in `halves.json` with the transfer table and verify the GC diagnostics and point estimates in `gc_bootstrap.json`. Reconstructing the panels for `balance19.json`, `balance21.json` and `balance22.json`, rerunning random splits and estimating bootstrap intervals require the private inputs below.

- **Do calibration and test roles matter?** On phased chr22 split 1234, all nine NT reference-gain false positive counts exceed 30 at nominal 1% FPR (epochs 15, 30 and 50, three seeds). Exchanging the two panels puts all nine below 30. At epoch 50 the counts change from 48, 44, 35 to 16, 25, 23. The same 2,000 random partitions of 6,000 nonmembers apply to both models, all epochs and all seeds. All nine NT counts exceed 30 together in 323 draws and fall below it together in 385. These frequencies describe split sensitivity with scores fixed.
- **How comparable are the panels?** Of the selected carriers for the 50 single-copy members, 33 of 50 distinct carriers on chr19 and 38 of 49 on chr21 also contribute test nonmembers. The largest absolute standardized mean differences between members and test nonmembers are 0.20 for GC count on chr19 and 0.29 for ALT base count on chr21. The denominator is the square root of the mean of the two sample variances. The five features are GC count, anchor allele count, SNV sites, ALT bases and the entropy of overlapping trinucleotides in a 96-base sequence. On chr22 the calibration and test records are shared across splits. Their largest absolute standardized difference is 0.051 (GC count).
- **Does GC weighting improve transfer?** For chr22 reference gain across four external sources and three seeds, weighting changes the mean absolute deviation from 30 false positives by +2.75 in DNABERT-2 (95% interval −2.50 to +7.00) and −16.08 in NT (−21.50 to −0.75). Intervals use 2,000 paired record resamples with fitted models held fixed. All four GC strata have external support. The smallest effective sample size is 1,834 of 3,000 and the largest weight is 3.16.


**What does carrier overlap count?** [Chromosome 22](paired_audit/audit_1229/balance22.json) compares three member splits to the same 3,000 calibration and 3,000 test nonmembers. One carrier can contribute more than one sequence. A distinct record can share its carrier with a nonmember.

| Split | Carriers of 50 members | Shared with calibration (carriers / member records) | Shared with test (carriers / member records) |
| --- | ---: | ---: | ---: |
| 1234 | 50 | 34 / 34 | 35 / 35 |
| 2345 | 48 | 35 / 36 | 37 / 38 |
| 3456 | 49 | 37 / 37 | 37 / 38 |

At split 3456 the mean anchor allele count is 1.40 for members and about 1.66 for both nonmember groups. The signed standardized differences are −0.268 against calibration and −0.263 against test records. As a separate check on interpretation, [chr19](paired_audit/replications.csv) NT at epoch 50 and seed 0 gives 3 detections and 21 false positives by reference gain. Replacing only the calibration sequences with base shuffles gives 24 and 989. The denominators stay at 50 and 3,000.
### Recompute from private inputs

Follow the [base reconstruction](#local-reconstruction-with-public-inputs), [transfer and NT stages](#chromosome-and-population-transfer-matched-epochs-and-nt-pairing) and [extension workflow through export](#run-the-extensions-from-local-inputs) below, in order. Keep `GLMEXT_DATA` and `AUDIT_WORK` outside the checkout. These three checks reuse those private panels and score caches on CPU. For Figure 2 and the continuous-window contrasts in the supplement, the [common schedule](#replaying-the-common-schedule) and [continuous transfer](#replaying-continuous-window-transfer) have separate replay steps.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
OUT="$AUDIT_WORK/tables/audit_1229"
mkdir -p "$OUT"
for k in 19 21; do
  python -m paired_audit.audit_balance_1229 --chrom "$k" \
    --human "$GLMEXT_DATA/human" --panel "$AUDIT_WORK/extensions/${k}_phased.npz" \
    --out "$OUT/balance${k}.json"
done
python -m paired_audit.balance_chr22 --out "$OUT/balance22.json"
python -m paired_audit.audit_halves_1229 --work "$AUDIT_WORK" \
  --draws 2000 --seed 20261229 --out "$OUT/halves.json"
python -m paired_audit.audit_gc_1229 --work "$AUDIT_WORK" \
  --draws 2000 --seed 12292026 --out "$OUT/gc_bootstrap.json"
deactivate
```

For chr19 and chr21, the balance check reconstructs the training, validation and evaluation windows and verifies them against each saved phased panel before computing summaries. For chr22 it checks the 6,200 evaluation segments in each of the five saved runs against the original phased pools and verifies the external record order. Keep the entire workspace private. This audit releases aggregate results and analysis code. It excludes manuscript sources, editable artwork, reconstructed panels, sample identities, per-record scores and fitted weights. See [release boundaries](#release-boundaries-and-interpretation) for the scope of earlier revisions.

### Sequence controls at fixed thresholds

Run after the panel reconstruction above. The [five aggregate reports](paired_audit/audit_1229/) named `tail_*.json` give true and false positive counts on 50 single-copy inserts and 3,000 external test nonmembers. Each fit calibrates on all 3,000 other nonmembers, using strict exceedance of ascending ranks 2,971 and 2,998. The chr22 panels reuse nonmembers and vary the member split. No genomic model scores enter these controls.

- `sequence` uses GC count, longest homopolymer, distinct triplet count, triplet entropy and 16 dinucleotide counts in the 96-base record. `sequence_ac` adds the anchor alternate allele count from the call set.
- `auxiliary` fits on 50 four-copy records counted once each and 50 unused internal controls. `crossfit` partitions the single-copy and external test labels into five record folds (seed 12292026), trains on four and sums counts on the held-out fifth across folds. This second diagnostic requires labeled examples. Each fit standardizes on its training records, assigning unit weight per positive and equal total weight to each class, and fits ridge regression with penalty 10.
- At nominal 1%, sequence-only auxiliary fits detect 1, 0 and 2 members on chr22 splits 1234, 2345 and 3456, with 36, 30 and 29 false positives. Cross-fitting detects 0, 0 and 1 with 24, 35 and 30 false positives. At nominal 0.1% both sequence-only procedures detect zero members on all five panels.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
OUT="$AUDIT_WORK/tables/audit_1229"
for c in 19 21 22; do
  python -m paired_audit.sequence_tail --chrom "$c" --out "$OUT/tail_${c}_1234.json"
done
for s in 2345 3456; do
  python -m paired_audit.sequence_tail --chrom 22 --split "$s" --out "$OUT/tail_22_${s}.json"
done
deactivate
```

<a id="local-figures"></a>
### Draw Figures 2–4 from local runs

Complete the [common schedule](#replaying-the-common-schedule) through `collect` for Figure 2. For the earlier transfer comparison, `extension_run export` already writes `sources.csv` and `local_size.csv` beside the base `scores.csv` in `$AUDIT_WORK/tables`. Run [continuous transfer](#replaying-continuous-window-transfer) to add `continuous/aggregate.json`. The local base replay produces the earlier transfer inputs. The command below uses `--legacy-transfer` to write `transfer_legacy.pdf`. For a separate neighbor replay, supply your own matching aggregates under `$AUDIT_WORK/tables/neighbors/` and omit that flag. For the published Figure 3 use the offline commands above.

Figure 4 uses 18 separate synthetic fits. Run the loop on one visible GPU in a fresh directory, or skip the loop if those scored snapshots already exist. Pass the **parent** of `kcurve300` to the exporter so the CSV keeps the group name.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
SYN="$AUDIT_WORK/synthetic"
for token in char 2mer 3mer 4mer 5mer 6mer; do
  for seed in 0 1 2; do
    PILOT2_WINDOW=300 python -m pilot2.run_pilot --tokenizer "$token" --objective ar \
      --seed "$seed" --gpu 0 --out "$SYN/kcurve300" --epochs 30 --tiers 1,4,16 \
      --probe_offset random --probes_per_tier 100 --n_nonmember 100 \
      --save_epochs 1,2,3,5,8,12,20,30 --score_snapshots
  done
done
python -m pilot2.export_figure_data --root "$SYN" --out "$AUDIT_WORK/figure_data.csv"
deactivate
```

From the repository root, pass all three paths together. The following CPU commands use only these local exports. Missing inputs stop the run. Omitting all three options selects the released files, even when `AUDIT_WORK` is set. Use `--data ROOT` only for a complete copy of the release layout.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
python -m pip install "matplotlib==3.9.2"
inputs=(--tables "$AUDIT_WORK/tables" --common "$AUDIT_WORK/extensions/common"
        --figure-data "$AUDIT_WORK/figure_data.csv")
python -m paired_audit.draw_current --legacy-transfer "${inputs[@]}" --font "DejaVu Sans" \
  --out "$AUDIT_WORK/figures/current"
deactivate
```

For an optional comparison with the published numbers, run `python -m paired_audit.check_current "${inputs[@]}"` before `deactivate`. This also reads `selected.csv` from the common schedule, the local beam, replication and transfer tables, and the reports from [the sensitivity checks](#recompute-from-private-inputs). A new fit can differ and fail this comparison. Drawing is independent of the comparison. In local mode, missing chr22 balance or a completely absent set of sequence reports produces an explicit `SKIPPED` message. A partial set of sequence reports fails verification. The release check requires every report.

## Paired audit

Run from the repository root in a single Bash session. Keep the same input and working directories across stages. If you only want the published figures, use [the offline commands](#check-the-aggregates).

1. [Build the chromosome 22 panels and train both models](#local-reconstruction-with-public-inputs).
2. [Run the transfer analyses and NT pairing](#chromosome-and-population-transfer-matched-epochs-and-nt-pairing), then [export the extensions](#run-the-extensions-from-local-inputs).
3. [Recompute sensitivity checks](#recompute-from-private-inputs) and [sequence controls](#sequence-controls-at-fixed-thresholds) for the appendix.
4. [Run continuous transfer](#replaying-continuous-window-transfer) and [the common schedule](#replaying-the-common-schedule). Use the [local figure commands](#local-figures) to rebuild the synthetic sweep and plot Figures 2–4.

<a id="reproduce-model-measurements"></a>
### Local reconstruction with public inputs

The following optional Linux workflow trains models on one visible GPU. For a non-executing preview use `python -m paired_audit.run fit --plan`. Keep input data and the entire work directory outside the checkout. Use fresh directories for a new setup. No rare windows, provenance by participant, individual scores or fitted checkpoints are distributed.

1. Put the chr22 VCF and FASTA listed below under `$GLMEXT_DATA/human/`. Place the [GUE](https://github.com/MAGICS-LAB/DNABERT_2) human promoter 300 all train/test splits in `$GLMEXT_DATA/gue/prom_300_all_{train,test}.csv` with columns `sequence,label`.
2. Download the [DNABERT-2 MLM](https://huggingface.co/zhihan1996/DNABERT-2-117M) files into `$DNABERT2_ROOT` and [NT v2 250M](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species) into `$NT_ROOT/nucleotide-transformer-v2-250m-multi-species/`. Review the upstream custom code before loading it. [Input hashes](paired_audit/inputs.sha256) identify the exact source files used. A different assembly, FASTA layout, model snapshot or code file can change the checks.
3. Adjust the paths below. The first builder reconstructs the old positional exclusion set. The second selects 400 training-pool records and 6,000 external records using phased SNVs, including common alleles. The old builder's phased flag does not implement that selection. Both model loaders read their local checkpoint directories. If the hash check fails, inspect the input version before running training.

For K = 18 through 22 save [IGSR](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/) `ALL.chrK.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz` as `$GLMEXT_DATA/human/ALL.chrK.GRCh38.phased.vcf.gz` (replace K). Decompress [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/) `chrK.fa.gz` alongside it as `chrK.fa`. Check the six files for 18–20 against [the additional hashes](paired_audit/extension_inputs.sha256). The original manifest covers 21 and 22.

```bash
set -euo pipefail
umask 077
export GLMEXT_DATA="$HOME/genomic-inputs"
export DNABERT2_ROOT="$HOME/models/DNABERT2"
export NT_ROOT="$HOME/models/NT"
export AUDIT_WORK="$HOME/paired-local"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1
python3.10 -m venv .venv-paired
source .venv-paired/bin/activate
python -m pip install "numpy==1.24.3" "torch==2.1.1" "scipy==1.15.1" \
    "scikit-learn==1.5.1" "transformers==4.29.2" "tokenizers==0.13.3" \
    "huggingface_hub==0.24.6" "einops==0.8.0"
python -m paired_audit.verify_inputs bpe
python -m pilot2.human_canary --seed 0
python -m paired_audit.records --out "$GLMEXT_DATA/reviewer_20261030_v1"
python -m paired_audit.run fit
python -m paired_audit.run cross
python -m paired_audit.run statistics
python -m paired_audit.run trajectory
python -m paired_audit.run beam
python -m paired_audit.run original
python -m paired_audit.run diagnostics
python -m paired_audit.diagnostic_counts
deactivate
```

`fit` builds five phased and five shuffled fits. `cross` scores the opposite calibration construction with the same batch boundaries. `statistics` reads these caches only. The next two stages evaluate the phased checkpoints and beam lists. `original` and `diagnostics` supply the positional comparison, ranking, variant and search controls. For the NT panel, keep the same paths and use a separate environment. The NT stage checks the BPE host and record alignment before training three seeds.

```bash
python3.10 -m venv .venv-nt
source .venv-nt/bin/activate
python -m pip install "numpy==1.24.3" "torch==2.1.1" "transformers==4.44.2" \
    "tokenizers==0.19.1" "huggingface_hub==0.24.6"
python -m paired_audit.verify_inputs nt
python -m paired_audit.run nt
python -m paired_audit.export --out "$AUDIT_WORK/tables"
python -I paired_audit/check.py --base-only --data "$AUDIT_WORK/tables"
deactivate
```

### Chromosome and population transfer, matched epochs and NT pairing

The previous export produces the base 24 tables. Complete the following stages before redrawing. Keep the environment variables set. Add IGSR `ALL.chr21.GRCh38.phased.vcf.gz`, its GRCh38 `chr21.fa` and the 1000 Genomes Phase 3 `integrated_call_samples_v3.20130502.ALL.panel` under `$GLMEXT_DATA/human`. Use a fresh private workspace for each input version. Keep record metadata, labels, caches and weights private.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
python -m paired_audit.verify_inputs transfer
python -m paired_audit.transfer_chr
python -m paired_audit.transfer pop
python -m paired_audit.transfer align
python -m paired_audit.transfer chrB
deactivate
source .venv-nt/bin/activate
python -m paired_audit.transfer alignN
python -m paired_audit.transfer chr
python -m paired_audit.transfer_train
python -m paired_audit.transfer shuffle
python -m paired_audit.paired_limits
python -m paired_audit.transfer_export "$AUDIT_WORK/measurements/transfer" "$AUDIT_WORK/tables"
python -I paired_audit/check.py --data "$AUDIT_WORK/tables"
deactivate
```

The new input check covers the chromosome 21 FASTA, VCF and Phase 3 panel. Start in a fresh private workspace if inputs, weights or scoring code change. Transfer caches without matching identities cannot be reused. Run all scoring stages before computing intervals. `paired_limits.csv` reports paired differences in percentage points at nominal 1% for split 1234, reference gain. For FP, replace chr22 calibration with chr21 and resample calibration positions and test negatives separately. For TP, compare matched shuffled minus matched phased NT and resample calibration and members separately. Share indices within each pair and refit thresholds in 2,000 draws. Percentile limits condition on fitted weights and do not account for genomic clustering. The offline check verifies counts and differences. Recomputing endpoints requires private scores.

In `transfer.csv`, split 1234 uses seeds 0–2. The training and test sets share the same construction. The chr21 condition replaces the chr22 calibration sequences only. Strict exceedance of the 30th or 3rd largest score targets 1% or 0.1% FPR. TP and FP denominators are 50 and 3,000. The phased NT rows use `scores.csv`. For `population.csv`, stratify by selected carriers' superpopulation labels and keep the target tests fixed over 1,000 equal-size calibration draws per direction. Quantiles describe calibration subsampling only.

Run `paired_audit.export` in an empty output directory after the base stages. Keep the resulting tables in place for `paired_audit.transfer_export`, which adds `transfer.csv` and `population.csv` and requires both names to be unused. Floating-point kernels and software versions can affect trained scores. To compare with the released tables, run the offline check with and without `--data`. The code never downloads a private checkpoint.

For an existing complete set of local caches, keep `GLMEXT_DATA` and `AUDIT_WORK` set. Run `python -m paired_audit.diagnostic_counts` in the BPE environment, then run the export and check commands above with a fresh output directory. This path reads cached scores, record metadata and the chromosome 22 reference. It writes only counts and summaries to `$AUDIT_WORK/diagnostics/diagnostic_counts.json` and needs no model calls. The exporter reads the pretrained calibration counts from the paired and NT summaries. To reuse only the published aggregates, follow [the aggregate checks](#check-the-aggregates).

### Run the extensions from local inputs

Complete both model workflows and the chromosome transfer steps above first. Keep their paths, caches and 27 exported tables. Run from the repository root in Linux with one visible GPU for the model stages. To print the queue without loading a model, use `python -m paired_audit.extension_run bpe --plan` (likewise for `panels`, `nt` or `export`). The commands below execute the jobs.

Check all 28 inputs before running the extension stages.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
python -m paired_audit.verify_inputs all
python -m paired_audit.extension_run panels
python -m paired_audit.extension_run bpe
deactivate
source .venv-nt/bin/activate
python -m paired_audit.extension_run nt
deactivate
source .venv-paired/bin/activate
python -m paired_audit.extension_run export
export AUDIT_TABLES="$AUDIT_WORK/tables"
python -I paired_audit/check.py --data "$AUDIT_TABLES"
python -I paired_audit/extended.py
deactivate
unset AUDIT_TABLES
```

* `panels` builds each panel once in a fresh process. The 19/21 insertion panels, the continuous 22 panel and the four transfer pools have separate selection rules. A transfer pool uses 7,000 candidates with seed 20261030, excludes matches to the original chr22 pools on both strands and checks against the training corpus. Each source directory has its own `pool.npy`.
* `bpe` and `nt` cover 24 independent fits on 19 and 21, three continuous-window fits, three mixed-flank fits, six complementary allele fits and four transfer sources per model. DNABERT-2 warms up for 10% of updates. NT uses a constant rate.
* `export` reads completed private caches without new model calls. It replaces the nine extension CSVs under `$AUDIT_WORK/tables`.
* Use a fresh private workspace if inputs or software change. Keep the whole `extensions/` working tree private, including sequence panels, coordinates, scores and fitted weights. Only the fixed aggregate columns are intended for sharing. Offline checks reproduce the reported summaries from the distributed tables. Independent training may vary with hardware and library versions.

### Replaying continuous-window transfer

After the extension workflow, keep its environment variables and three continuous chr22 fits. Start in the repository root with one visible GPU. Use `all --plan` to preview the steps. The stages `panels`, `score` and `compare` also run separately. Only `score` needs a GPU.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
export AUDIT_TABLES="$AUDIT_WORK/tables"
python -m paired_audit.continuous.run all
python -m paired_audit.continuous.check --data "$AUDIT_TABLES"
python -m paired_audit.continuous.intervals --input "$AUDIT_TABLES/continuous/aggregate.json"
deactivate
unset AUDIT_TABLES
```

1. Rebuild and verify the chr22 split above. Use the same filters, random seed and carrier partition on chr21. Exclude both orientations of center matches anywhere in the chr22 training rows or among chr22 nonmember centers. Take the first 3,000 eligible chr21 calibration windows.
2. Score the middle 96 nt with both 96 nt flanks intact, before fine-tuning and at epochs 15, 50, 80 and 150 for seeds 0–2. Reuse all chr22 scores. Set each threshold to the 30th largest calibration score and count strict exceedances.
3. Subtract the chr22-calibrated rates from the chr21-calibrated rates. Resample selected carriers 5,000 times (seed 12292026) in three groups, members, test nonmembers and the union of calibration carriers. The two calibration sets share 622 carriers. Each draw preserves their pairing and uses the same multiplicities across fits. Refit each threshold at ascending rank ceil(0.99 × (n + 1)) for the resampled size n. Take percentiles after averaging seed differences within each draw. Validation checks the 25 count pairs and independently expands the draws for mean reference gain at epochs 50 and 150.

Keep `$AUDIT_WORK/extensions/continuous` private, including carrier keys and per-window scores. Only the aggregate goes under `tables/continuous`.

### Replaying the common schedule

First complete both paired model workflows and the extension panels above. Retain the private workspace and model paths. Add the [GUE prom_300_all development split](https://github.com/MAGICS-LAB/DNABERT_2) beside train and test, with the same columns. Verify its hash below. Start with a fresh common subdirectory. Append `--plan` to any run stage for a preview. Use the same inputs when resuming.

The panels stage recomputes carrier transfer from chr22 scores and Phase 3 labels and builds two dinucleotide controls. B and N each train and evaluate 18 fits. Rerun an interrupted model stage in the same environment to resume from five-epoch snapshots. For each chromosome and seed, joint selection restricts each of six fits to 110% of its minimum measured loss and the development MCC spread to 0.02. Maximize total epochs, then minimize spread, then choose the lexicographically greatest epoch tuple in fixed order. Infeasible sets have no joint row. Evaluate the test split after selection.

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source .venv-paired/bin/activate
python -m paired_audit.verify_inputs all
echo "d55d950af5d3a7882f9706cd25309a3f513ce7c60bf39d0cc423c8bffd5a5a3c  $GLMEXT_DATA/gue/prom_300_all_dev.csv" | sha256sum -c -
python -m paired_audit.common.run panels
python -m paired_audit.common.run B
deactivate
source .venv-nt/bin/activate
python -m pip install "scipy==1.15.1" "scikit-learn==1.5.1" "einops==0.8.0"
python -m paired_audit.common.run N
python -m paired_audit.common.run choose
python -m paired_audit.common.run testN
deactivate
source .venv-paired/bin/activate
python -m paired_audit.common.run testB
python -m paired_audit.common.run collect
export COMMON_INPUT="$AUDIT_WORK/extensions/common"
python -m paired_audit.common.summary
unset COMMON_INPUT
deactivate
```

The release includes 1,512 trajectory rows, 288 matched rows, 288 paired differences and six support rows. Construction order is phased, dinuc, shuffle. Scores are gain and loss (negative loss). In population_summary.json each fp, tp and delta_pp vector gives the mean and 2.5th, 50th and 97.5th percentiles over 1,000 eligible splits with 250 records per half per group. TP uses the original 50 members and does not measure group-specific detection. Keep all per-record scores, sequences, carrier assignments, weights and intermediate files private.

## Release boundaries and interpretation

Use the current checkout for reproduction. Earlier revisions included record-level
metadata and sequences from the historical corpus-size study. We removed those
run directories and their linked scores from the current tree. Earlier commits
and copies may retain them. Please avoid redistributing those snapshots.
Run `python check_release.py` to scan staged files for known disclosure patterns.

All source inputs are public. The release includes aggregate measurements and
redacted evaluation records, but not the consolidated human canary collection,
anchor-to-sample links, or fine-tuned weights. Reconstructing inputs and retraining
are separate from replaying published tables. Three training seeds reuse records
and do not constitute independent cohort replications. One numerical replay changed
extraction by six percentage points; that is not a general variance estimate or a
guarantee that membership rankings will be stable across platforms.

## Manuscript and public artifacts

This checkout includes code, released measurements and provenance. Manuscript sources, editable figure assets and earlier appendix sources stay outside the public release. The [archive](docs/ARCHIVE.md) preserves older commands, numbering and interpretation for readers comparing versions.

## Contents

- [Current measurements and checks](#current-audit)
- [Rebuild the paired audit](#paired-audit)
- [Release boundaries](#release-boundaries-and-interpretation)
- [Repository navigation and checks](#repository-navigation-and-checks)

<a id="offline-reproduction"></a><a id="common-training-schedule-and-disjoint-carriers"></a><a id="calibration-transfer-in-continuous-windows"></a><a id="additional-checks-on-fixed-scores"></a><a id="what-changes-across-chromosomes"></a><a id="reproduce-the-five-extensions"></a>

**Earlier paired audit** · [Offline reproduction](docs/ARCHIVE.md#offline-reproduction) · [Common schedule](docs/ARCHIVE.md#common-training-schedule-and-disjoint-carriers) · [Continuous windows](docs/ARCHIVE.md#calibration-transfer-in-continuous-windows) · [Fixed scores](docs/ARCHIVE.md#additional-checks-on-fixed-scores) · [Extensions](docs/ARCHIVE.md#reproduce-the-five-extensions)

<a id="original-study"></a><a id="main-findings"></a><a id="quick-start-regenerate-figures-and-tables"></a><a id="figure-and-table-provenance"></a><a id="decoder-commands-and-budgets"></a><a id="controlled-tokenizer-sweep"></a>

**Original ranking study** · [Findings](docs/ARCHIVE.md#main-findings) · [Quick start](docs/ARCHIVE.md#quick-start-regenerate-figures-and-tables) · [Figure sources](docs/ARCHIVE.md#figure-and-table-provenance) · [Models](docs/ARCHIVE.md#reproduce-model-measurements) · [Decoders](docs/ARCHIVE.md#decoder-commands-and-budgets) · [Tokenizers](docs/ARCHIVE.md#controlled-tokenizer-sweep)

<a id="evidence-map"></a><a id="supplementary-audit-details"></a><a id="measurement-campaigns-and-conditional-diagnostics"></a><a id="separate-fine-tuned-head-comparison"></a><a id="redrawing-the-membercontrol-split"></a>

**Earlier diagnostics** · [Evidence map](docs/ARCHIVE.md#evidence-map) · [Measurement campaigns](docs/ARCHIVE.md#measurement-campaigns-and-conditional-diagnostics) · [Fine-tuned head](docs/ARCHIVE.md#separate-fine-tuned-head-comparison) · [Split sensitivity](docs/ARCHIVE.md#redrawing-the-membercontrol-split)

## Repository navigation and checks

- [Measurement guide](results/README.md): provenance and reported quantities.
- [Code map](pilot2/README.md): current experiment and analysis entry points.
- [Repository guide](docs/REPOSITORY.md): current versus historical material.
- [Dated notes](notes/README.md): experiments and corrections. Older interpretations
  can be superseded; use the current paper and measurement guide.

`pilot2/` holds this study's code, `results/` its measurements, and `notes/` the dated
laboratory record. `pilot/` is a frozen earlier implementation. Optional regression check:

```bash
python -m unittest discover -s tests -v
```

## Credit and license

Built on Alexander Nemecek's GLM-Memorization framework and released genomic-model
backends. The predecessor is Nemecek et al., *Quantifying memorization and privacy
risks in genomic language models*, ACM-BCB 2026.
Licensed under [Apache License 2.0](LICENSE).
