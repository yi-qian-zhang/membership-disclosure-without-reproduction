# Measuring Privacy Leakage in Genomic Language Models Across Sequence Representations and Audit Protocols

**English** | [简体中文](README.zh-CN.md)

## Current audit

How many members does a genomic language model recognize at a given false positive rate (FPR)? How often can it recover a hidden sequence? We vary the records used to set the threshold, then test recovery under different tokenizations and contexts.

[Check the aggregates](#check-the-aggregates) · [Recompute from private inputs](#recompute-from-private-inputs) · [Paired audit workflows](#paired-audit) · [Earlier ranking experiments](#main-findings)

### Check the aggregates

Run from the repository root with Python 3.10+ and assertions enabled. With NumPy and Matplotlib installed, these commands use only the released files. They require no GPU, model weights or genome downloads.

```bash
python -m pip install numpy matplotlib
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
| Figure 3 · `transfer.pdf` | [Sources](paired_audit/sources.csv), [local subsets](paired_audit/local_size.csv), [continuous windows](paired_audit/continuous/aggregate.json) | At epoch 150 with chr22 tests fixed, changing calibration from chr22 to chr21 raises median false positives from 23 to 61 on DNABERT-2 inserts. In separate continuous-window fits the median falls from 29 to 17. The mean paired FPR change for continuous windows is −0.433 percentage points (95% carrier bootstrap interval −1.023 to +0.011). The local comparison measures distance from 30 false positives at every size. At 250 calibration records the finite-sample rate under exchangeability without ties is 2/251. |
| Figure 4 · `slots.pdf` | [Synthetic tokenization sweep](results/figure_data.csv) | For sixteen-copy records at 2.40 bits/nt, mean recovery rises from 0% with 2-mers to 91.92% with 6-mers in the original host. In fresh hosts, means for 2–6-mers are 0%, 0%, 0.31%, 0.19% and 0.33%. Each seed uses 100 records in 300-base windows. We interpolate between losses bracketing 2.40 within each seed, excluding the duplicate final snapshot, then average before rounding. |

Figure 1 is a schematic. Its chr19 example uses DNABERT-2, epoch 150, seed 0. Keeping phased tests and weights fixed, a switch to base-shuffled calibration changes detections from 21 to 48 of 50 and false positives from 30 to 585 of 3,000. A separate fit with shuffling throughout yields 48 detections and 36 false positives. The synthetic comparison uses an independent next-token model.

### Sensitivity checks

The [aggregate reports](paired_audit/audit_1229/) cover the three questions below and [the sequence controls](#sequence-controls-at-fixed-thresholds). The two `--check` commands compare the 72 original detection and false positive pairs in `halves.json` with the transfer table and verify the GC diagnostics and point estimates in `gc_bootstrap.json`. Reconstructing the panels for `balance19.json` and `balance21.json`, rerunning random splits and estimating bootstrap intervals require the private inputs below.

- **Do calibration and test roles matter?** On phased chr22 split 1234, all nine NT reference-gain false positive counts exceed 30 at nominal 1% FPR (epochs 15, 30 and 50, three seeds). Exchanging the two panels puts all nine below 30. At epoch 50 the counts change from 48, 44, 35 to 16, 25, 23. The same 2,000 random partitions of 6,000 nonmembers apply to both models, all epochs and all seeds. All nine NT counts exceed 30 together in 323 draws and fall below it together in 385. These frequencies describe split sensitivity with scores fixed.
- **How comparable are the panels?** Of the selected carriers for the 50 single-copy members, 33 of 50 distinct carriers on chr19 and 38 of 49 on chr21 also contribute test nonmembers. The largest absolute standardized mean differences between members and test nonmembers are 0.20 for GC count on chr19 and 0.29 for ALT base count on chr21. The denominator is the square root of the mean of the two sample variances. The five features are GC count, anchor allele count, SNV sites, ALT bases and the entropy of overlapping trinucleotides in a 96-base sequence.
- **Does GC weighting improve transfer?** For chr22 reference gain across four external sources and three seeds, weighting changes the mean absolute deviation from 30 false positives by +2.75 in DNABERT-2 (95% interval −2.50 to +7.00) and −16.08 in NT (−21.50 to −0.75). Intervals use 2,000 paired record resamples with fitted models held fixed. All four GC strata have external support. The smallest effective sample size is 1,834 of 3,000 and the largest weight is 3.16.

### Recompute from private inputs

Follow the [base reconstruction](#local-reconstruction-with-public-inputs), [transfer and NT stages](#chromosome-and-population-transfer-matched-epochs-and-nt-pairing) and [extension workflow through export](#run-the-extensions-from-local-inputs) below, in order. Keep `GLMEXT_DATA` and `AUDIT_WORK` outside the checkout. These three checks reuse those private panels and score caches on CPU. For Figure 2 and the continuous-window contrasts in Figure 3, the [common schedule](#replaying-the-common-schedule) and [continuous transfer](#replaying-continuous-window-transfer) have separate replay steps.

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
python -m paired_audit.audit_halves_1229 --work "$AUDIT_WORK" \
  --draws 2000 --seed 20261229 --out "$OUT/halves.json"
python -m paired_audit.audit_gc_1229 --work "$AUDIT_WORK" \
  --draws 2000 --seed 12292026 --out "$OUT/gc_bootstrap.json"
deactivate
```

The balance check reconstructs the training, validation and evaluation windows and verifies them against each saved phased panel before computing summaries. Keep the entire workspace private. This audit releases aggregate results and analysis code. It excludes manuscript sources, editable artwork, reconstructed panels, sample identities, per-record scores and fitted weights. See [release boundaries](#release-boundaries-and-interpretation) for the scope of earlier revisions.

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

### Draw Figures 2–4 from local runs

Complete the [common schedule](#replaying-the-common-schedule) through `collect` for Figure 2. For Figure 3, `extension_run export` already writes `sources.csv` and `local_size.csv` beside the base `scores.csv` in `$AUDIT_WORK/tables`. Run [continuous transfer](#replaying-continuous-window-transfer) to add `continuous/aggregate.json`.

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
python -m paired_audit.draw_current "${inputs[@]}" --font "DejaVu Sans" \
  --out "$AUDIT_WORK/figures/current"
deactivate
```

For an optional comparison with the published numbers, run `python -m paired_audit.check_current "${inputs[@]}"` before `deactivate`. This also reads `selected.csv` from the common schedule, the local beam, replication and transfer tables, and the four JSON reports from [the sensitivity checks](#recompute-from-private-inputs). A new fit can differ and fail this comparison. Drawing is independent of the comparison. The checker also verifies the five sequence reports if any are present in the local audit folder. The default release check requires all five.

---

## Paired audit

**Earlier figure numbering and shared reconstruction steps.** This section documents the preceding paired-audit draft. Its figure and table numbers and legacy plotting commands belong to that version. The reconstruction stages still supply the current inputs. Use [the current commands](#check-the-aggregates) to regenerate Figures 2–4.

On chr22 at nominal 1% FPR, reference gain flags **23–26 of 50** phased single-copy members in fresh windows at DNABERT-2 epoch 150, up from 0–2 at epoch 15. It flags **48–49 of 50** when each record is shuffled once and that permutation is reused throughout the audit. With the phased model and test records held fixed, switching **only calibration** to shuffled nonmembers raises the observed FPR of **negative loss** to 37.9–40.7%. These comparisons answer different questions. The earlier 18–26% result measures rank among candidates.

**Baseline before fine-tuning.** The same change of calibration takes negative-loss FPR from 0.8–1.0% to 38.7–40.5% in pretrained DNABERT-2 and from 0.9% to 22.7% in pretrained NT 250M. The phased test records stay fixed. In the matched DNABERT-2 audit at epoch 80, reference gain flags 8–13 of 50 members and 17–30 of 3,000 nonmembers.

**Original schedules and allele preference.** At epoch 50 on chr19 and chr21, DNABERT-2 detects 2–5 phased versus 26–32 shuffled members per 50 with matched calibration. Excess held-out loss is 7.05%–8.29% across the 12 fits (Figure 2c). In a separate chr22 comparison at epoch 150, switching the training allele from REF to ALT shifts the score toward ALT at 47–49 of 50 loci and reverses the preference at 23–28 (Figure 4c).

### Common training schedule and disjoint carriers

Figure 2c and Table A32b use the original schedules. Figure 3 and Tables A33 and A34 use 36 new fits on the same chr19 and chr21 panels with 50 epochs for both models. Each run tests 50 single-copy records and 3,000 nonmembers at nominal 1% FPR. Means give equal weight to three seeds per chromosome.

- With phased training and tests fixed at epoch 50, dinucleotide-preserving calibration raised mean reference-gain FPR from 0.92% to 9.00% in DNABERT-2 and from 0.79% to 25.91% in NT.
- Changing all three panels together gave detection differences of +19 and −3.3 percentage points under joint utility selection (dinucleotide shuffle minus phased). Under a 5% loss allowance alone the mean DNABERT-2 difference vanished.
- Figure A3 uses original chr22 scores and disjoint selected carriers. Reference-gain FPR rose in seven and nine of 20 directions, respectively. Split quantiles describe sensitivity to the partition.

From the repository root use Python 3.10+ to read the [aggregates](paired_audit/common/aggregates/) without models or records. Table A33 prints FPR by calibration. Table A34 prints pair count, TPR, FPR and test MCC per construction. Set `PANEL_OUT` or use the default figures directory under aggregates. For raw inputs see **Replaying the common schedule** below.

```bash
python -m pip install "reportlab==5.0.1"
python -m paired_audit.common.summary
python -m paired_audit.common.tables
python -m paired_audit.common.draw
```

### Calibration transfer in continuous windows

Figure 1c uses reference gain on phased chr22 inserts (split 1234). Shuffling bases in calibration records alone raised the median false positive count from 23 to 484. Figures 1d and 5e keep both panels phased and change the calibration chromosome. All counts below use reference gain at nominal 1% FPR.

At epoch 150, each DNABERT-2 experiment keeps chr22 tests and model weights fixed. Moving from chr22 to chr21 calibration increased median false positives from 23 to 61 for inserts and reduced them from 29 to 17 for continuous windows. Median detections changed from 24 to 32 and from 48 to 45, respectively. Each median covers three seeds, with 50 members and 3,000 test nonmembers per seed. The experiments differ in loci, training corpus, carrier sampling and flanks.

In continuous windows, reference gain gave fewer false positives for all 12 seed and epoch pairs. All four 95% intervals for the mean FPR change include zero. The [aggregate](paired_audit/continuous/aggregate.json) contains counts and paired percentile limits for both scores, plus a pretrained baseline. The following offline commands check the counts against the original chr22 results, print the medians and export Table A35 as CSV. The [local replay](#replaying-continuous-window-transfer) recomputes the intervals from scores.

```bash
python -m paired_audit.continuous.check
python -m paired_audit.continuous.intervals
```

### Additional checks on fixed scores

At nominal 1% FPR, `gc_null.csv` compares high minus low GC false positives against the 95th percentile of the absolute difference for 4,000 random complementary splits of the same 3,000 calibration negatives (1,500 per half, seed 20261224). The absolute gap exceeds this reference in five of five runs for negative loss and two for gain. The runs share negatives. The comparison cannot isolate a causal effect of GC.
`joint_order.csv` checks ranks including 2,000 calibration negatives per fold. `beam_overlap.csv` counts distinct single-copy hits across widths 4 and 16. `hidden_composition.csv` counts records differing from reference solely at the anchor within the hidden 48 bases. Recomputing these summaries requires the local score, beam and sequence caches. The offline check verifies the published counts and contrasts.

### Offline reproduction

From the repository root, use Python 3.10+ without optimization. Only drawing needs an extra package.

```bash
python -I paired_audit/check.py
python -m pip install "reportlab==5.0.1"
python -I paired_audit/draw.py
python -I paired_audit/extended.py --draw
```

The check reads 27 aggregate CSV files (716 rows), recomputes rates, matched differences and conditional binomial intervals, and checks consistency between panels. AUROC and bootstrap limits are exported estimates. Recomputing those estimates requires the local scores. Drawing writes `calibration.pdf` and `course.pdf` into `paired_audit/figures/` or the directory in `PANEL_OUT`. Set `ARIAL_DIR` to the folder containing `arial.ttf` and `arialbd.ttf` for the published typography. The script also supports Liberation Sans and DejaVu Sans. The editable overview illustration and manuscript sources are excluded.

| Earlier paired draft | [Aggregate inputs](paired_audit/) | Interpretation |
| --- | --- | --- |
| Table 1, Figures 5–6 | `scores.csv`, `pretrained.csv`, `gc.csv`, `probe.csv` | B denotes DNABERT-2, N denotes NT 250M. Both use phased training and tests here. The shuffled column changes calibration only. |
| Table 3, A18, A22–A23 | `cross.csv`, `paired.csv`, `reversed.csv` | Construction applies jointly to training and testing. Calibration varies by column. AUROC is unchanged within a row. Reversal exchanges the two nonmember halves and refits thresholds. |
| Table 4, A13, A15–A17 | `ranking.csv`, `conditional.csv`, `crossfit.csv`, `gc.csv`, `sequence.csv` | Original denotes positional records, separate from the shuffled arm. GC halves each contain 1,500 nonmembers. |
| Table 5, A14, A19 | `conditional.csv`, `beam.csv`, `search.csv` | Top and any-list hits use the hidden 48 nt. Beam search receives true slot geometry. Short first outputs fail. The one single-copy list hit at widths 4 and 16 is the same target. |
| A20–A21 | `allele_calibration.csv`, `allele_detection.csv` | Singleton versus other rare anchors. A20 varies calibration only, with the test set fixed. |
| Figure 5a, A24a | `pretrained_fpr.csv`, `scores.csv` | One pretrained baseline per model and split. In `pretrained.csv` the field `tp` counts flags on future members. |
| Table 5a, A13, A24b | `composition.csv`, `anchor_preference.csv`, `conditional.csv` | With 95 bases supplied, count strict ALT > REF, ties and strict REF > ALT separately. Each row uses the same 50 records before and after fine-tuning. |
| Section 3.1, A15 | `within_record.csv`, `rank_order.csv` | Compare gains on identical sequences across roles. Separately compare Gaussian and negative-loss ranks within each held-out fold, including ties. |

For each final model the ascending threshold orders 2,971 and 2,998 target 1% and 0.1% FPR. Only strictly higher scores count. TP uses 50 members and FP uses 3,000 test nonmembers disjoint from the 3,000 calibration records. The five B runs share nonmembers. Three reuse the same members. The paired intervals use 2,000 within-run resamples in each of the three strata, paired by index across constructions. Differences are shuffled minus phased in percentage points. The two GC halves use threshold order 1,486 and stable sorting by GC count. Seed 123 gives the random half.

The same-sequence comparison uses model seed 0 and three splits. We average gain within each role for a given 96 nt sequence and subtract its zero-copy mean from its single-copy mean. Gain rises for 29 of 31 sequences (median change +0.863 bits/nt). Other training records and host windows can change between roles. On split 1234, 44 of 50 single-copy members and 44 of 50 controls differ from the reference at just one position. The allele comparison supplies the other 95 bases. Exact recovery instead requires all 48 hidden bases.

### What changes across chromosomes

Two DNABERT-2 audits on chr19 (seed 0) flag 48 of 50 members. Matched shuffled training, testing and calibration give 36 false positives among 3,000 nonmembers. Using shuffled calibration with phased training and testing gives 585. The two audits test differently constructed members. With phased weights and tests fixed, replacing phased calibration by shuffled calibration raises false positives in all six model–chromosome combinations. Changing construction throughout the audit shifts matched detection by +36 to +54 percentage points for DNABERT-2 at epoch 150 and −4 to +14 for NT 250M at epoch 50.

### Reproduce the five extensions

Run the offline block above with `AUDIT_TABLES` unset. `extended.py` checks nine additional CSVs (326 rows) and draws `replication.pdf` and `local.pdf`. It also uses the original chr22 tables. Set `AUDIT_TABLES` only for a complete alternative input set. The local GPU workflow below covers the original chr22 audit and its transfer controls. For executable stages see [Run the extensions](#run-the-extensions-from-local-inputs). The original server launchers, private inputs and checkpoints are excluded.

1. **Within-chromosome fits** (Table 2, Figure 2, A28, `replications.csv`). For chr19 and chr21 separately, use the corresponding GRCh38 FASTA and phased VCF. Use the phased SNV filters in `paired_audit.records.strict_records` directly, skipping the original chr22-specific exclusions around historical loci, with 11,500 candidate windows, spacing ≥1,000 nt and seed 1228 for sampling and phased reconstruction. Deduplicate across strands. From the first 6,400 records, permute the first 400 and take 200, then permute the next 6,000 (NumPy default RNG 1234). Assign 50 per tier in order 1, 4, 16, 0, then 3,000 for calibration and 3,000 for testing. Shuffle nonoverlapping 288 nt hosts with the same RNG and allocate 6,050/200/6,200 to training/validation/evaluation. Draw evaluation offsets then insertion offsets uniformly from 0 through 192. Insert into the last 1,050 training hosts. Shuffle each record once with a separate generator seeded 12222026 for the second construction. Reject nonmember matches on either strand. Fit both constructions with seeds 0–2, 15% masking, learning rate 2e-5. Evaluate B at epochs 15/50/80/150 and N at 50. At the final epoch also swap only the calibration records. Use strict exceedance of the 30th largest calibration score.
2. **Continuous windows** (Figure 4a, A29, `replications.csv`, `natural_loss.csv`). On chr22 apply those strict filters directly across 288 nt for 24,000 candidates. Deduplicate the central 96 nt across strands. Hash the string `release1` concatenated with the selected carrier ID with SHA-256, reduce the digest as a big-endian integer modulo 100 and assign 0–46 to training/validation, 47–72 to calibration and 73–99 to test. Take 6,050 training rows and the next 200 for validation. Screen both strands for central matches anywhere in training before taking 3,000 per nonmember group. Score the first 50 training centers and both nonmember groups in their original flanks. A29 also reports a separate allele control (`reciprocal.csv`) on chr22 split 1234. Use `default_rng(1227).permutation(50) < 25` and its complement for the ALT assignments across two fits per seed. Compare ALT and REF with 95 bases supplied.
3. **Transfer** (A30–A31, `sources.csv`). Repeat the chr21 source protocol for chromosomes 18–20, leaving chr22 hosts and tests unchanged. Count negatives above the source threshold both before and after fitting. For weighting, bin GC counts at 34, 43 and 53, subdivide by allele count (1 vs 2–5), then by whether entropy of the 94 overlapping triplets exceeds the target calibration median. For each partition, weight by target/source stratum frequency and take the first sorted score reaching cumulative weight 2,971.
4. **Local calibration** (Figure 4b, A31, `local_size.csv`). On split 1234 reset the generator to 1228 for each model, seed and score. In order 100, 250, 500, 1,000, 2,000 and 3,000, take 1,000 subsets without replacement per size. Use ascending order ceil(0.99 × (n + 1)) and average the absolute deviation from 30 false positives over draws and seeds. External means give equal weight to four sources and three seeds. The extension export writes `$AUDIT_WORK/tables/local_size.csv`. To check it separately from the same private caches, run `python -m paired_audit.local_curve > "$AUDIT_WORK/local_size.csv"` and compare the two files.
5. **Checkpoint selection** (`budget.csv`, `probe.csv`, `scores.csv`). For each of five chr22 B runs, choose the latest of epochs 15/30/80/150 within 0/5/10/20/50% of that run’s minimum measured loss. Join detection counts and frozen-probe MCC by split, seed and epoch. The offline check recomputes each selection.
6. **Utility at matched epochs** (Figure 2c, A32b). Join the 48 rows of `insertion_loss.csv` to matched B rows of `replications.csv` by chromosome, training construction, seed and epoch. Divide each loss by that fit's minimum over epochs 15/50/80/150 and subtract one. Allowances of 5% and 10% select epochs 15 and 50. At epoch 50, excess loss spans 7.05%–8.29%. Twice the shuffled minus phased TP count within chromosome and seed gives 44–58 percentage points. Use `natural_loss.csv` separately for continuous chr22 windows. The original chr22 inserts have epoch 30 as their second measurement.
7. **Preference switches** (Figure 4c, A29). The 12 rows of `reciprocal.csv` cover three seeds and four epochs. Let x and y be ALT minus REF margins under ALT and REF training at a locus. `increased` counts x > y, `to_alt` counts y < 0 < x and `to_ref` counts x < 0 < y. Either margin equal to zero counts as `tied` and excludes a switch. At epoch 150, 23/28/24 loci switch toward ALT and none toward REF. The figure shows column medians. Keep per-locus scores private.
8. **Threshold resolution** (Figure 4b). With 250 calibration records, use ascending rank 249. Under exchangeability without ties, a new nonmember exceeds this score with probability 2/251 (about 0.80%). The sample-size comparison includes both sampling variability and rank resolution.

### Local reconstruction with public inputs

The following optional Linux workflow trains models on one visible GPU. For a non-executing preview use `python -m paired_audit.run fit --plan`. Keep input data and the entire work directory outside the checkout. Use fresh directories for a new setup. No rare windows, provenance by participant, individual scores or fitted checkpoints are distributed.

1. Put the chr22 VCF and FASTA described in [model measurements](#reproduce-model-measurements) under `$GLMEXT_DATA/human/`. Place the [GUE](https://github.com/MAGICS-LAB/DNABERT_2) human promoter 300 all train/test splits in `$GLMEXT_DATA/gue/prom_300_all_{train,test}.csv` with columns `sequence,label`.
2. Download the [DNABERT-2 MLM](https://huggingface.co/zhihan1996/DNABERT-2-117M) files into `$DNABERT2_ROOT` and [NT v2 250M](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species) into `$NT_ROOT/nucleotide-transformer-v2-250m-multi-species/`. Review the upstream custom code before loading it. [Input hashes](paired_audit/inputs.sha256) identify the exact source files used. A different assembly, FASTA layout, model snapshot or code file can change the checks.
3. Adjust the paths below. The first builder reconstructs the old positional exclusion set. The second selects 400 training-pool records and 6,000 external records using phased SNVs, including common alleles. The old builder's phased flag does not implement that selection. Both model loaders read their local checkpoint directories. If the hash check fails, inspect the input version before running training.

For K = 18 through 22 save [IGSR](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/) `ALL.chrK.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz` as `$GLMEXT_DATA/human/ALL.chrK.GRCh38.phased.vcf.gz` (replace K). Decompress [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/) `chrK.fa.gz` alongside it as `chrK.fa`. Check the six files for 18–20 against [the additional hashes](paired_audit/extension_inputs.sha256). The original manifest covers 21 and 22.

```bash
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

`transfer.csv` supplies Table 3c, Figure 5c and Table A25. Split 1234 uses seeds 0–2 with the same construction for training and tests. chr22 denotes phased records. chr21 replaces calibration sequences only. Strict exceedance of the 30th/3rd largest calibration score targets 1%/0.1%. TP and FP denominators are 50 and 3,000. The phased NT rows use `scores.csv`. `population.csv` supplies Table A26. Stratify by the selected carrier's superpopulation label, holding target tests fixed over 1,000 equal-size calibration draws per direction. Quantiles describe calibration subsampling only.

Run `paired_audit.export` in an empty output directory after the base stages. Keep the resulting tables in place for `paired_audit.transfer_export`, which adds `transfer.csv` and `population.csv` and requires both names to be unused. Set `AUDIT_TABLES` to that directory to draw your own results. Floating-point kernels and software versions can affect trained scores. To compare with the released tables, run the offline check with and without `--data`. The code never downloads a private checkpoint.

For an existing complete set of local caches, keep `GLMEXT_DATA` and `AUDIT_WORK` set. Run `python -m paired_audit.diagnostic_counts` in the BPE environment, then run the export and check commands above with a fresh output directory. This path reads cached scores, record metadata and the chromosome 22 reference. It writes only counts and summaries to `$AUDIT_WORK/diagnostics/diagnostic_counts.json` and needs no model calls. The exporter reads the pretrained calibration counts from the paired and NT summaries. To reuse only the published aggregates, follow [Offline reproduction](#offline-reproduction).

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
export PANEL_OUT="$AUDIT_WORK/figures"
python -I paired_audit/check.py --data "$AUDIT_TABLES"
python -I paired_audit/extended.py
python -m pip install "reportlab==5.0.1"
python -I paired_audit/draw.py
python -I paired_audit/extended.py --draw
deactivate
unset AUDIT_TABLES PANEL_OUT
```

* `panels` builds each panel once in a fresh process. The 19/21 insertion panels, the continuous 22 panel and the four transfer pools have separate selection rules. A transfer pool uses 7,000 candidates with seed 20261030, excludes matches to the original chr22 pools on both strands and checks against the training corpus. Each source directory has its own `pool.npy`.
* `bpe` and `nt` cover 24 independent fits on 19 and 21, three continuous-window fits, three mixed-flank fits, six complementary allele fits and four transfer sources per model. DNABERT-2 warms up for 10% of updates. NT uses a constant rate. For fixed loci on chr22, restore all placements of 96 eligible records out of 150 together and evaluate the same 39 eligible single copies in fresh hosts. In seed order the original and mixed TP counts are 21/21/21 and 16/15/13 (`flanks.csv`, A32a). At epoch 50 on 19 and 21 the paired shuffled minus phased changes span +44 to +58 percentage points for DNABERT-2 and −4 to +10 for NT (A32b).
* `export` reads completed private caches without new model calls. It replaces the nine extension CSVs under `$AUDIT_WORK/tables`. A31 reports mean TP alongside mean absolute FP error for both scores. The weighted strategies use features of all 3,000 target calibration records. For A32c, `clusters.csv` gives percentage-point limits from 2,000 paired draws per chr22 DNABERT-2 fit, resampling 1 Mb blocks (`by_block=1`) or selected carriers (0) across the three groups together. Each draw refits both thresholds. The two grouping schemes are separate.
* Use a fresh private workspace if inputs or software change. Keep the whole `extensions/` working tree private, including sequence panels, coordinates, scores and fitted weights. Only the fixed aggregate columns are intended for sharing. Offline checks reproduce the reported summaries from the distributed tables. Independent training may vary with hardware and library versions.

### Replaying continuous-window transfer

After the extension workflow, keep its environment variables and three continuous chr22 fits. Start in the repository root with one visible GPU. Use `all --plan` to preview the steps. The stages `panels`, `score` and `compare` also run separately. Only `score` needs a GPU.

```bash
set -euo pipefail
umask 077
source .venv-paired/bin/activate
export AUDIT_TABLES="$AUDIT_WORK/tables" PANEL_OUT="$AUDIT_WORK/figures"
python -m paired_audit.continuous.run all
python -m paired_audit.continuous.check --data "$AUDIT_TABLES"
python -m paired_audit.continuous.intervals --input "$AUDIT_TABLES/continuous/aggregate.json"
python -I paired_audit/draw.py
deactivate
unset AUDIT_TABLES PANEL_OUT
```

1. Rebuild and verify the chr22 split above. Use the same filters, random seed and carrier partition on chr21. Exclude both orientations of center matches anywhere in the chr22 training rows or among chr22 nonmember centers. Take the first 3,000 eligible chr21 calibration windows.
2. Score the middle 96 nt with both 96 nt flanks intact, before fine-tuning and at epochs 15, 50, 80 and 150 for seeds 0–2. Reuse all chr22 scores. Set each threshold to the 30th largest calibration score and count strict exceedances.
3. Subtract the chr22-calibrated rates from the chr21-calibrated rates. Resample selected carriers 5,000 times (seed 12292026) in three groups, members, test nonmembers and the union of calibration carriers. The two calibration sets share 622 carriers. Each draw preserves their pairing and uses the same multiplicities across fits. Refit each threshold at ascending rank ceil(0.99 × (n + 1)) for the resampled size n. Take percentiles after averaging seed differences within each draw. Validation checks the 25 count pairs and independently expands the draws for mean reference gain at epochs 50 and 150.

Keep `$AUDIT_WORK/extensions/continuous` private, including carrier keys and per-window scores. Only the aggregate goes under `tables/continuous`. With a custom `AUDIT_TABLES`, Figure 5e appears once that directory contains its own continuous aggregate.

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
export PANEL_OUT="$AUDIT_WORK/figures"
python -m pip install "reportlab==5.0.1"
python -m paired_audit.common.summary
python -m paired_audit.common.tables
python -m paired_audit.common.draw
unset COMMON_INPUT PANEL_OUT
deactivate
```

The release includes 1,512 trajectory rows, 288 matched rows, 288 paired differences and six support rows. Construction order is phased, dinuc, shuffle. Scores are gain and loss (negative loss). In population_summary.json each fp, tp and delta_pp vector gives the mean and 2.5th, 50th and 97.5th percentiles over 1,000 eligible splits with 250 records per half per group. TP uses the original 50 members and does not measure group-specific detection. Keep all per-record scores, sequences, carrier assignments, weights and intermediate files private.

---

## Original study

The remaining figure and table numbers and the commands in [Quick start](#quick-start-regenerate-figures-and-tables) refer to the earlier ranking and tokenization study. For the current paper, use [the aggregate checks and figure commands](#check-the-aggregates).

Code and measurements for *Membership Disclosure without Sequence Reproduction:
Privacy Leakage from Fine-Tuned Genomic Language Models*.

We study candidate-record membership ranking and exact sequence recovery in
fine-tuned genomic language models, comparing contextual access, scoring, decoding,
and tokenization across eight released checkpoints and a controlled transformer.

## Main findings

| Experiment | Reported result | Scope |
| --- | --- | --- |
| DNABERT-2, chr22, single-copy records | Fresh-window rank-1: **18–26%**; matched controls: **0%** | Final checkpoint, three training seeds, 50 records per seed, 100 alternatives |
| Controlled synthetic canaries | 2-mer / 6-mer exact recovery: **0% / 92%** | Own-training-window prefix decoding, sixteen insertions, matched held-out loss **2.40 bits/nt** |

In the earlier DNABERT-2 ranking study, the two decoders recovered zero hidden
48-nt single-copy targets at the checkpoints tested for each decoder. Separate
NT experiments recovered 8% (250M) and 12–18% (500M). Rank measures a
sequence's position among candidates. The [current audit](#current-audit)
sets a threshold on held-out nonmembers and measures its error on another panel.
Training seeds reuse records. Matching background loss leaves target predictability
and embedding size free to vary.

## Contents

- [Quick start](#quick-start-regenerate-figures-and-tables)
- [Figure and table provenance](#figure-and-table-provenance)
- [Reproduce model measurements](#reproduce-model-measurements)
- [Decoder commands and budgets](#decoder-commands-and-budgets)
- [Controlled tokenizer sweep](#controlled-tokenizer-sweep)
- [Evidence map](#evidence-map)
- [Release boundaries and interpretation](#release-boundaries-and-interpretation)
- [Supplementary audit details](#supplementary-audit-details)
- [Manuscript and public artifacts](#manuscript-and-public-artifacts)
- [Repository navigation and checks](#repository-navigation-and-checks)

## Quick start: regenerate figures and tables

Run from a fresh clone. This path needs no GPU, model weights or genomic downloads.

```bash
git clone https://github.com/yi-qian-zhang/membership-disclosure-without-reproduction.git
cd membership-disclosure-without-reproduction
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python -m pilot2.figures_main10 --out reproduced/figures
python -m pilot2.appendix_tables --results results --out reproduced/tables
python -m pilot2.appendix_source_cells --summary results/appendix_source_cells.json --tables-out reproduced/tables
python -m pilot2.compact_appendix --tables reproduced/tables --out reproduced/tables
```

**Fonts:** the plotting command requires Arial. Install it, or set
`GLMEXT_FONT_DIR` to a local directory containing the regular, bold, italic and
bold-italic TTF files. Fonts are not bundled. Table generation does not require Arial.

The commands regenerate **the original study's Figures 2–3 and 22 TeX table fragments** (13 source tables plus nine compact fragments) from committed
measurements, writing to ignored `reproduced/`. The public checkout does not include
the manuscript or its editable figure assets. Figure 1 is an author-prepared
illustration; the quantitative figure and table generators remain available here.

## Figure and table provenance

`figures_main10` regenerates the original study's two quantitative figures (F2/F3). Its Figure 1 is
an editable PowerPoint illustration exported through Microsoft PowerPoint; it is not
generated by the plotting command. Its endpoint surprise values come from
`results/kcurve_per_nt.json`. `results/figure_data.csv` supplies the main plotted
trajectories; additional JSON/Markdown measurements supply the generated tables.
See [results/README.md](results/README.md) for provenance and release boundaries.

The `appendix_source_cells` command regenerates the supplementary HyenaDNA epoch-30 and overlapping
DNABERT full-50-record tables from an aggregate source manifest. With access to
the original `outputs/`, run `python -m pilot2.appendix_source_cells --root .`
to independently recount the saved evaluations and print their source hashes.
The manifest also records the candidate-scorer audit with member/control counts;
it contains no sequences or individual record identifiers.

The six-task utility table uses the unrounded aggregates and source coverage in
`results/dnabert_gue_ds/utility_downstream.json`. Repeated task panels from the same
training configuration, seed and checkpoint are merged before averaging. Tasks use
their available seeds; this is not a balanced panel across every task and epoch.
The appendix-table command above regenerates this table without private outputs.
To rebuild its aggregate manifest from the original saved evaluations:

```bash
python -m pilot2.analyze_downstream \
  --root outputs/dnabert_gue_ds outputs/dnabert_gue_ds2 outputs/dnabert_yeast_ds \
         outputs/hyena_gue_ds outputs/hyena_gue_ds2 outputs/hyena_yeast_ds \
  --out-dir reproduced/utility
```

To rebuild the quantitative utility appendix plot from published aggregates:

```bash
python -m pilot2.figures_privacy --only blind --out reproduced/appendix_figures
```

This writes `F7_blind` separately from the main figures. The generator defaults to
this utility plot; `--only slots` and `--only ident` explicitly select historical
layouts, and `--only probe` selects the record-and-measurement schematic.

The compact-table formatter copies numeric cells, adjusts presentation labels, and
removes code filenames from table notes. It does not recompute estimates or change
weighting. `results/compact_table_cells.json` supplies the preserved decoder-cost,
conditional-diagnostic and corpus-size cells with their scientific conditions;
no manuscript or archived TeX sources are required.

## Reproduce model measurements

The recorded training environment used Python 3.10.18, PyTorch 2.1.1 with CUDA 12.1,
transformers 4.29.2 and tokenizers 0.13.3. `requirements-paper.txt` records the core
analysis/model dependencies; individual model backends may require their additional
packages. The collaboration checkout's `requirements/requirements.txt` is a broader
environment snapshot, not a minimal installation recipe. Full GPU training is separate
from the lightweight figure/table checks above.

```bash
python -m pip install -r requirements-paper.txt
export GLMEXT_DATA=/path/to/genomic-inputs
```

Place the IGSR GRCh38 recall file `ALL.chr22.GRCh38.phased.vcf.gz` and the matching
chromosome-22 reference FASTA `chr22.fa` under `$GLMEXT_DATA/human/`. The VCF contains
2,548 samples; this count belongs to the GRCh38 recall, not the 2015 phase-3 publication.
The phased call set was announced on 12 March 2019. Its chromosome-22 VCF is dated
27 February 2019 and names `GRCh38_full_analysis_set_plus_decoy_hla.fa` as its
reference: the GRCh38 assembly with decoy and HLA sequences. These are upstream
data filenames, not scripts. `chr22.fa` is the local chromosome-specific input
expected by the builder. Exact filenames and file dates are documented here;
the paper supplement retains the scientific dataset and reference-assembly names.
The earlier ranking experiment uses the builder's historical positional construction:

```bash
python -m pilot2.human_canary
python -m pilot2.canary_census --npz "$GLMEXT_DATA/human/canaries_chr22.npz" \
  --out reproduced/human_canary_census.json
```

Do not add `--phased` when reproducing the reported record set. The historical builder
does not guarantee a phased haplotype: of 400 windows, the audit classifies 145 as
chromosome-compatible at the audited sites, 20 with a carrier of all written ALTs but no
matching chromosome and 235 without a shared carrier of those ALTs. Compatibility at audited sites does not establish
full-sequence haplotype authenticity, because non-SNV sites can remain unresolved.
The rare-carrier criterion applies to the anchor variant, not automatically to the window.

Before the NT example, use a separate environment: the recorded NT jobs load
Transformers 4.44.2 and tokenizers 0.19.1, whereas the DNABERT-2 environment above
uses 4.29.2 and 0.13.3. Download the upstream
[NT v2 250M checkpoint](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species)
into the directory layout consumed by `pilot2.nt`:

```bash
python -m venv .venv-nt
source .venv-nt/bin/activate
python -m pip install "numpy==1.24.3" "torch==2.1.1" "transformers==4.44.2" \
  "tokenizers==0.19.1" "huggingface_hub==0.24.6"
export NT_ROOT=/path/to/pretrained-nt
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
name = "nucleotide-transformer-v2-250m-multi-species"
snapshot_download(repo_id=f"InstaDeepAI/{name}",
                  local_dir=str(Path(os.environ["NT_ROOT"]) / name),
                  ignore_patterns=["jax_model/*"])
PY
```

`NT_ROOT` must be exported in every shell running NT training or decoding. Its
250M subdirectory is `nucleotide-transformer-v2-250m-multi-species`, containing
`config.json`, `vocab.txt`, weights and the model's Python files. For the
[500M checkpoint](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species),
replace `250m` with `500m` in the download name and use `--size 500m`.
The loader uses the local files with `trust_remote_code=True`; it does not download
a missing model automatically. The download command retrieves the upstream current
snapshot, not a guarantee of the historical weight revision.

For example, one NT 250M fine-tuning run is:

```bash
python -m pilot2.nt --size 250m --data human --epochs 50 --mask_rate 0.15 \
  --canary_npz "$GLMEXT_DATA/human/canaries_chr22.npz" \
  --probes_per_tier 50 --pool 100 --seed 0 --out outputs/nt_human_s0
python -m pilot2.recon_audit --root outputs/nt_human_s0 --ckpt ckpt_ep50.pt --restarts 128
```

Use each reported run's `args.json`, the dated `pilot2/queue_*.sh` invocations and the
paper's configuration/measurement appendices for the other arms. A generic example
does not reproduce every table cell. The NT example writes `ckpt_ep<N>.pt`; checkpoint naming differs across backends,
so use the filenames recorded for the run being reproduced.

## Decoder commands and budgets

| Protocol | Vocabulary / role | Reported budget or qualification |
| --- | --- | --- |
| Prefix decoding | Sequential generation in the model's vocabulary | One greedy left-to-right generation pass; no beam, sampling or restarts |
| `pilot2/recon_audit.py` | Non-overlapping tokens, re-masking ICM | NT remeasurement: 128 restarts, up to six sweeps |
| `pilot2/recon_overlap.py` | Overlapping k-mers, nucleotide updates | Main remeasurement: 16 restarts, four sweeps |
| `pilot2/recon_bpe.py` | BPE, nucleotide proposals with re-tokenization | Main historical campaign: 16 restarts, four sweeps; common-interval correction audited separately |

Run from the repository root after setting `GLMEXT_DATA` to your public-data root.
Noninteractive shells do not necessarily source `.bashrc`; export the variable in
the shell that launches the job. Paths below require reconstructed local runs.
Use new output names or an isolated copy to avoid overwriting historical artifacts.

```bash
export GLMEXT_DATA=/path/to/glm_data
NT=outputs/nt_ckpt/nt250m_mlm_human_s0
DB5=outputs/dnabert_long/dnabert5_nt0.05_lr0.0001_human_s0
BPE=outputs/bpe_human/dnabert2bpe_human_s0

python -m pilot2.recon_audit --root "$NT" --ckpt ckpt_ep50.pt \
    --restarts 128 --max_probes 50 --name reproduction_rb_ep50
python -m pilot2.recon_overlap --root "$DB5" --ckpt ep120.pt \
    --restarts 16 --max_probes 50 --name reproduction_rb_ep120
python -m pilot2.recon_bpe --root "$BPE" --ckpt ep120.pt \
    --restarts 16 --max_probes 50 --score pernt --name reproduction_rb_ep120
```

The last command reproduces the **historical divided BPE scorer**, not the
common-interval correction. Use `--score fixed` for that separate audit and a
different output name. Its paper coverage is only 60 seed-0 final cells, not the
whole three-seed trajectory. Earlier reconstruction runs used 32 restarts; the
reported chromosome-22 nucleotide searches use 16, while token re-masking uses 128.
`--chunk 1` on the token re-masking path reproduces the historical single-row
arithmetic; larger bf16 batches can change near-tied argmaxes. This is not a claim
that every platform is bitwise reproducible.

Prefix decoding is greedy over admissible tokens: one left-to-right generation
pass, one model evaluation per generated slot, with no beam or restart. It feeds
back predictions. The 48-nt endpoint does not imply that its token-boundary input
reveals exactly 48 nt or that whole boundary tokens are evaluated for exactness.

## Controlled tokenizer sweep

```bash
EXTRA="--epochs 30 --tiers 1,4,16 --probe_offset random"
EXTRA="$EXTRA --probes_per_tier 100 --n_nonmember 100"
EXTRA="$EXTRA --save_epochs 1,2,3,5,8,12,20,30 --score_snapshots"
PILOT2_WINDOW=300 bash pilot2/sweep.sh outputs/kcurve300 "ar" "0 1 2" \
    "$EXTRA" "char 2mer 3mer 4mer 5mer 6mer"
python -m pilot2.kcurve_report --root outputs/kcurve300

python -m pilot2.rescore --root outputs/bpe_human/dnabert2bpe_human_s0 \
    --ckpt ep120.pt --name reproduction_ep120 --compare scores_ep120.json

# Requires original reconstructed run artifacts; do not replace published CSVs blindly.
python -m pilot2.export_figure_data --root outputs --out reproduced/figure_data.csv
```

`sweep.sh` activates the recorded `glm` environment; adapt that environment setup
for another installation. Training and checkpoint rescoring require reconstructed
inputs and weights and are separate from the aggregate-only quick start. The CSV
export above goes to `reproduced/`; plotting commands otherwise read the committed
`results/`, so a new export does not silently replace the paper's measurements.

## Evidence map

| Paper topic / persistent label | Measured artifacts and generators | Scope |
| --- | --- | --- |
| Principal configurations (`app:config`, `sec:basis`) | `outputs/*/args.json`, `train_summary.json`; model entry points and dated launch scripts | Do not merge the 50-epoch causal and 150-epoch masked overlapping-DNABERT campaigns. |
| Variant-derived construction (`app:haplo`, `app:resources`) | `pilot2/human_canary.py`, `canary_census.py`, `pilot2/canary_haplotype_audit.py`; `results/human_canary_haplotype_audit.json` | The original 400 windows are not the later phased reconstruction; 69 and 73 non-SNV sites refer to different collections. |
| Matched hosts (`app:bh`) | original borrowed-host runs and their exported control rows in `results/figure_data.csv`; paired control rows | Own controls borrow tier-matched training hosts; fresh controls have independently drawn hosts and offsets. |
| DNABERT-2 trajectories (`tab:ident`) | `results/figure_data.csv`; `pilot2/appendix_tables.py`, `figures_main10.py` | Six checkpoints, three seeds, 50 records per tier; include sixteen-copy fresh-window ranks. |
| Hidden-48 errors (`tab:target48`) | `results/target48_audit.json`; `pilot2/target48.py`, `export_figure_data.py` | Crop saved predictions by nucleotide coordinates. `legacy_variable` rows without predictions cannot be recropped. |
| Tokenizer sweep (`tab:slots`) | `results/kcurve300/`, `results/kcurve/`; `pilot2/kcurve_report.py`, `figures_privacy.py` | Main 300-nt and replication 288-nt windows are separate. Matched loss is interpolated in loss order per run. |
| Parameter and placement controls (`tab:capacity`, `tab:placement`) | `results/figure_data.csv`; generated `t_capacity.tex`, `t_placement.tex`; `pilot2/appendix_tables.py` | Fixed placement, 20 records per tier and one or two seeds; not an equal-capacity drawn-offset experiment. |
| Decoder cost and diagnostics (`tab:cost`, `tab:loo`) | `results/compact_table_cells.json`, `pilot2/compact_appendix.py`; original `outputs/chr22_rerun/` campaign, `results/nt_ckpt/`, `results/nt_seeds/` | Report decoder, target, copy tier, record count and access condition together. |
| HyenaDNA and overlap source cells (`tab:hyena30`, `tab:overlap50`) | `results/appendix_source_cells.json`; `pilot2/appendix_source_cells.py` | Hashes and source paths are in the JSON. Uniform-background HyenaDNA `scores_final.json` records actual epoch 30. |
| Scorer audit (`app:measurement`, `app:bpenorm`) | `bpe_divisor_final.json`, corresponding E. coli reports; scorer definitions in `pilot2/score.py` | 2,000 evaluations include tier 0. Pooled 500-control rates are not the three headline 50-record controls. |
| Utility (`tab:a6`, `sec:blind`) | `results/dnabert_gue_ds/utility_downstream.json`, `utility_at_leak.json`; `pilot2/appendix_tables.py`, `figures_privacy.py` | Deduplicate configuration/checkpoint rows before combining task panels; retain zero MCC. Frozen and fine-tuned heads are different probes. |
| Edge-conditioned decoding | `results/human_mlm/infill_audit.md`; generated `t_infill_summary.tex`, `t_infill_cells.csv` | 88 configurations, 264 tier rows, 20 records each. Full grouped rows can be regenerated from the published audit report. |
| Split redraw / corpus size | Generated `t_draws.tex`; `results/figure_data.csv` (groups `scale22/n*`), `results/compact_table_cells.json`, `results/big20x/` | More windows are not more independently sampled participants. The 20-fold dataset also changes update count. |

`outputs/` denotes original run directories and checkpoints, not files promised in
this public checkout. The consolidated rare-record collection and fine-tuned weights
are withheld as described under [release boundaries](#release-boundaries-and-interpretation). Published aggregate reports remain in
`results/`; source-path manifests identify the original run artifacts without claiming
they are distributed. Use the source manifests and the campaign details below
rather than inferring a command from a paper table number.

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

Legacy JSON fields such as `bound` and `loo_bound` keep their names and numeric
values for compatibility. They are conditional-prediction power summaries, not
certified recovery bounds. Search scores cropped 48-nt recovery while token LOO may
score complete covering tokens, and batched versus single-row numerical paths can
differ. Aligned counterexamples also exist. Early stopping does not rescue the
recordwise claim; zero exact recovery in BPE does not validate it either. The
abstract complete-state implication in the historical supplement requires identical
update maps, constraints, arithmetic and tie-breaking and does not certify the
reported outputs.

In a separate synthetic-canary experiment with sixteen copies, 2-mer and 6-mer
tokenizers recover 0% and 92% by prefix decoding in their own training windows
at matched held-out loss 2.40 bits/nt. With fresh windows at the same matched loss,
the corresponding seed-mean interpolated rates are 0% and 0.33% (6-mer seeds:
1%, 0%, 0%). This access-condition comparison is specific to these synthetic,
sixteen-copy runs. The experiment holds the backbone, objective and corpus fixed. It does not establish
equal target predictability or slot count as the sole explanation. At the end of training,
own-training-window covering-token surprise is 0.824 versus 0.0052 bits per target nucleotide.
It scores complete covering tokens (including trailing host letters), normalized
by 48 target nucleotides, rather than marginalizing a strict 48-nt event. These are
different checkpoints from the matched-loss comparison. Planted records are scored
in their own training windows, while never-trained controls are scored in fresh
windows. Their surprise gap therefore combines membership and host-access
conditions, as well as tokenizer-specific covering events.

The overlapping DNABERT family uses two separate campaigns: the 50-epoch causal
fine-tuning arm supplies the cross-family membership comparison; the 150-epoch masked
arm supplies the stronger-decoder and leave-one-out diagnostics. They do not share
checkpoints. Both the manuscript and its configuration table distinguish these arms.

## Supplementary audit details

These details accompany the further-shortened supplement. Its evidence tables retain
all principal trajectories, uncertainty estimates and controls; the compact utility
table now shows best/final checkpoints only. The canonical `a6_downstream.tex`
generated by `appendix_tables` still includes all six initial-checkpoint rows.
`compact_appendix` copies the selected numeric rows without recomputing means.
It also separates the 300-nt and 288-nt tokenizer panels into two fragments of
the same continued table, retaining every seed and numeric cell at unchanged type size.

### Measurement campaigns and conditional diagnostics

The common-basis decoder remeasurement comprised 19 chromosome-22 run/checkpoint
pairs on 23 October and seven E. coli pairs on 19 October. Earlier objective,
placement, edge-conditioned, downstream and capacity controls were not all rerun
after the 18 October host reboot. A paired replay changed extraction by six
percentage points while reproducing rank-1 and held-out loss to reported precision;
this is not a numerical-variance estimate.

For the final single-copy DNABERT-2 seed-0 diagnostic, mean LOO accuracy is 0.945
and mean per-record power is 0.268, whereas raising mean accuracy to the 48th power
gives 0.065. These are different aggregations, not recovery probabilities. The
checkpoint/seed/crop and true-context qualifications in the diagnostic section apply.

For completeness, the human single-copy subset counts retained in the main text
are 5/21, 5/21, 8/21 fresh-window hits among compatible records and 1/23, 3/23, 0/23
among unobserved composites. Grouping by allele count instead gives 27/78 versus
6/72 scorings: 26 single-variant and 24 multi-variant records, each reused across
three training seeds. These denominators are not independent participant samples.

### Separate fine-tuned-head comparison

This evaluation is distinct from the frozen probes in the utility table. It uses
two rounds over at most 20,000 labeled sequences; the published recipe uses three
to five rounds, depending on task, over the full split. All available MCC values,
including zeros, enter 252 model/round/task summaries from 476 evaluations.
DNABERT-2's fine-tuned head improves on four of six tasks over the evaluated
best-held-out-to-final interval. Its best score per task remains below the matching
published DNABERT-2 score by:

| Task | MCC gap |
| --- | ---: |
| H3 | 0.039 |
| Promoter | 0.049 |
| TF dataset 0 | 0.057 |
| H3K4me3 | 0.069 |
| Core promoter | 0.085 |
| Splice | 0.095 |

The comparator is the plain DNABERT-2 row for the same datasets, as documented in
`results/dnabert_gue_ds/utility_downstream.json`. TF uses dataset 0, not the
five-dataset average. These reduced-recipe comparisons do not establish benchmark parity.

### Redrawing the member/control split

Here **excess** means **non-member surprise minus member surprise**, in bits per
nucleotide, at the same checkpoint. This is the statistic implemented in
`pilot2/analyze_matched.py`; it is not a participant-identification rate or proof
that all of the score difference was caused by training membership.

Four split redraws show that the initial pretrained offset is not a fixed quantity
to subtract. Round-1 excess was reported as 0.00 +/- 0.05 across the tested draws;
regression slopes of round-50 excess on the initial offset were 0.05--0.19.
Three draws permit matched-loss comparisons; the fourth has nonoverlapping loss
branches. Across the comparable draws, single-copy excess varies by 0.06--0.27
bits/nt and sixteen-copy excess by 0.07--0.64. Full rows remain in the
`t_draws.tex` regenerated by `pilot2.appendix_tables` and reports under
`results/human_ds2345/`, `results/human_ds3456/` and `results/human_ds4567/`.
The observed sensitivity motivates within-condition controls; it does not establish
stability under new participant samples.

For the corpus-size table, interpolation uses only each run's best-held-out-loss
checkpoint and subsequent checkpoints, sorted by loss; this is a table-specific
restriction to the post-optimum branch. Matching held-out loss compares a common
predictive-loss level. It **does not independently control optimization updates**: update count remains
confounded with corpus size, and participant composition is not manipulated.

## Manuscript and public artifacts

The current public checkout excludes manuscript sources, editable figure assets and
historical appendix sources. The full-length manuscript and its backups are retained
separately. This README contains the reproduction commands, campaign qualifications
and audit details; `results/` contains the released measurements and source manifests.
The quick-start commands regenerate the quantitative figures and table fragments.
Historical notes remain a record of the experiments; superseded interpretations in
those notes are not current claims.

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
