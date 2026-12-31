# Measuring Privacy Leakage in Genomic Language Models Across Sequence Representations and Audit Protocols

[English](README.md) | **简体中文**

## 当前版本的审计与复现

在给定误报率（FPR）下，基因组语言模型能识别多少成员记录？它又能多大程度上恢复被隐藏的序列？我们分别考察校准集如何改变判定阈值，以及分词和上下文如何影响序列恢复。

[核对发布结果](#离线核对汇总) · [从输入重建](#配对审计) · [使用本地汇总](#local-figures) · [历史版本](docs/ARCHIVE.zh-CN.md)

### 离线核对汇总

在仓库根目录使用 Python 3.10 及以上版本，保持断言开启。安装 NumPy 和 Matplotlib 后，以下命令只读取公开汇总，无需 GPU、模型权重或基因组数据。

```bash
python -m pip install numpy matplotlib
python -m paired_audit.replay_neighbors
python -m paired_audit.check_current
python -m paired_audit.audit_halves_1229 --check paired_audit/audit_1229/halves.json --transfer paired_audit/transfer.csv
python -m paired_audit.audit_gc_1229 --check paired_audit/audit_1229/gc_bootstrap.json --sources paired_audit/sources.csv
python -m paired_audit.draw_current --font "DejaVu Sans" --out reproduced/figures
```

如需使用论文中的 Arial 字体，安装 Arial 或将 `ARIAL_DIR` 指向含 `arial.ttf` 和 `arialbd.ttf` 的目录，并去掉 `--font "DejaVu Sans"`。使用 Matplotlib 自带的 DejaVu Sans 时，程序会缩小标签以适应同一面板。

| 当前结果 | 公开输入 | 核对要点 |
| --- | --- | --- |
| 成员检出与恢复 | [评分汇总](paired_audit/scores.csv)、[束搜索计数](paired_audit/beam.csv)、[束搜索重叠](paired_audit/beam_overlap.csv)、[重复实验](paired_audit/replications.csv) | 名义误报率为 1% 时，DNABERT-2 第 150 轮在 chr22 新宿主的定相植入组以参考增益检出 50 条单拷贝成员中的 24、24、23、23、26 条（五次拟合的中位数为 24）。宽度 4 和 16 的束搜索列表仅命中同一条单拷贝记录，该记录未超过检出阈值。 |
| 图 2 · `design.pdf` | [统一训练日程](paired_audit/common/aggregates/) | chr19 和 chr21 各用三个种子。固定定相模型和测试记录，改用保留双核苷酸计数的打乱记录校准，第 50 轮的平均参考增益误报率从 0.92% 升至 9.00%（DNABERT-2），从 0.79% 升至 25.91%（NT 250M）。按两个模型的上述顺序，参考增益的配对平均增幅为 8.08 和 25.12 个百分点，负损失为 37.67 和 28.84 个百分点。每次定相拟合选取基因组损失较最低值上升不超过 5% 的最晚检查点时（分别为第 30 和 20 轮），两组的参考增益误报率分别从 0.96% 升至 10.36%、从 0.69% 升至 31.24%。较早检查点的 12 个配对中，误报率均上升。 在全部六个染色体和种子配对中，参考增益的误报率增幅在 NT 更大，负损失则在 DNABERT-2 更大。联合选点和 5% 规则复用这些拟合，排序一致。第 50 轮检出率的平均增幅按 DNABERT-2、NT 排列，参考增益为 35.00、30.67 个百分点，负损失为 63.33、36.00 个百分点。 |
| 图 3 · `transfer.pdf` | [近邻与重训汇总](paired_audit/neighbors/) | chr22 的 B 原面板上，本地和外部校准的平均绝对误差分别为 0.39 和 1.13 个百分点。筛查校准与测试面板后变为 0.29 和 0.16。 |
| 图 4 · `slots.pdf` | [合成分词实验](results/figure_data.csv) | 16 拷贝、2.40 bits/nt 条件下，原宿主的平均恢复率从 2-mer 的 0% 升至 6-mer 的 91.92%。新宿主中，2–6-mer 分别为 0%、0%、0.31%、0.19%、0.33%。每个种子在 300 nt 窗口里评估 100 条记录，剔除重复的末轮快照后，在夹住 2.40 的两个损失值之间逐种子插值，取平均后再舍入。 |

图 1 为示意图。chr19 的例子取 DNABERT-2 第 150 轮、种子 0。固定定相测试和模型权重，仅改用按碱基打乱的校准记录，50 条成员中的检出数从 21 增至 48，3,000 条非成员中的误报数从 30 增至 585。另一次全流程使用打乱记录的拟合检出 48 条，误报 36 条。合成实验使用独立训练的下一词元预测模型。

### 六项训练近邻分析

在仓库根目录运行 `python -m paired_audit.replay_neighbors`。程序读取[汇总结果](paired_audit/neighbors/)，将 CSV 写入 `reproduced/tables/`。B 和 N 分别代表 DNABERT-2 和 NT 250M。按记录计数，率差以百分点表示。每次拟合独立校准，在 n 条记录中取升序第 ceil(0.99 × (n + 1)) 项，严格超过阈值才判为成员。

1. **启动子效用**。95/95 要求双链 megablast 的单段比对同时达到 95% 一致性和 95% 查询覆盖率。开发集对训练集筛查，测试集对训练集与原开发集的并集筛查。分别保留 5,867/5,919 和 5,864/5,920。程序从选中时点的汇总重算 MCC 变化。
2. **基因组留出损失**。同一染色体的不同训练构造合并筛查留出窗。5% 规则下 36 次拟合有 4 次改变选点，联合规则下均未改变。程序也重算 chr22 筛查前后的损失与 MCC 中位数。
3. **配对比较**。`trajectory.csv` 按轮次和筛查条件记录计数。重查选点、分母、1,512 对原始 TP/FP 及 840 项对比。S35 各行复用同六个染色体和种子配对，切换评分后两模型 FPR 增幅排序在六对中均反转。90/90 行使用该筛查条件下重新选择的轮次。
4. **删除校准近邻**。在训练窗双链的全部 193 个起点比较 96 个碱基。chr22 划分 1234 中，68 条单错配测试记录贡献了 B 三个种子合计 72 次误报中的 48 次。删除 81 条校准近邻后误报为 52、56、61 次。5,000 次等量随机删除同样取第 29 大。S36 分开报告校准侧与测试侧筛查。
5. **跨染色体迁移**。比较本地 500 条与 chr18–21 各 3,000 条。先在每次抽样计算 FPR 偏离 1% 的绝对值，再跨抽样、种子和来源平均。双侧筛查改变测试人群。另行核对连续窗口的 chr21 迁移。
6. **配对重训**。chr22 两臂分别替换 188 个普通背景或近邻背景，加入相同新背景，保留 1,050 个植入宿主。按干预前距离分组。参考增益重设阈值后，单错配组 FPR 差为 −17.16 个百分点，总体为 +0.19，95% 区间为 −0.28 至 +0.60。S37 从计数重算差值，区间端点读取已保存的汇总。

`table1.csv` 和 `table2.csv` 对应正文两张表。`S35.csv` 至 `S37.csv` 及 `transfer.csv` 对应新增分析。`figure1c.csv` 和 `figure1d.csv` 复算示意图中的数字。仓库不含原始幻灯片及论文源码。离线流程复算计数和点估计，使用已保存的比对统计、选点、随机删除汇总及区间端点。重新构建训练集、序列比对、模型拟合及按携带者重抽需要另行准备输入，公开汇总无法还原逐记录分数。

绘图命令加 `--frozen-layout` 可重现最初冻结的图 3 排版。默认排版为最右侧刻度多留少量空间，数据完全相同。

### 敏感性核查

[汇总报告](paired_audit/audit_1229/)覆盖以下三个问题和[序列特征对照](#固定阈值下的序列特征对照)。两条 `--check` 命令分别将 `halves.json` 中原划分的 72 组检出与误报计数对照迁移表，并核对 `gc_bootstrap.json` 的 GC 权重诊断和点估计。重建 `balance19.json`、`balance21.json` 和 `balance22.json` 对应的面板、重做随机分半和估计重抽区间需要下文的私有输入。

- **交换校准集和测试集会怎样？** 在 chr22 定相组的划分 1234 上，名义误报率为 1% 时，NT 参考增益在第 15、30、50 轮和三个种子的九个误报计数都高于 30。互换后九个都低于 30。第 50 轮三个种子的计数从 48、44、35 变为 16、25、23。将 6,000 条非成员随机分半 2,000 次，两个模型、各轮次和各种子共用每次划分。NT 九个计数同时高于 30 出现 323 次，同时低于 30 出现 385 次。这些频次反映固定评分对划分的敏感性。
- **不同记录是否共享携带者？** 50 条单拷贝成员来自 chr19 的 50 名选定携带者和 chr21 的 49 名选定携带者，其中分别有 33 和 38 人也提供了测试非成员记录。成员和测试非成员之间，绝对标准化均值差最大的是 chr19 的 GC 个数（0.20）和 chr21 的 ALT 碱基个数（0.29）。分母为两组样本方差的平均值再开方。五项特征分别为 96 个碱基内的 GC 个数、锚点等位基因计数、SNV 位点数、ALT 碱基个数和重叠三联体的熵。 chr22 三个成员划分共用校准和测试非成员，这两组之间最大的绝对标准化均差为 0.051（GC 个数）。
- **GC 重加权能否改善迁移？** 对于 chr22 参考增益，按四个外部来源和三个种子取平均后，与 30 次误报的平均绝对偏差在 DNABERT-2 中增加 2.75 次（95% 区间 [−2.50, +7.00]），在 NT 中减少 16.08 次（带符号差的区间 [−21.50, −0.75]）。区间固定已训练模型，按记录配对重抽 2,000 次。外部各来源的四个 GC 层均有样本。每个来源有 3,000 条，最小有效样本量为 1,834，最大权重为 3.16。


**共享携带者怎么计数？** [chr22 汇总](paired_audit/audit_1229/balance22.json)将三个成员划分分别与同一批 3,000 条校准非成员和 3,000 条测试非成员比较。同一人可能贡献多条不同的序列，因此同时列出共享人数和涉及的成员记录数。

| 划分 | 50 条成员的携带者人数 | 与校准组共享（人数 / 成员记录数） | 与测试组共享（人数 / 成员记录数） |
| --- | ---: | ---: | ---: |
| 1234 | 50 | 34 / 34 | 35 / 35 |
| 2345 | 48 | 35 / 36 | 37 / 38 |
| 3456 | 49 | 37 / 37 | 37 / 38 |

划分 3456 的成员锚点等位基因平均计数为 1.40，两组非成员均约为 1.66。成员相对校准组和测试组的标准化均差分别为 −0.268 和 −0.263。另看[chr19 的 NT](paired_audit/replications.csv)，第 50 轮、种子 0 的参考增益检出 3 条，误报 21 条。仅把校准序列换成碱基打乱序列后，检出 24 条，误报 989 条。分母始终是 50 条成员和 3,000 条非成员。
### 从私有输入重新计算

依次完成下文的[基础重建](#从公开输入在本地重做)、[迁移与 NT 步骤](#paired-transfer)和[扩展实验直至导出](#从本地输入运行扩展实验)。`GLMEXT_DATA` 和 `AUDIT_WORK` 均放在仓库外。以下三项核查在 CPU 上复用私有面板与评分缓存。要重跑图 2 和补充材料的连续窗口对比，请分别参照[统一日程重跑](#统一日程重跑)和[连续窗口迁移重跑](#连续窗口迁移重跑)。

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

chr19 和 chr21 的平衡性检查会重建训练、验证和评估窗口，并逐一校对已保存的定相面板，然后再统计。chr22 则将五次运行各 6,200 条评估片段逐条比对原定相记录池，核对外部非成员顺序。完整工作目录仅存本地。本轮公开汇总和分析代码，排除论文源文件、可编辑图件、重建面板、样本身份、逐条分数和微调权重。早期版本的情况见[发布范围](#release-boundaries)。

### 固定阈值下的序列特征对照

先完成上面的面板重建。[五份汇总](paired_audit/audit_1229/)中的 `tail_*.json` 记录 50 条单拷贝成员和 3,000 条外部测试非成员上的检出与误报数。每次拟合都用另 3,000 条非成员校准，分数严格高于升序第 2,971 或 2,998 项才计为阳性。chr22 的三次划分共用非成员，成员集合变化。这些对照不读取基因组模型评分。

- `sequence` 使用 96 个碱基内的 GC 计数、最长同聚物长度、不同三联体数、三联体熵和 16 个二核苷酸计数。`sequence_ac` 另加变异数据提供的锚点替代等位基因计数。
- `auxiliary` 以 50 条四拷贝记录和 50 条内部未训练对照拟合，每条只计一次。`crossfit` 将单拷贝成员和外部测试非成员按记录分五折（种子 12292026），使用其余四折的标签拟合，汇总五个留出折的检出和误报数。该诊断需要有标签的样本。每次仅在拟合记录上标准化并做岭回归，正例权重为 1，两类总权重相等，惩罚系数为 10。
- 名义误报率 1% 时，纯序列独立拟合在 chr22 的 1234、2345、3456 三个划分分别检出 1、0、2 条，误报 36、30、29 条。交叉拟合检出 0、0、1 条，误报 24、35、30 条。名义误报率 0.1% 时，两种纯序列对照在五个面板均未检出成员。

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
### 用本地重跑结果绘制图 2–4

图 2 需要将[统一日程重跑](#统一日程重跑)执行到 `collect`。原迁移分析的 `sources.csv` 和 `local_size.csv` 已由 `extension_run export` 写入 `$AUDIT_WORK/tables`，与基础流程的 `scores.csv` 同目录。再执行[连续窗口迁移重跑](#连续窗口迁移重跑)，生成 `continuous/aggregate.json`。 本地重跑基础流程只生成旧迁移图的输入，因此下面使用 `--legacy-transfer` 生成 `transfer_legacy.pdf`。若另有与公开目录格式一致的独立近邻汇总，放入 `$AUDIT_WORK/tables/neighbors/` 后去掉该选项。复现当前稿请直接用开头的离线命令。

图 4 使用 18 次独立的合成数据拟合。用一张可见 GPU 在新目录中执行以下循环。已有这些检查点的评分文件时可跳过循环。导出时将 `--root` 指向 `kcurve300` 的**父目录**，以便 CSV 保留实验组名。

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

在仓库根目录同时指定以下三个路径。绘图只读取指定的本地汇总，缺少输入会直接报错。省略三个选项时，即使设置了 `AUDIT_WORK`，程序仍读取公开汇总。`--data ROOT` 仅适用于完整保留发布版目录结构的副本。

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

如需对照论文数值，在 `deactivate` 前执行 `python -m paired_audit.check_current "${inputs[@]}"`。此检查还会读取统一日程的 `selected.csv`、本地束搜索、重复实验和迁移表，以及[敏感性核查](#从私有输入重新计算)导出的各份 JSON。独立训练的数值可能有差异，导致对照检查未通过。绘图可独立完成。指定本地路径时，缺少 chr22 平衡性汇总或全部五份序列对照汇总时会明确显示 `SKIPPED`。只提供部分序列对照汇总会报错。默认发布版检查要求所有汇总齐全。

## 配对审计

从仓库根目录开始，在同一个 Bash 会话内执行。各阶段沿用同一套输入路径和工作目录。只需重绘发布版图表时，可直接使用[离线命令](#离线核对汇总)。

1. [构建 chr22 面板并训练两种模型](#从公开输入在本地重做)。
2. 依次完成[迁移与 NT 配对](#paired-transfer)和[扩展实验导出](#从本地输入运行扩展实验)。
3. 复算附录中的[敏感性分析](#从私有输入重新计算)和[固定阈值下的序列特征对照](#固定阈值下的序列特征对照)。
4. 完成[连续窗口迁移](#连续窗口迁移重跑)和[统一训练日程](#统一日程重跑)。使用[本地作图命令](#local-figures)重跑合成序列对照并绘制图 2–4。

<a id="model-measurements"></a>
### 从公开输入在本地重做

以下 Linux 可选流程在一张可见 GPU 上训练。仅查看阶段说明可执行 `python -m paired_audit.run fit --plan`。输入和工作目录均放到仓库外，首次运行使用新目录。公开材料不提供罕见窗口、参与者标识、逐条分数或微调后的权重。

1. 按下方下载说明准备 chr22 的 VCF 与 FASTA，放在 `$GLMEXT_DATA/human/`。将 [GUE](https://github.com/MAGICS-LAB/DNABERT_2) 人类启动子 300 all 的训练集和测试集放在 `$GLMEXT_DATA/gue/prom_300_all_{train,test}.csv`，列名为 `sequence,label`。
2. 将 [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M) 的 MLM 文件置于 `$DNABERT2_ROOT`，将 [NT v2 250M](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species) 置于 `$NT_ROOT/nucleotide-transformer-v2-250m-multi-species/`。加载前检查上游自定义代码。[输入哈希清单](paired_audit/inputs.sha256)记录实际实验所用版本，参考组装、FASTA 格式、模型快照或代码版本不同都会影响校验。
3. 根据本机情况调整下方路径。第一步构建早期按位点生成的排除集，第二步按定相 SNV 构建 400 条训练池记录和 6,000 条外部记录，并计入常见等位基因。旧脚本的 phased 参数不执行这套筛选。

将 K 分别替换为 18 至 22。从 [IGSR](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/) 下载 `ALL.chrK.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz`，保存为 `$GLMEXT_DATA/human/ALL.chrK.GRCh38.phased.vcf.gz`。将 [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/) 的 `chrK.fa.gz` 解压为同目录的 `chrK.fa`。用[新增哈希清单](paired_audit/extension_inputs.sha256)核对 18–20 号染色体的六个输入，21 和 22 由原清单覆盖。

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

`fit` 分别训练五组定相与五组打乱模型，`cross` 保持原始批次边界交叉评分，`statistics` 只读取这些缓存。随后测量训练轨迹和束搜索。`original` 与 `diagnostics` 补充按位点构造的对比、候选排名、变异位点及解码对照。下方 NT 阶段沿用相同路径，切换独立环境，先与 BPE 的窗口和记录核对，再训练三个种子。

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

<a id="paired-transfer"></a>
### 跨染色体与人群校准、轮次对齐和 NT 配对

上一步导出基础 24 表。完整复现还需以下步骤。在同一终端保留路径变量，在 `$GLMEXT_DATA/human` 放入 IGSR 的 `ALL.chr21.GRCh38.phased.vcf.gz`、对应 GRCh38 的 `chr21.fa`、1000 Genomes Phase 3 的 `integrated_call_samples_v3.20130502.ALL.panel`。请用独立的私有工作目录，不要上传缓存、个体标签、模型或逐条输出。换输入时使用新目录。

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

新增校验覆盖 chr21 FASTA、VCF 和第三阶段分组文件。更换输入、权重或评分代码后使用新的私有工作区，不复用标识不匹配的迁移缓存。完成评分后再计算区间。`paired_limits.csv` 给出划分 1234、名义 1% 下参考增益的配对差值（百分点）。FP 为 chr21 减 chr22 校准，分别重抽校准位置和测试负例。TP 为 NT 两种匹配构造下打乱减定相，分别重抽校准和成员。每对共享索引，2000 次重拟阈值。百分位区间以固定权重为条件，未校正基因组聚类。离线校验计数及差值，重算端点需要私有评分。

`transfer.csv` 使用划分 1234 和种子 0–2。训练与测试保持同一构造，chr21 条件只替换 chr22 的校准序列。分数严格高于第 30 或第 3 大值，分别对应名义误报率 1% 或 0.1%。TP 和 FP 的分母分别为 50 和 3,000。NT 定相结果来自 `scores.csv`。`population.csv` 按选中携带者的超人群标签分层。每个方向等量校准，固定目标组测试，重复 1,000 次。分位数只反映校准抽样波动。

完成基础阶段后，用 `paired_audit.export` 将表格导出到空目录。保留这些表格，再用 `paired_audit.transfer_export` 向同一目录新增 `transfer.csv` 和 `population.csv`，两个文件名都不能已被占用。浮点计算与软件版本可能影响分数，分别带与不带 `--data` 运行检查脚本即可比较两组结果。

如果已有完整本地缓存，保留 `GLMEXT_DATA` 和 `AUDIT_WORK` 环境变量，在 BPE 环境中运行 `python -m paired_audit.diagnostic_counts`，再用新的空目录执行上面的导出和检查命令。这条路径读取已保存的分数、记录信息和 22 号染色体参考序列，无需调用模型。脚本只将计数和汇总写入 `$AUDIT_WORK/diagnostics/diagnostic_counts.json`。导出器从配对审计和 NT 汇总中读取微调前的校准计数。只使用公开汇总时，参见[离线核对汇总](#离线核对汇总)。

### 从本地输入运行扩展实验

先完成上方两种模型的流程及染色体迁移步骤，保留路径变量、缓存和已导出的 27 张表。在 Linux 仓库根目录运行，模型阶段仅暴露一张 GPU。只预览队列可用 `python -m paired_audit.extension_run bpe --plan`，也可把 `bpe` 换成 `panels`、`nt` 或 `export`。下方命令会实际执行。

运行扩展流程前核查全部 28 个输入。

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

* `panels` 在独立进程中逐个构建面板，每个面板只构建一次。19 和 21 的植入实验、22 的连续窗口及四个来源校准池各有抽样规则。迁移池用种子 20261030 抽取 7,000 个候选，双链排除原 chr22 记录池匹配，再查训练集。各来源单独保存 `pool.npy`。
* `bpe` 和 `nt` 覆盖 chr19/21 的 24 次独立拟合、3 次连续窗口训练、3 次混合侧翼训练、6 次互补等位基因训练及每个模型的四个迁移来源。DNABERT-2 在前 10% 更新中预热，NT 使用恒定学习率。
* `export` 从已有私有缓存重建九份扩展汇总，覆盖 `$AUDIT_WORK/tables` 下对应的 CSV，不调用模型。
* 更换输入或软件后使用新私有目录。整个 `extensions/` 工作目录包含序列、坐标、分数和权重，均应留在本地。对外只分享固定字段的汇总表。离线检查基于已发布的汇总，独立训练结果可能受硬件和软件版本影响。

### 连续窗口迁移重跑

完成扩展流程后，保留原环境变量和 chr22 连续窗口的三个拟合。在仓库根目录运行，暴露一张 GPU。可用 `all --plan` 预览任务，也可分开运行 `panels`、`score`、`compare`，仅 `score` 需要 GPU。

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

1. 重建并逐行核对上述 chr22 划分，按相同过滤、随机种子和携带者分组规则构建 chr21 面板。排除中心序列在 chr22 训练行任意位置或 chr22 非成员中心的正反向匹配，取最先符合条件的 3,000 条 chr21 校准窗口。
2. 保留两侧各 96 nt，对中心 96 nt 评分。使用预训练模型，以及种子 0–2 在第 15、50、80、150 轮的权重。复用 chr22 的全部分数，每组取第 30 大校准分数为阈值，严格超过才计入。
3. 用 chr21 校准后的比率减去 chr22 校准后的比率。按选定携带者分组重抽 5,000 次（种子 12292026），成员、测试非成员、两套校准携带者的并集各自独立抽样。两套校准共享 622 名携带者，每次重抽保留配对并在不同拟合间共用抽样次数。按重抽后的记录数 n 分别取升序第 ceil(0.99 × (n + 1)) 个分数为阈值。每次先求三个种子的差值均值，再取百分位区间。验证程序核对 25 组配对计数，并显式展开重抽记录，独立核算第 50 和 150 轮的平均参考增益差值区间。

`$AUDIT_WORK/extensions/continuous` 中的携带者分组键和逐窗口分数等均保留在私有目录。仅汇总写入 `tables/continuous`。

### 统一日程重跑

先完成前述两模型配对工作流和扩展面板生成，沿用私有工作目录及模型路径。在 GUE 训练和测试文件旁加入相同格式的 [prom_300_all 开发集](https://github.com/MAGICS-LAB/DNABERT_2) 并按下方哈希核对。使用新的 common 子目录。各阶段可加 `--plan` 预览。不要在不同输入间复用缓存。

`panels` 从 chr22 分数和 Phase 3 标签重算携带者互斥比较，并生成两条染色体的双核苷酸打乱面板。B/N 分别训练和评估 18 个拟合。每五轮保存恢复点，训练中断后原环境重跑该模型阶段。每个染色体和种子内，六个拟合各自损失不超过最低观测值的 110%，开发集 MCC 极差不超过 0.02。先最大化总轮次，再最小化极差，最后按固定顺序取字典序最大轮次组合。无解时 joint 缺失。测试集仅在选点后使用。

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

已发布汇总含 1,512 行轨迹、288 行匹配结果、288 行配对差、6 行共同效用支撑。P/D/S 对应 phased、dinuc、shuffle。增益与负损失分别记为 gain、loss。人口汇总 JSON 的 fp、tp、delta_pp 依次记录各指标的均值和 2.5、50、97.5 分位。每组从选定携带者互斥的两半分别抽 250 条，1,000 次有效划分。TP 使用原 50 条成员，不能解释为群体特异检出率。逐条分数、序列、成员归属、权重和中间输出只保存在私有目录。

<a id="release-boundaries"></a>
## 发布范围与解释边界

复现请使用当前版本。早期版本的语料规模实验目录含逐条元数据和序列。当前版本已移除这些目录及关联评分，保留汇总值。
旧提交和既有副本仍可能含有这些数据，请勿转发旧快照。运行 `python check_release.py` 可检查暂存区是否存在已知披露模式。

原始输入来自公开来源。仓库提供聚合测量和去除敏感字段的评估记录，
不分发完整稀有记录集合、锚定位点到样本的关联信息、或包含这些记录的微调权重。
重新构造并训练与重放已发布表格不同。三个训练种子重复使用同一记录集，不是独立队列复现。
一次数值重放导致抽取率变化六个百分点，不能由此估计通用数值方差或保证成员排名始终稳定。

<a id="manuscript-artifacts"></a>
## 论文与公开复现材料

仓库提供代码、已发布的测量结果和来源说明。论文源码、可编辑图件和旧版附录源码均保存在公开版本之外。[历史版本说明](docs/ARCHIVE.zh-CN.md)保留旧命令、当时的图表编号和解释，便于对照。

## 目录

- [当前测量与核查](#当前版本的审计与复现)
- [重建配对审计](#配对审计)
- [发布范围](#release-boundaries)
- [仓库导航与检查](#navigation)

<a id="用汇总数据离线复核"></a><a id="统一训练日程与携带者互斥对照"></a><a id="连续窗口的跨染色体校准"></a><a id="固定分数上的补充核查"></a><a id="跨染色体结果"></a><a id="五项扩展实验的复现方法"></a>

**早期配对审计** · [离线复核](docs/ARCHIVE.zh-CN.md#用汇总数据离线复核) · [统一日程](docs/ARCHIVE.zh-CN.md#统一训练日程与携带者互斥对照) · [连续窗口](docs/ARCHIVE.zh-CN.md#连续窗口的跨染色体校准) · [固定分数](docs/ARCHIVE.zh-CN.md#固定分数上的补充核查) · [扩展实验](docs/ARCHIVE.zh-CN.md#五项扩展实验的复现方法)

<a id="早期研究"></a><a id="核心结果"></a><a id="快速开始重生成图表"></a><a id="quick-start"></a><a id="provenance"></a><a id="图表来源与生成口径"></a><a id="重新训练与测量"></a><a id="decoders"></a><a id="解码命令与预算"></a><a id="tokenizer-sweep"></a><a id="受控分词器扫描"></a>

**原始排名研究** · [核心结果](docs/ARCHIVE.zh-CN.md#核心结果) · [快速开始](docs/ARCHIVE.zh-CN.md#quick-start) · [图表来源](docs/ARCHIVE.zh-CN.md#provenance) · [模型](docs/ARCHIVE.zh-CN.md#model-measurements) · [解码器](docs/ARCHIVE.zh-CN.md#decoders) · [分词器](docs/ARCHIVE.zh-CN.md#tokenizer-sweep)

<a id="evidence-map"></a><a id="论文证据索引"></a><a id="supplementary-details"></a><a id="补充审计细节"></a><a id="测量批次与条件预测诊断"></a><a id="单独的微调分类头比较"></a><a id="成员对照划分重抽样"></a>

**历史诊断** · [证据索引](docs/ARCHIVE.zh-CN.md#evidence-map) · [测量批次](docs/ARCHIVE.zh-CN.md#测量批次与条件预测诊断) · [微调分类头](docs/ARCHIVE.zh-CN.md#单独的微调分类头比较) · [重新划分](docs/ARCHIVE.zh-CN.md#成员对照划分重抽样)

<a id="navigation"></a>
## 仓库导航与检查

- [测量说明](results/README.md)：来源与指标口径。
- [代码导航](pilot2/README.md)：当前实验与分析入口。
- [仓库整理说明](docs/REPOSITORY.md)：当前与历史材料。
- [实验笔记](notes/README.md)：实验及更正记录；旧解释可能已被撤回，须结合当前论文阅读。

`pilot2/` 为本研究代码，`results/` 为测量结果，`notes/` 为实验日志；`pilot/` 是冻结的早期实现。
可选回归检查：

```bash
python -m unittest discover -s tests -v
```

## 致谢与许可

本工作基于 Alexander Nemecek 的 GLM-Memorization 框架及公开基因组模型后端。
前作为 Nemecek 等人的 *Quantifying memorization and privacy risks in genomic language models*
（ACM-BCB 2026）。采用 [Apache License 2.0](LICENSE)。
