# Measuring Privacy Leakage in Genomic Language Models Across Sequence Representations and Audit Protocols

[English](README.md) | **简体中文**

## 当前版本的审计与复现

在给定误报率（FPR）下，基因组语言模型能识别多少成员记录？它又能多大程度上恢复被隐藏的序列？我们分别考察校准集如何改变判定阈值，以及分词和上下文如何影响序列恢复。

[离线核对汇总](#离线核对汇总) · [从私有输入重新计算](#从私有输入重新计算) · [配对审计流程](#配对审计) · [早期排名实验](#核心结果)

### 离线核对汇总

在仓库根目录使用 Python 3.10 及以上版本，保持断言开启。安装 NumPy 和 Matplotlib 后，以下命令只读取公开汇总，无需 GPU、模型权重或基因组数据。

```bash
python -m pip install numpy matplotlib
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
| 图 3 · `transfer.pdf` | [外部来源](paired_audit/sources.csv)、[本地子集](paired_audit/local_size.csv)、[连续窗口](paired_audit/continuous/aggregate.json) | 第 150 轮固定 chr22 测试，将校准来源从 chr22 切换到 chr21，DNABERT-2 植入组的误报中位数从 23 升到 61。独立训练的连续窗口组从 29 降至 17。连续窗口的配对平均误报率变化为 −0.433 个百分点，按携带者重抽的 95% 区间为 [−1.023, +0.011]。本地校准在每个样本量下都计算与 30 次误报的距离。校准集有 250 条时，在可交换且无并列条件下，有限样本误报率为 2/251。 |
| 图 4 · `slots.pdf` | [合成分词实验](results/figure_data.csv) | 16 拷贝、2.40 bits/nt 条件下，原宿主的平均恢复率从 2-mer 的 0% 升至 6-mer 的 91.92%。新宿主中，2–6-mer 分别为 0%、0%、0.31%、0.19%、0.33%。每个种子在 300 nt 窗口里评估 100 条记录，剔除重复的末轮快照后，在夹住 2.40 的两个损失值之间逐种子插值，取平均后再舍入。 |

图 1 为示意图。chr19 的例子取 DNABERT-2 第 150 轮、种子 0。固定定相测试和模型权重，仅改用按碱基打乱的校准记录，50 条成员中的检出数从 21 增至 48，3,000 条非成员中的误报数从 30 增至 585。另一次全流程使用打乱记录的拟合检出 48 条，误报 36 条。合成实验使用独立训练的下一词元预测模型。

### 敏感性核查

[汇总报告](paired_audit/audit_1229/)覆盖以下三个问题和[序列特征对照](#固定阈值下的序列特征对照)。两条 `--check` 命令分别将 `halves.json` 中原划分的 72 组检出与误报计数对照迁移表，并核对 `gc_bootstrap.json` 的 GC 权重诊断和点估计。重建 `balance19.json` 和 `balance21.json` 对应的面板、重做随机分半和估计重抽区间需要下文的私有输入。

- **交换校准集和测试集会怎样？** 在 chr22 定相组的划分 1234 上，名义误报率为 1% 时，NT 参考增益在第 15、30、50 轮和三个种子的九个误报计数都高于 30。互换后九个都低于 30。第 50 轮三个种子的计数从 48、44、35 变为 16、25、23。将 6,000 条非成员随机分半 2,000 次，两个模型、各轮次和各种子共用每次划分。NT 九个计数同时高于 30 出现 323 次，同时低于 30 出现 385 次。这些频次反映固定评分对划分的敏感性。
- **不同记录是否共享携带者？** 50 条单拷贝成员来自 chr19 的 50 名选定携带者和 chr21 的 49 名选定携带者，其中分别有 33 和 38 人也提供了测试非成员记录。成员和测试非成员之间，绝对标准化均值差最大的是 chr19 的 GC 个数（0.20）和 chr21 的 ALT 碱基个数（0.29）。分母为两组样本方差的平均值再开方。五项特征分别为 96 个碱基内的 GC 个数、锚点等位基因计数、SNV 位点数、ALT 碱基个数和重叠三联体的熵。
- **GC 重加权能否改善迁移？** 对于 chr22 参考增益，按四个外部来源和三个种子取平均后，与 30 次误报的平均绝对偏差在 DNABERT-2 中增加 2.75 次（95% 区间 [−2.50, +7.00]），在 NT 中减少 16.08 次（带符号差的区间 [−21.50, −0.75]）。区间固定已训练模型，按记录配对重抽 2,000 次。外部各来源的四个 GC 层均有样本。每个来源有 3,000 条，最小有效样本量为 1,834，最大权重为 3.16。

### 从私有输入重新计算

依次完成下文的[基础重建](#从公开输入在本地重做)、[迁移与 NT 步骤](#paired-transfer)和[扩展实验直至导出](#从本地输入运行扩展实验)。`GLMEXT_DATA` 和 `AUDIT_WORK` 均放在仓库外。以下三项核查在 CPU 上复用私有面板与评分缓存。要重跑图 2 和图 3 的连续窗口对比，请分别参照[统一日程重跑](#统一日程重跑)和[连续窗口迁移重跑](#连续窗口迁移重跑)。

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

平衡性检查会重建训练、验证和评估窗口，并逐一校对已保存的定相面板，然后再统计。完整工作目录仅存本地。本轮公开汇总和分析代码，排除论文源文件、可编辑图件、重建面板、样本身份、逐条分数和微调权重。早期版本的情况见[发布范围](#release-boundaries)。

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

### 用本地重跑结果绘制图 2–4

图 2 需要将[统一日程重跑](#统一日程重跑)执行到 `collect`。图 3 的 `sources.csv` 和 `local_size.csv` 已由 `extension_run export` 写入 `$AUDIT_WORK/tables`，与基础流程的 `scores.csv` 同目录。再执行[连续窗口迁移重跑](#连续窗口迁移重跑)，生成 `continuous/aggregate.json`。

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
python -m paired_audit.draw_current "${inputs[@]}" --font "DejaVu Sans" \
  --out "$AUDIT_WORK/figures/current"
deactivate
```

如需对照论文数值，在 `deactivate` 前执行 `python -m paired_audit.check_current "${inputs[@]}"`。此检查还会读取统一日程的 `selected.csv`、本地束搜索、重复实验和迁移表，以及[敏感性核查](#从私有输入重新计算)导出的四个 JSON。独立训练的数值可能有差异，导致对照检查未通过。绘图可独立完成。 若本地审计目录中已有任一份序列对照汇总，检查器还会核对全部五份。默认发布版检查要求五份齐全。

---

## 配对审计

**旧版图表编号与共用重建流程。** 本节记录上一版配对审计长稿。这里的图表编号和旧绘图命令均对应上一版。重建步骤仍为当前分析提供输入。重绘当前图 2–4 请使用[当前命令](#离线核对汇总)。

在 chr22 上，名义误报率 1% 时，DNABERT-2 在新窗口中用参考增益检出 **23–26/50** 条单拷贝定相记录，第 15 轮仅为 0–2/50，第 150 轮达到上述范围。每条记录只打乱一次，在训练、校准和测试中固定使用对应的排列时，第 150 轮检出 **48–49/50**。固定定相模型与测试集，**只打乱校准记录**，负损失的实测误报率升到 37.9–40.7%。这两项比较分别衡量记录构造与阈值选择。早期的 18–26% 是候选集内的排名第一比例。

**微调前的基线。** 固定定相测试记录，同样替换校准集，预训练 DNABERT-2 负损失的误报率从 0.8–1.0% 升到 38.7–40.5%，预训练 NT 250M 从 0.9% 升到 22.7%。在校准集匹配的情况下，DNABERT-2 第 80 轮的参考增益检出 8–13/50 条成员，误报 17–30/3,000 条非成员。

**原训练方案与等位基因偏好。** chr19 和 chr21 的 DNABERT-2 在第 50 轮采用匹配校准，定相组检出 2–5/50，打乱组检出 26–32/50。12 个拟合的留出损失相对升幅为 7.05%–8.29%（图 2c）。在独立的 chr22 互补训练中，第 150 轮将训练等位基因由 REF 换为 ALT，50 个位点里有 47–49 个分差向 ALT 移动，其中 23–28 个偏好翻转（图 4c）。

### 统一训练日程与携带者互斥对照

图 2c 和表 A32b 对应原训练日程。图 3、表 A33 和 A34 使用同一批 chr19、chr21 面板另训 36 次，两种模型均训练 50 轮。每次测试 50 条单拷贝记录和 3,000 个非成员，名义误报率 1%。下列结果对两条染色体各三个种子等权平均。

- 第 50 轮固定定相训练及测试，仅改用保留双核苷酸计数的打乱记录校准，参考增益误报率从 0.92% 升至 9.00%（DNABERT-2），从 0.79% 升至 25.91%（NT）。
- 训练、测试和校准一起改变时，在联合效用约束下，双核苷酸打乱相对定相的检出率差分别为 +19 和 −3.3 个百分点。只允许损失上升 5% 时，DNABERT-2 的平均差降至零。
- 图 A3 复用原始 chr22 分数。选定携带者互斥时，参考增益误报率在 20 个方向中分别有 7 和 9 个方向升高。分半分位数描述对划分的敏感性。

从仓库根目录用 Python 3.10+ 读取[汇总](paired_audit/common/aggregates/)，无需模型和原始记录。表 A33 输出每种校准的 FPR；表 A34 每组依次给出配对数、TPR、FPR、测试 MCC。绘图输出至 `PANEL_OUT`，默认在汇总目录下的 figures。完整重跑步骤见下方“统一日程重跑”。

```bash
python -m pip install "reportlab==5.0.1"
python -m paired_audit.common.summary
python -m paired_audit.common.tables
python -m paired_audit.common.draw
```

### 连续窗口的跨染色体校准

图 1c 在 chr22 定相植入组（划分 1234）只打乱校准记录的碱基顺序，误报中位数从 23 增至 484。图 1d 和图 5e 保持两组记录均为定相序列，改换校准染色体。这些比较均使用参考增益，名义误报率为 1%。

图 5e 比较 DNABERT-2 第 150 轮的两项实验。各自固定 chr22 测试记录和权重，将校准来源从 chr22 换成 chr21。植入实验的误报中位数从 23 增至 61，连续窗口实验从 29 降至 17。检出中位数分别从 24 增至 32、从 48 降至 45。每项实验按三个种子取中位数，每个种子测试 50 条成员和 3,000 条非成员。两项实验的位点、训练语料、携带者抽样和侧翼均有区别。

连续窗口的参考增益在 12 组种子与轮次比较中均出现误报减少。四个轮次的平均误报率变化的 95% 区间均包含零。[汇总文件](paired_audit/continuous/aggregate.json)包含两种评分和预训练基线的计数与配对百分位区间。以下离线命令核对原 chr22 计数、输出图中位数及表 A35 的 CSV。[本地重跑](#连续窗口迁移重跑)可以从分数重新估计区间。

```bash
python -m paired_audit.continuous.check
python -m paired_audit.continuous.intervals
```

### 固定分数上的补充核查

`gc_null.csv` 记录名义误报率 1% 时高 GC 组减低 GC 组的误报数差，以及随机分半差值绝对值的第 95 百分位。固定测试集，把同一批 3,000 条校准非成员随机分成互补的两半，每半 1,500 条，重复 4,000 次，种子 20261224。负损失的差值绝对值在五次运行中均超过各自参照值，参考增益为两次。运行共享非成员，无法据此认定 GC 的因果作用。
`joint_order.csv` 将每折的 2,000 条校准非成员计入排名核对。`beam_overlap.csv` 统计宽度 4 和 16 去重后的单拷贝命中。`hidden_composition.csv` 统计隐藏的 48 个碱基中只有锚点与参考不同的记录。重算依赖本地分数、束搜索和序列缓存，离线检查可验证已公布的计数和对比。

### 用汇总数据离线复核

从仓库根目录运行，使用 Python 3.10 或更新版本，保留断言。只有重画图需要安装额外依赖。

```bash
python -I paired_audit/check.py
python -m pip install "reportlab==5.0.1"
python -I paired_audit/draw.py
python -I paired_audit/extended.py --draw
```

检查脚本读取 27 份 CSV 共 716 行，重算比例、配对差值与固定阈值下的二项区间，并核对各表之间的关系。AUROC 和重抽区间端点来自汇总，重算需要本地逐条分数。图 5、6 默认写到 `paired_audit/figures/` 中的 `calibration.pdf` 和 `course.pdf`，可用 `PANEL_OUT` 指定目录。将 `ARIAL_DIR` 指向含 `arial.ttf` 和 `arialbd.ttf` 的目录可复现原字体，也支持 Liberation Sans 和 DejaVu Sans。公开版不包含示意图编辑源文件及论文源码。

| 上一版配对审计长稿 | [汇总输入](paired_audit/) | 口径 |
| --- | --- | --- |
| 表 1，图 5–6 | `scores.csv`、`pretrained.csv`、`gc.csv`、`probe.csv` | B 为 DNABERT-2，N 为 NT 250M。都用定相记录训练与测试，shuffled 仅改变校准。 |
| 表 3、A18、A22–A23 | `cross.csv`、`paired.csv`、`reversed.csv` | 行对应训练与测试共同采用的记录构造，列对应校准构造。同一行的 AUROC 不随阈值改变。互换两批非成员后重新拟合阈值。 |
| 表 4、A13、A15–A17 | `ranking.csv`、`conditional.csv`、`crossfit.csv`、`gc.csv`、`sequence.csv` | original 是早期按位点构造的记录，与打乱组分开。GC 分半每组 1,500 条。 |
| 表 5、A14、A19 | `conditional.csv`、`beam.csv`、`search.csv` | 首选和候选列表都按隐藏的 48 nt 计。束搜索知道真实槽位布局，过短算失败。宽度 4 和 16 的单拷贝命中是同一条。 |
| A20–A21 | `allele_calibration.csv`、`allele_detection.csv` | 锚点等位基因计数分组。A20 只重抽校准记录，测试集固定。 |
| 图 5a、表 A24a | `pretrained_fpr.csv`、`scores.csv` | 每种模型每个划分只计一次预训练基线。`pretrained.csv` 的 `tp` 表示随后会被植入的记录中有多少条超过阈值。 |
| 表 5a、A13、A24b | `composition.csv`、`anchor_preference.csv`、`conditional.csv` | 给定其余 95 个碱基，分别统计 ALT > REF、平局及 REF > ALT。每行在微调前后比较相同的 50 条记录。 |
| 第 3.1 节、表 A15 | `within_record.csv`、`rank_order.csv` | 比较同一序列在不同角色下的参考增益。另在各留出折内逐条比较高斯评分与负损失的排名，计入并列。 |

校准阈值从小到大取第 2,971 或 2,998 个分数，对应名义误报率 1% 或 0.1%，严格大于阈值才记为命中。每次对 50 条单拷贝成员和 3,000 条独立于校准集的测试非成员计数。五组 B 运行共用同一批校准和测试非成员，其中三组的成员也相同。每组分别对成员、校准非成员和测试非成员重抽 2,000 次，两种构造共用抽样下标。差值为打乱减定相，单位为百分点。GC 分半按 GC 数量稳定排序，阈值取第 1,486 个分数，随机半组用种子 123。

同序列比较使用模型种子 0 和三个数据划分。对同一条 96 nt 序列，在各角色内先求参考增益的平均值，再用单拷贝均值减去零拷贝均值。31 条中有 29 条上升，差值中位数为 +0.863 bits/nt。其他训练记录和宿主窗口也可随划分改变。在划分 1234 中，单拷贝成员和对照各有 44/50 条仅与参考序列相差一个位点。比较等位基因时提供其余 95 个碱基，精确恢复则要求全部 48 个隐藏碱基正确。

### 跨染色体结果

chr19 上 DNABERT-2 种子 0 的两种设置都检出 48/50 条成员。训练、测试与校准都采用打乱记录时，误报为 36/3,000，训练和测试用定相记录、仅校准使用打乱记录时为 585/3,000。两组成员的构造不同。固定定相模型和测试集，仅替换校准记录，六个模型与染色体组合的误报都升高。全程切换构造时，匹配校准下 DNABERT-2 第 150 轮的检出率变化为 +36 至 +54 个百分点，NT 250M 第 50 轮为 −4 至 +14 个百分点。

### 五项扩展实验的复现方法

复核发布数据时取消设置 `AUDIT_TABLES`，运行上面的离线命令。`extended.py` 结合原有 chr22 汇总，检查新增 9 张 CSV 共 326 行，输出 `replication.pdf` 和 `local.pdf`。仅在另有完整输入时为它设置 `AUDIT_TABLES`。下方 GPU 命令覆盖原 chr22 实验和迁移对照。扩展实验的运行命令见[从本地输入运行扩展实验](#从本地输入运行扩展实验)，原服务器调度脚本、私有输入和权重不随仓库分发。

1. **同染色体重训**（表 2、图 2、A28，`replications.csv`）。分别使用 chr19、chr21 的 GRCh38 FASTA 和定相 VCF。直接调用 `paired_audit.records.strict_records` 的定相 SNV 筛选，跳过原 chr22 流程中对历史位点邻域的排除，候选 11,500 条，间距至少 1,000 nt，抽样及定相重建用种子 1228。双链去重后取前 6,400 条，以 NumPy 默认随机数生成器 1234 打乱前 400 条取 200，再打乱后 6,000 条。按 1、4、16、0 拷贝各 50 条分组，接着校准、测试各 3,000 条。继续打乱不重叠的 288 nt 宿主，按训练、验证、评价分配 6,050、200、6,200 条。先抽评价偏移再抽植入偏移，范围 0 到 192，植入最后 1,050 条训练宿主。另一构造用独立种子 12222026 逐条打乱一次。检查非成员在训练集中双链均无匹配。各用种子 0–2、15% 掩码、学习率 2e-5。B 评估第 15/50/80/150 轮，N 评估第 50 轮。末轮另做仅互换校准样本的对照，计入严格高于第 30 大校准分数的记录。
2. **连续窗口**（图 4a、A29，`replications.csv`、`natural_loss.csv`）。chr22 用 24,000 条候选，对整段 288 nt 作定相筛选，按中心 96 nt 双链去重。`release1` 拼接选定携带者 ID 后取 SHA-256，以大端整数模 100，0–46 用于训练和验证、47–72 校准、73–99 测试。训练取前 6,050 条，验证取之后 200 条。排除中心在训练集中任意位置正反匹配的非成员后，各取 3,000 条。训练前 50 条及非成员都保留原侧翼评分。A29 另列 chr22 划分 1234 的独立等位基因对照（`reciprocal.csv`）。每个种子用 `default_rng(1227).permutation(50) < 25` 及其补集分配两次训练的 ALT，在给定其余 95 个碱基时比较 ALT 和 REF。
3. **阈值迁移**（A30–A31，`sources.csv`）。按 chr21 的来源构造法分别处理 chr18–20，保持 chr22 宿主和测试集不变，分别统计微调前后误报。加权时按 GC 个数 34、43、53 分箱，再按等位基因计数 1 与 2–5 分层，最后按 94 个重叠三联体的熵是否高于目标校准中位数分层。各方案用目标频率除以来源频率加权，升序累计至 2,971 取阈值。
4. **本地校准**（图 4b、A31，`local_size.csv`）。划分 1234 中每个模型、种子、评分组合重置随机种子 1228。依次按 100、250、500、1,000、2,000、3,000 条各无放回抽样 1,000 次。升序取第 ceil(0.99 × (n + 1)) 位，先计算误报数与 30 的绝对差，再跨抽样和种子取均值。外部对照按四个来源和三个种子等权。扩展导出会写入 `$AUDIT_WORK/tables/local_size.csv`。如需用同一套私有缓存单独核对，可执行 `python -m paired_audit.local_curve > "$AUDIT_WORK/local_size.csv"` 后比较两份文件。
5. **检查点选择**（`budget.csv`、`probe.csv`、`scores.csv`）。chr22 的五次 B 运行分别在 15/30/80/150 轮中，取损失相对该次最低值升幅在 0/5/10/20/50% 以内的最晚轮次，按划分、种子和轮次匹配检出数与冻结探针 MCC。离线检查会重算每次选择。
6. **同轮次效用与检出**（图 2c、A32b）。将 `insertion_loss.csv` 的 48 行按染色体、训练构造、种子和轮次与 `replications.csv` 的 B 模型匹配校准行连接。对每个拟合，以第 15/50/80/150 轮中最低的留出损失为分母，计算相对升幅。5% 和 10% 允许值分别选中第 15 和 50 轮。第 50 轮的升幅为 7.05%–8.29%，同染色体同种子检出率差为 2 ×（打乱 TP − 定相 TP），即 44–58 个百分点。连续 chr22 窗口用 `natural_loss.csv` 单独计算。原 chr22 植入组的第二个检查点是第 30 轮。
7. **偏好翻转**（图 4c、A29）。用 `reciprocal.csv` 中 12 行汇总核对三个种子和四个轮次。对每个位点，x、y 分别为训练 ALT、训练 REF 时的 ALT 减 REF 分差。`increased` 统计 x > y，`to_alt` 和 `to_ref` 分别要求 y < 0 < x 和 x < 0 < y。任一分差等于零计入 `tied`，不计为翻转。第 150 轮三个种子中 23/28/24 个位点翻向 ALT，反向均为零。图示各列中位数，逐位点分数留在本地。
8. **阈值离散性**（图 4b）。250 条校准记录取第 249 小的分数。在可交换且无并列的条件下，下一条非成员超过它的概率为 2/251（约 0.80%）。样本量比较同时反映抽样波动和可用秩的差异。

### 从公开输入在本地重做

以下 Linux 可选流程在一张可见 GPU 上训练。仅查看阶段说明可执行 `python -m paired_audit.run fit --plan`。输入和工作目录均放到仓库外，首次运行使用新目录。公开材料不提供罕见窗口、参与者标识、逐条分数或微调后的权重。

1. 按下方“重新训练与测量”准备 chr22 的 VCF 与 FASTA，放在 `$GLMEXT_DATA/human/`。将 [GUE](https://github.com/MAGICS-LAB/DNABERT_2) 人类启动子 300 all 的训练集和测试集放在 `$GLMEXT_DATA/gue/prom_300_all_{train,test}.csv`，列名为 `sequence,label`。
2. 将 [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M) 的 MLM 文件置于 `$DNABERT2_ROOT`，将 [NT v2 250M](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species) 置于 `$NT_ROOT/nucleotide-transformer-v2-250m-multi-species/`。加载前检查上游自定义代码。[输入哈希清单](paired_audit/inputs.sha256)记录实际实验所用版本，参考组装、FASTA 格式、模型快照或代码版本不同都会影响校验。
3. 根据本机情况调整下方路径。第一步构建早期按位点生成的排除集，第二步按定相 SNV 构建 400 条训练池记录和 6,000 条外部记录，并计入常见等位基因。旧脚本的 phased 参数不执行这套筛选。

将 K 分别替换为 18 至 22。从 [IGSR](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/) 下载 `ALL.chrK.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz`，保存为 `$GLMEXT_DATA/human/ALL.chrK.GRCh38.phased.vcf.gz`。将 [UCSC hg38](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/) 的 `chrK.fa.gz` 解压为同目录的 `chrK.fa`。用[新增哈希清单](paired_audit/extension_inputs.sha256)核对 18–20 号染色体的六个输入，21 和 22 由原清单覆盖。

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

`transfer.csv` 对应表 3c、图 5c 与表 A25。划分 1234，模型种子 0–2，训练与测试保持同一构造。chr22 指定相，chr21 只替换校准序列。第 30/3 大阈值对应名义 1%/0.1%，严格超过才计入，TP 分母 50，FP 分母 3000。NT 定相训练结果来自 `scores.csv`。`population.csv` 对应表 A26，按选中携带者的超人群标签分层。每个方向等量校准，固定目标组测试，重复 1000 次。分位数只反映校准抽样波动。

完成基础阶段后，用 `paired_audit.export` 将表格导出到空目录。保留这些表格，再用 `paired_audit.transfer_export` 向同一目录新增 `transfer.csv` 和 `population.csv`，两个文件名都不能已被占用。将 `AUDIT_TABLES` 指向该目录即可用自己的结果绘图。浮点计算与软件版本可能影响分数，分别带与不带 `--data` 运行检查脚本即可比较两组结果。

如果已有完整本地缓存，保留 `GLMEXT_DATA` 和 `AUDIT_WORK` 环境变量，在 BPE 环境中运行 `python -m paired_audit.diagnostic_counts`，再用新的空目录执行上面的导出和检查命令。这条路径读取已保存的分数、记录信息和 22 号染色体参考序列，无需调用模型。脚本只将计数和汇总写入 `$AUDIT_WORK/diagnostics/diagnostic_counts.json`。导出器从配对审计和 NT 汇总中读取微调前的校准计数。只使用公开汇总时，参见[离线复核](#用汇总数据离线复核)。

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
export PANEL_OUT="$AUDIT_WORK/figures"
python -I paired_audit/check.py --data "$AUDIT_TABLES"
python -I paired_audit/extended.py
python -m pip install "reportlab==5.0.1"
python -I paired_audit/draw.py
python -I paired_audit/extended.py --draw
deactivate
unset AUDIT_TABLES PANEL_OUT
```

* `panels` 在独立进程中逐个构建面板，每个面板只构建一次。19 和 21 的植入实验、22 的连续窗口及四个来源校准池各有抽样规则。迁移池用种子 20261030 抽取 7,000 个候选，双链排除原 chr22 记录池匹配，再查训练集。各来源单独保存 `pool.npy`。
* `bpe` 和 `nt` 覆盖 chr19/21 的 24 次独立拟合、3 次连续窗口训练、3 次混合侧翼训练、6 次互补等位基因训练及每个模型的四个迁移来源。DNABERT-2 在前 10% 更新中预热，NT 使用恒定学习率。chr22 的 150 条植入记录中，96 条的全部训练位置可恢复天然侧翼。一起替换后，在同一批新宿主中比较 39 条符合条件的单拷贝记录，原组和混合组分别检出 21/21/21 和 16/15/13 条（`flanks.csv`，A32a）。统一在第 50 轮比较 chr19/21，打乱减定相的配对检出率差在 DNABERT-2 为 +44 至 +58 个百分点，NT 为 −4 至 +10 个百分点（A32b）。
* `export` 从已有私有缓存重建九份扩展汇总，覆盖 `$AUDIT_WORK/tables` 下对应的 CSV，不调用模型。A31 同时报两种评分的平均检出数和误报数平均绝对偏差。加权策略使用全部 3,000 条目标校准记录的特征。A32c 的 `clusters.csv` 以百分点给出区间。对 chr22 的每次 DNABERT-2 配对拟合，分别按 1 Mb 区块（`by_block=1`）或选定携带者（0）将成员、校准和测试非成员一起分组，配对重抽 2,000 次，每次重定两个阈值。
* 更换输入或软件后使用新私有目录。整个 `extensions/` 工作目录包含序列、坐标、分数和权重，均应留在本地。对外只分享固定字段的汇总表。离线检查基于已发布的汇总，独立训练结果可能受硬件和软件版本影响。

### 连续窗口迁移重跑

完成扩展流程后，保留原环境变量和 chr22 连续窗口的三个拟合。在仓库根目录运行，暴露一张 GPU。可用 `all --plan` 预览任务，也可分开运行 `panels`、`score`、`compare`，仅 `score` 需要 GPU。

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

1. 重建并逐行核对上述 chr22 划分，按相同过滤、随机种子和携带者分组规则构建 chr21 面板。排除中心序列在 chr22 训练行任意位置或 chr22 非成员中心的正反向匹配，取最先符合条件的 3,000 条 chr21 校准窗口。
2. 保留两侧各 96 nt，对中心 96 nt 评分。使用预训练模型，以及种子 0–2 在第 15、50、80、150 轮的权重。复用 chr22 的全部分数，每组取第 30 大校准分数为阈值，严格超过才计入。
3. 用 chr21 校准后的比率减去 chr22 校准后的比率。按选定携带者分组重抽 5,000 次（种子 12292026），成员、测试非成员、两套校准携带者的并集各自独立抽样。两套校准共享 622 名携带者，每次重抽保留配对并在不同拟合间共用抽样次数。按重抽后的记录数 n 分别取升序第 ceil(0.99 × (n + 1)) 个分数为阈值。每次先求三个种子的差值均值，再取百分位区间。验证程序核对 25 组配对计数，并显式展开重抽记录，独立核算第 50 和 150 轮的平均参考增益差值区间。

`$AUDIT_WORK/extensions/continuous` 中的携带者分组键和逐窗口分数等均保留在私有目录。仅汇总写入 `tables/continuous`。自定义 `AUDIT_TABLES` 时，生成对应连续窗口汇总后再绘图即可包含图 5e。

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
export PANEL_OUT="$AUDIT_WORK/figures"
python -m pip install "reportlab==5.0.1"
python -m paired_audit.common.summary
python -m paired_audit.common.tables
python -m paired_audit.common.draw
unset COMMON_INPUT PANEL_OUT
deactivate
```

已发布汇总含 1,512 行轨迹、288 行匹配结果、288 行配对差、6 行共同效用支撑。P/D/S 对应 phased、dinuc、shuffle。增益与负损失分别记为 gain、loss。人口汇总 JSON 的 fp、tp、delta_pp 依次记录各指标的均值和 2.5、50、97.5 分位。每组从选定携带者互斥的两半分别抽 250 条，1,000 次有效划分。TP 使用原 50 条成员，不能解释为群体特异检出率。逐条分数、序列、成员归属、权重和中间输出只保存在私有目录。

---

## 早期研究

以下图表编号和[快速开始](#quick-start)中的命令对应早期排序与分词研究。当前论文请使用[离线核对汇总与绘图命令](#离线核对汇总)。

论文 *Membership Disclosure without Sequence Reproduction:
Privacy Leakage from Fine-Tuned Genomic Language Models* 的代码与测量结果。

我们研究微调后的基因组语言模型是否会泄露候选记录的训练成员身份，以及是否能精确恢复序列。
实验涵盖八个公开检查点和一个受控 Transformer，比较上下文访问条件、评分方法、解码协议和分词方式。

## 核心结果

| 实验 | 报告结果 | 条件 |
| --- | --- | --- |
| DNABERT-2，chr22，单拷贝记录 | 未见窗口中的 rank-1 比例 **18–26%**；匹配对照 **0%** | 最终检查点、三个训练种子、每种子 50 条记录、100 个其他候选 |
| 受控合成 canary | 2-mer / 6-mer 精确恢复率 **0% / 92%** | 原训练窗口（own-window）中的前缀解码，植入十六次，匹配 held-out loss **2.40 bits/nt** |

早期 DNABERT-2 排名研究中，两种解码器在各自评估的检查点均未精确恢复单拷贝记录中隐藏的 48 nt。
独立的 NT 实验中，单拷贝恢复率为 8%（250M）和 12–18%（500M）。排名衡量序列在候选集中的位置。
[当前审计](#当前版本的审计与复现)在一组非成员上确定判定阈值，再用另一组非成员测量误报。
不同训练种子共用记录。即使背景损失匹配，目标可预测性和嵌入表规模仍可变化。

## 目录

- [快速开始](#quick-start)
- [图表来源与生成口径](#provenance)
- [重新训练与测量](#model-measurements)
- [解码命令与预算](#decoders)
- [受控分词器扫描](#tokenizer-sweep)
- [论文证据索引](#evidence-map)
- [发布范围与解释边界](#release-boundaries)
- [补充审计细节](#supplementary-details)
- [论文与公开复现材料](#manuscript-artifacts)
- [仓库导航与检查](#navigation)

<a id="quick-start"></a>
## 快速开始：重生成图表

从新克隆的仓库根目录运行。此流程不需要 GPU、模型权重或基因组数据下载。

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

**字体：**绘图需要 Arial。可以安装字体，或将 `GLMEXT_FONT_DIR` 设为包含常规、粗体、
斜体和粗斜体 TTF 文件的本地目录。仓库不分发字体；缺失时会明确报错，不会静默替换。
只生成表格不需要 Arial。

上述命令从公开测量生成 **Figure 2–3 和 22 个 TeX 表格片段**（13 个原表及 9 个精简排版片段），
输出到 Git 忽略的 `reproduced/`。公开仓库不包含论文稿件或可编辑图件资源。
Figure 1 是作者制作的示意图；定量图表的生成程序仍在仓库中，重生成这些图表不需要 TeX。

<a id="provenance"></a>
## 图表来源与生成口径

`figures_main10` 生成早期研究的两张定量图。该研究的 Figure 1 通过 Microsoft PowerPoint 导出，
其中训练终点的 surprise 数值来自 `results/kcurve_per_nt.json`。
`results/figure_data.csv` 提供主要轨迹，其余 JSON/Markdown 测量报告提供补充表格数据，
详见[测量结果说明](results/README.md)。

`appendix_source_cells` 从聚合清单重建 HyenaDNA 第 30 轮与重叠 DNABERT 全量 50 条记录的表格。
如果持有原始 `outputs/`，可运行 `python -m pilot2.appendix_source_cells --root .`
独立重数原始评估并输出来源哈希。清单也记录成员与对照的 scorer 审计，不包含序列或记录身份标识。

六任务效用表使用 `results/dnabert_gue_ds/utility_downstream.json` 的未舍入聚合值和覆盖信息。
同一训练配置、种子、检查点的重复任务面板先合并，再计算均值；各任务使用可用种子，
不是每个任务与轮次都齐全的平衡面板。快速开始中的命令不需要私有输出即可生成效用表。
如需从原始评估重新生成聚合清单：

```bash
python -m pilot2.analyze_downstream \
  --root outputs/dnabert_gue_ds outputs/dnabert_gue_ds2 outputs/dnabert_yeast_ds \
         outputs/hyena_gue_ds outputs/hyena_gue_ds2 outputs/hyena_yeast_ds \
  --out-dir reproduced/utility
```

效用附录定量图也可从公开聚合结果重建：

```bash
python -m pilot2.figures_privacy --only blind --out reproduced/appendix_figures
```

该命令将 `F7_blind` 写入独立目录。生成器默认只绘制这张效用图；
`--only slots` 和 `--only ident` 显式选择历史排版，`--only probe` 选择记录与测量示意图。

精简表格式化程序复制数值单元，仅调整展示标签和移除表注中的程序文件名；
不重新加权或计算统计量。`results/compact_table_cells.json` 保存解码代价、条件诊断及
语料规模表的原数值和科学条件，生成这些表不需要论文或历史 TeX 源文件。

<a id="model-measurements"></a>
## 重新训练与测量

原训练环境为 Python 3.10.18、PyTorch 2.1.1 / CUDA 12.1、transformers 4.29.2、
tokenizers 0.13.3。核心依赖记录在 `requirements-paper.txt`，具体模型后端可能需要额外包。
协作仓库中的 `requirements/requirements.txt` 是更广的环境快照，并非最小安装方案。
完整 GPU 训练与上面的轻量图表复现是两条独立流程。

```bash
python -m pip install -r requirements-paper.txt
export GLMEXT_DATA=/path/to/genomic-inputs
```

将 IGSR GRCh38 recall 的 `ALL.chr22.GRCh38.phased.vcf.gz` 与匹配的 chr22 参考
FASTA `chr22.fa` 放到 `$GLMEXT_DATA/human/`。VCF 的 2,548 个样本属于 GRCh38 recall，
不是 2015 年 phase-3 论文的样本数。该相位化调用集于 2019 年 3 月 12 日公告，
染色体 22 的 VCF 文件日期为 2019 年 2 月 27 日，其参考序列标识为
`GRCh38_full_analysis_set_plus_decoy_hla.fa`，即包含 decoy 和 HLA 序列的 GRCh38 组装。
这些是上游数据文件名，不是脚本；`chr22.fa` 则是构造程序要求的本地染色体输入文件名。
具体文件名和文件日期在此记录，论文附录只保留科学数据集和参考组装名称。
论文实验使用历史的按位置替换构造：

```bash
python -m pilot2.human_canary
python -m pilot2.canary_census --npz "$GLMEXT_DATA/human/canaries_chr22.npz" \
  --out reproduced/human_canary_census.json
```

复现论文记录集时**不要加 `--phased`**。原构造不能保证真实的相位单倍型：400 个窗口中，
审计分类为 145 个在已审计位点上与某条染色体兼容的记录、20 个有共同携带者但无单条染色体匹配的记录、
235 个所有写入的 ALT 没有共同携带者的记录。已审计位点上的兼容性不证明完整序列是真实单倍型，
因为非 SNV 位点仍可能未被解析。
稀有携带者筛选针对锚定位点，不自动适用于整段窗口。

运行 NT 示例前请使用单独环境：原 NT 任务实际使用 Transformers 4.44.2 和 tokenizers 0.19.1，
而上面的 DNABERT-2 环境使用 4.29.2 和 0.13.3。将上游
[NT v2 250M 检查点](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-250m-multi-species)
下载到 `pilot2.nt` 要求的目录结构：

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

每个启动 NT 训练或解码的 shell 都要导出 `NT_ROOT`。它下面的 250M 子目录名必须为
`nucleotide-transformer-v2-250m-multi-species`，包含 `config.json`、`vocab.txt`、权重及模型 Python 文件。
使用 [500M 检查点](https://huggingface.co/InstaDeepAI/nucleotide-transformer-v2-500m-multi-species) 时，
将下载名中的 `250m` 换成 `500m`，训练参数改为 `--size 500m`。
加载器以 `trust_remote_code=True` 读取本地模型，缺失时不会自动下载。
该下载命令取得上游当前快照，不保证等于历史训练使用的权重修订。

下面是一个 NT 250M 微调示例：

```bash
python -m pilot2.nt --size 250m --data human --epochs 50 --mask_rate 0.15 \
  --canary_npz "$GLMEXT_DATA/human/canaries_chr22.npz" \
  --probes_per_tier 50 --pool 100 --seed 0 --out outputs/nt_human_s0
python -m pilot2.recon_audit --root outputs/nt_human_s0 --ckpt ckpt_ep50.pt --restarts 128
```

其他实验应结合对应运行的 `args.json`、带日期的 `pilot2/queue_*.sh` 与论文配置读取，
一个通用示例不能复现所有表格单元。该 NT 示例保存 `ckpt_ep<N>.pt`；其他后端的命名可能不同，
请以各次运行记录为准。

<a id="decoders"></a>
## 解码命令与预算

| 协议 | 更新单位或用途 | 报告预算 |
| --- | --- | --- |
| Prefix | 模型词表中的逐步生成 | 一次从左到右的 greedy 生成；无 beam、采样或重启 |
| `pilot2/recon_audit.py` | 非重叠 token 的 re-masking ICM | NT 重测：128 次重启，最多 6 轮 sweep |
| `pilot2/recon_overlap.py` | 重叠 k-mer 的核苷酸更新 | 主重测：16 次重启、4 轮 |
| `pilot2/recon_bpe.py` | 重新分词后的 BPE 核苷酸候选 | 历史主测：16 次重启、4 轮；共同区间修正另作审计 |

从仓库根目录运行，并在启动命令的 shell 中显式设置 `GLMEXT_DATA`。
非交互 shell 不一定读取 `.bashrc`。以下路径要求已有重建后的运行目录；
使用新输出名或隔离副本，避免覆盖历史结果。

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

最后一条命令复现的是**历史的按候选覆盖长度相除的 BPE scorer**。
共同区间修正应使用 `--score fixed` 和另一个输出名；论文只在 seed 0 最终检查点的 60 个单元上审计了它，
不是整条三种子轨迹。早期搜索使用 32 次重启，主 chr22 核苷酸搜索使用 16 次，token 搜索使用 128 次。
Token re-masking 的 `--chunk 1` 可复现历史单行计算路径；更大的 bf16 batch 可能改变近似平局的 argmax，
不保证跨所有平台逐位一致。

Prefix 在每一步对允许的 token 取 argmax，并回填自己的预测。一次从左到右生成并不是整条记录只调用模型一次，
而是每个生成 slot 调用一次。48 nt 评价终点也不意味着边界对齐后的输入恰好透露 48 nt，
或评价时要求覆盖边界的完整 token 都正确。

<a id="tokenizer-sweep"></a>
## 受控分词器扫描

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

`sweep.sh` 会激活记录中的 `glm` 环境，其他机器需要相应调整。
训练和重评分需要输入及检查点，不能与只读公开聚合结果的快速开始混为一谈。
上述 CSV 导出写入 `reproduced/`；绘图命令默认仍读取已提交的 `results/`，
新导出不会自动替换论文测量。

<a id="evidence-map"></a>
## 论文证据索引

| 论文内容 / 稳定标签 | 测量文件与生成程序 | 关键范围 |
| --- | --- | --- |
| 配置与批次（`app:config`, `sec:basis`） | `outputs/*/args.json`、`train_summary.json`、模型入口和带日期的启动脚本 | 重叠 DNABERT 的 50 轮 causal 与 150 轮 masked 是不同批次。 |
| 人类记录（`app:haplo`, `app:resources`） | `pilot2/human_canary.py`、`canary_census.py`、`pilot2/canary_haplotype_audit.py`；`results/human_canary_haplotype_audit.json` | 原始 400 个窗口与后来的相位重建不同；69、73 对应不同集合。 |
| 匹配宿主（`app:bh`） | 原 borrowed-host 运行与 `results/figure_data.csv` 的对照行；配对对照行 | own 对照匹配 donor tier；fresh 的背景和偏移独立抽样。 |
| DNABERT-2 轨迹（`tab:ident`） | `results/figure_data.csv`；`pilot2/appendix_tables.py`、`figures_main10.py` | 六个检查点、三个种子、每 tier 50 条；含十六拷贝 fresh 排名。 |
| Hidden-48 误差（`tab:target48`） | `results/target48_audit.json`；`pilot2/target48.py`、`export_figure_data.py` | 按核苷酸坐标裁剪；没有预测字符串的 `legacy_variable` 行不能重新裁剪。 |
| 分词器扫描（`tab:slots`） | `results/kcurve300/`、`results/kcurve/`；`pilot2/kcurve_report.py`、`figures_privacy.py` | 300 nt 主实验与 288 nt 复现分开；逐 run 按 loss 顺序插值。 |
| 参数与位置（`tab:capacity`, `tab:placement`） | `results/figure_data.csv`；生成的 `t_capacity.tex`、`t_placement.tex`；`pilot2/appendix_tables.py` | 固定位置、每 tier 20 条、一或两个种子，不是严格等容量的随机位置实验。 |
| 解码代价与诊断（`tab:cost`, `tab:loo`） | `results/compact_table_cells.json`、`pilot2/compact_appendix.py`；原 `outputs/chr22_rerun/`；`results/nt_ckpt/`、`results/nt_seeds/` | 解码器、目标、拷贝层级、分母和访问条件须一并读取。 |
| 跨模型来源单元（`tab:hyena30`, `tab:overlap50`） | `results/appendix_source_cells.json`；`pilot2/appendix_source_cells.py` | 含来源路径和哈希；均匀背景 HyenaDNA 的 `scores_final.json` 实际记录 epoch 30。 |
| Scorer 审计（`app:measurement`, `app:bpenorm`） | `bpe_divisor_final.json` 及 E. coli 报告；`pilot2/score.py` 中的定义 | 2,000 次评估包括 tier 0；500 次合并对照不等于三个 headline 的 50 条对照。 |
| 效用（`tab:a6`, `sec:blind`） | `results/dnabert_gue_ds/utility_downstream.json`、`utility_at_leak.json`；表格和绘图程序 | 配置/检查点去重后合并任务面板；包含零 MCC；冻结探针与微调头分开。 |
| Edge-conditioned 解码 | `results/human_mlm/infill_audit.md`；生成的 `t_infill_summary.tex`、`t_infill_cells.csv` | 88 个配置、264 个 tier 行、每行 20 条；完整分组可从公开审计报告重新生成。 |
| 数据划分与语料规模 | 生成的 `t_draws.tex`；`results/figure_data.csv`（`scale22/n*` 分组）、`results/compact_table_cells.json`、`results/big20x/` | 窗口数不是独立参与者数；20 倍数据也改变更新次数。 |

`outputs/` 指原始运行和检查点目录，不表示公开仓库包含这些文件。
已公开的聚合报告在 `results/`；来源清单标明原始路径，并不承诺分发相应权重。
完整路径见来源清单，批次例外条件见下文；不要仅凭表号推断命令。

<a id="release-boundaries"></a>
## 发布范围与解释边界

复现请使用当前版本。早期版本的语料规模实验目录含逐条元数据和序列。当前版本已移除这些目录及关联评分，保留汇总值。
旧提交和既有副本仍可能含有这些数据，请勿转发旧快照。运行 `python check_release.py` 可检查暂存区是否存在已知披露模式。

原始输入来自公开来源。仓库提供聚合测量和去除敏感字段的评估记录，
不分发完整稀有记录集合、锚定位点到样本的关联信息、或包含这些记录的微调权重。
重新构造并训练与重放已发布表格不同。三个训练种子重复使用同一记录集，不是独立队列复现。
一次数值重放导致抽取率变化六个百分点，不能由此估计通用数值方差或保证成员排名始终稳定。

`bound`、`loo_bound` 等历史 JSON 字段为兼容性保留名字和数值，其含义是条件预测幂值诊断，
不是经过证明的恢复上界。搜索评价裁剪后的 48 nt，token LOO 可能评价完整覆盖 token；
batch 与单行路径的数值也可能不同，且存在边界已对齐的反例。提前停止不能恢复该逐记录证书，
BPE 的零恢复也不能验证它。历史附录中的完整状态命题要求更新映射、约束、数值运算和 tie-breaking
全部相同，并不为已报告输出提供证书。

合成 canary 十六拷贝的 2-mer / 6-mer，在匹配 loss 2.40 bits/nt 时，
原训练窗口（own-window）中的前缀恢复率为 0% / 92%。同一 matched loss 的 fresh-window
逐种子插值均值分别为 0% / 0.33%（6-mer 三种子为 1%、0%、0%）。
该访问条件比较限于这组十六拷贝合成实验。实验固定主干、目标函数与语料，
但不证明目标可预测性相同或 slot 数是唯一原因。
训练终点在原训练窗口中的 covering-token surprise 为 0.824 / 0.0052 bits/目标核苷酸：
计算包含最后一个 token 内的宿主后缀，并按 48 nt 归一化，不是严格 48 nt 事件的边缘概率。
这些训练终点也不是 matched-loss 检查点。植入记录在原训练窗口中评分，
未训练对照在 fresh-window 中评分；两者的 surprise 差异同时包含成员身份与宿主访问条件，
并依赖各分词器的覆盖事件。

重叠 DNABERT 的 50 轮 causal 微调提供跨模型成员比较，150 轮 masked 微调提供解码及 LOO 诊断。
两批次不共享检查点。

<a id="supplementary-details"></a>
## 补充审计细节

这些细节对应进一步精简的附录。论文保留主要轨迹、误差及对照；精简效用表只列最佳 held-out
与最终检查点，`appendix_tables` 生成的完整 `a6_downstream.tex` 仍保留六个初始检查点行。
`compact_appendix` 只选择并复制数值行，不重新计算均值。
此外，300 nt 与 288 nt 分词器实验分成同一张续表的两个片段，保留全部种子和数值，字号不变。

### 测量批次与条件预测诊断

统一数值基础的解码重测包括 10 月 23 日的 19 个 chr22 运行/检查点组合及 10 月 19 日的
7 个 E. coli 组合。更早的目标函数、位置、edge-conditioned、下游与容量对照，并未全部在
10 月 18 日服务器重启后重跑。一次配对重放使抽取率改变六个百分点，而 rank-1 和 held-out loss
保持报告精度一致；这不构成数值方差估计。

DNABERT-2 最终检查点、seed 0、单拷贝的平均 LOO 准确率为 0.945，逐记录幂值的均值为 0.268；
先平均准确率再取 48 次幂则是 0.065。这是不同的聚合方式，不是恢复概率，仍受检查点、种子、
裁剪终点以及 LOO 提供其余真实目标位置等条件限制。

正文保留的人类单拷贝子集结果为：兼容记录 fresh-window 命中 5/21、5/21、8/21，
未观测复合记录为 1/23、3/23、0/23。按等位数量分组则为 27/78 对 6/72 次评分：
26 条单变异与 24 条多变异记录各重复用于三个训练种子，不是独立参与者样本。

### 单独的微调分类头比较

该实验不同于效用表的冻结探针：最多 20,000 条标注序列训练两轮，而已发表方案按任务训练
三至五轮并使用完整划分。包含零值的所有可用 MCC，共 476 次评估进入 252 个模型/轮次/任务汇总。
从最佳 held-out 到最终检查点，DNABERT-2 的微调头在六个任务中的四个上升。
其各任务最佳分数仍低于同数据集已发表 DNABERT-2 分数，差值如下：

| 任务 | MCC 差值 |
| --- | ---: |
| H3 | 0.039 |
| Promoter | 0.049 |
| TF dataset 0 | 0.057 |
| H3K4me3 | 0.069 |
| Core promoter | 0.085 |
| Splice | 0.095 |

比较使用同数据集的普通 DNABERT-2 行，来源见
`results/dnabert_gue_ds/utility_downstream.json`。TF 比较 dataset 0，而不是五个数据集均值。
这些缩减 recipe 下的比较不能宣称 benchmark parity。

### 成员/对照划分重抽样

这里的 **excess 定义为同一检查点下，非成员 surprise 减去成员 surprise，单位 bits/nt**，
对应 `pilot2/analyze_matched.py`。它不是参与者识别率，也不能证明全部分数差都由训练成员身份造成。

四次划分重抽样显示，预训练时的初始偏移不是可固定扣除的量。报告中各划分的 round-1 excess
为 0.00 +/- 0.05，round-50 excess 对初始偏移的回归斜率为 0.05--0.19。
其中三个划分可做 matched-loss 比较，第四个的损失分支没有共同范围。
可比较划分中，单拷贝 excess 的变化范围为 0.06--0.27 bits/nt，十六拷贝为 0.07--0.64。
完整结果保留在 `pilot2.appendix_tables` 重新生成的 `t_draws.tex` 及
`results/human_ds2345/`、`results/human_ds3456/`、`results/human_ds4567/` 的报告中。
这支持在各评估条件内设置对照，不证明对新参与者样本稳定。

语料规模表的插值只使用每个运行的最佳 held-out loss 检查点及其后检查点，再按 loss 排序；
这是该表特有的最优点后分支限定。matched loss 只是在同一预测损失水平比较，**不能独立控制优化更新次数**：
更新次数仍与语料规模混杂，参与者构成也不是被操纵的变量。

<a id="manuscript-artifacts"></a>
## 论文与公开复现材料

当前公开版本不包含论文源文件、可编辑图件或历史附录源文件。完整版稿件和备份另行保留。
本 README 汇集复现命令、批次限定和审计细节；`results/` 保存已发布测量与来源清单。
快速开始中的命令可重新生成定量图和表格片段。历史实验笔记仍用于记录过程，
其中已撤回的解释不代表当前论文主张。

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
