# TraceECG Phase 1 验收报告

**交付与完整性检查通过，Phase 1 pytest 16 项全部通过。** XResNet 完整模型在三项解剖定位指标和八项检索指标上均居主对比首位。两项忠实度 AUC 仍由直接窗口遮挡领先，PLAN 的全面领先预期未达到。[验收报告](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/phase1_report.md)

## 数据隔离与因果缓存

六个模型均使用 `.venv/bin/python` 在 Apple M5 MPS 上以 FP32 实训。Train 17,104 条用于训练与建库，Val 2,155 条用于选优，Test 2,163 条仅在八份权重锁定后执行一次最终评测。患者 ID、100 Hz 与 500 Hz 波形哈希均跨集零交集。FAISS 的 OpenMP 冲突在盲测前通过独立进程解决，修复前后权重哈希一致。解剖映射仅用于 Fold 10 评分。[锁定清单](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_model_lock.json) · [最终评测记录](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_final_run/complete.json)

每套骨干均缓存 21,422 条冻结输出、`(21422, 5, 12)` 掉分和 `(21422, 5, 2)` 秒数窗。窗口中位数为 1.25 s，范围为 1.25–10 s。边界窗口保留最短宽度。完整心动周期覆盖未做逐窗 R 峰验证。

| 骨干 | 划分 | 独立遮挡前向数 | 正掉分占比 | 全零掉分的样本–类别对 |
|---|---|---:|---:|---:|
| XResNet1d101 | Train | 852,588 | 52.25% | 0.79% |
| XResNet1d101 | Val | 108,840 | 52.76% | 0.72% |
| XResNet1d101 | Test | 110,112 | 52.85% | 0.64% |
| Inception1D | Train | 746,268 | 49.89% | 0.43% |
| Inception1D | Val | 95,760 | 50.09% | 0.38% |
| Inception1D | Test | 97,296 | 49.98% | 0.42% |

## Fold 9 验证

种子 42，batch 256，最多 20 轮，早停耐心值 5。完整模型的因果、子类、对比损失权重为 `1 / 1 / 0.25`。辅助头使用 23 个官方诊断子类，对比配对使用 Train 中出现的诊断 SCP 码。各变体按自身联合验证损失选优。[逐轮训练日志](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_training.log)

| 模型 | 参数量 | 最佳轮 / 实训轮 | 验证损失首轮 → 最佳 → 末轮 | 最佳轮 因果 / 子类 / 对比 |
|---|---:|---:|---|---|
| XResNet Full | 2,425,944 | 5 / 10 | 2.1659 → 2.0786 → 2.2259 | 0.6537 / 0.1129 / 5.2479 |
| XResNet w/o sub | 2,425,944 | 5 / 10 | 2.0160 → 1.9670 → 2.1213 | 0.6545 / — / 5.2498 |
| XResNet w/o causal | 2,425,944 | 5 / 10 | 1.4773 → 1.4205 → 1.5847 | — / 0.1115 / 5.2363 |
| XResNet w/o hard-neg | 2,425,944 | 5 / 10 | 2.1291 → 2.0492 → 2.2004 | 0.6556 / 0.1137 / 5.1199 |
| XResNet Metric MLP | 447,104 | 9 / 14 | 1.3007 → 1.2820 → 1.2866 | — / — / 5.1282 |
| Inception1D Full | 2,409,560 | 5 / 10 | 2.1429 → 1.9371 → 1.9800 | 0.5179 / 0.1147 / 5.2181 |

## Table I · Fold 10 导联归因

忠实度覆盖 XResNet 的 2,100 对和 Inception1D 的 1,915 对冻结骨干判阳性的异常样本–类别对。定位覆盖 853 条记录及 1,080 个记录–类别参考，由诊断码和预设临床映射派生。PTB-XL 无逐条人工导联标注。延迟包含冻结前向和五类归因，预热 5 次，同步计时 10 次，单位为 ms/样本。

| 方法 | Deletion AUC ↓ | Insertion AUC ↑ | P@3 ↑ | R@4 ↑ | Any-Hit@3 ↑ | B=1 ↓ | B=64 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D Input×Grad（Grad-CAM proxy） | 0.6838 | 0.7002 | 0.4819 | 0.3880 | 0.8113 | 29.6526 | 5.7236 |
| Vanilla IG（16 步） | 0.6841 | 0.6995 | 0.4689 | 0.3823 | 0.8029 | 102.8442 | 83.3794 |
| Window-Gated IG（16 步） | 0.6836 | 0.7000 | 0.4777 | 0.3829 | 0.8062 | 103.1646 | 104.3845 |
| Pure Window Causal Ablation | 0.6632 | 0.7208 | 0.5117 | 0.4024 | 0.8835 | 39.4741 | 29.6061 |
| TraceNet w/o L_sub | 0.6710 | 0.7118 | 0.5346 | 0.4076 | 0.8656 | 11.2061 | 0.6620 |
| TraceNet w/o L_causal | 0.6920 | 0.6907 | 0.4764 | 0.3740 | 0.8601 | 11.3876 | 0.6054 |
| **TraceNet Full（XResNet）** | **0.6702** | **0.7121** | **0.5498** | **0.4121** | **0.8886** | **12.2357** | **0.6985** |
| TraceNet Full（Inception1D） | 0.6415 | 0.6920 | 0.5782 | 0.4485 | 0.8992 | 4.2296 | 0.8191 |

[JSON（含 13 点曲线）](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table1_lead_attribution.json) · [CSV](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table1_lead_attribution.csv) · [TeX](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table1_lead_attribution.tex)

## Table II · Fold 10 查 Train

Recall@k 是 Top-k 邻居并集覆盖的查询子类比例。跨部位误召率以同超类邻居为分母，计入部位未知的邻居。JSON 另报仅已知部位的误召率及分母。

| 方法 | 全量 R@1 ↑ | R@3 ↑ | R@5 ↑ | 定位 R@1 ↑ | R@3 ↑ | R@5 ↑ | 部位匹配@3 ↑ | 跨部位误召@3 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Retrieval | 0.2473 | 0.4921 | 0.6141 | 0.0982 | 0.2548 | 0.3796 | 0.1059 | 0.2644 |
| Frozen XResNet Global Feature + FAISS | 0.6045 | 0.7614 | 0.8123 | 0.4429 | 0.6714 | 0.7494 | 0.5475 | 0.1573 |
| Simple Metric MLP + FAISS | 0.6083 | 0.7664 | 0.8103 | 0.4464 | 0.6787 | 0.7421 | 0.5549 | 0.1361 |
| TraceNet 128-d w/o Hard-Neg Weighting | 0.6421 | 0.7666 | 0.8084 | 0.5426 | 0.6978 | 0.7565 | 0.6409 | 0.0519 |
| **TraceNet 128-d Full（XResNet）** | **0.6474** | **0.7795** | **0.8176** | **0.5612** | **0.7158** | **0.7699** | **0.6553** | **0.0395** |
| TraceNet 128-d Full（Inception1D） | 0.6282 | 0.7788 | 0.8231 | 0.5230 | 0.7150 | 0.7774 | 0.6362 | 0.0399 |

XResNet 加入难负样本加权后，定位 Recall@1 从 0.5426 升至 0.5612，跨部位误召率从 0.0519 降至 0.0395。跨骨干实测中，Inception1D 的 P@3 为 0.5782，定位 Recall@5 为 0.7774，跨部位误召率为 0.0399。[JSON](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table2_rag_retrieval.json) · [CSV](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table2_rag_retrieval.csv) · [TeX](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/tables/table2_rag_retrieval.tex)

## 交付验证

**16 项 pytest 通过，耗时 2.52 s。** 已核验 stem 的跨导联梯度严格为零、六个 checkpoint 可重载、两个 FAISS 索引各含全部 17,104 条 Train ECG、两表三种格式一致且无 NaN。两张 TeX 表在 IEEEtran 下编译通过。每套证据覆盖全部 2,163 条 Test ECG，含冻结概率、秒数窗、Top-4 导联和 Top-5 Train 邻居及原始报告。[pytest 日志](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_pytest.log) · [XResNet 证据](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_evidence_xresnet1d101.json) · [Inception1D 证据](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/data/cache/phase1_evidence_inception1d.json)