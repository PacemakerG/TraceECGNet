# TraceECG Phase 0 验收报告

**部分通过。** Inception1D 的 Fold 10 Macro-AUC 为 **0.926167**，达到 0.920。XResNet1d101 为 **0.922926**，低于 0.925，差 **0.002074**。

## 环境与数据

- Apple M5（24 GB），`uv` 创建 Python 3.11.15 环境。全部核心依赖导入通过，`uv pip check` 通过。`mlx-lm 0.32.2` 安装与 CLI 检查通过。PyTorch 2.15.0 的 `torch.backends.mps.is_available()` 为 `True`，两套模型均在本机 MPS 上完成训练和评估。
- PTB-XL v1.0.1 共 21,837 条，其中 21,430 条含至少一个诊断超类。已逐条核验对应的 100 Hz 和 500 Hz WFDB 头文件。12 导联依次为 `I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`。100 Hz 原始缓存为 `(21430, 12, 1000)`、`float32`、mV，逐导联均值和标准差仅用有效训练集估计。500 Hz 波形可按需读取。[PTB-XL v1.0.1](https://physionet.org/content/ptb-xl/1.0.1/)

| 划分 | 缓存记录 | 实验记录 | 实验患者 |
|---|---:|---:|---:|
| Train，Folds 1–8 | 17,111 | 17,104 | 14,828 |
| Val，Fold 9 | 2,156 | 2,155 | 1,921 |
| Test，Fold 10 | 2,163 | 2,163 | 1,881 |

- 按 Test、Val、Train 的优先顺序处理跨集完全重复波形，实验中排除 Train 的 7 条及 Val 的 1 条副本。三组的患者 ID、100 Hz 物理波形哈希和 500 Hz 原始波形哈希均两两零交集。[PhysioNet 重复记录说明](https://physionet.org/content/ptb-xl/1.0.2/)
- 标签包含 5 个超类、23 个子类及原始非零 likelihood 的诊断 SCP 码。超类和子类沿用官方按诊断码是否出现的聚合口径，`HYP` 表示 Hypertrophy（心肌肥厚）。Fold 10 有 **853 / 2,163（39.44%）** 条记录命中至少一个预设解剖映射（28 个码，likelihood ≥ 50）。这些参考导联来自临床文献与 SCP 码，PTB-XL 未提供独立的逐记录导联标注。[官方基准实现](https://github.com/helme/ecg_ptbxl_benchmarking/blob/master/code/utils/utils.py) · [解剖映射及来源](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/configs/anatomical_leads.json)

## 分类实测

随机种子为 42。XResNet1d101 和 Inception1D 分别于第 34 和 22 轮早停，选中第 22 和 10 轮。两者均使用全局平均池化与线性头生成 32 个时间区间的 CAM。逐类阈值在 Fold 9 最大化 F1 后锁定。下表每格为 **AUROC / F1**。

| 类别 | XResNet1d101 Fold 9 | XResNet1d101 Fold 10 | Inception1D Fold 9 | Inception1D Fold 10 |
|---|---:|---:|---:|---:|
| NORM | 0.947913 / 0.860747 | 0.944490 / 0.863817 | 0.948292 / 0.866279 | 0.948229 / 0.856462 |
| MI | 0.934111 / 0.751613 | 0.930562 / 0.746197 | 0.928063 / 0.762085 | 0.920714 / 0.715750 |
| STTC | 0.924551 / 0.738243 | 0.921730 / 0.748867 | 0.934479 / 0.759259 | 0.935881 / 0.763478 |
| CD | 0.932544 / 0.785504 | 0.918591 / 0.748515 | 0.934712 / 0.780749 | 0.920850 / 0.757642 |
| HYP | 0.902903 / 0.615635 | 0.899260 / 0.591304 | 0.909669 / 0.608553 | 0.905163 / 0.610114 |
| **宏平均** | **0.928405 / 0.750348** | **0.922926 / 0.739740** | **0.931043 / 0.755385** | **0.926167 / 0.740689** |

**12 项 pytest 全部通过（9.96 秒）。** 验证了数据互斥、真实导联顺序、训练集专用缩放、接口形状与值域及物理秒数边界。两套权重在同一 MPS 环境重载后，Fold 9 和 Fold 10 的全量预测 SHA-256 及全部指标完全一致。[XResNet 权重](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/checkpoints/xresnet1d101_best.pt) · [Inception 权重](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/checkpoints/inception1d_best.pt) · [完整指标与阈值](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/phase0_backbones_metrics.json)