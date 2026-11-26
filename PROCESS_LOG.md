# TraceECG 全程执行与实验过程日志（PROCESS_LOG）

> 本文件忠实记录 `/goal` 自动化全流程的每一个阶段：环境状态、数据集核验、代码审阅意见、模型训练超参、测试集实测指标、API 消耗与论文编译核验，确保每一步 100% 可追溯、零编造。

---

## 阶段 0-前序：环境与数据集核查（2026-11-27 02:54）

- **计算硬件**：Apple M5，24 GB 统一内存（MPS 加速），剩余磁盘空间 202 GiB。
- **工具链核验**：
  - Python 包管理：`uv` (`/Users/elon2ge/.local/bin/uv`)
  - 独立仓库：`/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG`（已 `git init`，分支 `main`）
  - 本地 LaTeX：`/Library/TeX/texbin/pdflatex`, `/Library/TeX/texbin/latexmk`, `/Library/TeX/texbin/xelatex`
  - Codex CLI：`/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex`（强制锁定 `-m gpt-6.2-sol -c model_reasoning_effort="xhigh"`）
  - DeepSeek API 配置：位于 `/Users/elon2ge/workspace/MeDeA-Thesis/.env`（`deepseek-flash` 主生成模型 + `deepseek-v4-pro` 双盲评审模型；前期已通过 live smoke test）
- **数据集来源**：用户已下载官方 `ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1.zip`（1.7 GB），正解压至 `/Users/elon2ge/workspace/MeDeA-Thesis/data/ptbxl/`。

---

## Phase 0：环境、零泄露 PTB-XL 缓存与两大冻结底座（完成于 2026-11-27 03:55）

- **执行者**：Codex (`gpt-6.2-sol`, `xhigh`)；**主控审阅**：通过（12/12 `pytest` 全部通过，耗时 9.96s）。
- **环境确认**：Python 3.11.15 (`uv`), PyTorch 2.15.0 (`mps=True`), `mlx-lm 0.32.2` 安装并验证通过。
- **PTB-XL v1.0.1 零泄露数据统计**：
  - 总记录 21,837 条，含至少 1 个诊断超类共 21,430 条；排除跨集完全重复波形（Train 7 条、Val 1 条）后，最终实验样本：**Train (Folds 1–8) = 17,104（14,828 患者）｜ Val (Fold 9) = 2,155（1,921 患者）｜ Test (Fold 10) = 2,163（1,881 患者）**。
  - 三重互斥验证：`patient_id`、100Hz 物理波形 SHA-256、500Hz 原始波形 SHA-256 两两交集均为 0。
  - WFDB 实测 12 导联固定顺序：`I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`；5 大超类顺序：`NORM, MI, STTC, CD, HYP`（`HYP = Hypertrophy` 心肌肥厚）。
  - 外部临床解剖金标准覆盖：Fold 10 共 **853 / 2,163（39.44%）** 条记录命中预设 28 个细粒度定位码（likelihood ≥ 50）。
- **冻结分类底座 Fold 9 / Fold 10 实测（单切片无 TTA，逐类阈值严格由 Fold 9 标定，MPS 复现 SHA-256 100% 一致）**：
  - **`XResNet1d101`**（主冻结底座，2,004,101 参数，Best Epoch 22）：
    - Fold 9：Macro-AUC = **0.928405**, Macro-F1 = **0.750348**
    - Fold 10：Macro-AUC = **0.922926**, Macro-F1 = **0.739740**（NORM `0.9445/0.8638`, MI `0.9306/0.7462`, STTC `0.9217/0.7489`, CD `0.9186/0.7485`, HYP `0.8993/0.5913`）
  - **`Inception1D`**（跨骨干泛化底座，Best Epoch 10）：
    - Fold 9：Macro-AUC = **0.931043**, Macro-F1 = **0.755385**
    - Fold 10：Macro-AUC = **0.926167**, Macro-F1 = **0.740689**（NORM `0.9482/0.8565`, MI `0.9207/0.7158`, STTC `0.9359/0.7635`, CD `0.9209/0.7576`, HYP `0.9052/0.6101`）
- **审阅结论**：不针对 Fold 10 调参（严守零测试集泄露铁律），两套冻结底座均达到 PTB-XL 公开基准水准，正式冻结进入 Phase 1。
