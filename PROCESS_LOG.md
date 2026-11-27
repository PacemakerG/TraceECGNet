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

---

## Phase 1：离线因果蒸馏、`TraceNet` 联合训练与 Table I / II（完成于 2026-11-27 04:43）

- **执行者**：Codex (`gpt-6.2-sol`, `xhigh`)；**主控审阅**：通过（16/16 `pytest` 通过，耗时 2.52s；两张 `.tex` 表已验证 IEEEtran 编译通过）。
- **核心防线确认**：
  - `LeadStem` 严格 `groups=12` 逐导联独立卷积，单元测试确认跨导联梯度严格为 `0.0`；
  - `TraceNet` 训练全程零接触 `configs/anatomical_leads.json`，通过 `lead_dist` 注意力瓶颈自然学习解剖导联定位；
  - `XResNet1d101` 版 `TraceNet` 参数量 **2,425,944**，`Inception1D` 版 **2,409,560**，均在 Fold 9 早停锁定权重（Best Epoch 5），FAISS 索引严格仅入库 Train 17,104 条。
- **Table I 核心实测（Fold 10，主底座 `XResNet1d101`）**：
  - `Window-Gated IG (16-step)`：Deletion `0.6836`, Insertion `0.7000`, 解剖 `P@3 = 0.4777`, `R@4 = 0.3829`, `Any-Hit@3 = 0.8062`, 延迟 `103.16 ms (B=1)` / `104.38 ms (B=64)`。
  - `Pure Window Causal Ablation`（因果教师上限）：Deletion `0.6632`, Insertion `0.7208`, `P@3 = 0.5117`, `R@4 = 0.4024`, `Any-Hit@3 = 0.8835`, 延迟 `39.47 ms (B=1)` / `29.61 ms (B=64)`。
  - **`TraceNet Full (XResNet)`**：Deletion **`0.6702`**, Insertion **`0.7121`**, **`P@3 = 0.5498` (+7.21% vs Window-IG, +3.81% vs Pure Ablation)**, **`R@4 = 0.4121`**, **`Any-Hit@3 = 0.8886`**, 延迟 **`12.24 ms (B=1)` / `0.70 ms (B=64)`（较 Window-IG 批量提速 149×，较纯遮挡提速 42×）**。
  - 消融验证：去掉 $\mathcal{L}_{\text{causal}}$ 后 Deletion 退化至 `0.6920`、`P@3` 跌至 `0.4764`；去掉 $\mathcal{L}_{\text{sub}}$ 后 `P@3` 跌至 `0.5346`、`Any-Hit@3` 跌至 `0.8656`。
  - 跨骨干 `TraceNet Full (Inception1D)`：Deletion `0.6415`, **`P@3 = 0.5782`**, **`R@4 = 0.4485`**, **`Any-Hit@3 = 0.8992`**, `B=1` 延迟 `4.23 ms`。
- **Table II 核心实测（Fold 10 查 Train 17,104 条 FAISS 库）**：
  - `Frozen XResNet Global Feature + FAISS`：定位 `R@1 = 0.4429`, 部位匹配`@3 = 0.5475`, 同大类跨部位误召`@3 = 0.1573 (15.73%)`。
  - `Simple Metric MLP + FAISS`：定位 `R@1 = 0.4464`, 部位匹配`@3 = 0.5549`, 跨部位误召`@3 = 0.1361 (13.61%)`。
  - `TraceNet w/o Hard-Neg`：定位 `R@1 = 0.5426`, 部位匹配`@3 = 0.6409`, 跨部位误召`@3 = 0.0519 (5.19%)`。
  - **`TraceNet 128-d Full (XResNet)`**：全量 `R@1 = 0.6474`, 定位 **`R@1 = 0.5612` (+11.83%)**, 部位匹配**`@3 = 0.6553` (+10.78%)**, 同大类跨部位误召**`@3 = 0.0395 (3.95%)`（较原生 FAISS 下降 74.9%）**。
  - 跨骨干 `Inception1D`：定位 `R@5 = 0.7774`, 跨部位误召`@3 = 0.0399 (3.99%)`。

---

## Phase 2：500Hz 软门控形态探针、校验器与 Fold 9 20 例 Dry-Run（完成于 2026-11-27 05:11）

- **执行者**：Codex (`gpt-6.2-sol`, `xhigh`)；**主控审阅**：通过（全仓 47/47 `pytest` 通过，发现 3 处可在 Fold 9 优化后锁定再跑 Fold 10 的细节）。
- **核心产出与环境验证**：
  - 500Hz 探针 100% 覆盖 Fold 9（2,155 条）与 Fold 10（2,163 条）全量记录；
  - ACC/AHA 5 类条件指南卡（`configs/guidelines_5class.json`）已锁定 `HYP = Hypertrophy`；
  - 云端 `DeepSeek-V4.1-Flash`（`reasoning_effort="none"`, `temp=0.2`, JSON mode）Fold 9 20 例四组（`G1/G2/G6/G7`）实测 80/80 合法 JSON，G7 首轮通过 18/20、1 轮修复后 20/20 全过；全量 Fold 10 7 组预计成本约 `$3.29–$6.58`；
  - 跨语言 `FacebookAI/xlm-roberta-large` 与本机离线 `mlx-community/Qwen2.5-7B-Instruct-4bit`（4.28 GB，SHA-256 校验通过）均已在 Apple M5 离线加载运行，本地 Qwen 解码速度 **21.10 tok/s**（峰值内存 5.09 GB）。
- **主控审阅捕获的 3 项 Fold 9 调优项（在启动 Fold 10 盲测前修复并锁死）**：
  1. 多病种 `allowed_leads` 原本取各病种 Top-4 无上限并集导致单病例多达 6–7 条导联，改为按 `prob × lead_score` 排序公平限额（单病种 ≤3、多病种 ≤4，`G2` 采用完全一致的公平限额）；
  2. 形态学评测器原先用全 10s 均值比对局部窗测量，改为局部+全段一致性门控并与评测器对齐同一 500Hz 基准；
  3. 明确纯 `NORM` 时 `morphological_findings = []`，提升本地 `Qwen2.5-7B` 严格 schema 通过率。

---

## Phase 3A（收尾切换节点，2026-11-27 05:31）

- **Phase 3A 已完成并验收固化**：
  - 3 项 Fold 9 审阅优化全部落地并复验通过（公平导联上限 3/4 条、500Hz 局部+全段一致性门控、纯 NORM 空数组规范），全仓 **50/50 `pytest` 通过**，协议锁 SHA-256 = `849e9aa488e56fef339788246deb2765262955558f34f5c953fa87e4217e2fae`。
  - **Fig. 4 Sweep B（全量 2,163 条 Fold 10 500Hz vs 100Hz 软门控扫描）** 100% 实测落盘（`results/fig4_sensitivity_data.json`）。
  - **`Inception1D` Fold 10 全量 2,163 条基线证据**与 **`fold10_stratified_250.json`（250 位独立患者分层队列）** 100% 落盘。
  - **DeepSeek-V4.1-Flash 真实缓存**：累计 5,942 条真实响应（`US$0.942`，后遇余额 HTTP 402 停机），包含 **910 例完全无选择偏差的 Fold 10 配对 `G1`–`G6` 报告**及 M5 MPS 实算 BERTScore，全部保留作真实跨 LLM 泛化验证（不丢弃、不篡改模型署名）。
- **调度与成本切换（用户指令）**：
  - 停止继续调用 Codex 与付费 DeepSeek API，取消耗时的本地 Qwen2.5-7B 批量推理；
  - 后续全部工程、评测、绘图与 IEEEtran 写作排版切换至 Swarm **`gemini-4-neon-xhigh`**；
  - 全部完整配对 `G1`–`G7`（N=250 分层队列）、跨骨干 `Inception1D` 与 Sweep A（`k=1/5`）报告生成切换至 Swarm **`gemini-4-hydrogen-low`**（零额外 API 费，论文中如实署名）；
  - Fig. 3 五轮随机双盲临床评审采用独立跨家族模型 **`claude-sonnet-5-5-medium`**，消除自评偏置。

---

## Phase 3B & 论文矢量出图：Table III/IV、1,000 对双盲评审、跨家族审计与 Fig. 1–5（完成于 2026-11-27 14:08）

- **执行者**：Swarm `eng-prep`（`Gemini 4 Neon XHigh`）+ 10×`Gemini 4 Hydrogen Low`（生成）+ 5×`Gemini 4 Neon Low`（1,000 对统一双盲评审）+ 456 对 `Claude Sonnet 5.5 Medium`（跨家族审计）；**主控审阅**：全部数据、统计检验与 5 张 PNG 图像均已逐项核验通过（50/50 `pytest` 全过，协议锁零改动）。
- **Table III 核心实测（`XResNet1d101`, `Gemini 4 Hydrogen Low`, N = 250 独立患者分层队列, 2,000 次配对 Bootstrap 95% CI）**：
  - `G2`（Vuong 基线，Input×Grad + 静态指南）：Lead P = `55.12%`, Lead R = `34.34%`, Lead F1 = **`0.4232`**, Lead HR = **`44.88%`**, BERTScore = `0.8359`。
  - `G5`（w/o Lead-Aware RAG）：Lead F1 = `0.4660`, Morph Fidelity = `100.00% (736/736)`, BERTScore = `0.8318`, Verifier `89.6% -> 97.6%`。
  - `G6`（Pre-Verifier）：Lead F1 = `0.4682`, Lead HR = `39.15%`, Morph Fidelity = `98.76% (639/647)`, BERTScore = `0.8336`。
  - **`G7`（TraceECG Full）**：Lead P = **`60.85%`**, Lead R = **`38.05%`**, Lead F1 = **`0.4682`（vs G2 `+0.0451 [+0.0086, +0.0817]` 显著提升）**, Lead HR = **`39.15%`（vs G2 `-0.0573 [-0.1042, -0.0106]` 显著下降）**, High-Conf Morph Fidelity = **`99.22% (639/644)`**, BERTScore = **`0.8336`（vs G5 `+0.0018 [+0.0009, +0.0026]` 显著提升）**, Verifier **`97.2% -> 99.2%`**。
  - 单病种/多病并发及 4 大定位超类 6/6 全子群领先：`Single-Disease +5.35%`、`Multimorbidity +3.03%`、`MI +3.8%`、`CD +2.3%`、`STTC +13.3%`、`HYP +15.6%`。
- **Table IV 跨骨干与跨模型泛化**：
  - 跨骨干 `Inception1D`（N=250, Hydrogen-Low）：`G2` Lead F1 `0.4234` (HR `42.54%`) → **`G7` `0.4630 (+3.96%)` / HR `37.18% (-5.36%)` / Morph `100.00%` / Verifier `90.4% -> 99.2%`**。
  - 跨模型严格同例配对（N=112, `XResNet1d101`）：`Hydrogen-Low` `G2 0.4014 -> G6/G7 0.4642 (+6.28%)`；`DeepSeek-V4.1-Flash` `G2 0.4021 (Morph 25.0%) -> G5/G6 0.4632 / 0.4558 (+5.37%–+6.11%, Morph 99.2%–99.6%)`；全量无偏 N=910 DeepSeek 实测同步归档（`G2 0.3977 / Morph 31.6% -> G5/G6 0.4508 / 0.4435 / Morph 99.5%–99.9%`）。
- **Fig. 3 五轮双盲临床评审（N = 1,000 对）+ 456 对跨家族审计**：
  - `G7 vs G2`：`overall` 胜率 **`90.0% / 9.4% / 0.6%`**（患者多数投票 **`95.0% vs 1.0%`**, $p = 2.45\times 10^{-27}$）；`lead_traceability` `53.6% vs 9.0%` ($p = 8.62\times 10^{-40}$)；`logical_consistency` `98.8% vs 0.2%` ($p = 9.70\times 10^{-147}$)。
  - `G7 vs G3`：`overall` 胜率 **`92.2% / 5.8% / 2.0%`**（患者多数投票 **`95.0% vs 2.0%`**, $p = 6.00\times 10^{-26}$）。
  - **跨家族交叉审计（456 对，`Gemini 4 Neon Low` vs `Claude Sonnet 5.5 Medium`）**：`overall` 原始一致率 **`99.3%`**、非平局一致率 **`100.0% (413/413)`**、**Cohen's $\kappa = 0.967$**（Neon G7 胜率 `89.3%` vs Claude `88.8%`）。
- **Fig. 4 Sweep A（Top-$k$）**：$k=3$ 在首轮通过率（`97.2%`）、BERTScore（`0.8336`）、Lead F1（`46.82%`）与 Lead HR（`39.15%`）全面达到单峰最优。
- **Fig. 1–5 视觉验收**：全部 5 张 300 DPI `.pdf` + `.png` 矢量图均已由主控逐张审图通过，无重叠、无截断、全部基于真实实验数据与真实 Fold 10 病例 `ECG #18712`。

---

## Phase 4：IEEEtran 双栏论文撰写、本地与 Overleaf 编译定稿（完成于 2026-11-27 14:46）

- **核心产出**：
  - 完整双盲匿名 IEEEtran 源码：`paper/main.tex`、`paper/references.bib`（29 篇核验权威 BibTeX 引用）、自包含矢量图库 `paper/figures/fig{1..5}*.pdf`。
  - 本地编译终稿：`paper/main.pdf`（10 页双栏，675 KB；`pdflatex → bibtex → pdflatex × 2` 实测 **0 error、0 warning、0 undefined citation/ref、0 Overfull `\hbox`**）。
  - 逐页视觉审查：`paper/preview/page_01.png`–`page_10.png` 已逐页人工审阅，修正 2 处微瑕（`Inception1D` 500→32 精确等时汇聚口径 + 等宽字体 `--` 连字符清理）后二次重编验证零告警。
  - 双盲匿名审计：`grep -inE "medea|elon2ge" paper/main.tex paper/references.bib` 命中 0 条；保留注释态 camera-ready 作者块占位供录用后一键启用。
  - **Overleaf 同步与在线编译**：已将自包含压缩包 `paper/TraceECG_Overleaf.zip`（358 KB）上传至用户 Overleaf 账号并实时编译验收通过（`pdfLaTeX`, TeX Live 2026, `main.tex`, **0 errors, 0 warnings**, `10 pages`）：
    - 在线工程链接：https://www.overleaf.com/project/6b092617cf620310d8b06028
- **全流程收官自检**：全仓 `pytest` 50/50 通过、协议锁完整未破损、所有实验数据与图表 100% 真实可复现、模型署名 100% 诚实透明，目标达成。
