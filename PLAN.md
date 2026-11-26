# TraceECG 技术方案与 IEEE 会议论文实验总计划（PLAN）

> **项目定位**：完全独立、双盲投稿安全的 **IEEE 双栏会议论文（`IEEEtran`，6–8 页）**。全程**不引入旧工作 `MeDeA`**，基于 PTB-XL 国际权威公开分类骨干（`XResNet1d101` + `Inception1D`）验证通用框架；同时在代码底层预留 3 个标准化接口，以便后续无缝衔接硕士学位论文。
>
> **工程协作规范**：
> - **用户**：把控研究方向、关键决策与最终拍板；
> - **主控 Agent（Tech Lead）**：架构与实验设计、拆单派活、逐项 Code Review 与结果核验、面向用户的统一汇报；
> - **本机 Codex CLI**：执行重型代码开发、单测与本地实验运行——**强制指定模型 `gpt-6.2-sol`，推理档位 `xhigh`（极高）**。
> - **硬件与算力边界**：全程基于本机 **Apple M5（24GB 统一内存，MPS 加速）** + **DeepSeek API**（外加 M5 本地离线 `Qwen2.5-7B-Instruct` 隐私对照），零租卡成本。

---

## 一、 论文核心故事（Storyline）

1. **行业真实痛点**：
   - 现有高性能 12 导联心电图（ECG）分类模型（如 `XResNet1D`、`Inception1D` 等）为了高效提取全局特征，普遍在第一层卷积就将 12 条导联混合融合，导致**分类很准但彻底丢失了“哪条导联异常”的空间定位信息**；
   - 如果直接把分类标签喂给大语言模型（LLM）写报告，LLM 会频繁出现**编造责任导联、写反 ST/T 波方向、虚构波形数值**等高危临床幻觉；
   - 如果直接用分类器全局特征做 RAG 检索历史报告，容易把“同大类、不同病变部位”的病例（如**前壁心梗 `AMI`** 与 **下壁心梗 `IMI`**）混为一谈，检索回来的错误导联报告反而会污染大模型输出；
   - 如果改用传统事后梯度归因（Grad-CAM / Integrated Gradients）强行反推导联，不仅推理耗时长、梯度噪声大，且难以与下游检索协同优化。

2. **我们的核心解法（`TraceECG`）**：
   - 提出一套**不挑上游分类器（Backbone-Agnostic）、不微调大模型（Training-Free LLM）**的即插即用可溯源 ECG 报告生成框架；
   - **唯一需要训练的轻量模块 `TraceNet`（约 2–3M 参数，M5 上约 10 分钟训完）**：外接于任意冻结 12 导联分类器旁，通过**逐导联独立卷积 + 上游分病种时间权重门控**，在**反事实因果蒸馏 + 细粒度解剖监督 + 难负样本对比学习**三项联合损失下端到端训练——**一次前向同时输出“因果忠实的 12 导联贡献得分”和“用于信号搜信号 RAG 的 128 维检索向量”**；
   - **500Hz 置信度软门控形态探针**：用采样率无关的物理秒数区间 `[t_start, t_end]` 切片同记录 500Hz 高清信号测量心率 / QRS / ST(J+40ms) / T 波，按波形质量动态切换硬校验/软校验，避免 100Hz 测量误差被校验器反向锁死；
   - **指南受限生成 + 三位一体规则校验**：将实测结构化证据、部位对齐的信号搜信号参考报告及条件化 ACC/AHA 临床指南卡片送入冻结 LLM（支持云端 `DeepSeek-V4.1-Flash` 与本地隐私 `Qwen2.5-7B`），并经确定性规则校验器闭环核验。

---

## 二、 标准化系统架构与 3 个长期接口契约

### 1. 端到端数据流

```text
原始 12 导联 ECG: 100Hz (12, 1000) + 同 ID 500Hz (12, 5000)
  │
  ├──(100Hz)──► [冻结上游分类器：XResNet1d101 / Inception1D]
  │                └──► 标准化三元组接口：
  │                     ① probs (B, 5)
  │                     ② global_feat (B, D)
  │                     ③ class_temporal_map A ∈ [0,1]^(B, 5, L')  ──► 物理秒数窗口 [t_start, t_end]
  │                                               │                              │
  ├──(100Hz)──► [TraceNet：逐导联独立卷积] ◄──────┴───(时间门控 + 全局拼接)       │
  │                │                                                             │
  │                ├──► 输出 1：导联得分矩阵 S ∈ [0,1]^(B, 5, 12) ──► 锁定责任导联│
  │                │                                                   │         │
  │                └──► 输出 2：128 维 L2 归一化向量 z ∈ R^(B, 128)     ▼         ▼
  │                       │                                   [500Hz 置信度软门控形态探针]
  │                       ▼                                    输出: HR / QRS / ST / T + q_morph
  │              [FAISS 信号搜信号 RAG]                                 │
  │              (Folds 1-8 信号向量库 -> Top-k 真实报告)               │
  │                       │                                            │
  └───────────────────────┴────────► [结构化证据 JSON + ACC/AHA 指南卡] ◄┘
                                                   │
                                                   ▼
                            [冻结 LLM：DeepSeek-V4.1-Flash / 本地 Qwen2.5-7B]
                                                   │
                                                   ▼
                              [确定性三位一体规则校验器（置信度软门控，R ≤ 2）]
                                                   │
                                                   ▼
                                       最终可溯源结构化临床报告
```

### 2. 必须严格遵守的 3 项架构契约（兼顾会议独立性与未来大论文无痛合体）

1. **契约 1 — 标准上游适配器 `FrozenClassifierAdapter`**：
   - 所有上游冻结分类器统一封装为同一接口，输入 `(B, 12, 1000)`，必须输出标准字典：`{"logits": (B, 5), "probs": (B, 5), "global_feat": (B, D), "class_temporal_map": (B, 5, L')}`；
   - 独立会议论文阶段实现 `XResNet1d101Adapter`（主实验）与 `Inception1DAdapter`（跨骨干泛化，基于 1D Class Activation Map 导出分病种时间图 `class_temporal_map`）；
   - *(未来大论文扩展预留)*：后续合回硕士大论文第四章时，只需新增一个适配器把第三章模型的多查询注意力直接映射到 `class_temporal_map`，无需改动下游任何一行代码。
2. **契约 2 — 100Hz 神经计算与 500Hz 物理测量按“物理秒数”解耦**：
   - 分类器与 `TraceNet` 统一输入 **100Hz `(12, 1000)`**（与 PTB-XL 标准分类评测一致，M5 上训练与推理高效）；
   - 异常时间窗统一转换为采样率无关的物理秒数 `[t_start, t_end]`（范围 `[0.0s, 10.0s]`）；
   - 仅形态测量探针读取同 `ecg_id` 的 **500Hz `(12, 5000)`** 波形并按 `[t_start, t_end]` 切片测量（1 采样点 = `2ms`，比 100Hz 精细 5 倍）。
3. **契约 3 — 官方标签定义零误差**：
   - PTB-XL 5 大诊断超类严格固定列序与临床含义：
     - `NORM`：Normal ECG（正常心电图）
     - `MI`：Myocardial Infarction（心肌梗死）
     - `STTC`：ST/T Change（ST-T 改变）
     - `CD`：Conduction Disturbance（传导阻滞）
     - `HYP`：**Hypertrophy（心肌肥厚，如 LVH/RVH——严禁误写为 Hypertension 高血压！）**

---

## 三、 两大核心技术模块详细设计

### 模块 A：`TraceNet`（导联-时域交叉解耦与解剖对比检索网络，~2–3M 参数）

#### 1. 网络结构
1. **逐导联独立卷积干（Depthwise Lead-Specific Stem）**：
   - 使用 `groups=12` 的多尺度 1D 分组卷积块（绝不跨导联混叠），将原始 `(B, 12, 1000)` 下采样至与上游时间图对齐的时间分辨率 $L'$，输出 $\mathbf{F}_{\text{lead}} \in \mathbb{R}^{B \times 12 \times d \times L'}$（默认 $d=64$）。
2. **分病种时间注意力门控聚合**：
   - 将上游冻结分类器输出的归一化 `class_temporal_map` $\mathbf{A} \in [0,1]^{B \times 5 \times L'}$ 作为时间权重，对 12 条导联的特征沿时间维做加权汇总：
     $$\mathbf{E}_{b,c,l} = \sum_{t=1}^{L'} \tilde{\mathbf{A}}_{b,c,t} \, \mathbf{F}_{\text{lead}}[b, l, :, t] \in \mathbb{R}^{d}$$
   - 得到分病种导联张量 $\mathbf{E} \in \mathbb{R}^{B \times 5 \times 12 \times d}$。
3. **轻量导联交互编码器 + 三头输出**：
   - 对每病种的 12 条导联向量加上导联身份位置编码（Lead Positional Embedding），经 2 层轻量 Transformer Encoder（沿 12 导联维交互，捕捉相邻解剖导联协同关系如 `V1–V4` 或 `II, III, aVF`）；
   - **正式输出 1（导联归因头）**：每病种每导联经线性投影 + Sigmoid 输出导联贡献得分矩阵 $S \in [0,1]^{B \times 5 \times 12}$；
   - **正式输出 2（128 维信号检索头）**：将“按预测概率加权后的导联特征” + “展平导联得分 $S$（60 维）” + “上游冻结 `global_feat`（投影至 128 维）” + “5 类概率（投影至 16 维）”拼接，经 2 层残差 MLP + L2 归一化，输出 **128 维检索向量 $z \in \mathbb{R}^{B \times 128}$**；
   - **训练辅助头（细粒度解剖分类头，仅训练阶段使用）**：从导联交互特征预测 PTB-XL 23/44 个细粒度诊断子类 logits（如 `AMI`, `ASMI`, `ALMI`, `IMI`, `ILMI`, `LMI`, `CLBBB`, `CRBBB`, `LVH` 等），推理时弃用。

#### 2. 三项协同联合损失（全在 PTB-XL Folds 1–8 训练集上完成，零测试集泄露）
$$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{causal}} + \lambda_2 \mathcal{L}_{\text{sub}} + \lambda_3 \mathcal{L}_{\text{con}}$$

1. **反事实因果蒸馏损失 $\mathcal{L}_{\text{causal}}$（保证导联归因忠实于冻结上游模型）**：
   - 训练前在 Folds 1–8 上一次性离线运行**窗口掩码因果导联遮挡**：仅在物理异常窗内将第 $l$ 条导联置零（保留其余 11 导联），批量前向冻结分类器记录正向置信度掉分 $\Delta \hat{y}_c(l) = \max(0, \hat{y}_c - \hat{y}_c^{(-l)})$，归一化为目标分布 $p_c^{\text{causal}}(l)$；
   - 用 KL 散度 + Smooth-L1 监督 $S_c(l)$ 拟合 $p_c^{\text{causal}}(l)$（仅在阳性或高置信病种上激活）。
   - **收益**：既完全抛弃不稳定的事后梯度（IG/Grad-CAM），又将推理速度提升 **15–20×**（单次前向即得因果对齐的导联得分）。
2. **细粒度解剖子类辅助损失 $\mathcal{L}_{\text{sub}}$**：
   - 使用 PTB-XL 训练集自带的细粒度诊断子类 multi-hot 标签做 `BCEWithLogitsLoss`，促使导联独立分支精准分辨前壁/下壁/侧壁/左右束支等空间差异。
3. **解剖难负样本对比损失 $\mathcal{L}_{\text{con}}$（ECG-to-ECG 信号搜信号 RAG 核心）**：
   - 在 Mini-batch 内对 128 维向量 $z$ 执行加权 Supervised Contrastive Loss：
     - **正样本对**：共享相同细粒度解剖子类（如两条 `AMI`）或均属正常 `NORM`；
     - **普通负样本**：不同诊断超类；
     - **解剖难负样本（加权 $w_{\text{hard}} = 2.0$）**：属于**同一诊断超类但不同解剖部位**的样本（例如 `AMI` vs `IMI`、`CLBBB` vs `CRBBB`、`LVH` vs `RVH`）。
   - **边界处理**：对仅标注大类无明确局部细类的样本，仅按超类相似度低权重参与对比，防止错误推远。

#### 3. 信号搜信号（ECG-to-ECG）FAISS 检索机制
- **建库**：将 Folds 1–8 所有训练样本经「冻结分类器 + `TraceNet`」算出 128 维向量 $z_i$，构建 `FAISS IndexFlatIP` 内积索引，每条向量绑定其原始 `ecg_id` 与真实医生报告文本（**全程不需要文本 Embedding 模型**）；
- **检索**：测试样本算出 $z_q$，检索余弦相似度 Top-$k$（默认 $k=3$）的历史信号，将其真实医生报告标记为 `[STYLE REFERENCE ONLY — DO NOT COPY LEADS OR VALUES]` 喂给大模型。

---

### 模块 B：500Hz 置信度软门控形态探针 + 指南受限生成与校验

1. **500Hz 置信度软门控形态探针**：
   - 读取同 `ecg_id` 的 500Hz 信号，在异常秒数窗口 `[t_start, t_end]` 及 Top-$K$ 责任导联内计算：心率 HR（bpm）、RR 间期规律度、QRS 时限（ms）、ST 段偏移（J+40ms，mV）、T 波极性/振幅、Sokolow-Lyon 指数（针对 `HYP`）。
   - **信号质量软门控 `q_morph ∈ [0, 1]`**：综合 R 波检出率、逐拍相关性（template correlation）与基线漂移噪声水平判定：
     - `q_morph >= 0.7`（高置信度）：输出精确数值与极性标签，**启用校验器硬极性检查**；
     - `q_morph < 0.7`（波形严重畸变/高噪声）：标记 `measurement_reliability: "low"`，隐藏易错的毫伏细节、仅保留可靠宏观特征（如心率），**校验器自动降级为定性不矛盾检查**，彻底杜绝测错数值反向污染报告。
2. **条件化 ACC/AHA 临床知识卡片**：
   - 仅按冻结分类器判定阳性的超类动态挂载对应标准诊断要点 JSON（`NORM` 病例不挂载异常疾病卡片，防止引导大模型胡乱找病）。
3. **冻结 LLM 配置与确定性三位一体校验器**：
   - **云端主模型**：`DeepSeek-V4.1-Flash`（`model="deepseek-flash"`，`extra_body={"reasoning_effort": "none"}`，`temperature=0.2`，`response_format={"type": "json_object"}`，密钥仅存根目录 `.env`）；
   - **本地隐私对照模型**：Apple M5 本地运行 `Qwen2.5-7B-Instruct`（via `mlx-lm` / Ollama，离线零外传）；
   - **盲评裁判模型**：`DeepSeek-V4-Pro`（5 轮随机顺序双盲评测）；
   - **三位一体确定性校验器（最多定向修复 $R \le 2$ 轮）**：
     1. **病种一致性**：生成诊断结论与上游冻结分类器阳性集合零冲突、零无中生有；
     2. **导联白名单约束**：提及的异常导联必须落在 `TraceNet` 锁定的责任导联及其合法解剖导联组内，严禁抄袭 RAG 范例报告中的无关导联；
     3. **置信度门控形态一致性**：仅对 `q_morph >= 0.7` 的高置信度实测指标核查极性无反转（如实测 ST 抬高禁止写成压低）。

---

## 四、 严谨实验设计（4 表 5 图，零泄露、防循环论证）

> **数据划分铁律**：严格遵循 PTB-XL（v1.0.1 / v1.0.3）官方 `strat_fold` 患者级划分：**Folds 1–8 训练与建库、Fold 9 验证与超参/阈值定标、Fold 10 最终盲测**，确保零患者泄露。

### Table I：导联归因忠实度、解剖定位精度与推理速度对比（Fold 10）
- **对比方法**：
  1. `1D Grad-CAM`（基于冻结骨干事后梯度）
  2. `Vanilla Integrated Gradients (IG)`（全时域 16 步积分梯度）
  3. `Window-Gated IG`（仅在异常时间窗内做积分梯度）
  4. `Pure Window Causal Ablation`（推理时 12 次逐导联遮挡实测）
  5. `TraceNet w/o L_sub`（仅因果蒸馏，去掉细粒度子类监督）
  6. `TraceNet w/o L_causal`（仅细粒度监督，去掉因果蒸馏）
  7. **`TraceNet (Ours Full)`**
- **评价指标**：
  - **因果忠实度**（对冻结分类器）：Lead Deletion AUC ↓、Lead Insertion AUC ↑；
  - **外部临床解剖定位**（对 PTB-XL Fold 10 留出细粒度定位码 `AMI/ASMI/IMI/LMI/CLBBB/CRBBB/LVH`）：Top-3 / Top-4 解剖导联命中率（Hit Rate / Recall）↑；
  - **效率**：单样本导联归因延迟（ms）↓。

### Table II：ECG-to-ECG（信号搜信号）RAG 检索质量对比（Fold 10 查 Folds 1–8 库）
- **对比方法**：
  1. `Random Retrieval`
  2. `Frozen Classifier Feature + FAISS`（直接用冻结骨干全局特征搜）
  3. `Simple Metric MLP + FAISS`（不含导联独立分支，仅对全局特征做对比投影）
  4. `TraceNet 128-d (w/o Hard-Negative Weighting)`
  5. **`TraceNet 128-d (Ours Full, Anatomical Hard-Neg)`**
- **评价指标**：细粒度解剖子类 `Recall@1 / Recall@3 / Recall@5` ↑、检索报告解剖部位一致率 ↑、同大类异部位误召率（如 `AMI` 误召 `IMI` 比例）↓。

### Table III：Fold 10 心电报告生成 7 组全量主对比与消融大表
- **对比组别**（统一基于冻结 `XResNet1d101` + `DeepSeek-V4.1-Flash`）：
  - `G1`：Zero-shot Prompting（仅喂 5 类预测概率）
  - `G2`：Guide-Grounded Baseline（对齐 Vuong et al. 2026 范式：事后 Grad-CAM + 静态教材指南）
  - `G3`：Vanilla ECG-RAG（冻结分类器全局特征 FAISS + LLM）
  - `G4`：`TraceECG` w/o 导联解耦（仅保留全局特征 RAG + 指南）
  - `G5`：`TraceECG` w/o 导联感知 RAG（保留导联证据与 500Hz 测量，去掉 RAG 范例）
  - `G6`：`TraceECG` Pre-Verifier（关闭后置规则校验的原始生成输出 — **专门破解循环论证质疑**）
  - **`G7`：`TraceECG` Full（完整闭环系统）**
- **多维评价指标（不唯德语电报短句 BLEU 论）**：
  - 临床诊断抽取 Macro-F1 ↑（基于独立规则/临床信息抽取器）；
  - **外部解剖导联一致率（Anatomical Lead Consistency）** ↑（拿生成报告提及的导联与 PTB-XL 细粒度 SCP 临床金标准直接核对，外部真值非循环！）；
  - 高置信度形态极性忠实率 ↑ & 导联幻觉率 ↓；
  - 跨语言 `xlm-roberta-large` BERTScore + 英译参考报告 BERTScore ↑；
  - 校验触发率与首轮通过率（透明报告 `G6` vs `G7` 净增益）。

### Table IV：跨骨干通用性、本地隐私 LLM 泛化与计算效率分析
- **跨冻结上游底座（证明 Backbone-Agnostic）**：`XResNet1d101` vs `Inception1D`（挂接 `TraceECG` 前后幻觉率与导联一致率变化）；
- **跨冻结大语言模型（证明 LLM-Agnostic & 医院隐私可落地）**：云端 `DeepSeek-V4.1-Flash` vs **M5 本地离线 `Qwen2.5-7B-Instruct`**；
- **系统延迟与成本**：冻结分类 / `TraceNet` / 500Hz 探针 / FAISS / LLM 各环节耗时（ms）与单份报告 API 成本；
- *(选做加分项，主表跑通后再评估时间)*：**SPH 山东省立医院公开 12 导联数据集**（抽样 300–500 条）Zero-shot 跨中心泛化测试。

### 5 张核心论文图表蓝图
- **Fig. 1**：痛点对比图（传统黑箱/错误部位 RAG 导致的导联幻觉 vs `TraceECG` 导联因果解耦与证据闭环）；
- **Fig. 2**：`TraceECG` 系统总架构图（冻结骨干标准化接口 + `TraceNet` 双头输出 + 500Hz 软门控探针 + 受限生成校验）；
- **Fig. 3**：`DeepSeek-V4-Pro` 5 轮随机顺序双盲临床评测胜率图（临床准确性 / 导联可溯源性 / 逻辑一致性）+ 单病种 vs 多病种并发分层柱状图；
- **Fig. 4**：超参敏感度与机制诊断图（检索 Top-$k \in \{0,1,3,5\}$ 影响曲线 + 软门控阈值 $\tau$ 对高噪波形错误拦截效果）；
- **Fig. 5**：复杂并发病例（如 `MI + CD`）全链路可视化溯源大图（12 导联波形 + 物理秒数异常窗 + `TraceNet` 导联热力图 + 500Hz 实测指标 + 检出同部位病例 + 最终带溯源高亮报告）。

---

## 五、 IEEE 双栏会议论文（6–8 页 `IEEEtran`）篇幅规划

- **拟定题目**：*TraceECG: Backbone-Agnostic Lead-Causal Disentanglement and Evidence-Constrained Retrieval for Traceable 12-Lead ECG Report Generation*
- **Abstract + I. Introduction (1.1 页)**：临床可溯源痛点 + 3 条核心贡献 + **Fig. 1**
- **II. Related Work (0.7 页)**：12 导联 ECG 分类与可解释性 + 微调 / RAG / 指南受限 ECG 报告生成对比
- **III. Methodology (2.0 页)**：标准化上游接口 + `TraceNet` 结构与三项联合损失 + 信号搜信号 RAG + 500Hz 软门控探针与三位一体校验（**Fig. 2** + **Algorithm 1**）
- **IV. Experiments (2.6 页)**：数据集与协议 + **Table I** + **Table II** + **Table III** + **Fig. 3** + **Table IV & Fig. 4** + **Fig. 5**
- **V. Discussion & Limitations + VI. Conclusion + References (1.3 页)**

---

## 六、 本机 Codex（`gpt-6.2-sol` · `xhigh`）分阶段执行与 Review 路线图

| 阶段 | 派给 Codex 的任务（`gpt-6.2-sol`, `xhigh`） | 关键产出 | 主控 Review 验收红线 |
| :--- | :--- | :--- | :--- |
| **Phase 0：环境与冻结底座就绪** | 配置 `uv` 环境；接入共享 PTB-XL（100Hz + 500Hz）并生成零泄露 Folds 1–8/9/10 索引与细粒度解剖码映射表；实现并训练标准冻结底座 `XResNet1d101` 与 `Inception1D`（验证标准接口三元组输出） | `pyproject.toml`, `src/dataset.py`, `src/backbones.py`, `checkpoints/xresnet1d101.pt`, `checkpoints/inception1d.pt` | 零患者泄露单测通过；`HYP = Hypertrophy` 核对无误；`XResNet1d101` Fold 10 Macro-AUC $\ge 0.925$；输出三元组形状与数值精确验收。 |
| **Phase 1：`TraceNet` 离线因果蒸馏与训练 + Table I & II** | 离线计算 Folds 1–8 窗口因果遮挡目标；实现并训练 `TraceNet`；构建 Folds 1–8 FAISS 索引；跑完 **Table I（含 6 组基线与消融）** 与 **Table II（检索评测）** | `src/tracenet.py`, `src/rag_index.py`, `checkpoints/tracenet_*.pt`, `results/tables/table1_*`, `table2_*` | 逐行审阅 `groups=12` 零通道混叠与难负样本采样零泄露；验证 `TraceNet` 在因果 Deletion/Insertion、解剖命中率、速度及检索难负样本误召率上全面领先基线。 |
| **Phase 2：500Hz 软门控探针 + 生成与校验闭环（20 例 Dry-Run）** | 实现 500Hz 秒级切片软门控形态探针、ACC/AHA 5 类指南卡、`DeepSeek-V4.1-Flash` 与本地 `Qwen2.5-7B` 推理客户端及三位一体校验器；先跑 Fold 9/10 **20 例 Dry-Run** | `src/morph_probe.py`, `configs/guidelines_5class.json`, `src/generator.py`, `src/verifier.py`, `results/dry_run_20.json` | 人工逐例抽审 20 份生成 JSON：零格式崩坏、无 RAG 导联污染、低置信波形正确降级不锁死错误、正常 ECG 不臆造病灶。 |
| **Phase 3：全量实验、盲评与论文绘图** | 跑完 Fold 10 7 组全量主实验（**Table III**）、`DeepSeek-V4-Pro` 5 轮双盲评审与分层分析（**Fig. 3**）、跨骨干/本地 Qwen 泛化与敏感度实验（**Table IV, Fig. 4**）及案例溯源大图（**Fig. 5**） | `results/tables/table3_*`, `table4_*`, `results/figures/fig1-5.pdf` | 核验零丢样本、Pre-Verifier vs Post-Verifier 增益真实、全部 LaTeX 表格与高清矢量图一键生成无报错。 |
| **Phase 4：Overleaf IEEEtran 写作定稿** | 将全部核验通过的公式、表、图与分析填入 Overleaf IEEE 双栏工程，完成编译、排版与双盲匿名检查 | Overleaf `IEEEtran` 终稿 PDF | 全文数字与表格 100% 一致，无排版溢出，零身份泄露。 |

---

## 附录：后续合回硕士学位论文的“无痛扩展说明”（会议论文阶段暂不执行）

1. **大论文第四章衔接第三章**：会议论文投出后，只需在 `src/backbones.py` 中新增一个 `MeDeAAdapter`（将工作一的多查询时间注意力直接接入 `class_temporal_map` 接口），半天内补跑一行 `MeDeA + TraceECG` 对比实验，即可用实测数据把大论文第三、四章无缝打通；
2. **大论文第五章补齐开题**：直接复用本仓库生成的结构化证据 JSON 与报告，对接同 `ecg_id` 的公开 `ECG-QA` 基准跑定量受限问答实验 + 搭建支持云端/本地模型切换的可视化交互界面，1 周内 100% 闭环开题报告。
