# TraceECG

**Backbone-Agnostic Lead-Causal Disentanglement and Evidence-Constrained Retrieval for Traceable 12-Lead ECG Report Generation**

`TraceECG` 是一个面向 **12 导联心电图可溯源诊断报告生成** 的完全独立研究项目与代码仓库，目标产出为 **IEEE 双栏会议论文（`IEEEtran`，6–8 页）**。

## 核心特点

- **不挑上游分类器（Backbone-Agnostic）**：兼容任意已训练并冻结的 12 导联心电分类器（主实验基于 PTB-XL 权威公开底座 `XResNet1d101`，跨骨干泛化基于 `Inception1D`），通过标准化时间权重接口即插即用。
- **零微调大模型（Training-Free LLM）**：不微调大语言模型参数，同时支持云端 API（`DeepSeek-V4.1-Flash`）与本机隐私离线开源模型（Apple Silicon 本地 `Qwen2.5-7B-Instruct`）。
- **单模型联合解决“找导联 + 信号搜信号 RAG”**：仅需训练一个约 2–3M 参数的轻量网络 `TraceNet`（Apple M5 上约 10 分钟训练完毕），一次前向同时输出：
  1. 因果忠实于冻结分类器的 12 导联贡献得分矩阵；
  2. 用于 FAISS 信号搜信号（ECG-to-ECG）检索的 128 维解剖感知向量。
- **500Hz 软门控定量探针 + 规则闭环校验**：以采样率无关的物理秒数区间切片同记录 500Hz 高清信号测量心率 / QRS / ST / T 波指标，按波形质量软门控约束生成，防止测量噪声反向误导报告。

## 目录结构

```text
TraceECG/
├── README.md          # 项目简介与目录导航
├── PLAN.md            # 完整技术架构、接口契约、实验矩阵（4表5图）与分阶段执行路线图
├── .gitignore         # 密钥、数据、权重与编译产物忽略规则
├── configs/           # 5 超类临床指南卡片 JSON、Prompt 模板与实验配置
├── src/               # 核心模块：冻结底座适配器、TraceNet、500Hz 软门控探针、FAISS RAG、受限生成与评测
├── scripts/           # 数据索引构建、底座训练、TraceNet 训练、全量评测与绘图脚本
├── checkpoints/       # 冻结分类器权重与 TraceNet 权重（不入库）
├── results/           # 生成报告 JSON、LaTeX/CSV 表格与高清论文图表
└── paper/             # IEEEtran 论文源码与图表资源
```

> 详细方法设计、张量契约与全部实验安排见 [`PLAN.md`](PLAN.md)。
