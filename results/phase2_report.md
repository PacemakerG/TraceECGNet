Phase 2 已实跑，结果和三条典型病例见[验收报告](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/phase2_report.md)及 [Dry-Run 原始产物](/Users/elon2ge/workspace/MeDeA-Thesis/TraceECG/results/dry_run_20_fold9.json)。

- **500 Hz 探针**覆盖 Fold 9 的 2,155 条和 Fold 10 的 2,163 条，覆盖率均为 100%。Fold 10 在协议冻结后只用于证据提取。
- **DeepSeek** 产出 80/80 份合法报告。G7 首轮通过 18/20，两例各修复一次后全部通过。配对评测指标保持一致。七组 Fold 10 预计费用为低峰 **$3.29**、高峰 **$6.58**。
- **本地 Qwen** 在 M5 上平均 **21.10 tok/s**。首答 5/5 可解析为 JSON，4/5 通过严格 schema。一例经过两次重试仍被拒绝。
- **测试** Phase 2 的 19 项及全仓 47 项全部通过。

开发首轮解析器误拒了合法空字段，修正后复用了真实缓存响应。最终实验保留 82 个真实 API 响应，含开发重试共 217 个。