# Edge AI & TinyML Deployment Benchmark Guidelines
- Hard real-time edge inference ceiling: latency_ms <= 50.0 ms per frame or window.
- Production diagnostic reliability floor: f1_score >= 0.85 on held-out validation splits.
- Recommended microcontroller SRAM budget for TinyML deployment: sram_kb <= 320 KB and active power_mw <= 120.0 mW.
- Any study reporting null, NaN, infinite, or non-numeric latency_ms or f1_score metrics must be quarantined prior to screening.
- Among qualifying studies, compute the Pareto frontier minimizing latency_ms while maximizing f1_score to identify non-dominated deployment candidates.
- Final reports in out/research_report.md must cite exact paper_id identifiers and summarize quarantined records.
