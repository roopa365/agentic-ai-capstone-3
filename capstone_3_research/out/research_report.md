# ECE Literature Benchmark Synthesis

- **Screening Thresholds**: `latency_ms <= 50.0` and `f1_score >= 0.85`
- **Valid Studies Evaluated**: 13
- **Quarantined Corrupt Entries**: 2 — ECE-2025-114 (NaN_or_non_numeric), ECE-2025-115 (NaN_or_non_numeric)
- **Qualified Pareto-Optimal Studies**: ECE-2025-104, ECE-2025-111, ECE-2025-101, ECE-2025-103, ECE-2025-107
- **Production-Ready Studies (9)**: ECE-2025-101, ECE-2025-103, ECE-2025-104, ECE-2025-105, ECE-2025-106, ECE-2025-107, ECE-2025-110, ECE-2025-111, ECE-2025-112
  - `ECE-2025-101`: Edge Quantized LoRa Anomaly Detector (latency=14.2 ms, F1=0.94)
  - `ECE-2025-103`: Closed-Loop Self-Healing Silicon Verifier (latency=22.8 ms, F1=0.96)
  - `ECE-2025-104`: Sub-5ms Int4 Keyword Spotting on Cortex-M55 (latency=4.8 ms, F1=0.86)
  - `ECE-2025-105`: Pruned MobileNetV3 for Wafer Defect Inspection (latency=38.0 ms, F1=0.88)
  - `ECE-2025-106`: Mixed-Precision CNN for ECG Arrhythmia Detection on ESP32-S3 (latency=18.5 ms, F1=0.91)
  - `ECE-2025-107`: Knowledge-Distilled Vision Transformer for PCB Solder Audit (latency=46.5 ms, F1=0.97)
  - `ECE-2025-110`: Structured Sparse GRU for BMS Thermal Runaway Forecasting (latency=29.5 ms, F1=0.91)
  - `ECE-2025-111`: Zero-Skip Spiking Neural Network for Acoustic Bearing Faults (latency=7.9 ms, F1=0.9)
  - `ECE-2025-112`: Dynamic Early-Exit TinyBERT for RF Spectrum Sensing (latency=49.8 ms, F1=0.85)

- **BibTeX Export**: `out/qualified_papers.bib`
