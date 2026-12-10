# Final Validation Report — FedSCADA-Zero

1. **Project Name:** FedSCADA-Zero  
2. **Project Title:** Privacy-Preserving Zero-Day Attack Detection in SCADA / ICS Networks  

---

## 3. Implemented Features
- **Benign-Only Symmetric Autoencoder Architecture:** `[44, 32, 16, 32, 44]` (`3,964` trainable `float32` parameters) trained exclusively on benign SCADA/ICS network flows.
- **Four Trained & Integrated Models:**
  - `Centralized Autoencoder` (`models/centralized_autoencoder_44.keras`)
  - `IID Federated FedAvg` (`models/federated_44/iid_fedavg_checkpoints/round_030_global.keras`)
  - `Non-IID FedAvg Recovery` (`models/federated_44/noniid_fedavg/noniid_fedavg_final.keras`)
  - `Non-IID FedProx (μ=0.001)` (`results/fedprox_experiments/noniid_fedprox_0.001/noniid_fedprox_0.001.keras`)
- **Standardized Benign-Validation Threshold Calibration:** Unified `float64` 99th-percentile MSE calibration on `242,346` strictly benign validation records (`val_labels == 0`) with anti-leakage checks (`results/threshold_calibration/calibrated_thresholds.json`).
- **Controlled Held-Out Zero-Day Experiment:** Dynamic evaluation across 3 held-out attack families (`TCP SYN / RST Floods & Scans`, `SCADA / IIoT (Modbus & MQTT)`, `UDP / Generic Volumetric Floods`) with zero train/val/test overlap (`results/zeroday_experiment/zeroday_results.json`).
- **Dynamic Attack Category Analysis:** Live per-category recall, FNR, and MSE evaluation replacing static benchmark values.
- **Dynamic Gaussian Noise Robustness Evaluation:** Reproducible Gaussian noise injection (`0%`, `1%`, `5%`, `10%`, `seed=42`) using fixed benign-validation thresholds (`results/dynamic_robustness/dynamic_robustness_results.json`).
- **Dynamic KernelSHAP Explainability:** Per-record and global feature attributions using `shap.KernelExplainer` with unified MSE calculation.
- **Measured Communication & Resource Overhead:** Actual `torch.save` serialized payload byte counts (upload vs. download), wall-clock time, aggregation time, CPU time, and `tracemalloc` peak memory (`results/communication_measurements/communication_overhead_results.json`).
- **Privacy Verification & Optional DP-FedAvg:** Runtime payload auditing plus isolated optional Client-Level DP-FedAvg (`L2` clipping + Gaussian noise) with exact Mironov (2017) RDP accounting (`results/privacy_verification/dp_experiment_results.json`).
- **Centralized Experiment Summary & Streamlit Dashboard:** Single-source-of-truth `results/final_experiment_summary.json` and 7-section interactive Streamlit UI (`dashboard/app.py`) including Live Attack Detection.

---

## 4. Features Not Implemented or Remaining Future Work
- **Secure Aggregation (Cryptographic Masking / MPC):** Not implemented (Future Work). The coordinator currently observes individual client `state_dict` updates before aggregation.
- **Differential Privacy in Baseline Models:** Not implemented in the baseline FedAvg / FedProx production checkpoints; implemented only as an isolated optional experiment (`training/differential_privacy.py`).
- **Live Network Packet Capture / Real Multi-Host Deployment:** Client training is simulated sequentially on a single host rather than distributed across physical SCADA RTUs/PLCs over TLS/gRPC.

---

## 5. Dataset and Experimental Methodology
- **Dataset:** Edge-IIoTset (`preprocessing/scaled_numeric_v2`), `44` canonical numerical features.
- **Partitions (`preprocessing_checkpoint.json`):**
  - Training: `1,130,950` benign-only records (`train_labels == 0`).
  - Validation: `242,346` benign-only records (`val_labels == 0`), used exclusively for 99th-percentile threshold calibration.
  - Full Test Set: `845,905` records (`242,347` benign, `603,558` attack).
- **Preprocessing:** Training-fitted `MinMaxScaler` after `log1p` on 35 variable features and binary deviation on 9 constant features (`transformation_metadata.json`).
- **Federated Setup:** `5` clients, `30` communication rounds, `1` local epoch/round, `batch_size=1024`, `lr=0.001`, `seed=42`.
- **Shared Prediction Rule:** `float32` forward pass, `float32` squared error cast to `float64` MSE, flagged anomalous when `MSE > τ`.

---

## 6. Actual Model Performance Results

### A. Full Test Set Benchmarks (`845,905` records — `dashboard/data/benchmark_data.py`)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized Autoencoder | 73.27% | 99.38% | 62.93% | 77.06% | 0.6305 | 0.8916 |
| IID Federated FedAvg | 72.17% | 99.36% | 61.39% | 75.89% | 0.8469 | 0.9450 |
| Non-IID FedAvg Recovery | 71.85% | 99.34% | 60.91% | 75.46% | 0.8412 | 0.9418 |

### B. Standardized Calibrated Thresholds (`242,346` benign validation flows, 99th percentile)
- `Centralized Autoencoder`: `τ = 6.0175433645781438e-06` (`val_FPR = 1.0002%`)
- `IID Federated FedAvg`: `τ = 2.0487719521042883e-04` (`val_FPR = 1.0002%`)
- `Non-IID FedAvg Recovery`: `τ = 2.0487719521042883e-04` (`val_FPR = 1.0002%`)
- `Non-IID FedProx (μ=0.001)`: `τ = 9.5761814340949061e-02` (`val_FPR = 1.0002%`)

### C. FedProx Demo Evaluation (`1,000` flows: `500` benign + `500` attack)
- `IID FedAvg (μ=0)`: Accuracy `83.10%`, Precision `98.82%`, Recall `67.00%`, F1 `0.7986`, ROC-AUC `0.9629`
- `Non-IID FedAvg (μ=0)`: Accuracy `74.00%`, Precision `98.00%`, Recall `49.00%`, F1 `0.6533`, ROC-AUC `0.9137`
- `Non-IID FedProx (μ=0.001)`: Accuracy `73.00%`, Precision `98.73%`, Recall `46.60%`, F1 `0.6332`, ROC-AUC `0.9185`

---

## 7. Zero-Day Detection Results (Held-Out Attack Families)
Evaluated on `500` benign flows vs. held-out attack family flows (`results/zeroday_experiment/zeroday_results.json`):
- **TCP SYN / RST Floods & Scans (`248` flows):**
  - Centralized: Recall `1.0000`, F1 `0.9880`, ROC-AUC `0.9999`
  - IID FedAvg & Non-IID FedAvg: Recall `0.9919`, F1 `0.9899`, ROC-AUC `0.9994`
  - Non-IID FedProx (μ=0.001): Recall `0.1935`, F1 `0.3211`, ROC-AUC `0.8560`
- **SCADA / IIoT (Modbus & MQTT) (`184` flows):**
  - Centralized: Recall `1.0000`, F1 `0.9840`, ROC-AUC `1.0000`
  - IID FedAvg & Non-IID FedAvg: Recall `1.0000`, F1 `0.9919`, ROC-AUC `1.0000`
  - Non-IID FedProx (μ=0.001): Recall `0.6359`, F1 `0.7697`, ROC-AUC `0.9726`
- **UDP / Generic Volumetric Floods (`68` flows):**
  - All 4 models: Recall `1.0000`, ROC-AUC `1.0000` (F1: `0.9577` Centralized, `0.9784` Federated models).

---

## 8. Communication and Robustness Results
- **Measured Serialized Communication Overhead (`30` rounds, `5` clients, `torch.save` payload):**
  - `19,149` B uploaded and `19,085` B downloaded per client per round (`191,170` B/round across 5 clients).
  - `5,735,100` B (`5.469418` MB) total over 30 rounds (`2,872,350` B upload + `2,862,750` B download). Excludes TCP/IP, TLS 1.3, gRPC framing, and retransmissions.
  - Non-IID FedAvg wall-clock: `79.79` s (Peak RAM `11.95` MB); Non-IID FedProx (`μ=0.001`) wall-clock: `53.28` s (Peak RAM `11.94` MB).
- **Dynamic Gaussian Noise Robustness (`0%` Clean vs. `10%` Noise, `seed=42`):**
  - `0% (Clean)`: Centralized Acc `0.994` (FPR `0.012`), IID FedAvg Acc `0.995` (FPR `0.006`), Non-IID FedAvg Acc `0.995` (FPR `0.006`), Non-IID FedProx Acc `0.730` (FPR `0.006`).
  - `10% Noise`: Centralized / IID FedAvg / Non-IID FedAvg drop to Acc `0.500` with FPR `1.000` (clean-calibrated thresholds are exceeded by 10% perturbation); Non-IID FedProx retains FPR `0.020` (Acc `0.549`, F1 `0.2074`) due to its higher threshold (`9.576e-02`).

---

## 9. Privacy Limitations
- **What FL Protects:** Raw SCADA traffic, labels, and identifiers never leave clients; only `3,964`-parameter `state_dict` tensors, `n_k`, and scalar `avg_loss` are exchanged.
- **What FL Alone Does NOT Guarantee:** Unmasked parameter updates can still leak training set membership or feature statistics via **Membership Inference** or **Model Inversion / Gradient Leakage** attacks.
- **Optional DP-FedAvg Tradeoff (`5` clients, `10` rounds, `δ = 1e-5`):** At `σ = 1.0` (`ε = 20.1743`) and `σ = 2.0` (`ε = 8.8371`), client-level noise increases validation MSE (`2.577e+02` and `6.285e+04` vs. `9.810e-02` non-private) due to the small client pool (`K = 5`, sensitivity `C / K = 0.2`).

---

## 10. Automated Test Results
- `python tests/test_dashboard.py`: **18 / 18 unit & integration tests passed** (`test_01`–`test_18`), verifying model loading, unified threshold calibration, benchmark integrity, attack categories, demo CSVs, CSV validation, live inference, Plotly figures, zero data leakage, KernelSHAP, zero-day isolation, FedProx math, Gaussian noise robustness, communication profiling, privacy/DP accounting, and centralized summary integration.
- `python tests/run_app_test.py`: **Passed with 0 exceptions** across all 7 Streamlit pages, forward/backward navigation, and Live Attack Detection.

---

## 11. Known Limitations and Recommendations
1. **Small Client Count (`K = 5`) for Client-Level DP:** Scaling to larger IIoT deployments (`K >= 50–100` edge gateways) reduces DP sensitivity `C / K` proportionally, improving the privacy-utility tradeoff.
2. **Noise Sensitivity of Unsupervised MSE Thresholds:** Clean-calibrated Autoencoder thresholds exhibit `100%` FPR under `10%` Gaussian feature noise; adversarial/denoising Autoencoder training is recommended for noisy industrial links.
3. **Production Transport:** Integrating cryptographic Secure Aggregation (e.g., SecAgg) and TLS-authenticated gRPC clients is recommended before field deployment.
