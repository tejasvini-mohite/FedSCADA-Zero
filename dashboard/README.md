# Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks
## Cybersecurity Operations & Research Dashboard

An interactive cybersecurity dashboard evaluating **Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks** using the IEEE Edge-IIoTset benchmark dataset.

The system evaluates three distinct Autoencoder topologies under an unsupervised anomaly detection protocol:
1. **Centralized Baseline Autoencoder** (central data pooling)
2. **IID Federated FedAvg** (uniform multi-client partitions, 30 rounds)
3. **Non-IID FedAvg Recovery** (heterogeneous partitions, 30 rounds)

---

## 1. Quick Launch Instructions

### Option A: One-Click Edge Launcher (Recommended)
Double-click:
- **`RUN_DASHBOARD_IN_EDGE.bat`** (located on Desktop or project folder)
- Or double-click **`Open_Project_in_Edge.url`** to open directly in Microsoft Edge.

### Option B: Terminal Command
```bash
# From the project root folder:
python -m streamlit run dashboard/app.py
```

The application runs locally at:
**`http://localhost:8501`**

---

## 2. Seven Dedicated Analytical Pages

The dashboard features sidebar navigation across seven pages:

1. **📊 1. Project Overview**
   - Research context, SCADA vulnerabilities, and label-free anomaly detection.
   - Edge-IIoTset benchmark figures (1,130,950 train, 242,346 validation, 845,905 test records).
   - Clear distinction between IIoT benchmark evaluation and physical plant deployments.
   - Hub-and-Spoke Federated Averaging (FedAvg) workflow across 5 simulated client partitions.

2. **⚖️ 2. Model Performance**
   - Side-by-side comparison of Centralized Baseline (73.27% Acc, 99.38% Prec, 62.93% Recall) vs. IID FedAvg (72.17% Acc, 99.36% Prec, 61.39% Recall) vs. Non-IID FedAvg Recovery (71.85% Acc, 99.34% Prec, 60.91% Recall).
   - Interactive grouped metric bar chart (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).
   - Multi-metric radar comparison chart.
   - Annotated confusion matrices across 845,905 held-out test flows.
   - One-click CSV export of the benchmark evaluation matrix.

3. **🎯 3. Attack Analysis**
   - Granular breakdown of **all 14 attack classes** from the Edge-IIoTset dataset.
   - High-detection volumetric attacks (DDoS TCP, UDP, ICMP, Port Scanning: >97% recall).
   - Technical analysis of difficult-to-detect stealth vectors (MITM/ARP spoofing, OS Fingerprinting, Slow HTTP DDoS, Backdoors: <60% recall).
   - Dynamic difficulty filter and category-wise comparison chart with CSV export.

4. **🌪️ 4. Robustness Evaluation**
   - Gaussian noise stress testing (**0% Clean, 1% Noise, 5% Noise, 10% Noise**).
   - Precision, Recall, FPR, FNR, and AUROC across noise levels.
   - Critical scientific explanation of the **Recall vs. False Positive Rate (FPR)** trade-off: explains why noise-induced reconstruction drift inflates apparent recall while causing false alarms to surge from 0.98% up to 18.12% (operator fatigue).
   - Downloadable robustness benchmark matrix.

5. **🔍 5. Explainable AI (SHAP)**
   - Shapley Additive exPlanations (SHAP) computed on Autoencoder reconstruction loss $\mathcal{L}(x, \hat{x})$.
   - Top anomaly drivers: `tcp.flags` (18.5%), `tcp.len` (15.2%), `tcp.connection.syn` (14.1%), `tcp.dstport` (11.4%).
   - Contrast between normal flat attribution vs. attack-specific localized spikes.
   - Downloadable SHAP attribution dataset.

6. **📡 6. Communication Efficiency**
   - Profiling of the 3,964-parameter Autoencoder architecture ($44 \to 32 \to 16 \to 32 \to 44$).
   - Weight payload per client: 15.48 KB (15,856 bytes float32).
   - 30-round total theoretical transfer: 4.54 MB across 5 clients (upload + broadcast).
   - Comparison with estimated centralized raw telemetry transfer (~189.8 MB).
   - Methodological distinction between theoretical model payload and real-world network traffic (TLS 1.3, TCP headers, gRPC framing).

7. **⚡ 7. Live Attack Detection**
   - Split-screen interface: Ingestion on the left, Real-Time Analytics on the right.
   - Model selector (Centralized, IID FedAvg, Non-IID FedAvg Recovery) with calibrated threshold display.
   - Strict 44-feature CSV validation: rejects malformed, reordered, non-numeric, or incomplete files.
   - One-click loading of verified demonstration datasets:
     * `dashboard/demo_data/benign_validation_demo.csv` (Normal operational flows, produces low MSE $\le \tau$).
     * `dashboard/demo_data/heldout_attack_demo.csv` (Zero-day attack flows, produces high MSE $> \tau$).
   - Interactive reconstruction error gauge and error distribution histogram.
   - Record-level prediction table and full CSV download button.

---

## 3. Input CSV Data Schema & Validation Rules

To prevent model degradation and silent failures, the Live Detection interface strictly enforces the following schema:
- **Columns (44):** `arp.opcode, arp.hw.size, icmp.checksum, icmp.seq_le, icmp.transmit_timestamp, icmp.unused, http.content_length, http.response, http.tls_port, tcp.ack, tcp.ack_raw, tcp.checksum, tcp.connection.fin, tcp.connection.rst, tcp.connection.syn, tcp.connection.synack, tcp.dstport, tcp.flags, tcp.flags.ack, tcp.len, tcp.seq, tcp.srcport, udp.port, udp.stream, udp.time_delta, dns.qry.name, dns.qry.name.len, dns.qry.qu, dns.qry.type, dns.retransmission, dns.retransmit_request, dns.retransmit_request_in, mqtt.conflag.cleansess, mqtt.conflags, mqtt.hdrflags, mqtt.len, mqtt.msg_decoded_as, mqtt.msgtype, mqtt.proto_len, mqtt.topic_len, mqtt.ver, mbtcp.len, mbtcp.trans_id, mbtcp.unit_id`
- **Format:** Already-preprocessed, normalized numerical floats.
- **Labels:** Must contain NO label columns (`Attack_label`, `Attack_type`, or row indices).
- **Integrity:** Finite values only (no `NaN` or `Inf`).

---

## 4. Models & Calibrated Threshold Configurations

All models use a symmetric 4-layer Deep Autoencoder topology ($44 \to 32 \to 16 \to 32 \to 44$) with 3,964 trainable parameters:

| Architecture | Model Path | Decision Threshold ($\tau$) | Calibration Basis |
|---|---|---|---|
| **Centralized Baseline** | `models/centralized_autoencoder_44.keras` | `0.000006017536634317366` | Benign Validation 99th Percentile |
| **IID FedAvg (Round 30)** | `models/federated_44/iid_fedavg_checkpoints/round_030_global.keras` | `0.00020487741858232766` | Benign Validation 99th Percentile |
| **Non-IID FedAvg Recovery** | `models/federated_44/noniid_fedavg/noniid_fedavg_final.keras` | `0.00021329778246581554` | Heterogeneous Partitions (FPR ~0.93%) |
