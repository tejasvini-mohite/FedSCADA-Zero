# Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-brightgreen.svg)](https://plotly.com/)
[![Edge-IIoTset](https://img.shields.io/badge/Dataset-Edge--IIoTset-orange.svg)](https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications)

A presentation-ready cybersecurity operations dashboard evaluating privacy-preserving intrusion detection across industrial Supervisory Control and Data Acquisition (SCADA) and Industrial IoT (IIoT) infrastructures.

---

## 1. Quick Launch Instructions

### Option A: One-Click Desktop & Edge Launcher (Easiest)
Simply double-click:
- **`RUN_DASHBOARD_IN_EDGE.bat`** (located on your Desktop or in the project folder)
- Or double-click **`Open_Project_in_Edge.url`** to open directly in Microsoft Edge.

The launcher automatically checks Python, verifies/starts the Streamlit server, and opens Microsoft Edge at `http://localhost:8501`. It stays open and never immediately closes.

### Option B: Terminal Command
```bash
# Navigate to the project root directory
cd "Federated Learning Project"

# Launch the Streamlit application (Recommended)
python -m streamlit run dashboard/app.py
```

The application will launch on your default local address:
**`http://localhost:8501`**

---

## 2. Environment Setup & Installation

Install the required core dependencies using `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Core Technology Stack:
- **Python**: 3.10+
- **Streamlit**: Interactive dashboard interface
- **Plotly**: Dark navy & neon themed dynamic charts
- **Pandas & NumPy**: High-performance telemetry array handling
- **H5Py**: Direct model weights loading from `.keras` archives
- **Scikit-Learn**: Metrics computation and preprocessing validation

---

## 3. Seven Functional Dashboard Sections

| # | Section | Key Visualizations & Capabilities |
|---|---|---|
| **1** | **📊 Project Overview** | Architecture overview, Edge-IIoTset benchmark figures (2.22M records), hub-and-spoke federated workflow across 5 clients, and clear distinction between IIoT benchmark testing and physical SCADA deployment. |
| **2** | **⚖️ Model Performance** | Side-by-side evaluation of **Centralized Autoencoder**, **IID Federated FedAvg**, and **Non-IID FedAvg Recovery**. Interactive bar charts, multi-metric radar comparison, 3 annotated confusion matrices (845,905 test samples), and downloadable benchmark CSV. |
| **3** | **🎯 Attack Analysis** | Granular detection breakdown across **all 14 attack classes** in Edge-IIoTset (DDoS floods, Port Scanning, Password cracking, Ransomware, SQLi, Backdoors, Fingerprinting, MITM). Explains why stealthy Layer-2/3 vectors are difficult to detect. |
| **4** | **🌪️ Robustness Evaluation** | Gaussian noise stress-testing (**0% Clean, 1%, 5%, 10%**). Demonstrates the trade-off between Recall and False Positive Rate (FPR), explaining why apparent recall spikes under noise can induce alert fatigue. |
| **5** | **🔍 Explainable AI (SHAP)** | Shapley value attribution on reconstruction error $\mathcal{L}(x, \hat{x})$. Contrasts benign flat attribution vs. attack-specific flag/port anomalies (`tcp.flags`, `tcp.connection.syn`, `tcp.dstport`, `mbtcp.len`). Downloadable attribution table. |
| **6** | **📡 Communication Efficiency** | Exact profiling of 3,964-parameter model payloads across 30 rounds and 5 clients (4.54 MB theoretical transfer), compared with theoretical centralized raw data transmission (~189.8 MB). Explains theoretical model payload vs. measured real-world network traffic. |
| **7** | **⚡ Live Attack Detection** | Split-screen real-time anomaly detection interface. Validates uploaded 44-feature SCADA telemetry, computes MSE loss against calibrated threshold $\tau$, renders classification donut and distribution histogram, and provides downloadable prediction CSVs. |

---

## 4. Models & Calibrated Threshold Configurations

All models use a symmetric 4-layer Deep Autoencoder topology ($44 \to 32 \to 16 \to 32 \to 44$) with 3,964 trainable parameters:

| Architecture | Model Path | Decision Threshold ($\tau$) | Calibration Basis |
|---|---|---|---|
| **Centralized Baseline** | `models/centralized_autoencoder_44.keras` | `0.000006017536634317366` | Benign Validation 99th Percentile |
| **IID FedAvg (Round 30)** | `models/federated_44/iid_fedavg_checkpoints/round_030_global.keras` | `0.00020487741858232766` | Benign Validation 99th Percentile |
| **Non-IID FedAvg Recovery** | `models/federated_44/noniid_fedavg/noniid_fedavg_final.keras` | `0.00021329778246581554` | Heterogeneous Partitions (FPR ~0.93%) |

---

## 5. Live Detection CSV Format Instructions

The live anomaly detection interface strictly enforces input data integrity to prevent silent feature reordering or unverified preprocessing:

### Format Rules:
1. **Column Count:** Exactly **44 columns**.
2. **Column Names:** Must match the exact canonical order defined in the 44-feature specification:
   ```
   arp.opcode, arp.hw.size, icmp.checksum, icmp.seq_le, icmp.transmit_timestamp, icmp.unused,
   http.content_length, http.response, http.tls_port, tcp.ack, tcp.ack_raw, tcp.checksum,
   tcp.connection.fin, tcp.connection.rst, tcp.connection.syn, tcp.connection.synack,
   tcp.dstport, tcp.flags, tcp.flags.ack, tcp.len, tcp.seq, tcp.srcport, udp.port,
   udp.stream, udp.time_delta, dns.qry.name, dns.qry.name.len, dns.qry.qu, dns.qry.type,
   dns.retransmission, dns.retransmit_request, dns.retransmit_request_in, mqtt.conflag.cleansess,
   mqtt.conflags, mqtt.hdrflags, mqtt.len, mqtt.msg_decoded_as, mqtt.msgtype, mqtt.proto_len,
   mqtt.topic_len, mqtt.ver, mbtcp.len, mbtcp.trans_id, mbtcp.unit_id
   ```
3. **Data Type:** Numerical floats only (`float32` / `float64`).
4. **No Labels:** Must NOT contain `Attack_label`, `Attack_type`, or indexing identifiers.
5. **No Missing Values:** Cells must contain finite numbers (no `NaN` or `Inf`).

### Quick Demonstration Files:
The application includes verified demonstration files for one-click testing in the UI:
- **`dashboard/demo_data/benign_validation_demo.csv`**: 500 verified normal operational flows (produces low MSE $\le \tau$).
- **`dashboard/demo_data/heldout_attack_demo.csv`**: 500 zero-day attack flows (produces high MSE $> \tau$).
