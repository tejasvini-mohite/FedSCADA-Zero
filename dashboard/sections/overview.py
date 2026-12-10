"""
Section 1: Project Overview
Presents the research background, benchmark dataset specifications,
three evaluated Autoencoder models, federated client partitioning, and detection methodology.
"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from dashboard.config.app_config import load_final_experiment_summary
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.sections.privacy_security import render_privacy_security_section

def render_overview_section():
    """Renders the comprehensive Project Overview section with researcher-grade AI visuals."""
    render_section_header(
        "Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks",
        "Empirical evaluation of privacy-preserving deep Autoencoders across distributed industrial IIoT benchmarks"
    )
    render_ai_banner(
        "scada_hero_banner_1794847552541.jpg",
        "FedSCADA-Zero: Distributed Industrial Intrusion Detection",
        "RESEARCH ARCHITECTURE",
        "Trains <b style='color:#00f5d4;'>5 Federated Edge Clients</b> exclusively on <b style='color:#3a86ff;'>benign SCADA/IIoT traffic</b> "
        "using a <b style='color:#f72585;'>44-feature Deep Autoencoder</b>—exchanging only <b>3,964 weight parameters</b> per round with zero raw telemetry pooling.",
        accent="#00f5d4",
    )

    # High-Contrast Key Metrics Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Benchmark Records", "2,219,201", "Edge-IIoTset Research Dataset", color="cyan")
    with c2:
        render_kpi("Input Features", "44 Numeric", "Standardized Flow Attributes", color="blue")
    with c3:
        render_kpi("Federated Clients", "5 Partitions", "Simulated Distributed Substations", color="pink")
    with c4:
        render_kpi("Evaluated Models", "3 Frameworks", "Centralized, IID & Non-IID FedAvg", color="green")

    st.markdown("<br>", unsafe_allow_html=True)

    # Research Context & Problem Statement
    st.markdown(
        """
        <div class="cyber-card">
            <h3 style="color: #00f5d4; margin-top: 0; font-size: 1.25rem;">Research Context & Industrial Problem Statement</h3>
            <p style="color: #e2e8f0; line-height: 1.7; font-size: 0.92rem; margin-bottom: 12px;">
                Supervisory Control and Data Acquisition (SCADA) networks and Industrial Internet of Things (IIoT) infrastructures 
                operate critical physical processes including electrical substations, water treatment facilities, and manufacturing plants. 
                Increasing digital interconnectivity exposes these systems to <b>zero-day attacks</b>—previously unseen exploits that produce no 
                matching signatures in conventional rule-based security systems.
            </p>
            <p style="color: #e2e8f0; line-height: 1.7; font-size: 0.92rem; margin-bottom: 0;">
                Traditional centralized machine learning requires pooling sensitive raw industrial telemetry onto an external server, 
                raising significant data sovereignty, regulatory compliance, and single-point-of-failure concerns. 
                This research evaluates <b>Federated Learning (FedAvg)</b> combined with deep <b>Autoencoder reconstruction error</b> to detect 
                anomalous zero-day flows while ensuring raw operational data remains localized at edge client nodes.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Dataset & Experimental Methodology
    col_data, col_method = st.columns(2, gap="medium")

    with col_data:
        st.markdown(
            """
            <div class="cyber-card" style="height: 100%;">
                <h4 style="color: #3a86ff; margin-top: 0;">Benchmark Dataset & Features</h4>
                <p style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6;">
                    Experiments are conducted on the realistic <b>IEEE Edge-IIoTset</b> cybersecurity dataset, reflecting multi-protocol industrial traffic:
                </p>
                <ul style="color: #e2e8f0; font-size: 0.85rem; padding-left: 20px; line-height: 1.7;">
                    <li><b>Training Split (Benign Baseline):</b> 1,130,950 normal traffic records</li>
                    <li><b>Validation Split (Threshold Calibration):</b> 242,346 benign records</li>
                    <li><b>Held-Out Test Split:</b> 845,905 records (242,347 benign + 603,558 attacks across 14 categories)</li>
                    <li><b>44 Preprocessed Numerical Features:</b> Flow duration, packet lengths, TCP state flags, Modbus TCP header fields, MQTT indicators, and DNS attributes (identifiers stripped).</li>
                </ul>
                <div style="margin-top: 10px; padding: 8px 12px; background: rgba(58, 134, 255, 0.12); border-left: 3px solid #3a86ff; border-radius: 4px; font-size: 0.80rem; color: #93c5fd;">
                    <b>Benchmark Note:</b> Edge-IIoTset serves as an empirical IIoT research benchmark to evaluate federated intrusion detection algorithms prior to physical plant deployment.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_method:
        st.markdown(
            r"""
            <div class="cyber-card" style="height: 100%;">
                <h4 style="color: #f72585; margin-top: 0;">Unsupervised Zero-Day Detection Principle</h4>
                <p style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6;">
                    The detection engine employs an unsupervised Autoencoder (44 &rarr; 32 &rarr; 16 &rarr; 32 &rarr; 44):
                </p>
                <ol style="color: #e2e8f0; font-size: 0.85rem; padding-left: 20px; line-height: 1.7;">
                    <li><b>Benign Manifold Learning:</b> The model trains strictly on normal operational telemetry to compress and reconstruct nominal flow patterns.</li>
                    <li><b>Latent Bottleneck:</b> A 16-neuron latent representation forces the network to retain essential regularities while discarding noise.</li>
                    <li><b>Reconstruction Error:</b> When an attack flow <i>x</i> arrives, the network fails to reconstruct it accurately, resulting in high Mean Squared Error (MSE).</li>
                    <li><b>Threshold Decision:</b> If MSE(<i>x</i>, <i>x̂</i>) &gt; <i>τ</i>, the flow is flagged as anomalous / zero-day.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Federated Architecture & Topology Breakdown
    col_topo_text, col_topo_img = st.columns([1.15, 1], gap="medium")

    with col_topo_text:
        st.markdown(
            r"""
            <div class="cyber-card" style="height: 100%;">
                <h4 style="color: #00f5d4; margin-top: 0; font-size: 1.12rem;">Federated Multi-Client Aggregation Workflow (5 Edge Clients)</h4>
                <p style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.6; margin-bottom: 14px;">
                    Five simulated federated edge clients train local Autoencoder instances on partitioned telemetry without central data sharing:
                </p>
                <div style="display: flex; flex-direction: column; gap: 10px;">
                    <div style="background: rgba(7, 18, 43, 0.7); padding: 10px 14px; border-radius: 8px; border-left: 3px solid #00f5d4; font-size: 0.83rem;">
                        <b style="color: #ffffff;">1. Local Edge Training</b><br>
                        <span style="color: #94a3b8;">Each of the 5 clients executes local training epochs using its local benign partition. Raw telemetry never leaves the client boundary.</span>
                    </div>
                    <div style="background: rgba(7, 18, 43, 0.7); padding: 10px 14px; border-radius: 8px; border-left: 3px solid #3a86ff; font-size: 0.83rem;">
                        <b style="color: #ffffff;">2. Weight Tensor Upload</b><br>
                        <span style="color: #94a3b8;">Clients transmit only the 3,964 weight tensors (15.48 KB) to the coordinator. Zero raw packet data transmitted.</span>
                    </div>
                    <div style="background: rgba(7, 18, 43, 0.7); padding: 10px 14px; border-radius: 8px; border-left: 3px solid #f72585; font-size: 0.83rem;">
                        <b style="color: #ffffff;">3. FedAvg Aggregation</b><br>
                        <span style="color: #94a3b8;">The coordinator computes the global model: $W_{\text{global}} = \sum_{k=1}^K \frac{n_k}{N} W_k$.</span>
                    </div>
                    <div style="background: rgba(7, 18, 43, 0.7); padding: 10px 14px; border-radius: 8px; border-left: 3px solid #ffbe0b; font-size: 0.83rem;">
                        <b style="color: #ffffff;">4. Global Distribution</b><br>
                        <span style="color: #94a3b8;">The updated global model weights are broadcast back to edge clients across 30 rounds for inference.</span>
                    </div>
                    <div style="background: rgba(0, 245, 212, 0.08); padding: 8px 12px; border-radius: 6px; border-left: 3px solid #00f5d4; font-size: 0.78rem; line-height: 1.4; color: #a7f3d0; margin-top: 4px;">
                        <b>Federated Privacy Scope:</b> Raw client training data remains local within the simulated federated learning environment. Model updates are exchanged for aggregation. Differential privacy and secure aggregation are not implemented; therefore, privacy leakage through model updates is not evaluated.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_topo_img:
        topo_img_path = Path(__file__).resolve().parent.parent / "assets" / "federated_topology_1794847587889.jpg"
        if not topo_img_path.exists():
            topo_img_path = Path(__file__).resolve().parent.parent / "assets" / "images" / "federated_topology.jpg"
        if topo_img_path.exists():
            st.markdown(
                """
                <div class="cyber-card" style="height: 100%; display: flex; flex-direction: column; justify-content: space-between;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                        <h4 style="color: #3a86ff; margin: 0; font-size: 1.10rem;">Federated Topology Visual Architecture</h4>
                        <span class="cyber-badge badge-cyan">AI-Rendered Architecture</span>
                    </div>
                """,
                unsafe_allow_html=True
            )
            st.image(str(topo_img_path), use_container_width=True)
            st.markdown(
                """
                    <div style="font-size: 0.78rem; color: #94a3b8; text-align: center; margin-top: 6px; line-height: 1.4;">
                        <b>Decentralized Federated Topology:</b> 5 Industrial SCADA/IIoT Edge Nodes synchronizing local Autoencoder weight tensors with central aggregation server.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("Federated Topology architecture active.")

    render_privacy_security_section()

    # ── Centralized Experiment Summary Manifest ──
    exp_summary = load_final_experiment_summary()
    if exp_summary:
        st.markdown("<br>", unsafe_allow_html=True)
        render_section_header(
            "Centralized Experiment Summary & Reproducibility Manifest",
            "Single-source-of-truth configuration and experimental parameters across all modules",
        )
        ds = exp_summary.get("dataset", {})
        fc = exp_summary.get("federated_configuration", {})
        ma = exp_summary.get("model_architecture", {})
        tc = exp_summary.get("threshold_calibration", {})
        manifest_rows = [
            {"Parameter": "Dataset & Version", "Value": f"{ds.get('name')} ({ds.get('version')})"},
            {"Parameter": "Total / Train / Val / Test Samples", "Value": f"{ds.get('total_samples', 0):,} / {ds.get('train_samples_benign_only', 0):,} / {ds.get('validation_samples_benign_only', 0):,} / {ds.get('test_partition', {}).get('total_test_samples', 0):,}"},
            {"Parameter": "Feature Count & Architecture", "Value": f"{ds.get('feature_count')} features | {ma.get('layer_dimensions')} ({ma.get('trainable_parameters'):,} params)"},
            {"Parameter": "Federated Setup", "Value": f"{fc.get('client_count')} clients | {fc.get('communication_rounds')} rounds | Seed={exp_summary.get('random_seed')}"},
            {"Parameter": "Algorithms Evaluated", "Value": ", ".join(fc.get("algorithms", []))},
            {"Parameter": "Threshold Calibration", "Value": f"{tc.get('percentile')}th percentile on {tc.get('validation_samples', 0):,} benign validation flows (test_data_accessed={tc.get('test_data_accessed')})"},
            {"Parameter": "Zero-Day Families Evaluated", "Value": ", ".join(exp_summary.get("zeroday_families_evaluated", []))},
        ]
        st.dataframe(pd.DataFrame(manifest_rows), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Centralized Experiment Summary (JSON)",
            data=json.dumps(exp_summary, indent=2).encode("utf-8"),
            file_name="final_experiment_summary.json",
            mime="application/json",
        )
