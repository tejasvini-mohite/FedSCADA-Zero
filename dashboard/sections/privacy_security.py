"""
Privacy Verification, Limitations, and Optional Differential Privacy Section.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.config.theme import render_section_header

DP_RESULTS_PATH = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "privacy_verification"
    / "dp_experiment_results.json"
)


def _load_dp_results() -> dict | None:
    if not DP_RESULTS_PATH.exists():
        return None
    with open(DP_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_privacy_security_section() -> None:
    """Renders Federated Privacy Verification, Limitations, and Optional DP Accounting."""
    st.markdown("<br>", unsafe_allow_html=True)
    render_section_header(
        "Privacy Verification & Differential Privacy",
        "Verified data-flow boundaries, honest privacy limitations, and optional DP-FedAvg accounting",
    )

    c_local, c_tx = st.columns(2, gap="medium")
    with c_local:
        st.markdown(
            """
            <div class="cyber-card" style="border-left: 4px solid #00f5d4; height: 100%;">
                <h4 style="color: #00f5d4; margin-top: 0;">What Stays on the Client (Local Only)</h4>
                <ul style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.65; margin-bottom: 0;">
                    <li><b>Raw SCADA/ICS Traffic:</b> Edge-IIoTset packet/flow records remain inside each client's local partition (<code>X_client</code>).</li>
                    <li><b>Local Labels &amp; Identifiers:</b> No attack labels, IP addresses, or individual flow timestamps are sent to the coordinator.</li>
                    <li><b>Local Feature Processing:</b> Min-max / standard scaling uses training-fitted parameters; raw client arrays are never serialized in checkpoints or experiment logs.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_tx:
        st.markdown(
            """
            <div class="cyber-card" style="border-left: 4px solid #3a86ff; height: 100%;">
                <h4 style="color: #3a86ff; margin-top: 0;">What Is Transmitted to the Server</h4>
                <ul style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.65; margin-bottom: 0;">
                    <li><b>Model Parameter Tensors:</b> <code>state_dict</code> containing 8 <code>float32</code> tensors (3,964 total parameters, ~19.1 KB serialized per round).</li>
                    <li><b>Aggregation Weight:</b> Integer local sample count <code>n_k</code> for sample-count-weighted FedAvg/FedProx.</li>
                    <li><b>Scalar Training Loss:</b> Single float <code>avg_loss</code> per round for convergence monitoring.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### Privacy & Security Protection Status")
    status_rows = [
        {
            "Mechanism": "Local Inference Processing (In-Memory Only)",
            "Status": "Implemented",
            "Notes": "Uploaded CSV telemetry is processed strictly locally in memory, never transmitted externally, and never saved permanently.",
        },
        {
            "Mechanism": "Local Raw Data Isolation (On-Device Training)",
            "Status": "Implemented",
            "Notes": "Verified across FedAvg, FedProx, and communication profiler; raw records never leave clients.",
        },
        {
            "Mechanism": "Parameter-Only Exchange (state_dict + n_k + scalar loss)",
            "Status": "Implemented",
            "Notes": "Runtime payload audit rejects raw feature matrices, labels, or client identifiers.",
        },
        {
            "Mechanism": "Differential Privacy in Baseline FedAvg / FedProx Models",
            "Status": "Not Implemented",
            "Notes": "Production/benchmark models are trained without clipping or Gaussian noise to preserve baseline accuracy.",
        },
        {
            "Mechanism": "Secure Aggregation (Cryptographic Masking / MPC)",
            "Status": "Not Implemented (Future Work)",
            "Notes": "Coordinator sees individual client state_dicts before averaging; cryptographic masking is future work.",
        },
        {
            "Mechanism": "Optional Client-Level DP-FedAvg + Exact RDP Accountant",
            "Status": "Implemented (Optional Experiment)",
            "Notes": "Isolated in training/differential_privacy.py with L2 clipping, Gaussian noise, and Mironov (2017) RDP accounting.",
        },
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.warning(
        "**Important Privacy Limitations:** Federated learning keeps raw SCADA traffic local, which prevents "
        "direct raw-data exposure, **but does not guarantee complete privacy**. Shared model weights/updates "
        "can still leak statistical properties of local training data under **Membership Inference Attacks** "
        "or **Model Inversion / Gradient Leakage** attacks, especially when the coordinator inspects "
        "unmasked per-client updates. **Differential Privacy** bounds per-client influence mathematically via "
        "(ε, δ)-DP, and **Secure Aggregation** prevents the server from inspecting individual updates."
    )

    dp_payload = _load_dp_results()
    if dp_payload and dp_payload.get("runs"):
        st.markdown("#### Optional Client-Level DP-FedAvg & RDP Accountant Results")
        st.caption(
            "Evaluated in isolation (`training/differential_privacy.py`, 5 clients, 10 rounds, "
            "q=1.0 full participation, uniform client weights 1/K, Mironov 2017 RDP -> (ε, δ)-DP with δ=1e-5)."
        )
        dp_rows = []
        for run in dp_payload["runs"]:
            cfg = run["config"]
            acc = run["privacy_accounting"]
            eps_val = acc.get("epsilon")
            eps_str = "∞ (Non-Private)" if eps_val is None else f"{eps_val:.4f}"
            um = run.get("utility_metrics") or {}
            dp_rows.append({
                "Experiment": run["label"],
                "Clients (K)": cfg["num_clients"],
                "Rounds (T)": cfg["rounds"],
                "Clip Norm (C)": cfg["clip_norm"],
                "Noise Multiplier (σ)": cfg["noise_multiplier"],
                "Privacy Budget (ε @ δ=1e-5)": eps_str,
                "Final Val MSE": f"{run['final_val_mse']:.6e}",
                "Accuracy": f"{um['accuracy']*100:.2f}%" if "accuracy" in um else "N/A",
                "F1-Score": f"{um['f1_score']*100:.2f}%" if "f1_score" in um else "N/A",
                "ROC-AUC": f"{um['roc_auc']:.4f}" if "roc_auc" in um else "N/A",
                "FPR": f"{um['fpr']*100:.2f}%" if "fpr" in um else "N/A",
                "Payload Audit": "PASS" if run["all_payload_audits_passed"] else "FAIL",
            })
        st.dataframe(pd.DataFrame(dp_rows), use_container_width=True, hide_index=True)
