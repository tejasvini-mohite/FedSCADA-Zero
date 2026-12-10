"""
Section 7: Live Attack Detection
Executes real-time zero-day intrusion detection on uploaded 44-feature SCADA telemetry.
Validates input schema, computes reconstruction MSE, evaluates calibrated threshold, and renders analytics.
"""
import html
import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config.app_config import (
    MODEL_CONFIGS,
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44
)
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.data.model_loader import (
    get_model,
    parse_binary_labels_strict,
    predict_anomalies,
    validate_input_csv,
    validate_uploaded_csv_bytes,
)
from dashboard.visualizations.plots import (
    plot_live_error_distribution,
    plot_detection_donut,
    plot_reconstruction_gauge,
    apply_chart_theme,
    COLOR_CYAN,
    COLOR_PINK,
    COLOR_AMBER,
)


def _compute_alert_severity(mse: float, threshold: float) -> str:
    """Determines deterministic alert severity from reconstruction MSE relative to threshold."""
    if mse <= threshold:
        return "Normal"
    ratio = mse / max(threshold, 1e-12)
    if ratio <= 2.0:
        return "Low"
    if ratio <= 10.0:
        return "Medium"
    return "Critical"


def _plot_simulated_stream(stream_df: pd.DataFrame, threshold: float) -> go.Figure:
    """Plots incoming simulated telemetry reconstruction MSE over record index."""
    fig = go.Figure()
    normal_pts = stream_df[stream_df["Prediction"] == "NORMAL (BENIGN)"]
    attack_pts = stream_df[stream_df["Prediction"] == "ANOMALOUS (ATTACK)"]

    fig.add_trace(go.Scatter(
        x=stream_df["Stream_Seq"],
        y=stream_df["Reconstruction_MSE"],
        mode="lines",
        name="MSE Trajectory",
        line=dict(color="rgba(58, 134, 255, 0.55)", width=1.5),
        showlegend=False,
    ))
    if not normal_pts.empty:
        fig.add_trace(go.Scatter(
            x=normal_pts["Stream_Seq"],
            y=normal_pts["Reconstruction_MSE"],
            mode="markers",
            name="Normal (Benign)",
            marker=dict(color=COLOR_CYAN, size=6),
        ))
    if not attack_pts.empty:
        fig.add_trace(go.Scatter(
            x=attack_pts["Stream_Seq"],
            y=attack_pts["Reconstruction_MSE"],
            mode="markers",
            name="Anomalous (Attack)",
            marker=dict(color=COLOR_PINK, size=8, symbol="diamond"),
        ))

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=COLOR_AMBER,
        annotation_text=f"Threshold τ = {threshold:.2e}",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis=dict(title="Simulated Stream Flow Sequence"),
        yaxis=dict(title="Reconstruction Error (MSE)", type="log"),
    )
    return apply_chart_theme(fig, "Simulated Telemetry Stream — Incoming Anomaly Scores", height=340)


def render_live_detection_section():
    """Renders the professional, fully verified Live Attack Detection interface."""
    render_section_header(
        "Live Zero-Day Attack Detection Interface",
        "Upload preprocessed 44-feature SCADA/IIoT telemetry or replay simulated telemetry for Autoencoder anomaly detection"
    )
    render_ai_banner(
        "live_cyber_scanner_1794904372082.jpg",
        "Real-Time In-Memory SCADA Telemetry Scanner",
        "LOCAL INFERENCE ENGINE",
        "Executes <b style='color:#00f5d4;'>sub-millisecond Autoencoder MSE scoring</b> on verified <b style='color:#3a86ff;'>44-feature CSV flows</b> "
        "strictly in-memory with zero external transmission.",
        accent="#00f5d4",
    )

    # Clear Scope & Deployment Limitation Banner
    st.markdown(
        """
        <div class="cyber-alert info" style="margin-bottom: 18px;">
            <b>Scope & Deployment Limitation:</b> This demonstration performs offline telemetry CSV inference and simulated streaming. Physical SCADA deployment and real network packet capture are not implemented.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Split-Screen Layout: Left Column (Model & Ingestion) vs. Right Column (Analytics)
    col_input, col_analytics = st.columns([1, 1.25], gap="large")

    with col_input:
        # ── 1. Model Selection Card ─────────────────────────────────────────
        st.markdown(
            """
            <div class="cyber-card">
                <h4 style="color: #00f5d4; margin-top: 0; font-size: 1.10rem;">1. Select Anomaly Detection Model</h4>
            """,
            unsafe_allow_html=True
        )

        selected_model_name = st.selectbox(
            "Detection Model Architecture:",
            options=list(MODEL_CONFIGS.keys()),
            index=1,  # Default to IID FedAvg
            help="Select the Autoencoder model to execute inference against."
        )

        cfg = MODEL_CONFIGS[selected_model_name]

        st.markdown(
            f"""
            <div style="background: rgba(8, 16, 38, 0.85); padding: 12px 14px; border-radius: 8px; margin: 10px 0; border: 1px solid rgba(0, 245, 212, 0.30);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div style="font-size: 0.82rem; color: #94a3b8;">Active Model: <b style="color: #ffffff;">{cfg['name']}</b></div>
                    <span class="cyber-badge" style="background: rgba(0, 245, 212, 0.15); color: {cfg['badge_color']}; border: 1px solid {cfg['badge_color']};">{cfg['badge']}</span>
                </div>
                <div style="font-size: 0.80rem; color: #cbd5e1; margin-bottom: 8px;">
                    Architecture: <b>44 &rarr; 32 &rarr; 16 &rarr; 32 &rarr; 44</b> ({cfg['params']:,} parameters)
                </div>
                <div style="font-size: 0.82rem; color: #94a3b8;">Calibrated Decision Threshold (&tau;):</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #00f5d4; font-family: 'JetBrains Mono', monospace;">{cfg['threshold']:.16f}</div>
                <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 4px;">Basis: {cfg['threshold_source']}</div>
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ── 2. Telemetry Ingestion Card ─────────────────────────────────────
        st.markdown(
            """
            <div class="cyber-card">
                <h4 style="color: #3a86ff; margin-top: 0; font-size: 1.10rem;">2. Telemetry Ingestion (44-Feature Input)</h4>
                <p style="color: #cbd5e1; font-size: 0.84rem; margin-bottom: 12px; line-height: 1.5;">
                    The Autoencoder requires <b>44 preprocessed numerical features</b>. Direct network identifiers (IPs, timestamps) are stripped, and features are normalized.
                </p>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<div style='font-size: 0.82rem; font-weight: 700; color: #ffffff; margin-bottom: 8px;'>Load Verified Demonstration Datasets:</div>", unsafe_allow_html=True)
        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if st.button("🟢 Benign Telemetry", use_container_width=True, help="Load 500 samples from verified normal validation split"):
                if BENIGN_DEMO_PATH.exists():
                    st.session_state["active_input_data"] = pd.read_csv(BENIGN_DEMO_PATH)
                    st.session_state["active_file_name"] = "benign_validation_demo.csv"
                    st.session_state["active_source_desc"] = "Benign Validation Split (500 samples)"
                    st.session_state["trigger_detection"] = True
                else:
                    st.error("Benign demonstration file not found.")

        with btn_col2:
            if st.button("🔴 Held-Out Attack", use_container_width=True, help="Load 500 samples of held-out zero-day attack traffic"):
                if ATTACK_DEMO_PATH.exists():
                    st.session_state["active_input_data"] = pd.read_csv(ATTACK_DEMO_PATH)
                    st.session_state["active_file_name"] = "heldout_attack_demo.csv"
                    st.session_state["active_source_desc"] = "Held-Out Zero-Day Attacks (500 samples)"
                    st.session_state["trigger_detection"] = True
                else:
                    st.error("Attack demonstration file not found.")

        st.markdown("<div style='margin: 14px 0 6px 0; font-size: 0.80rem; color: #94a3b8;'>Or upload a custom preprocessed CSV file:</div>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload 44-Feature Preprocessed CSV:",
            type=["csv"],
            help="Upload a CSV file (max 25 MB, 100,000 rows) containing the 44 preprocessed SCADA flow features."
        )
        st.caption(
            "Expects verified, preprocessed 44-feature CSV data (FedSCADAPreprocessor / scaled_numeric_v2 schema). "
            "Raw unpreprocessed CSVs are rejected. Uploaded telemetry stays in-memory locally and is never saved permanently."
        )

        if uploaded_file is not None:
            ok_bytes, err_bytes, uploaded_df, safe_name = validate_uploaded_csv_bytes(
                uploaded_file.name, uploaded_file.getvalue()
            )
            if ok_bytes:
                st.session_state["active_input_data"] = uploaded_df
                st.session_state["active_file_name"] = safe_name
                st.session_state["active_source_desc"] = f"Custom Upload ({len(uploaded_df):,} records)"
                st.session_state["trigger_detection"] = True
            else:
                st.error(err_bytes)

        input_df = st.session_state.get("active_input_data", None)
        input_file_name = st.session_state.get("active_file_name", "")
        input_source_desc = st.session_state.get("active_source_desc", "")

        if input_df is not None:
            st.markdown(
                f"""
                <div style="background: rgba(14, 26, 58, 0.70); padding: 10px 12px; border-radius: 6px; border-left: 3px solid #00f5d4; margin-top: 10px; font-size: 0.82rem;">
                    <span style="color: #94a3b8;">Loaded File:</span> <b style="color: #ffffff;">{html.escape(str(input_file_name))}</b><br>
                    <span style="color: #94a3b8;">Records:</span> <b style="color: #00f5d4;">{len(input_df):,} flows</b> | <span style="color: #94a3b8;">Columns:</span> <b style="color: #3a86ff;">{input_df.shape[1]} columns</b>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("<br>", unsafe_allow_html=True)
        # Action Buttons: Run Detection & Clear Temporary Data
        act_c1, act_c2 = st.columns([3, 1], gap="small")
        with act_c1:
            run_detection = st.button("🚀 Run Anomaly Detection", type="primary", use_container_width=True, disabled=(input_df is None))
            if run_detection:
                st.session_state["trigger_detection"] = True
        with act_c2:
            if st.button("🗑️ Clear", use_container_width=True, disabled=(input_df is None), help="Clear loaded telemetry and results from memory"):
                for k in ("active_input_data", "active_file_name", "active_source_desc", "active_results", "last_cache_key"):
                    st.session_state.pop(k, None)
                st.session_state["trigger_detection"] = False
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Analytics & Results Column ──────────────────────────────────────────
    with col_analytics:
        if input_df is None:
            st.markdown(
                """
                <div class="cyber-card" style="text-align: center; padding: 60px 20px;">
                    <div style="font-size: 3.2rem; margin-bottom: 12px;">🛡️</div>
                    <h3 style="color: #ffffff; margin: 0 0 10px 0; font-size: 1.30rem;">Awaiting Telemetry Ingestion</h3>
                    <p style="color: #cbd5e1; font-size: 0.90rem; max-width: 420px; margin: 0 auto; line-height: 1.6;">
                        Select <b>🟢 Benign Telemetry</b> or <b>🔴 Held-Out Attack</b> on the left, or upload a custom 44-feature CSV, then click <b>🚀 Run Anomaly Detection</b> to execute real-time intrusion detection.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            # Validate input data against 44-feature canonical schema
            is_valid, err_msg, input_arr = validate_input_csv(input_df)

            if not is_valid:
                st.markdown(
                    f"""
                    <div class="cyber-alert danger">
                        <h4 style="margin: 0 0 6px 0; color: #ff3366; font-size: 1.05rem;">Data Validation Failed</h4>
                        <p style="margin: 0; white-space: pre-line; color: #ffe4e6; font-size: 0.88rem;">{html.escape(err_msg)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                # Perform inference if triggered or if results not yet cached for current configuration
                current_cache_key = f"{selected_model_name}_{input_file_name}_{len(input_df)}"
                if st.session_state.get("trigger_detection", False) or st.session_state.get("last_cache_key") != current_cache_key:
                    with st.spinner("Executing deep Autoencoder inference across 44 features..."):
                        try:
                            pred_out = predict_anomalies(selected_model_name, input_arr)
                            run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            pred_out["timestamp"] = run_ts
                            st.session_state["active_results"] = pred_out
                            st.session_state["last_cache_key"] = current_cache_key
                            st.session_state["trigger_detection"] = False

                            max_mse = float(np.max(pred_out["reconstruction_errors"]))
                            history_entry = {
                                "Timestamp": run_ts,
                                "Source": str(input_file_name) or "Uploaded CSV",
                                "Model": selected_model_name,
                                "Records": pred_out["total_samples"],
                                "Normal": pred_out["normal_count"],
                                "Anomalies": pred_out["attack_count"],
                                "Mean_MSE": f"{pred_out['mean_mse']:.6e}",
                                "Threshold_τ": f"{pred_out['threshold']:.6e}",
                                "Max_Severity": _compute_alert_severity(max_mse, pred_out["threshold"]),
                            }
                            hist = st.session_state.setdefault("detection_history", [])
                            hist.insert(0, history_entry)
                            st.session_state["detection_history"] = hist[:20]
                        except Exception:
                            st.error("Model loading or inference failed. Verify model integrity and 44-feature input schema.")
                            st.session_state["active_results"] = None
                            st.session_state["trigger_detection"] = False

                results = st.session_state.get("active_results", None)

                if results is not None:
                    # Ingestion Summary Pill
                    st.markdown(
                        f"""
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; background: rgba(8, 16, 38, 0.75); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(0, 245, 212, 0.30);">
                            <div>
                                <span style="color: #94a3b8; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em;">Source File:</span>
                                <b style="color: #ffffff; font-size: 0.86rem; margin-left: 6px;">{html.escape(str(input_file_name))}</b>
                            </div>
                            <div style="font-size: 0.80rem; color: #00f5d4; font-weight: 600;">
                                {html.escape(str(input_source_desc))}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # KPI Cards
                    k1, k2, k3, k4 = st.columns(4)
                    with k1:
                        render_kpi("Inspected Records", f"{results['total_samples']:,}", "44 Flow Features", color="blue")
                    with k2:
                        render_kpi("Normal / Benign", f"{results['normal_count']:,}", f"{100 - results['attack_rate_pct']:.1f}% Classified", color="green")
                    with k3:
                        render_kpi("Anomalies / Attacks", f"{results['attack_count']:,}", f"{results['attack_rate_pct']:.1f}% Flagged", color="pink" if results['attack_count'] > 0 else "cyan")
                    with k4:
                        render_kpi("Inference Speed", f"{results['latency_us_per_sample']:.2f} µs", "Per Flow Latency", color="cyan")

                    # Visuals: Gauge & Donut
                    gauge_col, donut_col = st.columns([1.1, 1], gap="small")

                    with gauge_col:
                        fig_gauge = plot_reconstruction_gauge(results["mean_mse"], results["threshold"])
                        st.plotly_chart(fig_gauge, use_container_width=True)

                    with donut_col:
                        fig_donut = plot_detection_donut(results["normal_count"], results["attack_count"])
                        st.plotly_chart(fig_donut, use_container_width=True)

                    # Operational Verdict Alert Box
                    if results["attack_count"] == 0:
                        st.markdown(
                            """
                            <div class="cyber-alert success" style="margin-top: 5px;">
                                <b>OPERATIONAL VERDICT: ALL TELEMETRY CLASSIFIED NORMAL</b><br>
                                Reconstruction error (MSE) is strictly below decision threshold &tau; across all evaluated records.
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="cyber-alert danger" style="margin-top: 5px;">
                                <b>DETECTION VERDICT: {results['attack_count']:,} ANOMALOUS FLOWS DETECTED ({results['attack_rate_pct']:.1f}%)</b><br>
                                Reconstruction error exceeds calibrated decision threshold &tau; ({results['threshold']:.6e}). Flows deviate significantly from learned benign baseline.
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # Error Distribution Plot
                    fig_dist = plot_live_error_distribution(
                        results["reconstruction_errors"],
                        results["threshold"],
                        results["is_attack"]
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)

    # ── Bottom Full-Width Results Table & Download Reports ──────────────────
    if input_df is not None and "is_valid" in locals() and is_valid and "results" in locals() and results is not None:
        st.markdown("<hr style='border-color: rgba(58, 134, 255, 0.20); margin: 25px 0;'>", unsafe_allow_html=True)

        run_ts = results.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        severities = [_compute_alert_severity(float(err), float(results["threshold"])) for err in results["reconstruction_errors"]]
        res_df = pd.DataFrame({
            "Record_Index": range(1, len(input_arr) + 1),
            "Timestamp": run_ts,
            "Reconstruction_MSE": results["reconstruction_errors"],
            "Decision_Threshold_τ": results["threshold"],
            "Deviation_Ratio": results["reconstruction_errors"] / max(results["threshold"], 1e-12),
            "Alert_Severity": severities,
            "Prediction": ["ANOMALOUS (ATTACK)" if x else "NORMAL (BENIGN)" for x in results["is_attack"]],
        })

        # Ground-Truth Offline Evaluation (if label column present)
        label_col = None
        for col_candidate in ["Attack_label", "label", "Attack_type", "class"]:
            if col_candidate in input_df.columns:
                label_col = col_candidate
                break

        if label_col is not None:
            try:
                y_true = parse_binary_labels_strict(input_df[label_col])
                y_pred = results["predictions"]
                tp = int(np.sum((y_true == 1) & (y_pred == 1)))
                tn = int(np.sum((y_true == 0) & (y_pred == 0)))
                fp = int(np.sum((y_true == 0) & (y_pred == 1)))
                fn = int(np.sum((y_true == 1) & (y_pred == 0)))
                acc = (tp + tn) / max(1, len(y_true))
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                f1 = 2 * prec * rec / max(1e-12, prec + rec)

                with st.expander("📊 Offline Ground-Truth Evaluation Matrix (Labels Detected in Upload)", expanded=True):
                    st.markdown(
                        f"""
                        <div style="font-size: 0.85rem; color: #94a3b8; margin-bottom: 8px;">
                            Verified against offline ground-truth column <code>{label_col}</code> (Prediction model operated in unsupervised mode):
                        </div>
                        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 12px;">
                            <div style="background: rgba(14, 26, 58, 0.8); padding: 10px; border-radius: 6px; border-left: 3px solid #00f5d4;">
                                <div style="font-size: 0.75rem; color: #94a3b8;">Accuracy</div>
                                <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff;">{acc*100:.2f}%</div>
                            </div>
                            <div style="background: rgba(14, 26, 58, 0.8); padding: 10px; border-radius: 6px; border-left: 3px solid #3a86ff;">
                                <div style="font-size: 0.75rem; color: #94a3b8;">Precision</div>
                                <div style="font-size: 1.25rem; font-weight: 800; color: #3a86ff;">{prec*100:.2f}%</div>
                            </div>
                            <div style="background: rgba(14, 26, 58, 0.8); padding: 10px; border-radius: 6px; border-left: 3px solid #10b981;">
                                <div style="font-size: 0.75rem; color: #94a3b8;">Recall / Detection</div>
                                <div style="font-size: 1.25rem; font-weight: 800; color: #10b981;">{rec*100:.2f}%</div>
                            </div>
                            <div style="background: rgba(14, 26, 58, 0.8); padding: 10px; border-radius: 6px; border-left: 3px solid #f72585;">
                                <div style="font-size: 0.75rem; color: #94a3b8;">F1-Score</div>
                                <div style="font-size: 1.25rem; font-weight: 800; color: #f72585;">{f1*100:.2f}%</div>
                            </div>
                        </div>
                        <div style="font-size: 0.80rem; color: #cbd5e1;">
                            <b>Confusion Counts:</b> True Positives (TP) = <b>{tp:,}</b> | True Negatives (TN) = <b>{tn:,}</b> | False Positives (FP) = <b>{fp:,}</b> | False Negatives (FN) = <b>{fn:,}</b>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            except Exception as e:
                pass

        # Filter & Table Controls
        t_col1, t_col2 = st.columns([2.5, 1.5])
        with t_col1:
            st.markdown(f"### Record-Level Anomaly Predictions ({len(res_df):,} Total Flows)")
            filter_choice = st.radio(
                "Filter displayed rows:",
                options=["All Records", "Anomalies Only (Attacks)", "Normal Only (Benign)"],
                horizontal=True
            )
        with t_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            export_df = pd.DataFrame(input_arr, columns=FEATURE_COLUMNS_44)
            export_df["Timestamp"] = run_ts
            export_df["Reconstruction_MSE"] = results["reconstruction_errors"]
            export_df["Decision_Threshold"] = results["threshold"]
            export_df["Deviation_Ratio"] = results["reconstruction_errors"] / max(results["threshold"], 1e-12)
            export_df["Alert_Severity"] = severities
            export_df["Anomaly_Prediction"] = results["predictions"]
            export_df["Anomaly_Label"] = res_df["Prediction"]
            export_df["Evaluated_Model"] = selected_model_name

            csv_buffer = io.StringIO()
            export_df.to_csv(csv_buffer, index=False)

            st.download_button(
                label="📥 Download Predictions CSV",
                data=csv_buffer.getvalue(),
                file_name=f"live_detection_{selected_model_name.replace(' ', '_')}_{input_file_name}",
                mime="text/csv",
                use_container_width=True
            )

        # Apply Table Filter
        if filter_choice == "Anomalies Only (Attacks)":
            filtered_table = res_df[res_df["Prediction"] == "ANOMALOUS (ATTACK)"]
        elif filter_choice == "Normal Only (Benign)":
            filtered_table = res_df[res_df["Prediction"] == "NORMAL (BENIGN)"]
        else:
            filtered_table = res_df

        st.markdown(f"<span style='color: #94a3b8; font-size: 0.82rem;'>Showing {min(100, len(filtered_table)):,} of {len(filtered_table):,} matching records:</span>", unsafe_allow_html=True)

        formatted_res_df = filtered_table.head(100).copy()
        formatted_res_df["Reconstruction_MSE"] = formatted_res_df["Reconstruction_MSE"].apply(lambda x: f"{x:.8f}")
        formatted_res_df["Decision_Threshold_τ"] = formatted_res_df["Decision_Threshold_τ"].apply(lambda x: f"{x:.8f}")
        formatted_res_df["Deviation_Ratio"] = formatted_res_df["Deviation_Ratio"].apply(lambda x: f"{x:.2f}×")

        st.dataframe(formatted_res_df, use_container_width=True, hide_index=True)

    # ── Detection History Log ────────────────────────────────────────────────
    detection_history = st.session_state.get("detection_history", [])
    if detection_history:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander(f"🕒 Detection History ({len(detection_history)} Recent Runs)", expanded=False):
            st.dataframe(pd.DataFrame(detection_history), use_container_width=True, hide_index=True)

    # ── Simulated Incoming Telemetry Stream (Offline Demo Replay) ────────────
    st.markdown("<hr style='border-color: rgba(58, 134, 255, 0.20); margin: 28px 0;'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="cyber-card" style="border-left: 4px solid #3a86ff;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px;">
                <h4 style="color: #00f5d4; margin: 0; font-size: 1.12rem;">Simulated Incoming Telemetry Stream (Offline Demo Replay)</h4>
                <span class="cyber-badge badge-blue">SIMULATED TELEMETRY</span>
            </div>
            <p style="color: #cbd5e1; font-size: 0.85rem; margin: 0; line-height: 1.5;">
                Replays sequential 20-flow batches from the verified <b>Benign Validation</b> and <b>Held-Out Attack</b> demo datasets through the active trained Autoencoder model (<code>{model_name}</code>). All anomaly scores and predictions are computed live from the model weights—never fabricated.
            </p>
        </div>
        """.replace("{model_name}", html.escape(selected_model_name)),
        unsafe_allow_html=True,
    )

    s_ctrl1, s_ctrl2, s_ctrl3, s_ctrl4 = st.columns(4)
    with s_ctrl1:
        if st.button("▶️ Start Stream", key="sim_stream_start", use_container_width=True):
            st.session_state["stream_running"] = True
    with s_ctrl2:
        if st.button("⏹️ Stop Stream", key="sim_stream_stop", use_container_width=True):
            st.session_state["stream_running"] = False
    with s_ctrl3:
        step_once = st.button("⏭️ Step Next Batch", key="sim_stream_step", use_container_width=True)
    with s_ctrl4:
        if st.button("🔄 Reset Stream", key="sim_stream_reset", use_container_width=True):
            st.session_state["stream_running"] = False
            st.session_state["stream_cursor"] = 0
            st.session_state["stream_records"] = []

    if st.session_state.get("stream_running", False) or step_once:
        if BENIGN_DEMO_PATH.exists() and ATTACK_DEMO_PATH.exists():
            try:
                b_demo = pd.read_csv(BENIGN_DEMO_PATH)
                a_demo = pd.read_csv(ATTACK_DEMO_PATH)
                # Build deterministic interleaved demo stream: 60 benign, 40 attack, etc.
                stream_pool = pd.concat(
                    [b_demo.iloc[:100], a_demo.iloc[:60], b_demo.iloc[100:200], a_demo.iloc[60:120]],
                    ignore_index=True,
                )
                cursor = st.session_state.get("stream_cursor", 0)
                batch_size = 20
                if cursor < len(stream_pool):
                    batch_df = stream_pool.iloc[cursor : cursor + batch_size]
                    ok, msg, batch_arr = validate_input_csv(batch_df)
                    if ok:
                        out = predict_anomalies(selected_model_name, batch_arr)
                        now_ts = datetime.now().strftime("%H:%M:%S")
                        existing_recs = st.session_state.get("stream_records", [])
                        start_seq = len(existing_recs) + 1
                        for i in range(len(batch_arr)):
                            mse_val = float(out["reconstruction_errors"][i])
                            existing_recs.append({
                                "Stream_Seq": start_seq + i,
                                "Timestamp": now_ts,
                                "Reconstruction_MSE": mse_val,
                                "Threshold_τ": float(out["threshold"]),
                                "Alert_Severity": _compute_alert_severity(mse_val, float(out["threshold"])),
                                "Prediction": "ANOMALOUS (ATTACK)" if out["is_attack"][i] else "NORMAL (BENIGN)",
                            })
                        st.session_state["stream_records"] = existing_recs[-200:]
                        st.session_state["stream_cursor"] = cursor + batch_size
                    else:
                        st.error(f"Stream validation error: {msg}")
                        st.session_state["stream_running"] = False
                else:
                    st.session_state["stream_running"] = False
                    st.info("Simulated telemetry replay completed (320 flows processed). Click '🔄 Reset Stream' to replay.")
            except Exception as e:
                st.error(f"Simulated stream failure: {str(e)}")
                st.session_state["stream_running"] = False

    stream_recs = st.session_state.get("stream_records", [])
    if stream_recs:
        s_df = pd.DataFrame(stream_recs)
        n_total = len(s_df)
        n_atk = int((s_df["Prediction"] == "ANOMALOUS (ATTACK)").sum())
        n_norm = n_total - n_atk
        latest_sev = s_df["Alert_Severity"].iloc[-1]

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            render_kpi("Stream Processed", f"{n_total:,}", "Simulated Demo Flows", color="blue")
        with sk2:
            render_kpi("Stream Normal", f"{n_norm:,}", f"{(n_norm/max(1, n_total))*100:.1f}%", color="green")
        with sk3:
            render_kpi("Stream Anomalies", f"{n_atk:,}", f"{(n_atk/max(1, n_total))*100:.1f}%", color="pink" if n_atk > 0 else "cyan")
        with sk4:
            render_kpi("Latest Severity", latest_sev, f"MSE: {s_df['Reconstruction_MSE'].iloc[-1]:.2e}", color="pink" if latest_sev in ("Medium", "Critical") else "cyan")

        fig_stream = _plot_simulated_stream(s_df, float(cfg["threshold"]))
        st.plotly_chart(fig_stream, use_container_width=True)

        if st.session_state.get("stream_running", False):
            time.sleep(0.8)
            st.rerun()
