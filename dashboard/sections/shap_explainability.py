"""
Section 5: Dynamic Explainable AI (SHAP) & Anomaly Diagnostics
Computes genuine Shapley Additive exPlanations (SHAP) on Autoencoder reconstruction MSE
for Centralized, IID Federated, and Non-IID Federated models.
"""
import html
import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.config.app_config import (
    MODEL_CONFIGS,
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44,
)
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.data.benchmark_data import get_shap_features_df
from dashboard.data.model_loader import validate_input_csv, validate_uploaded_csv_bytes
from dashboard.data.shap_explainer import (
    SHAP_AVAILABLE,
    SHAP_IMPORT_ERROR,
    explain_records,
    build_record_explanation_df,
)
from dashboard.visualizations.plots import (
    plot_shap_importance,
    plot_shap_record_bar,
    plot_shap_waterfall,
    plot_shap_summary_beeswarm,
)


def render_shap_section():
    """Renders the dynamic SHAP Explainability section."""
    render_section_header(
        "Explainable AI (XAI) & Dynamic SHAP Anomaly Diagnostics",
        "Genuine KernelSHAP feature attribution explaining Autoencoder reconstruction error (MSE)"
    )
    render_ai_banner(
        "explainable_ai_neural_1794903838195.jpg",
        "KernelSHAP Feature Attribution for Reconstruction MSE",
        "EXPLAINABLE AI (XAI)",
        "Computes exact <b style='color:#00f5d4;'>Shapley attributions</b> across all <b style='color:#3a86ff;'>44 SCADA flow features</b> "
        "to pinpoint which protocol fields drive each anomaly alert.",
        accent="#00f5d4",
    )

    if not SHAP_AVAILABLE:
        st.markdown(
            f"""
            <div class="cyber-alert danger">
                <b>SHAP Library Unavailable:</b> Failed to import <code>shap</code> ({html.escape(SHAP_IMPORT_ERROR)}).
                Install <code>shap&gt;=0.54.0</code> to enable dynamic feature attribution.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── Controls: Model, Telemetry Source, Batch Size, Record Index ─────────
    ctrl_col1, ctrl_col2 = st.columns([1, 1.2], gap="medium")

    with ctrl_col1:
        st.markdown(
            """
            <div class="cyber-card">
                <h4 style="color: #00f5d4; margin-top: 0; font-size: 1.05rem;">1. Model & Telemetry Selection</h4>
            """,
            unsafe_allow_html=True,
        )
        selected_model_name = st.selectbox(
            "Model to Explain:",
            options=list(MODEL_CONFIGS.keys()),
            index=1,
            key="shap_model_select",
        )

        source_options = ["Held-Out Attack Demo", "Benign Validation Demo", "Upload Custom 44-Feature CSV"]
        if st.session_state.get("active_input_data") is not None:
            source_options.insert(0, "Active Live Detection Dataset")

        source_choice = st.radio(
            "Telemetry Source:",
            options=source_options,
            key="shap_source_choice",
        )

        uploaded_shap_file = None
        if source_choice == "Upload Custom 44-Feature CSV":
            uploaded_shap_file = st.file_uploader(
                "Upload 44-Feature Preprocessed CSV for SHAP:",
                type=["csv"],
                key="shap_csv_uploader",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with ctrl_col2:
        st.markdown(
            """
            <div class="cyber-card">
                <h4 style="color: #3a86ff; margin-top: 0; font-size: 1.05rem;">2. KernelSHAP Sampling & Record Selection</h4>
                <p style="color: #cbd5e1; font-size: 0.84rem; line-height: 1.5; margin-bottom: 10px;">
                    Explains each feature's additive contribution <i>ϕ<sub>i</sub></i> to the Autoencoder's MSE reconstruction loss
                    relative to a 20-centroid <code>shap.kmeans</code> benign background baseline.
                </p>
            """,
            unsafe_allow_html=True,
        )
        max_records = st.slider(
            "Max Records to Explain (for responsiveness on large CSVs):",
            min_value=1,
            max_value=30,
            value=10,
            key="shap_max_records",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Load & Validate Input Records ───────────────────────────────────────
    raw_df = None
    source_label = source_choice
    try:
        if source_choice == "Active Live Detection Dataset":
            raw_df = st.session_state.get("active_input_data")
            source_label = st.session_state.get("active_file_name", "Live Detection Dataset")
        elif source_choice == "Held-Out Attack Demo":
            raw_df = pd.read_csv(ATTACK_DEMO_PATH)
        elif source_choice == "Benign Validation Demo":
            raw_df = pd.read_csv(BENIGN_DEMO_PATH)
        elif source_choice == "Upload Custom 44-Feature CSV":
            if uploaded_shap_file is None:
                st.info("Upload a verified, preprocessed 44-feature CSV file above to compute dynamic SHAP explanations.")
                return
            ok_bytes, err_bytes, raw_df, source_label = validate_uploaded_csv_bytes(
                uploaded_shap_file.name, uploaded_shap_file.getvalue()
            )
            if not ok_bytes:
                st.error(err_bytes)
                return
    except Exception:
        st.error("Failed to load the selected telemetry source.")
        return

    if raw_df is None or raw_df.empty:
        st.error("Selected telemetry dataset is empty.")
        return

    is_valid, err_msg, valid_arr = validate_input_csv(raw_df.head(max_records))
    if not is_valid:
        st.markdown(
            f"""
            <div class="cyber-alert danger">
                <h4 style="margin: 0 0 6px 0; color: #ff3366; font-size: 1.05rem;">Input Validation Failed</h4>
                <p style="margin: 0; white-space: pre-line; color: #ffe4e6; font-size: 0.88rem;">{html.escape(err_msg)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── Execute Dynamic SHAP Calculation ────────────────────────────────────
    try:
        with st.spinner(f"Computing KernelSHAP explanations for {len(valid_arr)} record(s) using {selected_model_name}..."):
            explanation = explain_records(selected_model_name, valid_arr, nsamples=128, seed=42)
    except Exception as exc:
        st.error(f"Dynamic SHAP calculation failed: {exc}")
        return

    n_explained = len(explanation["X_records"])
    record_idx = st.number_input(
        f"Select Record Index to Inspect (0 to {n_explained - 1}):",
        min_value=0,
        max_value=max(0, n_explained - 1),
        value=0,
        step=1,
        key="shap_record_idx",
    )

    rec_df = build_record_explanation_df(explanation, int(record_idx))
    rec_mse = float(explanation["reconstruction_errors"][record_idx])
    rec_thresh = float(explanation["threshold"])
    rec_is_attack = bool(explanation["is_attack"][record_idx])
    rec_status = "ANOMALY" if rec_is_attack else "NORMAL"
    top_feat = str(rec_df.iloc[0]["Feature"])
    top_phi = float(rec_df.iloc[0]["SHAP_Value"])
    shap_sum_check = float(explanation["expected_value"] + np.sum(explanation["shap_values"][record_idx]))

    # ── Dynamic KPI Row ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Top Feature Driver", top_feat, f"SHAP φ = {top_phi:+.4e}", color="cyan")
    with c2:
        render_kpi("Reconstruction Error", f"{rec_mse:.6e}", f"Base E[MSE]: {explanation['expected_value']:.3e}", color="blue")
    with c3:
        render_kpi("Anomaly Threshold (τ)", f"{rec_thresh:.6e}", f"Source: {html.escape(str(source_label))}", color="amber")
    with c4:
        render_kpi("Record Classification", rec_status, f"Record #{record_idx} ({selected_model_name})", color="pink" if rec_is_attack else "green")

    # Additivity & Methodology Notice
    st.markdown(
        f"""
        <div class="cyber-alert {'danger' if rec_is_attack else 'success'}">
            <b>Explained Record #{record_idx} ({rec_status}):</b>
            Model <b>{html.escape(explanation['model_name'])}</b> produced Reconstruction MSE = <code>{rec_mse:.6e}</code>
            vs. Threshold <i>τ</i> = <code>{rec_thresh:.6e}</code>.
            Shapley additivity check: <code>E[MSE] + Σφᵢ = {shap_sum_check:.6e}</code>.
            Positive <i>φ<sub>i</sub></i> pushes MSE higher (towards anomaly); negative <i>φ<sub>i</sub></i> lowers MSE (towards normal baseline).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sample-Level Visualizations: Waterfall & Top-10 Bar ─────────────────
    col_wf, col_bar = st.columns(2, gap="medium")
    with col_wf:
        fig_wf = plot_shap_waterfall(rec_df, explanation["expected_value"], rec_mse, top_k=10)
        st.plotly_chart(fig_wf, use_container_width=True)
    with col_bar:
        fig_bar = plot_shap_record_bar(rec_df, selected_model_name, top_k=10)
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Multi-Record Summary / Beeswarm Plot ────────────────────────────────
    if n_explained > 1:
        fig_bee = plot_shap_summary_beeswarm(explanation, top_k=10)
        st.plotly_chart(fig_bee, use_container_width=True)

    # ── Global Cross-Model Comparison Plot ──────────────────────────────────
    try:
        global_comp_df = get_shap_features_df()
        fig_global = plot_shap_importance(global_comp_df)
        st.plotly_chart(fig_global, use_container_width=True)
    except Exception:
        st.warning("Global cross-model SHAP comparison is currently unavailable.")

    # ── Feature Contribution Table & CSV Download ───────────────────────────
    t_head_col, t_btn_col = st.columns([3, 1])
    with t_head_col:
        st.markdown(f"### Record #{record_idx} Feature Contributions (All 44 Features)")
    with t_btn_col:
        csv_buffer = io.StringIO()
        rec_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download SHAP Explanation CSV",
            data=csv_buffer.getvalue(),
            file_name=f"shap_explanation_{selected_model_name.replace(' ', '_')}_rec{record_idx}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    display_df = rec_df[["Feature", "Input_Value", "SHAP_Value", "Abs_SHAP", "Prediction"]].copy()
    display_df["Input_Value"] = display_df["Input_Value"].apply(lambda x: f"{x:.6f}")
    display_df["SHAP_Value"] = display_df["SHAP_Value"].apply(lambda x: f"{x:+.6e}")
    display_df["Abs_SHAP"] = display_df["Abs_SHAP"].apply(lambda x: f"{x:.6e}")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
