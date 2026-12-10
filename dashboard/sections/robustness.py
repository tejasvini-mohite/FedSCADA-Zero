"""
Section 4: Dynamic Gaussian Noise Robustness Analysis
Evaluates actual trained Autoencoders across 0%, 1%, 5%, and 10% Gaussian noise
using fixed benign-validation calibrated thresholds and deterministic random seeds.
"""
import html
import io
import json
import pandas as pd
import streamlit as st

from dashboard.config.app_config import MODEL_CONFIGS
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.data.robustness_eval import run_dynamic_robustness_evaluation, NOISE_LEVELS
from dashboard.visualizations.plots import (
    plot_robustness_noise,
    plot_robustness_metrics_curves,
    plot_robustness_fpr_comparison,
    plot_robustness_mse_vs_noise,
    plot_confusion_matrix,
)


def render_robustness_section():
    """Renders the fully dynamic Gaussian Noise Robustness Analysis section."""
    render_section_header(
        "Dynamic Adversarial & Sensor Noise Robustness Analysis",
        "Actual model inference under 0%, 1%, 5%, and 10% additive Gaussian noise on normalized [0, 1] features"
    )
    render_ai_banner(
        "adversarial_robustness_noise_1794904351654.jpg",
        "Sensor Perturbation & Gaussian Noise Stress Testing",
        "ROBUSTNESS VERIFICATION",
        "Injects reproducible <b style='color:#ffbe0b;'>0%–10% Gaussian sensor noise</b> (seed=42) into normalized SCADA telemetry "
        "while holding <b style='color:#00f5d4;'>calibrated thresholds fixed</b>.",
        accent="#ffbe0b",
    )

    # Controls: Model, Noise Level, Seed
    ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.1, 0.8], gap="medium")
    with ctrl1:
        selected_model = st.selectbox(
            "Select Trained Model:",
            options=list(MODEL_CONFIGS.keys()),
            index=1,
            key="rob_model_select",
        )
    with ctrl2:
        noise_labels = [nl["label"] for nl in NOISE_LEVELS]
        selected_noise_lvl = st.selectbox(
            "Select Noise Level:",
            options=noise_labels,
            index=1,
            key="rob_noise_select",
        )
    with ctrl3:
        rob_seed = int(st.number_input(
            "Random Seed:",
            min_value=0,
            max_value=99999,
            value=42,
            step=1,
            key="rob_seed_input",
        ))

    try:
        with st.spinner("Running dynamic Gaussian noise robustness evaluation across all models..."):
            rob_payload = run_dynamic_robustness_evaluation(seed=rob_seed, save_outputs=True)
    except Exception as exc:
        st.error(f"Dynamic robustness evaluation failed: {exc}")
        return

    df = rob_payload["summary_df"]
    sel_row = df[(df["Model"] == selected_model) & (df["Noise_Level"] == selected_noise_lvl)].iloc[0]
    subset_data = rob_payload["subset_breakdown"][f"{selected_model}||{selected_noise_lvl}"]

    # Experiment Metadata Banner
    st.markdown(
        f"""
        <div class="cyber-alert info" style="margin-bottom: 16px;">
            <b>Active Configuration:</b> Model = <b>{html.escape(selected_model)}</b> |
            Noise = <b>{html.escape(selected_noise_lvl)}</b> (σ = <code>{sel_row['Noise_Std']:.2f}</code>) |
            Test Samples = <b>{int(sel_row['Test_Samples']):,}</b> ({rob_payload['benign_sample_count']:,} Benign, {rob_payload['attack_sample_count']:,} Attack) |
            Seed = <b>{rob_seed}</b> |
            Fixed Benign Threshold τ = <code>{sel_row['Threshold']:.6e}</code><br>
            <span style="font-size: 0.82rem; color: #cbd5e1;">{html.escape(rob_payload['noise_definition'])} Thresholds remain strictly fixed (never recalibrated on test/noisy data).</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Dynamic KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Accuracy", f"{sel_row['Accuracy']*100:.2f}%", f"F1: {sel_row['F1-Score']*100:.2f}%", color="cyan")
    with c2:
        render_kpi("Attack Recall (TPR)", f"{sel_row['Recall']*100:.2f}%", f"Precision: {sel_row['Precision']*100:.2f}%", color="green")
    with c3:
        render_kpi("False Positive Rate", f"{sel_row['FPR']*100:.2f}%", f"FP: {int(sel_row['FP']):,} / {rob_payload['benign_sample_count']:,} Benign", color="pink")
    with c4:
        render_kpi("Average MSE", f"{sel_row['Average_MSE']:.6f}", f"Median MSE: {sel_row['Median_MSE']:.6f}", color="blue")

    st.markdown("<br>", unsafe_allow_html=True)

    # Selected Model Confusion Matrix + 4-Subset Breakdown
    cm_col, sub_col = st.columns([1, 1.35], gap="medium")
    with cm_col:
        st.plotly_chart(
            plot_confusion_matrix(
                {"TN": int(sel_row["TN"]), "FP": int(sel_row["FP"]), "FN": int(sel_row["FN"]), "TP": int(sel_row["TP"])},
                f"{selected_model} ({selected_noise_lvl})",
            ),
            use_container_width=True,
        )
    with sub_col:
        st.markdown(f"#### Subset Breakdown — {html.escape(selected_model)} ({html.escape(selected_noise_lvl)})")
        b_s = subset_data["benign_only"]
        k_s = subset_data["known_attacks_vs_benign"]
        z_s = subset_data["heldout_zeroday_vs_benign"]
        c_s = subset_data["combined_dataset"]
        sub_df = pd.DataFrame([
            {"Subset": "1. Benign Traffic Only", "Samples": b_s["samples"], "Precision": "N/A", "Recall / TNR": f"TNR {b_s['tnr']*100:.2f}%", "FPR": f"{b_s['fpr']*100:.2f}%", "ROC-AUC": "N/A"},
            {"Subset": "2. Known/Other Attacks vs Benign", "Samples": b_s["samples"] + k_s["TP"] + k_s["FN"], "Precision": f"{k_s['Precision']*100:.2f}%", "Recall / TNR": f"{k_s['Recall']*100:.2f}%", "FPR": f"{k_s['FPR']*100:.2f}%", "ROC-AUC": f"{k_s['ROC-AUC']:.4f}"},
            {"Subset": f"3. Held-Out Zero-Day ({rob_payload['heldout_family_reference']})", "Samples": b_s["samples"] + z_s["TP"] + z_s["FN"], "Precision": f"{z_s['Precision']*100:.2f}%", "Recall / TNR": f"{z_s['Recall']*100:.2f}%", "FPR": f"{z_s['FPR']*100:.2f}%", "ROC-AUC": f"{z_s['ROC-AUC']:.4f}"},
            {"Subset": "4. Combined Test Dataset", "Samples": int(sel_row["Test_Samples"]), "Precision": f"{c_s['Precision']*100:.2f}%", "Recall / TNR": f"{c_s['Recall']*100:.2f}%", "FPR": f"{c_s['FPR']*100:.2f}%", "ROC-AUC": f"{c_s['ROC-AUC']:.4f}"},
        ])
        st.dataframe(sub_df, use_container_width=True, hide_index=True)

        st.markdown(
            """
            <div class="cyber-alert danger" style="margin-top: 8px; font-size: 0.84rem;">
                <b>Mathematical Threshold-Drift Insight:</b> Adding Gaussian noise <i>N(0, σ²)</i> across all 44 normalized features increases expected MSE by approximately <b>σ²</b>.
                When <b>σ² ≥ τ</b> (e.g., at 1% noise σ² = 10<sup>-4</sup> &gt; τ<sub>cent</sub> = 6.02×10<sup>-6</sup>, and at 5% noise σ² = 2.5×10<sup>-3</sup> &gt; τ<sub>iid</sub> = 2.05×10<sup>-4</sup>),
                benign reconstruction errors exceed the fixed threshold τ, driving FPR toward 100% without adaptive thresholding.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Multi-Chart Robustness Analysis Grid
    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        st.plotly_chart(plot_robustness_metrics_curves(df, selected_model), use_container_width=True)
    with r1_c2:
        st.plotly_chart(plot_robustness_fpr_comparison(df), use_container_width=True)

    r2_c1, r2_c2 = st.columns(2, gap="medium")
    with r2_c1:
        st.plotly_chart(plot_robustness_mse_vs_noise(df), use_container_width=True)
    with r2_c2:
        st.plotly_chart(plot_robustness_noise(df), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Full Comparison Table + CSV & JSON Exports
    t_head_col, btn_csv_col, btn_json_col = st.columns([2.2, 1, 1])
    with t_head_col:
        st.markdown("### Actual Noise Perturbation Comparison Matrix")
    with btn_csv_col:
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv_buf.getvalue(),
            file_name=f"dynamic_robustness_seed{rob_seed}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with btn_json_col:
        json_export = {k: v for k, v in rob_payload.items() if k != "summary_df"}
        json_export["results"] = df.to_dict(orient="records")
        st.download_button(
            label="📥 Download JSON",
            data=json.dumps(json_export, indent=2),
            file_name=f"dynamic_robustness_seed{rob_seed}.json",
            mime="application/json",
            use_container_width=True,
        )

    noise_filter = st.multiselect(
        "Filter Perturbation Levels:",
        options=[nl["label"] for nl in NOISE_LEVELS],
        default=[nl["label"] for nl in NOISE_LEVELS],
        key="rob_table_filter",
    )
    filtered_df = df[df["Noise_Level"].isin(noise_filter)].copy()

    display_df = filtered_df[[
        "Model", "Noise_Level", "Accuracy", "Precision", "Recall",
        "F1-Score", "FPR", "ROC-AUC", "PR-AUC", "Average_MSE", "Median_MSE"
    ]].copy()
    for pc in ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]:
        display_df[pc] = display_df[pc].apply(lambda x: f"{x*100:.2f}%")
    display_df["ROC-AUC"] = display_df["ROC-AUC"].apply(lambda x: f"{x:.4f}")
    display_df["PR-AUC"] = display_df["PR-AUC"].apply(lambda x: f"{x:.4f}")
    display_df["Average_MSE"] = display_df["Average_MSE"].apply(lambda x: f"{x:.6f}")
    display_df["Median_MSE"] = display_df["Median_MSE"].apply(lambda x: f"{x:.6f}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)
