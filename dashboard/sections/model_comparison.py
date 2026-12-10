"""
Section 2: Model Performance & Benchmarks
Compares Centralized Autoencoder, IID Federated FedAvg, and Non-IID FedAvg Recovery.
Features interactive bar charts, radar comparisons, annotated confusion heatmaps, and downloadable metrics.
"""
import io
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from dashboard.config.app_config import BASE_DIR, MODEL_CONFIGS, load_calibrated_thresholds
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.data.benchmark_data import get_model_comparison_df, MODEL_COMPARISON_DATA
from dashboard.visualizations.plots import (
    plot_model_comparison_bar,
    plot_model_radar_comparison,
    plot_confusion_matrix,
    plot_fedprox_convergence,
    plot_fedprox_client_losses,
    plot_noniid_training_history,
    plot_validation_error_distribution,
)

def render_model_comparison_section():
    """Renders the comprehensive Model Performance section."""
    render_section_header(
        "Model Performance & Benchmark Evaluation",
        "Comparative evaluation across Centralized Baseline, IID FedAvg, Non-IID FedAvg Recovery, and FedProx models"
    )
    render_ai_banner(
        "model_benchmark_neural_1794904332616.jpg",
        "Autoencoder Reconstruction Benchmark (845,905 Test Flows)",
        "EMPIRICAL EVALUATION",
        "Compares <b style='color:#3a86ff;'>Centralized</b>, <b style='color:#00f5d4;'>IID FedAvg</b>, <b style='color:#f72585;'>Genuine Non-IID FedAvg</b>, "
        "and <b style='color:#10b981;'>FedProx (μ=0.001)</b> using strictly benign-validation <b style='color:#ffbe0b;'>99th-percentile thresholds</b>.",
        accent="#3a86ff",
    )

    df = get_model_comparison_df()

    # Model Summary KPI Cards
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="cyber-card" style="border-left: 5px solid #3a86ff; height: 100%; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="cyber-badge badge-blue">Baseline Benchmark</div>
                    <h3 style="margin: 8px 0 4px 0; color: #ffffff; font-size: 1.20rem;">Centralized Autoencoder</h3>
                    <div style="font-size: 1.85rem; font-weight: 800; color: #3a86ff;">73.27% <span style="font-size: 0.85rem; color: #94a3b8;">Accuracy</span></div>
                </div>
                <div style="font-size: 0.84rem; color: #cbd5e1; margin-top: 12px; line-height: 1.6; border-top: 1px solid rgba(58, 134, 255, 0.20); padding-top: 8px;">
                    Precision: <b style="color: #ffffff;">99.38%</b> | Recall: <b style="color: #ffffff;">62.93%</b><br>
                    F1-Score: <b style="color: #ffffff;">77.06%</b> | ROC-AUC: <b style="color: #ffffff;">0.6305</b><br>
                    Calibrated Threshold (τ): <code>6.0175e-06</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="cyber-card" style="border-left: 5px solid #00f5d4; height: 100%; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="cyber-badge badge-cyan">Federated / Data Locality (Proposed)</div>
                    <h3 style="margin: 8px 0 4px 0; color: #ffffff; font-size: 1.20rem;">IID Federated FedAvg</h3>
                    <div style="font-size: 1.85rem; font-weight: 800; color: #00f5d4;">72.17% <span style="font-size: 0.85rem; color: #94a3b8;">Accuracy</span></div>
                </div>
                <div style="font-size: 0.84rem; color: #cbd5e1; margin-top: 12px; line-height: 1.6; border-top: 1px solid rgba(0, 245, 212, 0.20); padding-top: 8px;">
                    Precision: <b style="color: #ffffff;">99.36%</b> | Recall: <b style="color: #ffffff;">61.39%</b><br>
                    F1-Score: <b style="color: #ffffff;">75.89%</b> | ROC-AUC: <b style="color: #ffffff;">0.8469</b><br>
                    Calibrated Threshold (τ): <code>0.00020488</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="cyber-card" style="border-left: 5px solid #f72585; height: 100%; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="cyber-badge badge-pink">Non-IID Client Drift (Genuine)</div>
                    <h3 style="margin: 8px 0 4px 0; color: #ffffff; font-size: 1.20rem;">Non-IID FedAvg (30 Rounds)</h3>
                    <div style="font-size: 1.85rem; font-weight: 800; color: #f72585;">28.73% <span style="font-size: 0.85rem; color: #94a3b8;">Accuracy</span></div>
                </div>
                <div style="font-size: 0.84rem; color: #cbd5e1; margin-top: 12px; line-height: 1.6; border-top: 1px solid rgba(247, 37, 133, 0.20); padding-top: 8px;">
                    Precision: <b style="color: #ffffff;">70.24%</b> | Recall: <b style="color: #ffffff;">0.20%</b><br>
                    F1-Score: <b style="color: #ffffff;">0.40%</b> | ROC-AUC: <b style="color: #ffffff;">0.5003</b><br>
                    Calibrated Threshold (τ): <code>0.090721</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Side-by-side Dual Visualizations: Bar Chart & Radar Chart
    chart_col1, chart_col2 = st.columns([1.15, 1], gap="medium")

    with chart_col1:
        fig_bar = plot_model_comparison_bar(df)
        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        fig_radar = plot_model_radar_comparison(df)
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Detailed Comparison Table with Export
    t_head_col, t_btn_col = st.columns([3, 1])
    with t_head_col:
        st.markdown("### Empirical Benchmark Evaluation Matrix")
    with t_btn_col:
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Download Benchmark CSV",
            data=csv_buffer.getvalue(),
            file_name="model_benchmark_results.csv",
            mime="text/csv",
            use_container_width=True
        )

    display_df = df[[
        "Model", "Type", "Threshold", "Accuracy", "Precision", "Recall",
        "F1-Score", "ROC-AUC", "PR-AUC", "TN", "FP", "FN", "TP", "Privacy"
    ]].copy()

    display_df["Threshold"] = display_df["Threshold"].apply(lambda x: f"{x:.6e}")
    display_df["Accuracy"] = display_df["Accuracy"].apply(lambda x: f"{x*100:.2f}%")
    display_df["Precision"] = display_df["Precision"].apply(lambda x: f"{x*100:.2f}%")
    display_df["Recall"] = display_df["Recall"].apply(lambda x: f"{x*100:.2f}%")
    display_df["F1-Score"] = display_df["F1-Score"].apply(lambda x: f"{x*100:.2f}%")
    display_df["ROC-AUC"] = display_df["ROC-AUC"].apply(lambda x: f"{x:.4f}")
    display_df["PR-AUC"] = display_df["PR-AUC"].apply(lambda x: f"{x:.4f}")
    display_df["TN"] = display_df["TN"].apply(lambda x: f"{x:,}")
    display_df["FP"] = display_df["FP"].apply(lambda x: f"{x:,}")
    display_df["FN"] = display_df["FN"].apply(lambda x: f"{x:,}")
    display_df["TP"] = display_df["TP"].apply(lambda x: f"{x:,}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div style="margin-top: 10px; padding: 10px 14px; background: rgba(0, 245, 212, 0.07); border-left: 3px solid #00f5d4; border-radius: 6px; font-size: 0.81rem; color: #cbd5e1; line-height: 1.5;">
            <b style="color: #00f5d4;">Privacy & Data Locality Scope:</b> Raw client training data remains local within the simulated federated learning environment. 
            Model updates (weight tensors) are exchanged for FedAvg aggregation. Differential privacy and secure aggregation are not implemented; 
            therefore, privacy leakage through model updates is not evaluated and represents future research scope.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Confusion Matrix Visualizations
    st.markdown("### Confusion Matrices (845,905 Held-Out Test Evaluation Flows)")
    cm1, cm2, cm3 = st.columns(3)

    with cm1:
        fig_cm1 = plot_confusion_matrix(MODEL_COMPARISON_DATA[0], "Centralized Autoencoder")
        st.plotly_chart(fig_cm1, use_container_width=True)
    with cm2:
        fig_cm2 = plot_confusion_matrix(MODEL_COMPARISON_DATA[1], "IID Federated FedAvg")
        st.plotly_chart(fig_cm2, use_container_width=True)
    with cm3:
        fig_cm3 = plot_confusion_matrix(MODEL_COMPARISON_DATA[2], "Non-IID FedAvg Recovery")
        st.plotly_chart(fig_cm3, use_container_width=True)

    # Scientific Takeaways
    st.markdown(
        """
        <div class="cyber-alert success">
            <b>Key Experimental Finding:</b> The proposed <b>IID Federated FedAvg</b> model achieves <b>99.36% Precision</b> and <b>72.17% Accuracy</b>,
            sacrificing only <b>1.10% accuracy</b> compared to the theoretical Centralized baseline (73.27%), while preserving client
            data locality by keeping raw industrial telemetry strictly on edge client nodes without central data pooling.
        </div>
        <div class="cyber-alert warning">
            <b>Non-IID Client Drift Analysis (Genuine 30-Round):</b> Under heterogeneous KMeans-5 client partitions, local Autoencoder weights diverge significantly from IID
            (max layer diff up to <b>1.60</b>), inflating the benign 99th-percentile threshold to <b>0.090721</b> (~443× higher than IID) and reducing test accuracy to
            <b>28.73%</b> (<b>0.20% Recall</b>, <b>0.5003 ROC-AUC</b>)—demonstrating the severe impact of Non-IID drift in unsupervised anomaly detection.
        </div>
        """,
        unsafe_allow_html=True
    )

    # ── FedAvg vs. FedProx (Non-IID Regularization & Convergence) ──────────
    fedprox_json_path = BASE_DIR / "results" / "fedprox_experiments" / "fedprox_comparison_results.json"
    fedprox_csv_path = BASE_DIR / "results" / "fedprox_experiments" / "fedprox_comparison_table.csv"

    st.markdown("<hr style='border-color: rgba(58, 134, 255, 0.25); margin: 28px 0;'>", unsafe_allow_html=True)
    st.markdown("### FedAvg vs. FedProx — Non-IID Convergence & Proximal Regularization (Actual Execution)")

    if not fedprox_json_path.exists():
        st.info("FedProx experimental results not found. Run `python scripts/run_fedprox_experiments.py` to generate results.")
        return

    with open(fedprox_json_path, "r", encoding="utf-8") as f:
        fp_data = json.load(f)

    best_fp = fp_data["best_fedprox_by_val_loss"]
    fp_exps = fp_data["experiments"]

    fk1, fk2, fk3, fk4 = st.columns(4)
    with fk1:
        render_kpi("Best FedProx μ", f"μ = {best_fp['mu']}", "Selected via Benign Val Loss", color="green")
    with fk2:
        render_kpi("Simulated Clients", f"{fp_data['num_clients']} Clients", f"{fp_data['rounds']} Rounds | {fp_data['local_epochs']} Local Epoch", color="cyan")
    with fk3:
        render_kpi("Best Val Loss (MSE)", f"{best_fp['final_val_loss']:.5f}", f"vs Non-IID FedAvg: {fp_exps['noniid_fedavg']['final_val_loss']:.5f}", color="blue")
    with fk4:
        render_kpi("FedProx ROC-AUC", f"{best_fp['evaluation']['roc_auc']:.4f}", f"FPR: {best_fp['evaluation']['fpr']*100:.2f}%", color="pink")

    st.markdown("<br>", unsafe_allow_html=True)

    # Interactive Model Selector among FedAvg / FedProx runs
    fp_sel_id = st.selectbox(
        "Inspect FedAvg / FedProx Experiment Configuration:",
        options=list(fp_exps.keys()),
        format_func=lambda k: fp_exps[k]["label"],
        index=2,
        key="fedprox_exp_select",
    )
    sel_fp = fp_exps[fp_sel_id]
    sel_ev = sel_fp["evaluation"]
    st.markdown(
        f"""
        <div class="cyber-alert info" style="margin-bottom: 14px;">
            <b>Selected Run (1,000-Flow Demo Eval):</b> <code>{sel_fp['label']}</code> | Partition: <b>{sel_fp['partition_type'].upper()}</b> |
            μ = <b>{sel_fp['mu']}</b> | Threshold τ = <code>{sel_fp['threshold']:.6e}</code> |
            Accuracy: <b>{sel_ev['accuracy']*100:.2f}%</b> | Precision: <b>{sel_ev['precision']*100:.2f}%</b> |
            Recall: <b>{sel_ev['recall']*100:.2f}%</b> | F1: <b>{sel_ev['f1_score']*100:.2f}%</b> |
            FPR: <b>{sel_ev['fpr']*100:.2f}%</b> | ROC-AUC: <b>{sel_ev['roc_auc']:.4f}</b> | PR-AUC: <b>{sel_ev['pr_auc']:.4f}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if "full_test_evaluation" in sel_fp:
        ft = sel_fp["full_test_evaluation"]
        st.caption(
            f"Full 845,905-record test_44.npy evaluation for {sel_fp['label']}: "
            f"Accuracy={ft['accuracy']*100:.2f}%, Precision={ft['precision']*100:.2f}%, "
            f"Recall={ft['recall']*100:.2f}%, F1={ft['f1_score']*100:.2f}%, "
            f"ROC-AUC={ft['roc_auc']:.4f}, PR-AUC={ft['pr_auc']:.4f} "
            f"(TN={ft['tn']:,}, FP={ft['fp']:,}, FN={ft['fn']:,}, TP={ft['tp']:,})."
        )

    if fedprox_csv_path.exists():
        fp_table = pd.read_csv(fedprox_csv_path)
        fmt_fp = fp_table[["Experiment", "Partition", "Mu", "Val_Loss", "accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"]].copy()
        fmt_fp.columns = ["Experiment", "Partition", "μ", "Val MSE", "Accuracy", "Precision", "Recall", "F1-Score", "FPR", "ROC-AUC", "PR-AUC"]
        for pc in ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]:
            fmt_fp[pc] = fmt_fp[pc].apply(lambda x: f"{x*100:.2f}%")
        fmt_fp["Val MSE"] = fmt_fp["Val MSE"].apply(lambda x: f"{x:.6f}")
        fmt_fp["ROC-AUC"] = fmt_fp["ROC-AUC"].apply(lambda x: f"{x:.4f}")
        fmt_fp["PR-AUC"] = fmt_fp["PR-AUC"].apply(lambda x: f"{x:.4f}")
        st.dataframe(fmt_fp, use_container_width=True, hide_index=True)

    # Convergence Comparison Charts
    c_conv1, c_conv2 = st.columns(2, gap="medium")
    with c_conv1:
        st.plotly_chart(
            plot_fedprox_convergence(fp_exps, loss_key="val_loss", title="Validation Loss vs. Communication Rounds"),
            use_container_width=True,
        )
    with c_conv2:
        st.plotly_chart(
            plot_fedprox_convergence(fp_exps, loss_key="mean_recon_loss", title="Client Reconstruction Loss vs. Rounds"),
            use_container_width=True,
        )

    st.plotly_chart(plot_fedprox_client_losses(fp_exps), use_container_width=True)

    # ── Unified FL Algorithm Comparison (FedAvg vs. FedProx vs. SCAFFOLD) ──
    fl_comp_json = BASE_DIR / "results" / "fl_algorithm_comparison" / "fl_comparison_results.json"
    fl_comp_csv = BASE_DIR / "results" / "fl_algorithm_comparison" / "fl_comparison_table.csv"
    if fl_comp_json.exists() and fl_comp_csv.exists():
        st.markdown("### Unified Non-IID Mitigation: FedAvg vs. FedProx vs. SCAFFOLD (Option-I Control Variates)")
        with open(fl_comp_json, "r", encoding="utf-8") as f:
            fl_data = json.load(f)
        fl_cfg = fl_data.get("config", {})
        st.caption(
            f"Controlled comparison ({fl_cfg.get('train_samples', 20000):,} benign train, "
            f"{fl_cfg.get('val_samples', 10000):,} benign val, {fl_cfg.get('eval_samples', 1000):,} eval flows, "
            f"{fl_cfg.get('rounds', 15)} rounds, seed={fl_cfg.get('seed', 42)})."
        )
        fl_df = pd.read_csv(fl_comp_csv)
        fmt_fl = fl_df[["Experiment", "Partition", "Algorithm", "Val_Loss", "accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc", "Wall_Clock_Sec"]].copy()
        fmt_fl.columns = ["Experiment", "Partition", "Algorithm", "Val MSE", "Accuracy", "Precision", "Recall", "F1-Score", "FPR", "ROC-AUC", "PR-AUC", "Wall Time"]
        for pc in ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]:
            fmt_fl[pc] = fmt_fl[pc].apply(lambda x: f"{x*100:.2f}%")
        fmt_fl["Val MSE"] = fmt_fl["Val MSE"].apply(lambda x: f"{x:.6f}")
        fmt_fl["ROC-AUC"] = fmt_fl["ROC-AUC"].apply(lambda x: f"{x:.4f}")
        fmt_fl["PR-AUC"] = fmt_fl["PR-AUC"].apply(lambda x: f"{x:.4f}")
        fmt_fl["Wall Time"] = fmt_fl["Wall Time"].apply(lambda x: f"{x:.2f}s")
        st.dataframe(fmt_fl, use_container_width=True, hide_index=True)

    # ── Standardized Threshold Calibration & Validation Error Distribution ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Threshold Calibration & Benign Validation Error Distribution")
    calib_payload = load_calibrated_thresholds()
    calib_models = calib_payload.get("models", {})
    if calib_models:
        st.info(
            "**Zero-Leakage Calibration Policy:** All decision thresholds (τ) are calibrated exclusively on "
            f"**{calib_payload.get('validation_records', 242346):,} strictly benign validation flows** "
            f"(`val_labels == 0`) at the **{calib_payload.get('default_percentile', 99.0):g}th percentile** "
            "of per-record MSE (`mean((x_f32 - recon_f32)^2)` in float64). Test data and attack labels are never accessed."
        )

        # Map test anomalous predictions from benchmark confusion matrices (TP + FP)
        test_anom_map = {}
        for row in MODEL_COMPARISON_DATA:
            test_anom_map[row["Model"]] = int(row["TP"]) + int(row["FP"])
        if "noniid_fedprox_0.001" in fp_exps:
            fp_001 = fp_exps["noniid_fedprox_0.001"]
            ev_fp = fp_001.get("full_test_evaluation", fp_001["evaluation"])
            if "tp" in ev_fp and "fp" in ev_fp:
                test_anom_map["Non-IID FedProx (μ=0.001)"] = int(ev_fp["tp"]) + int(ev_fp["fp"])

        calib_rows = []
        for m_key, m_info in calib_models.items():
            calib_rows.append({
                "Model": m_key,
                "Calibration Method": m_info["calibration_method"],
                "Percentile": f"{m_info['percentile']:g}%",
                "Benign Val Samples": f"{m_info['validation_records']:,}",
                "Calibrated Threshold (τ)": f"{m_info['threshold']:.12e}",
                "Val FPR": f"{m_info['validation_false_positive_rate']*100:.4f}%",
                "Test Anomalies Flagged (TP+FP)": (
                    f"{test_anom_map[m_key]:,}" if m_key in test_anom_map else "See Live / Eval"
                ),
            })
        st.dataframe(pd.DataFrame(calib_rows), use_container_width=True, hide_index=True)

        sel_calib_model = st.selectbox(
            "Inspect Benign Validation Error Distribution for Model",
            options=list(calib_models.keys()),
            key="calib_dist_model_select",
        )
        st.plotly_chart(
            plot_validation_error_distribution(calib_models[sel_calib_model], sel_calib_model),
            use_container_width=True,
        )

    # ── Genuine Non-IID Client Distribution & 30-Round Training History ──
    noniid_dir = BASE_DIR / "models" / "federated_44" / "noniid_fedavg"
    part_meta_path = noniid_dir / "partitions" / "partition_metadata.json"
    hist_path = noniid_dir / "noniid_fedavg_history.json"
    if part_meta_path.exists() and hist_path.exists():
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Genuine Non-IID FedAvg: 5-Client Distribution & 30-Round Training History")
        with open(part_meta_path, "r", encoding="utf-8") as f:
            pmeta = json.load(f)
        with open(hist_path, "r", encoding="utf-8") as f:
            nhist = json.load(f)

        client_rows = []
        for cs in pmeta["client_stats"]:
            top_feats = ", ".join(f"{k}: {v:.3f}" for k, v in list(cs["top_mean_features"].items())[:3])
            client_rows.append({
                "Client": f"Client {cs['client_id']}",
                "Benign Samples": f"{cs['sample_count']:,}",
                "Proportion": f"{cs['proportion']*100:.2f}%",
                "Overall Mean": f"{cs['overall_feature_mean']:.4f}",
                "Overall Std": f"{cs['overall_feature_std']:.4f}",
                "Dominant Features (Mean)": top_feats,
            })
        st.dataframe(pd.DataFrame(client_rows), use_container_width=True, hide_index=True)

        st.plotly_chart(plot_noniid_training_history(nhist), use_container_width=True)
