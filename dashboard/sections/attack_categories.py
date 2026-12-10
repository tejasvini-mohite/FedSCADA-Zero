"""
Section 3: Dynamic Attack Category & Zero-Day Analysis
Dynamically evaluates all discovered Edge-IIoTset attack categories across
Centralized, IID FedAvg, and Non-IID FedAvg Autoencoders using actual predictions.
"""
import html
import io
import json
import pandas as pd
import streamlit as st

from dashboard.config.app_config import MODEL_CONFIGS
from dashboard.config.theme import render_ai_banner, render_section_header, render_kpi
from dashboard.data.attack_category_eval import evaluate_attack_categories
from dashboard.data.benchmark_data import ATTACK_REFERENCE_TAXONOMY
from dashboard.data.zeroday_experiment import load_zeroday_results
from dashboard.visualizations.plots import (
    plot_attack_categories_recall,
    plot_missed_attacks_bar,
    plot_category_mse_vs_threshold,
    plot_category_sample_distribution,
    plot_confusion_matrix,
    plot_zeroday_roc_curves,
    plot_zeroday_pr_curves,
    plot_zeroday_model_comparison,
)


def render_attack_categories_section():
    """Renders the fully dynamic Attack Category & Zero-Day Analysis section."""
    render_section_header(
        "Dynamic Attack Category & Zero-Day Breakdown",
        "Actual model predictions across discovered attack categories using calibrated Autoencoder thresholds"
    )
    render_ai_banner(
        "zeroday_radar_1794847612964.jpg",
        "Held-Out Zero-Day & Protocol-Family Threat Radar",
        "ZERO-DAY EVALUATION",
        "Evaluates <b style='color:#00f5d4;'>benign-only trained Autoencoders</b> against <b style='color:#f72585;'>held-out attack categories</b> "
        "across TCP, Modbus/MQTT, and UDP signatures using continuous reconstruction MSE.",
        accent="#f72585",
    )

    try:
        zd_payload = load_zeroday_results()
    except Exception:
        zd_payload = None

    # Model Selector & Dynamic Category Evaluation
    ctrl_c1, ctrl_c2 = st.columns([1.2, 1.5], gap="medium")
    with ctrl_c1:
        selected_cat_model = st.selectbox(
            "Select Autoencoder Model for Category Diagnostics:",
            options=list(MODEL_CONFIGS.keys()),
            index=1,
            key="cat_eval_model_select",
        )
    with ctrl_c2:
        heldout_opts = list(zd_payload["experiments"].keys()) if zd_payload else ["TCP SYN / RST Floods & Scans"]
        selected_heldout = st.selectbox(
            "Active Held-Out Zero-Day Category (from Experiment Config):",
            options=heldout_opts,
            index=0,
            key="zd_family_select",
        )

    try:
        with st.spinner("Evaluating trained Autoencoders across discovered attack categories..."):
            eval_res = evaluate_attack_categories(heldout_family=selected_heldout)
    except Exception as exc:
        st.error(f"Dynamic attack category evaluation failed: {exc}")
        return

    wide_df = eval_res["wide_df"]
    per_model_df = eval_res["per_model_df"]
    sel_df = per_model_df[per_model_df["Model_Name"] == selected_cat_model].copy()
    sel_thresh = float(MODEL_CONFIGS[selected_cat_model]["threshold"])

    total_atk = int(sel_df["Total_Samples"].sum())
    total_det = int(sel_df["Detected_Samples"].sum())
    total_miss = int(sel_df["Missed_Samples"].sum())
    overall_rec = (total_det / max(1, total_atk)) * 100.0
    mean_mse_all = float(sel_df["Average_MSE"].mean())

    # Top Dynamic KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Discovered Categories", f"{len(eval_res['discovered_categories'])} Families", eval_res["category_source"][:28], color="cyan")
    with c2:
        render_kpi("Evaluated Attack Flows", f"{total_atk:,}", f"Detected: {total_det:,} | Missed: {total_miss:,}", color="blue")
    with c3:
        render_kpi("Overall Attack Recall", f"{overall_rec:.2f}%", f"Model: {selected_cat_model[:20]}", color="green")
    with c4:
        render_kpi("Mean Attack MSE", f"{mean_mse_all:.4f}", f"Threshold τ: {sel_thresh:.2e}", color="pink")

    st.markdown("<br>", unsafe_allow_html=True)

    # Explanation of Category Discovery
    st.markdown(
        f"""
        <div class="cyber-alert info" style="margin-bottom: 16px;">
            <b>Dynamic Category Discovery ({html.escape(eval_res['category_source'])}):</b>
            Discovered <b>{len(eval_res['discovered_categories'])}</b> attack categories across
            <b>{eval_res['total_attack_samples']:,}</b> verified 44-feature held-out attack flows
            (<code>{', '.join(eval_res['discovered_categories'])}</code>).
            Per-row <code>Attack_type</code> string labels (14 classes) are absent in the handover archive; therefore,
            categories are dynamically derived from protocol signatures without forcing a 14-row count.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Chart A & B: Cross-Model Detection Recall
    fig_cat = plot_attack_categories_recall(wide_df)
    st.plotly_chart(fig_cat, use_container_width=True)

    # Chart C & E: Missed Attacks & Sample Distribution
    c_miss, c_dist = st.columns(2, gap="medium")
    with c_miss:
        st.plotly_chart(plot_missed_attacks_bar(sel_df, selected_cat_model), use_container_width=True)
    with c_dist:
        st.plotly_chart(plot_category_sample_distribution(sel_df), use_container_width=True)

    # Chart D: Reconstruction Error vs Threshold
    st.plotly_chart(plot_category_mse_vs_threshold(sel_df, sel_thresh, selected_cat_model), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Dynamic Attack Category Details Table + CSV & JSON Export
    t_head_col, btn_csv_col, btn_json_col = st.columns([2.2, 1, 1])
    with t_head_col:
        st.markdown(f"### Dynamic Category Performance Table — {html.escape(selected_cat_model)}")
    with btn_csv_col:
        csv_buf = io.StringIO()
        per_model_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv_buf.getvalue(),
            file_name="dynamic_attack_category_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with btn_json_col:
        json_str = json.dumps(per_model_df.to_dict(orient="records"), indent=2)
        st.download_button(
            label="📥 Download JSON",
            data=json_str,
            file_name="dynamic_attack_category_results.json",
            mime="application/json",
            use_container_width=True,
        )

    cat_filter = st.multiselect(
        "Filter Attack Categories:",
        options=eval_res["discovered_categories"],
        default=eval_res["discovered_categories"],
        key="cat_table_filter",
    )
    filtered_sel = sel_df[sel_df["Attack_Category"].isin(cat_filter)].copy()

    display_df = filtered_sel[[
        "Attack_Category", "Training_Status", "Total_Samples", "Detected_Samples",
        "Missed_Samples", "Recall", "FNR", "Average_MSE", "Model_Name"
    ]].copy()
    display_df.columns = [
        "Attack Category", "Training Status", "Test Samples", "Detected",
        "Missed", "Recall", "FNR", "Average MSE", "Model"
    ]
    display_df["Test Samples"] = display_df["Test Samples"].apply(lambda x: f"{int(x):,}")
    display_df["Detected"] = display_df["Detected"].apply(lambda x: f"{int(x):,}")
    display_df["Missed"] = display_df["Missed"].apply(lambda x: f"{int(x):,}")
    display_df["Recall"] = display_df["Recall"].apply(lambda x: f"{x*100:.2f}%")
    display_df["FNR"] = display_df["FNR"].apply(lambda x: f"{x*100:.2f}%")
    display_df["Average MSE"] = display_df["Average MSE"].apply(lambda x: f"{x:.6f}")

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    with st.expander("📖 Reference Attack Mechanism Taxonomy (Descriptive Metadata Only)", expanded=False):
        st.dataframe(pd.DataFrame(ATTACK_REFERENCE_TAXONOMY), use_container_width=True, hide_index=True)

    # ── Controlled Held-Out Attack Family Zero-Day Experiment ────────────────
    st.markdown("<hr style='border-color: rgba(58, 134, 255, 0.25); margin: 28px 0;'>", unsafe_allow_html=True)
    st.markdown("### Controlled Held-Out Zero-Day Attack Experiment (Actual Model Execution)")

    if zd_payload is None:
        st.warning("Controlled Zero-Day Experiment results not loaded. Run scripts/run_zeroday_experiment.py.")
        return

    lv = zd_payload["leakage_verification"]
    fc = zd_payload["federated_config"]

    st.markdown(
        f"""
        <div class="cyber-alert success" style="margin-bottom: 16px;">
            <b>Held-Out Exclusion &amp; Anti-Leakage Verified:</b>
            All attack families were completely excluded from benign-only training
            (<b>{lv['train_samples']:,}</b> benign flows, <code>0</code> attacks) and threshold calibration
            (<b>{lv['val_samples']:,}</b> benign validation flows, <code>0</code> attacks; 99th-percentile &tau;).
            Federated models trained across <b>{fc['num_clients']} simulated clients</b> over <b>{fc['communication_rounds']} FedAvg rounds</b>
            (seed={zd_payload['random_seed']}).
        </div>
        """,
        unsafe_allow_html=True,
    )

    exp_fam = zd_payload["experiments"][selected_heldout]
    selected_cm_model = st.selectbox(
        "Select Model for Zero-Day Confusion Matrix & Subset Breakdown:",
        options=list(exp_fam["models"].keys()),
        index=1,
        key="zd_cm_model_select",
    )

    zk1, zk2, zk3, zk4 = st.columns(4)
    with zk1:
        render_kpi("Training (Benign Only)", f"{lv['train_samples']:,}", "0 Held-Out / 0 Attacks", color="green")
    with zk2:
        render_kpi("Validation (Benign Only)", f"{lv['val_samples']:,}", "99th Percentile τ Basis", color="cyan")
    with zk3:
        render_kpi("Held-Out Zero-Day Flows", f"{exp_fam['heldout_samples']:,}", selected_heldout, color="pink")
    with zk4:
        render_kpi("Other Unseen + Benign", f"{exp_fam['other_attack_samples'] + exp_fam['benign_test_samples']:,}", f"{exp_fam['benign_test_samples']:,} Benign | {exp_fam['other_attack_samples']:,} Other", color="blue")

    comp_rows = []
    for m_name, m_res in exp_fam["models"].items():
        zd = m_res["zero_day_vs_benign"]
        comp_rows.append({
            "Model": m_name,
            "Threshold": m_res["threshold"],
            "Accuracy": zd["accuracy"],
            "Zero-Day Precision": zd["precision"],
            "Zero-Day Recall": zd["recall"],
            "F1-Score": zd["f1_score"],
            "FPR": zd["fpr"],
            "ROC-AUC": zd["roc_auc"],
            "PR-AUC": zd["pr_auc"],
        })
    comp_df = pd.DataFrame(comp_rows)

    fmt_comp = comp_df.copy()
    fmt_comp["Threshold"] = fmt_comp["Threshold"].apply(lambda x: f"{x:.6e}")
    for pct_col in ["Accuracy", "Zero-Day Precision", "Zero-Day Recall", "F1-Score", "FPR"]:
        fmt_comp[pct_col] = fmt_comp[pct_col].apply(lambda x: f"{x*100:.2f}%")
    fmt_comp["ROC-AUC"] = fmt_comp["ROC-AUC"].apply(lambda x: f"{x:.4f}")
    fmt_comp["PR-AUC"] = fmt_comp["PR-AUC"].apply(lambda x: f"{x:.4f}")
    st.dataframe(fmt_comp, use_container_width=True, hide_index=True)

    c_comp, c_cm = st.columns([1.25, 1], gap="medium")
    with c_comp:
        st.plotly_chart(plot_zeroday_model_comparison(comp_df, selected_heldout), use_container_width=True)
    with c_cm:
        sel_m_res = exp_fam["models"][selected_cm_model]
        zd_cm = sel_m_res["zero_day_vs_benign"]
        st.plotly_chart(
            plot_confusion_matrix(
                {"TN": zd_cm["tn"], "FP": zd_cm["fp"], "FN": zd_cm["fn"], "TP": zd_cm["tp"]},
                f"{selected_cm_model} (Zero-Day)",
            ),
            use_container_width=True,
        )

    c_roc, c_pr = st.columns(2, gap="medium")
    with c_roc:
        st.plotly_chart(plot_zeroday_roc_curves(exp_fam), use_container_width=True)
    with c_pr:
        st.plotly_chart(plot_zeroday_pr_curves(exp_fam), use_container_width=True)

    b_only = sel_m_res["benign_only"]
    hd_only = sel_m_res["heldout_family_only"]
    other_res = sel_m_res["other_attacks_vs_benign"]
    all_res = sel_m_res["overall_mixed_test"]
    subset_df = pd.DataFrame([
        {"Evaluation Subset": "1. Benign Traffic Only", "Samples": b_only["samples"], "Precision": "N/A", "Recall / TNR": f"TNR {b_only['tnr']*100:.2f}%", "F1-Score": "N/A", "FPR": f"{b_only['fpr']*100:.2f}%", "ROC-AUC": "N/A", "PR-AUC": "N/A"},
        {"Evaluation Subset": f"2. Held-Out Zero-Day ({selected_heldout})", "Samples": hd_only["samples"], "Precision": f"{zd_cm['precision']*100:.2f}%", "Recall / TNR": f"{hd_only['recall']*100:.2f}%", "F1-Score": f"{zd_cm['f1_score']*100:.2f}%", "FPR": f"{zd_cm['fpr']*100:.2f}%", "ROC-AUC": f"{zd_cm['roc_auc']:.4f}", "PR-AUC": f"{zd_cm['pr_auc']:.4f}"},
        {"Evaluation Subset": "3. Other Unseen Attack Families vs Benign", "Samples": other_res["samples"], "Precision": f"{other_res['precision']*100:.2f}%", "Recall / TNR": f"{other_res['recall']*100:.2f}%", "F1-Score": f"{other_res['f1_score']*100:.2f}%", "FPR": f"{other_res['fpr']*100:.2f}%", "ROC-AUC": f"{other_res['roc_auc']:.4f}", "PR-AUC": f"{other_res['pr_auc']:.4f}"},
        {"Evaluation Subset": "4. Overall Mixed Test Set", "Samples": all_res["samples"], "Precision": f"{all_res['precision']*100:.2f}%", "Recall / TNR": f"{all_res['recall']*100:.2f}%", "F1-Score": f"{all_res['f1_score']*100:.2f}%", "FPR": f"{all_res['fpr']*100:.2f}%", "ROC-AUC": f"{all_res['roc_auc']:.4f}", "PR-AUC": f"{all_res['pr_auc']:.4f}"},
    ])
    st.markdown(f"#### Subset Breakdown — {html.escape(selected_cm_model)} (Threshold τ = `{sel_m_res['threshold']:.6e}`)")
    st.dataframe(subset_df, use_container_width=True, hide_index=True)
    st.caption(zd_payload["family_partitioning_note"] + " Note: The Autoencoder is an unsupervised anomaly detector flagging deviations from benign traffic, not a multi-class attack classifier.")
