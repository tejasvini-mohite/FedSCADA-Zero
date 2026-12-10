"""
Plotly visualization builders for the Federated Learning Cybersecurity Dashboard.
Provides interactive, luminous charts with a vibrant dark navy cybersecurity palette.
"""
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd

# Vibrant Cybersecurity Palette
COLOR_CYAN = "#00f5d4"
COLOR_BLUE = "#3a86ff"
COLOR_PINK = "#f72585"
COLOR_PURPLE = "#7209b7"
COLOR_GREEN = "#10b981"
COLOR_AMBER = "#ffbe0b"
COLOR_RED = "#ff3366"
CYBER_GRID = "rgba(58, 134, 255, 0.18)"

def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Applies unified dark theme styling with high contrast and readable text."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=15, color="#ffffff", family="Plus Jakarta Sans"),
            x=0.02,
            y=0.95
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10, 20, 48, 0.7)",
        font=dict(color="#e2e8f0", family="Plus Jakarta Sans"),
        height=height,
        margin=dict(l=48, r=24, t=64, b=44),
        legend=dict(
            bgcolor="rgba(8, 16, 38, 0.85)",
            bordercolor="rgba(0, 245, 212, 0.3)",
            borderwidth=1,
            font=dict(size=11, color="#ffffff")
        ),
        xaxis=dict(
            gridcolor=CYBER_GRID,
            linecolor="rgba(58, 134, 255, 0.4)",
            tickfont=dict(size=11, color="#cbd5e1")
        ),
        yaxis=dict(
            gridcolor=CYBER_GRID,
            linecolor="rgba(58, 134, 255, 0.4)",
            tickfont=dict(size=11, color="#cbd5e1")
        )
    )
    return fig


def plot_model_comparison_bar(df: pd.DataFrame) -> go.Figure:
    """Creates a multi-metric comparative bar chart across models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    models = df["Model"].tolist()

    fig = go.Figure()
    colors = [COLOR_BLUE, COLOR_CYAN, COLOR_PINK]

    for i, model in enumerate(models):
        row = df[df["Model"] == model].iloc[0]
        values = [row[m] * 100 for m in metrics]
        fig.add_trace(go.Bar(
            name=model,
            x=metrics,
            y=values,
            marker=dict(
                color=colors[i % len(colors)],
                line=dict(color="#ffffff", width=1)
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
            textfont=dict(color="#ffffff", size=11, family="Plus Jakarta Sans")
        ))

    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Score (%)", range=[0, 108]),
        xaxis=dict(title="Evaluation Metric")
    )
    return apply_chart_theme(fig, "Model Performance Benchmark Comparison (%)")


def plot_noniid_training_history(nhist: dict) -> go.Figure:
    """Plots genuine 30-round Non-IID FedAvg training and benign validation MSE convergence."""
    rounds = nhist.get("rounds", [])
    train_mse = nhist.get("mean_client_loss", [])
    val_mse = nhist.get("val_loss", [])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rounds,
        y=train_mse,
        mode="lines+markers",
        name="Mean Client Train MSE",
        line=dict(color=COLOR_CYAN, width=2.5),
        marker=dict(size=6, color=COLOR_CYAN),
    ))
    fig.add_trace(go.Scatter(
        x=rounds,
        y=val_mse,
        mode="lines+markers",
        name="Benign Validation MSE",
        line=dict(color=COLOR_PINK, width=2.5),
        marker=dict(size=6, color=COLOR_PINK),
    ))
    fig.update_layout(
        xaxis=dict(title="Communication Round"),
        yaxis=dict(title="Reconstruction MSE", type="log"),
    )
    return apply_chart_theme(fig, "Genuine Non-IID FedAvg: 30-Round Convergence (Log MSE)", height=360)


def plot_model_radar_comparison(df: pd.DataFrame = None) -> go.Figure:
    """Generates a multi-metric radar chart dynamically from verified model evaluation results."""
    if df is None:
        from dashboard.data.benchmark_data import get_model_comparison_df
        df = get_model_comparison_df()

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    fig = go.Figure()
    palette = [
        (COLOR_BLUE, "rgba(58, 134, 255, 0.20)"),
        (COLOR_CYAN, "rgba(0, 245, 212, 0.22)"),
        (COLOR_PINK, "rgba(247, 37, 133, 0.20)"),
        (COLOR_GREEN, "rgba(16, 185, 129, 0.20)"),
    ]

    for i, row in df.reset_index(drop=True).iterrows():
        line_col, fill_col = palette[i % len(palette)]
        vals = [float(row[m]) * 100.0 for m in metrics]
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=metrics + [metrics[0]],
            fill="toself",
            name=str(row["Model"]),
            line=dict(color=line_col, width=2.2),
            fillcolor=fill_col,
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(10, 20, 48, 0.55)",
            radialaxis=dict(visible=True, range=[0, 105], gridcolor=CYBER_GRID, tickfont=dict(color="#cbd5e1", size=10)),
            angularaxis=dict(gridcolor=CYBER_GRID, tickfont=dict(color="#ffffff", size=11)),
        ),
    )
    return apply_chart_theme(fig, "IID vs. Non-IID Multi-Metric Radar Profile (%)", height=420)


def plot_confusion_matrix(cm_data: dict, model_name: str) -> go.Figure:
    """Renders a high-contrast annotated confusion matrix heatmap."""
    z = [
        [cm_data["TN"], cm_data["FP"]],
        [cm_data["FN"], cm_data["TP"]]
    ]
    x_labels = ["Predicted Normal (0)", "Predicted Attack (1)"]
    y_labels = ["Actual Normal (0)", "Actual Attack (1)"]

    text = [
        [f"<b>TN</b>: {cm_data['TN']:,}<br><span style='font-size:10px;'>({cm_data['TN']/(cm_data['TN']+cm_data['FP'])*100:.1f}%)</span>",
         f"<b>FP</b>: {cm_data['FP']:,}<br><span style='font-size:10px;'>({cm_data['FP']/(cm_data['TN']+cm_data['FP'])*100:.2f}%)</span>"],
        [f"<b>FN</b>: {cm_data['FN']:,}<br><span style='font-size:10px;'>({cm_data['FN']/(cm_data['FN']+cm_data['TP'])*100:.1f}%)</span>",
         f"<b>TP</b>: {cm_data['TP']:,}<br><span style='font-size:10px;'>({cm_data['TP']/(cm_data['FN']+cm_data['TP'])*100:.1f}%)</span>"]
    ]

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=13, color="#ffffff", family="Plus Jakarta Sans"),
        colorscale=[[0, "#08122c"], [0.5, "#0b3c6d"], [1.0, "#00f5d4"]],
        showscale=False
    ))

    fig.update_layout(
        xaxis=dict(side="bottom"),
        yaxis=dict(autorange="reversed")
    )
    return apply_chart_theme(fig, f"Confusion Matrix: {model_name}", height=340)


def plot_attack_categories_recall(df: pd.DataFrame) -> go.Figure:
    """Creates a horizontal bar chart comparing category-wise recall."""
    df_sorted = df.sort_values(by="Centralized_Recall", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df_sorted["Category"],
        x=df_sorted["Centralized_Recall"] * 100,
        name="Centralized Baseline",
        orientation="h",
        marker_color=COLOR_BLUE
    ))
    fig.add_trace(go.Bar(
        y=df_sorted["Category"],
        x=df_sorted["IID_FedAvg_Recall"] * 100,
        name="IID FedAvg",
        orientation="h",
        marker_color=COLOR_CYAN
    ))
    fig.add_trace(go.Bar(
        y=df_sorted["Category"],
        x=df_sorted["NonIID_FedAvg_Recall"] * 100,
        name="Non-IID FedAvg Recovery",
        orientation="h",
        marker_color=COLOR_PINK
    ))

    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Attack Detection Rate / Recall (%)", range=[0, 105]),
        yaxis=dict(title="")
    )
    return apply_chart_theme(fig, f"{len(df_sorted)} Discovered Attack Categories: Detection Recall (%)", height=420)


def plot_missed_attacks_bar(cat_model_df: pd.DataFrame, model_name: str) -> go.Figure:
    """Plots missed attack counts and FNR (%) per attack category for the selected model."""
    df_sorted = cat_model_df.sort_values(by="Missed_Samples", ascending=True)
    fig = go.Figure(go.Bar(
        y=df_sorted["Attack_Category"],
        x=df_sorted["Missed_Samples"],
        orientation="h",
        marker_color=COLOR_PINK,
        text=df_sorted.apply(lambda r: f"{int(r['Missed_Samples'])} missed ({r['FNR']*100:.2f}% FNR)", axis=1),
        textposition="outside",
    ))
    fig.update_layout(
        xaxis=dict(title="Missed Attack Samples (False Negatives)"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_chart_theme(fig, f"Missed Attack Analysis — {model_name}", height=360)


def plot_category_mse_vs_threshold(cat_model_df: pd.DataFrame, threshold: float, model_name: str) -> go.Figure:
    """Compares average and median reconstruction MSE across attack categories against threshold τ."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cat_model_df["Attack_Category"],
        y=cat_model_df["Average_MSE"],
        name="Average MSE",
        marker_color=COLOR_CYAN,
    ))
    fig.add_trace(go.Bar(
        x=cat_model_df["Attack_Category"],
        y=cat_model_df["Median_MSE"],
        name="Median MSE",
        marker_color=COLOR_BLUE,
    ))
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color=COLOR_AMBER,
        annotation_text=f"Threshold τ = {threshold:.2e}",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="group",
        xaxis=dict(title=""),
        yaxis=dict(title="Reconstruction Error (MSE)", type="log"),
    )
    return apply_chart_theme(fig, f"Reconstruction Error vs. Threshold τ — {model_name}", height=380)


def plot_category_sample_distribution(cat_model_df: pd.DataFrame) -> go.Figure:
    """Displays actual evaluated sample counts per discovered attack category."""
    fig = go.Figure(go.Bar(
        x=cat_model_df["Attack_Category"],
        y=cat_model_df["Total_Samples"],
        marker_color=[COLOR_BLUE, COLOR_CYAN, COLOR_PINK][:len(cat_model_df)] if len(cat_model_df) <= 3 else COLOR_CYAN,
        text=cat_model_df["Total_Samples"].apply(lambda v: f"{int(v):,}"),
        textposition="outside",
    ))
    fig.update_layout(
        xaxis=dict(title=""),
        yaxis=dict(title="Evaluated Attack Flows"),
        showlegend=False,
    )
    return apply_chart_theme(fig, "Attack Sample Distribution by Discovered Category", height=360)


def plot_robustness_noise(df: pd.DataFrame) -> go.Figure:
    """Plots Recall vs FPR trade-off across noise levels to illustrate false-alarm drift."""
    fig = go.Figure()

    models = df["Model"].unique()
    styles = {
        "Centralized Autoencoder": (COLOR_BLUE, "solid"),
        "IID Federated FedAvg": (COLOR_CYAN, "dash"),
        "Non-IID FedAvg Recovery": (COLOR_PINK, "dot"),
        "Non-IID FedProx (μ=0.001)": (COLOR_GREEN, "dashdot"),
    }

    for model in models:
        m_df = df[df["Model"] == model]
        color, dash = styles.get(model, (COLOR_BLUE, "solid"))

        # FPR trace
        fig.add_trace(go.Scatter(
            x=m_df["Noise_Level"],
            y=m_df["FPR"] * 100,
            mode="lines+markers",
            name=f"{model} (FPR %)",
            line=dict(color=COLOR_RED, dash=dash, width=2.5),
            marker=dict(size=8, symbol="x")
        ))

        # Recall trace
        fig.add_trace(go.Scatter(
            x=m_df["Noise_Level"],
            y=m_df["Recall"] * 100,
            mode="lines+markers",
            name=f"{model} (Recall %)",
            line=dict(color=color, dash=dash, width=2.5),
            marker=dict(size=8)
        ))

    fig.update_layout(
        yaxis=dict(title="Rate (%)", range=[0, 105]),
        xaxis=dict(title="Gaussian Noise Perturbation Level")
    )
    return apply_chart_theme(fig, "Noise Robustness: Recall vs. False Positive Rate (FPR)", height=410)


def plot_robustness_metrics_curves(df: pd.DataFrame, model_name: str) -> go.Figure:
    """Plots Accuracy, Precision, Recall, and F1-Score versus noise level for a selected model."""
    m_df = df[df["Model"] == model_name]
    fig = go.Figure()
    for metric, col in [("Accuracy", COLOR_BLUE), ("Precision", COLOR_GREEN), ("Recall", COLOR_CYAN), ("F1-Score", COLOR_PINK)]:
        fig.add_trace(go.Scatter(
            x=m_df["Noise_Level"],
            y=m_df[metric] * 100.0,
            mode="lines+markers",
            name=metric,
            line=dict(color=col, width=2.5),
            marker=dict(size=8),
        ))
    fig.update_layout(
        yaxis=dict(title="Score (%)", range=[0, 105]),
        xaxis=dict(title="Gaussian Noise Perturbation Level"),
    )
    return apply_chart_theme(fig, f"Accuracy, Precision, Recall & F1 vs. Noise — {model_name}", height=400)


def plot_robustness_fpr_comparison(df: pd.DataFrame) -> go.Figure:
    """Plots False Positive Rate (FPR %) versus noise level across all available models."""
    fig = go.Figure()
    color_map = {
        "Centralized Autoencoder": COLOR_BLUE,
        "IID Federated FedAvg": COLOR_CYAN,
        "Non-IID FedAvg Recovery": COLOR_PINK,
        "Non-IID FedProx (μ=0.001)": COLOR_GREEN,
    }
    for model in df["Model"].unique():
        m_df = df[df["Model"] == model]
        fig.add_trace(go.Scatter(
            x=m_df["Noise_Level"],
            y=m_df["FPR"] * 100.0,
            mode="lines+markers",
            name=model,
            line=dict(color=color_map.get(model, COLOR_CYAN), width=2.5),
            marker=dict(size=8),
        ))
    fig.update_layout(
        yaxis=dict(title="False Positive Rate (%)", range=[0, 105]),
        xaxis=dict(title="Gaussian Noise Perturbation Level"),
    )
    return apply_chart_theme(fig, "False Positive Rate (FPR %) vs. Noise Level Across Models", height=400)


def plot_robustness_mse_vs_noise(df: pd.DataFrame) -> go.Figure:
    """Plots Average Reconstruction Error (MSE) versus noise level across all available models."""
    fig = go.Figure()
    color_map = {
        "Centralized Autoencoder": COLOR_BLUE,
        "IID Federated FedAvg": COLOR_CYAN,
        "Non-IID FedAvg Recovery": COLOR_PINK,
        "Non-IID FedProx (μ=0.001)": COLOR_GREEN,
    }
    for model in df["Model"].unique():
        m_df = df[df["Model"] == model]
        fig.add_trace(go.Scatter(
            x=m_df["Noise_Level"],
            y=m_df["Average_MSE"],
            mode="lines+markers",
            name=model,
            line=dict(color=color_map.get(model, COLOR_CYAN), width=2.5),
            marker=dict(size=8),
        ))
    fig.update_layout(
        yaxis=dict(title="Average Reconstruction Error (MSE)", type="log"),
        xaxis=dict(title="Gaussian Noise Perturbation Level"),
    )
    return apply_chart_theme(fig, "Reconstruction Error (MSE) vs. Gaussian Noise Level", height=410)


def plot_comm_method_comparison(summary_df: pd.DataFrame) -> go.Figure:
    """Compare total measured serialized communication volume (MB) across FL methods."""
    fig = go.Figure()
    colors = [COLOR_CYAN, COLOR_BLUE, COLOR_GREEN]
    methods = summary_df["Algorithm"].tolist()
    totals_mb = summary_df["Total_Communication_MB"].tolist()
    fig.add_trace(
        go.Bar(
            x=methods,
            y=totals_mb,
            marker_color=colors[: len(methods)],
            text=[f"{v:.3f} MB" for v in totals_mb],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Total Payload: %{y:.4f} MB<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(title="Total Serialized Payload (MB)"),
        xaxis=dict(title="Federated Learning Method"),
        showlegend=False,
    )
    return apply_chart_theme(fig, "Total Measured Communication Volume Across Methods", height=370)


def plot_comm_upload_download(summary_df: pd.DataFrame) -> go.Figure:
    """Compare measured client-to-server upload vs server-to-client download payload per method."""
    fig = go.Figure()
    methods = summary_df["Algorithm"].tolist()
    up_mb = [b / (1024.0 * 1024.0) for b in summary_df["Total_Uploaded_Bytes"].tolist()]
    down_mb = [b / (1024.0 * 1024.0) for b in summary_df["Total_Downloaded_Bytes"].tolist()]
    fig.add_trace(
        go.Bar(
            name="Client Upload (Client -> Server)",
            x=methods,
            y=up_mb,
            marker_color=COLOR_BLUE,
            text=[f"{v:.3f} MB" for v in up_mb],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Server Download (Server -> Client)",
            x=methods,
            y=down_mb,
            marker_color=COLOR_CYAN,
            text=[f"{v:.3f} MB" for v in down_mb],
            textposition="auto",
        )
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Measured Serialized Payload (MB)"),
        xaxis=dict(title="Federated Learning Method"),
    )
    return apply_chart_theme(fig, "Client Upload vs. Server Download Volume", height=370)


def plot_comm_training_time(summary_df: pd.DataFrame) -> go.Figure:
    """Compare measured total training time and CPU time (seconds) across FL methods."""
    fig = go.Figure()
    methods = summary_df["Algorithm"].tolist()
    wall_s = summary_df["Total_Training_Time_Sec"].tolist()
    cpu_s = summary_df["CPU_Time_Sec"].tolist()
    fig.add_trace(
        go.Bar(
            name="Total Wall-Clock Training Time (s)",
            x=methods,
            y=wall_s,
            marker_color=COLOR_AMBER,
            text=[f"{v:.1f}s" for v in wall_s],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Process CPU Time (s)",
            x=methods,
            y=cpu_s,
            marker_color=COLOR_PINK,
            text=[f"{v:.1f}s" for v in cpu_s],
            textposition="auto",
        )
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Time (seconds)"),
        xaxis=dict(title="Federated Learning Method"),
    )
    return apply_chart_theme(fig, "Measured Training Wall-Clock vs. CPU Time", height=380)


def plot_comm_vs_performance(summary_df: pd.DataFrame) -> go.Figure:
    """Scatter plot of total communication volume (MB) vs evaluation ROC-AUC and F1."""
    fig = go.Figure()
    colors = [COLOR_CYAN, COLOR_BLUE, COLOR_GREEN]
    label_offsets = [
        (0, -34, "center"),
        (-105, 30, "right"),
        (105, -24, "left"),
    ]
    for idx, row in summary_df.reset_index(drop=True).iterrows():
        color = colors[idx % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=[row["Total_Communication_MB"]],
                y=[row["Eval_ROC_AUC"]],
                mode="markers",
                name=row["Algorithm"],
                marker=dict(
                    size=max(16, min(36, float(row["Peak_Memory_MB"]) * 0.45)),
                    color=color,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                hovertemplate=(
                    f"<b>{row['Algorithm']}</b><br>"
                    f"Total Payload: {row['Total_Communication_MB']:.4f} MB<br>"
                    f"ROC-AUC: {row['Eval_ROC_AUC']:.4f}<br>"
                    f"F1-Score: {row['Eval_F1']:.4f}<br>"
                    f"Peak Memory: {row['Peak_Memory_MB']:.2f} MB<extra></extra>"
                ),
            )
        )
        ax, ay, xanchor = label_offsets[idx % len(label_offsets)]
        fig.add_annotation(
            x=float(row["Total_Communication_MB"]),
            y=float(row["Eval_ROC_AUC"]),
            text=f"<b>{row['Algorithm']}</b><br>AUC={row['Eval_ROC_AUC']:.4f}",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.2,
            arrowcolor=color,
            ax=ax,
            ay=ay,
            xanchor=xanchor,
            font=dict(size=11, color="#e2e8f0"),
            bgcolor="rgba(8, 16, 38, 0.85)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
        )
    fig.update_layout(
        xaxis=dict(title="Total Serialized Communication Volume (MB)", range=[4.6, 6.4]),
        yaxis=dict(title="Evaluation ROC-AUC", range=[0.87, 1.0]),
    )
    return apply_chart_theme(fig, "Communication Cost vs. Model Detection Performance (ROC-AUC)", height=380)


def plot_comm_round_cumulative(round_df: pd.DataFrame) -> go.Figure:
    """Plot cumulative serialized payload (MB) across communication rounds."""
    fig = go.Figure()
    color_map = {
        "IID FedAvg": COLOR_CYAN,
        "Non-IID FedAvg": COLOR_BLUE,
        "Non-IID FedProx (μ=0.001)": COLOR_GREEN,
    }
    for method, grp in round_df.groupby("Algorithm", sort=False):
        grp_sorted = grp.sort_values("Round")
        cum_mb = grp_sorted["Total_Bytes"].cumsum() / (1024.0 * 1024.0)
        fig.add_trace(
            go.Scatter(
                x=grp_sorted["Round"],
                y=cum_mb,
                mode="lines+markers",
                name=method,
                line=dict(color=color_map.get(method, COLOR_CYAN), width=2.5),
                marker=dict(size=5),
            )
        )
    fig.update_layout(
        xaxis=dict(title="Federated Communication Round"),
        yaxis=dict(title="Cumulative Serialized Payload (MB)"),
    )
    return apply_chart_theme(fig, "Cumulative Serialized Payload Across Rounds", height=360)



def plot_shap_importance(df: pd.DataFrame) -> go.Figure:
    """Plots top feature importance rankings."""
    df_sorted = df.sort_values(by="Importance_IID", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df_sorted["Feature"],
        x=df_sorted["Importance_Centralized"],
        name="Centralized Baseline",
        orientation="h",
        marker_color=COLOR_BLUE
    ))
    fig.add_trace(go.Bar(
        y=df_sorted["Feature"],
        x=df_sorted["Importance_IID"],
        name="IID FedAvg",
        orientation="h",
        marker_color=COLOR_CYAN
    ))
    fig.add_trace(go.Bar(
        y=df_sorted["Feature"],
        x=df_sorted["Importance_NonIID"],
        name="Non-IID FedAvg Recovery",
        orientation="h",
        marker_color=COLOR_PINK
    ))
    if "Importance_FedProx" in df_sorted.columns:
        fig.add_trace(go.Bar(
            y=df_sorted["Feature"],
            x=df_sorted["Importance_FedProx"],
            name="Non-IID FedProx (μ=0.001)",
            orientation="h",
            marker_color=COLOR_GREEN
        ))

    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Mean |SHAP| Value (Reconstruction MSE Attribution)"),
        yaxis=dict(title="")
    )
    return apply_chart_theme(fig, "Global Feature Importance — Mean |SHAP| Across Models", height=500)


def plot_shap_record_bar(record_df: pd.DataFrame, model_name: str, top_k: int = 10) -> go.Figure:
    """Plots top-k signed SHAP feature contributions for an individual record."""
    top_df = record_df.head(top_k).iloc[::-1]
    colors = [COLOR_PINK if v >= 0 else COLOR_CYAN for v in top_df["SHAP_Value"]]

    fig = go.Figure(go.Bar(
        y=top_df["Feature"],
        x=top_df["SHAP_Value"],
        orientation="h",
        marker_color=colors,
        customdata=top_df["Input_Value"],
        hovertemplate="<b>%{y}</b><br>SHAP φ: %{x:.6e}<br>Input: %{customdata:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1)
    fig.update_layout(
        xaxis=dict(title="SHAP Contribution φᵢ to Reconstruction MSE (+ Increases Anomaly Score)"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return apply_chart_theme(fig, f"Top {top_k} Feature Contributions ({model_name})", height=440)


def plot_shap_waterfall(
    record_df: pd.DataFrame,
    expected_value: float,
    reconstruction_error: float,
    top_k: int = 10,
) -> go.Figure:
    """Plots a SHAP Waterfall chart from expected MSE E[f(x)] to actual MSE f(x)."""
    top_df = record_df.head(top_k)
    other_sum = float(record_df.iloc[top_k:]["SHAP_Value"].sum()) if len(record_df) > top_k else 0.0

    labels = ["Base E[MSE]"] + [f"{r['Feature']} ({r['Input_Value']:.3f})" for _, r in top_df.iterrows()]
    measures = ["absolute"] + ["relative"] * len(top_df)
    values = [expected_value] + [float(v) for v in top_df["SHAP_Value"]]

    if len(record_df) > top_k:
        labels.append(f"Other {len(record_df) - top_k} features")
        measures.append("relative")
        values.append(other_sum)

    labels.append("Predicted MSE f(x)")
    measures.append("total")
    values.append(reconstruction_error)

    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        connector=dict(line=dict(color="rgba(148, 163, 184, 0.45)", width=1)),
        increasing=dict(marker=dict(color=COLOR_PINK)),
        decreasing=dict(marker=dict(color=COLOR_CYAN)),
        totals=dict(marker=dict(color=COLOR_BLUE)),
    ))
    fig.update_layout(
        xaxis=dict(title="", tickangle=-30),
        yaxis=dict(title="Reconstruction Error (MSE)"),
        showlegend=False,
    )
    return apply_chart_theme(fig, "SHAP Waterfall — Additive Decomposition of Reconstruction MSE", height=440)


def plot_shap_summary_beeswarm(explanation: dict, top_k: int = 10) -> go.Figure:
    """Plots a multi-record SHAP summary/beeswarm scatter across the top-k features."""
    global_df = explanation["global_importance_df"].head(top_k)
    top_features = list(global_df["Feature"])[::-1]
    feat_names = explanation["feature_names"]
    shap_vals = explanation["shap_values"]
    X_vals = explanation["X_records"]

    fig = go.Figure()
    rng = np.random.default_rng(42)

    for idx, feat in enumerate(top_features):
        col_i = feat_names.index(feat)
        sv_col = shap_vals[:, col_i]
        x_col = X_vals[:, col_i]
        jitter = rng.uniform(-0.18, 0.18, size=len(sv_col))

        fig.add_trace(go.Scatter(
            x=sv_col,
            y=idx + jitter,
            mode="markers",
            name=feat,
            showlegend=False,
            marker=dict(
                size=7,
                color=x_col,
                colorscale="Plasma",
                cmin=0.0,
                cmax=1.0,
                colorbar=dict(title="Feature Value") if idx == len(top_features) - 1 else None,
                showscale=(idx == len(top_features) - 1),
                opacity=0.85,
            ),
            hovertemplate=f"<b>{feat}</b><br>SHAP φ: %{{x:.6e}}<br>Input: %{{marker.color:.4f}}<extra></extra>",
        ))

    fig.add_vline(x=0.0, line_color="#94a3b8", line_width=1, line_dash="dash")
    fig.update_layout(
        xaxis=dict(title="SHAP Value φᵢ (Impact on Reconstruction MSE)"),
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(top_features))),
            ticktext=top_features,
            title="",
        ),
    )
    return apply_chart_theme(fig, f"SHAP Summary Plot ({len(X_vals)} Evaluated Records)", height=460)


def plot_communication_comparison(fl_mb: float, cent_mb: float) -> go.Figure:
    """Creates a communication payload comparison chart."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=["Federated Learning (30 Rounds, 5 Clients)", "Centralized Training (Raw Data Transferred)"],
        y=[fl_mb, cent_mb],
        marker=dict(
            color=[COLOR_CYAN, COLOR_PINK],
            line=dict(color="#ffffff", width=1)
        ),
        text=[f"<b>{fl_mb:.2f} MB</b>", f"<b>{cent_mb:.1f} MB</b>"],
        textposition="auto",
        textfont=dict(color="#ffffff", size=13)
    ))

    fig.update_layout(
        yaxis=dict(title="Total Transferred Payload (MB)", type="log"),
        xaxis=dict(title="")
    )
    return apply_chart_theme(fig, "Network Communication Payload: Federated vs. Centralized", height=380)


def plot_reconstruction_gauge(current_mse: float, threshold: float) -> go.Figure:
    """Renders an interactive speedometer gauge showing reconstruction error vs threshold."""
    max_val = max(threshold * 5, current_mse * 1.3)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=current_mse,
        number=dict(valueformat=".6e", font=dict(color="#ffffff", size=20)),
        title=dict(text="<b>Mean Reconstruction MSE vs. Threshold</b>", font=dict(color="#00f5d4", size=14)),
        gauge=dict(
            axis=dict(range=[0, max_val], tickformat=".2e", tickcolor="#cbd5e1"),
            bar=dict(color=COLOR_RED if current_mse > threshold else COLOR_GREEN, thickness=0.8),
            bgcolor="rgba(10, 20, 48, 0.7)",
            borderwidth=1,
            bordercolor="rgba(0, 245, 212, 0.3)",
            steps=[
                {"range": [0, threshold], "color": "rgba(16, 185, 129, 0.25)"},
                {"range": [threshold, max_val], "color": "rgba(255, 51, 102, 0.35)"}
            ],
            threshold=dict(
                line=dict(color=COLOR_AMBER, width=4),
                thickness=0.85,
                value=threshold
            )
        )
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=260,
        margin=dict(l=30, r=30, t=40, b=20)
    )
    return fig


def plot_live_error_distribution(errors: np.ndarray, threshold: float, is_attack: np.ndarray) -> go.Figure:
    """Plots reconstruction error distribution with threshold demarcation line."""
    fig = go.Figure()

    benign_err = errors[~is_attack]
    attack_err = errors[is_attack]

    if len(benign_err) > 0:
        fig.add_trace(go.Histogram(
            x=benign_err,
            name=f"Normal Telemetry ({len(benign_err):,})",
            marker=dict(color=COLOR_GREEN, line=dict(color="#ffffff", width=0.5)),
            opacity=0.8,
            nbinsx=40
        ))

    if len(attack_err) > 0:
        fig.add_trace(go.Histogram(
            x=attack_err,
            name=f"Anomalous / Zero-Day ({len(attack_err):,})",
            marker=dict(color=COLOR_RED, line=dict(color="#ffffff", width=0.5)),
            opacity=0.8,
            nbinsx=40
        ))

    fig.add_vline(
        x=threshold,
        line_width=3,
        line_dash="dash",
        line_color=COLOR_AMBER,
        annotation_text=f"Decision Threshold (τ = {threshold:.4e})",
        annotation_position="top right",
        annotation_font=dict(color=COLOR_AMBER, size=11, family="Plus Jakarta Sans")
    )

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(title="Mean Squared Reconstruction Error (MSE)"),
        yaxis=dict(title="Sample Frequency")
    )
    return apply_chart_theme(fig, "Reconstruction Error Distribution vs. Decision Boundary (τ)", height=360)


def plot_detection_donut(normal_count: int, attack_count: int) -> go.Figure:
    """Creates a high-contrast donut status chart for live detection predictions."""
    fig = go.Figure(data=[go.Pie(
        labels=["Normal (Benign)", "Anomalous (Attack)"],
        values=[normal_count, attack_count],
        hole=0.62,
        marker=dict(
            colors=[COLOR_GREEN, COLOR_RED],
            line=dict(color="#060b18", width=2)
        ),
        textinfo="label+percent",
        textfont=dict(size=12, color="#ffffff", family="Plus Jakarta Sans")
    )])

    total = normal_count + attack_count
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=280,
        margin=dict(l=20, r=20, t=30, b=20),
        annotations=[dict(
            text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#94a3b8;'>Total Flows</span>",
            x=0.5, y=0.5,
            font_size=16,
            font_color="#ffffff",
            showarrow=False
        )]
    )
    return fig


def plot_zeroday_roc_curves(exp_family_data: dict) -> go.Figure:
    """Plots ROC curves across Centralized, IID, Non-IID, and FedProx models for a held-out attack family."""
    fig = go.Figure()
    color_map = {
        "Centralized Autoencoder": COLOR_BLUE,
        "IID Federated FedAvg": COLOR_CYAN,
        "Non-IID FedAvg Recovery": COLOR_PINK,
        "Non-IID FedProx (μ=0.001)": COLOR_GREEN,
    }
    for m_name, m_res in exp_family_data["models"].items():
        roc = m_res["roc_curve"]
        auc_val = m_res["zero_day_vs_benign"]["roc_auc"]
        fig.add_trace(go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name=f"{m_name} (AUC={auc_val:.4f})",
            line=dict(color=color_map.get(m_name, COLOR_AMBER), width=2.5),
        ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
        line=dict(color="#64748b", width=1, dash="dash"),
    ))
    fig.update_layout(
        xaxis=dict(title="False Positive Rate (FPR)", range=[-0.02, 1.02]),
        yaxis=dict(title="True Positive Rate (Zero-Day Recall)", range=[0, 1.05]),
    )
    return apply_chart_theme(fig, f"Zero-Day ROC Curve — {exp_family_data['heldout_family']}", height=380)


def plot_zeroday_pr_curves(exp_family_data: dict) -> go.Figure:
    """Plots Precision-Recall curves across Centralized, IID, Non-IID, and FedProx models for a held-out attack family."""
    fig = go.Figure()
    color_map = {
        "Centralized Autoencoder": COLOR_BLUE,
        "IID Federated FedAvg": COLOR_CYAN,
        "Non-IID FedAvg Recovery": COLOR_PINK,
        "Non-IID FedProx (μ=0.001)": COLOR_GREEN,
    }
    for m_name, m_res in exp_family_data["models"].items():
        pr = m_res["pr_curve"]
        pr_auc = m_res["zero_day_vs_benign"]["pr_auc"]
        fig.add_trace(go.Scatter(
            x=pr["recall"],
            y=pr["precision"],
            mode="lines",
            name=f"{m_name} (PR-AUC={pr_auc:.4f})",
            line=dict(color=color_map.get(m_name, COLOR_AMBER), width=2.5),
        ))
    fig.update_layout(
        xaxis=dict(title="Zero-Day Recall", range=[-0.02, 1.02]),
        yaxis=dict(title="Zero-Day Precision", range=[0, 1.05]),
    )
    return apply_chart_theme(fig, f"Zero-Day Precision-Recall Curve — {exp_family_data['heldout_family']}", height=380)


def plot_zeroday_model_comparison(comp_df: pd.DataFrame, heldout_family: str) -> go.Figure:
    """Plots Zero-Day Precision, Recall, F1, and FPR across the 3 models."""
    fig = go.Figure()
    metrics = ["Zero-Day Precision", "Zero-Day Recall", "F1-Score", "FPR"]
    colors = [COLOR_BLUE, COLOR_CYAN, COLOR_GREEN, COLOR_PINK]
    for metric, col in zip(metrics, colors):
        fig.add_trace(go.Bar(
            x=comp_df["Model"],
            y=comp_df[metric] * 100.0,
            name=metric,
            marker_color=col,
            text=comp_df[metric].apply(lambda v: f"{v*100:.1f}%"),
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Percentage (%)", range=[0, 115]),
        xaxis=dict(title=""),
    )
    return apply_chart_theme(fig, f"Zero-Day Model Comparison — {heldout_family}", height=340)


def plot_fedprox_convergence(experiments: dict, loss_key: str = "val_loss", title: str = "FedAvg vs. FedProx Convergence") -> go.Figure:
    """Plots communication-round loss trajectories across IID FedAvg, Non-IID FedAvg, and FedProx."""
    fig = go.Figure()
    palette = {
        "iid_fedavg": COLOR_CYAN,
        "noniid_fedavg": COLOR_PINK,
        "noniid_fedprox_0.001": COLOR_GREEN,
        "noniid_fedprox_0.01": COLOR_BLUE,
        "noniid_fedprox_0.1": COLOR_AMBER,
    }
    for exp_id, exp_data in experiments.items():
        hist = exp_data["history"]
        fig.add_trace(go.Scatter(
            x=hist["rounds"],
            y=hist[loss_key],
            mode="lines+markers",
            name=exp_data["label"],
            line=dict(color=palette.get(exp_id, COLOR_CYAN), width=2.3),
            marker=dict(size=5),
        ))
    y_label = "Benign Validation MSE" if loss_key == "val_loss" else "Mean Client Reconstruction MSE"
    fig.update_layout(
        xaxis=dict(title="Communication Round"),
        yaxis=dict(title=y_label),
    )
    return apply_chart_theme(fig, title, height=400)


def plot_fedprox_client_losses(experiments: dict) -> go.Figure:
    """Compares final-round per-client local reconstruction losses under Non-IID FedAvg vs FedProx."""
    fig = go.Figure()
    targets = [
        ("noniid_fedavg", "Non-IID FedAvg (μ=0)", COLOR_PINK),
        ("noniid_fedprox_0.001", "Non-IID FedProx (μ=0.001)", COLOR_GREEN),
    ]
    for exp_id, label, col in targets:
        if exp_id in experiments:
            last_round_clients = experiments[exp_id]["history"]["client_losses_per_round"][-1]
            clients = list(last_round_clients.keys())
            losses = list(last_round_clients.values())
            fig.add_trace(go.Bar(
                x=clients,
                y=losses,
                name=label,
                marker_color=col,
            ))
    fig.update_layout(
        barmode="group",
        xaxis=dict(title="Simulated Non-IID Edge Client"),
        yaxis=dict(title="Final Round Local Reconstruction MSE"),
    )
    return apply_chart_theme(fig, "Non-IID Client-Level Local Loss Stability (Round 30)", height=380)


def plot_validation_error_distribution(calib_entry: dict, model_name: str) -> go.Figure:
    """Plots the benign validation log10(MSE) distribution and calibrated threshold tau."""
    hist = calib_entry["log10_histogram"]
    counts = hist["counts"]
    edges = hist["bin_edges"]
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(counts))]
    widths = [edges[i + 1] - edges[i] for i in range(len(counts))]

    tau = float(calib_entry["threshold"])
    log_tau = float(np.log10(max(tau, 1e-12)))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            width=widths,
            name="Benign Validation Flows",
            marker_color=COLOR_CYAN,
            opacity=0.82,
            hovertemplate="log10(MSE): %{x:.2f}<br>Validation Flows: %{y:,}<extra></extra>",
        )
    )
    fig.add_vline(
        x=log_tau,
        line_width=2.5,
        line_dash="dash",
        line_color=COLOR_PINK,
        annotation_text=f"τ ({calib_entry['percentile']:g}th pct) = {tau:.4e}",
        annotation_position="top right",
        annotation_font_color=COLOR_PINK,
    )
    fig.update_layout(
        xaxis=dict(title="log10(Benign Validation Reconstruction MSE)"),
        yaxis=dict(title="Benign Validation Sample Count"),
        bargap=0.04,
    )
    return apply_chart_theme(fig, f"Benign Validation Error Distribution — {model_name}", height=360)
