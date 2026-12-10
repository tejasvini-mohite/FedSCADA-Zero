from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.config.theme import render_ai_banner, render_kpi, render_section_header
from dashboard.visualizations.plots import (
    plot_comm_method_comparison,
    plot_comm_round_cumulative,
    plot_comm_training_time,
    plot_comm_upload_download,
    plot_comm_vs_performance,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "communication_measurements"
RESULTS_JSON = RESULTS_DIR / "communication_overhead_results.json"
SUMMARY_CSV = RESULTS_DIR / "communication_overhead_summary.csv"
ROUND_LOGS_CSV = RESULTS_DIR / "communication_round_logs.csv"
FIVE_CLIENT_JSON = Path(__file__).resolve().parents[2] / "results" / "five_client_profiling" / "five_client_profiling_results.json"


def _load_communication_results() -> dict | None:
    if not RESULTS_JSON.exists():
        return None
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_five_client_profiling() -> dict | None:
    if not FIVE_CLIENT_JSON.exists():
        return None
    with open(FIVE_CLIENT_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def render_communication_cost_section() -> None:
    render_section_header(
        "Communication & Resource Overhead",
        "Measured serialized payload, training compute time, and memory footprint across federated runs.",
    )
    render_ai_banner(
        "scada_edge_hardware_1794903877463.jpg",
        "Edge-to-Coordinator Payload & Compute Profiling",
        "BANDWIDTH EFFICIENCY",
        "Measures actual <b style='color:#00f5d4;'>serialized model payloads</b> (<b style='color:#10b981;'>19.1 KB/model</b>), "
        "wall-clock/CPU time, and upload/download symmetry vs. pooling <b style='color:#f72585;'>189.8 MB raw traffic</b>.",
        accent="#10b981",
    )

    payload = _load_communication_results()
    if payload is None or not payload.get("methods"):
        st.warning(
            "Measured communication overhead results not found at "
            "`results/communication_measurements/communication_overhead_results.json`. "
            "Run `python scripts/run_communication_benchmark.py` to generate real measurements."
        )
        return

    summary_df = pd.DataFrame(payload["methods"])
    round_df = pd.DataFrame(payload.get("round_logs", []))

    first = summary_df.iloc[0]
    fastest_idx = summary_df["Total_Training_Time_Sec"].idxmin()
    fastest = summary_df.loc[fastest_idx]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi(
            "Model Parameters",
            f"{int(first['Model_Parameters']):,}",
            "Trainable float32 weights",
        )
    with c2:
        render_kpi(
            "Server Broadcast Size",
            f"{int(first['Serialized_Model_Bytes']):,} B",
            f"{first['Serialized_Model_Bytes'] / 1024:.2f} KB / client / round",
        )
    with c3:
        render_kpi(
            "Avg Payload / Round",
            f"{first['Avg_Bytes_Per_Round'] / 1024:.2f} KB",
            f"{int(first['Clients'])} clients (up + down)",
        )
    with c4:
        render_kpi(
            f"{int(first['Rounds'])}-Round Total Payload",
            f"{first['Total_Communication_MB']:.3f} MB",
            f"{int(first['Total_Communication_Bytes']):,} bytes measured",
        )
    with c5:
        render_kpi(
            "Fastest Profiled Run",
            f"{fastest['Total_Training_Time_Sec']:.1f} s",
            f"{fastest['Algorithm']} ({fastest['Peak_Memory_MB']:.1f} MB RAM)",
        )

    st.info(
        f"**Measurement Scope ({payload.get('serialization_method', 'torch.save BytesIO')}):** "
        f"Every value below is measured directly from serialized PyTorch `state_dict` + client metadata payloads "
        f"exchanged during {int(first['Rounds'])}-round federated training ({int(first['Clients'])} clients, "
        f"seed={payload.get('seed', 42)}). "
        f"**Excluded overhead:** {payload.get('excluded_overhead', 'TCP/IP, TLS 1.3, gRPC framing, and packet retransmissions')}. "
        f"Raw local SCADA traffic stays on-device and is never transmitted."
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_comm_method_comparison(summary_df), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_comm_upload_download(summary_df), use_container_width=True)

    col_left2, col_right2 = st.columns(2)
    with col_left2:
        st.plotly_chart(plot_comm_training_time(summary_df), use_container_width=True)
    with col_right2:
        st.plotly_chart(plot_comm_vs_performance(summary_df), use_container_width=True)

    if not round_df.empty:
        st.plotly_chart(plot_comm_round_cumulative(round_df), use_container_width=True)

    st.markdown("### Measured Communication & Resource Summary")
    display_cols = [
        "Algorithm",
        "Clients",
        "Rounds",
        "Model_Parameters",
        "Bytes_Uploaded_Per_Client_Per_Round",
        "Bytes_Downloaded_Per_Client_Per_Round",
        "Total_Uploaded_Bytes",
        "Total_Downloaded_Bytes",
        "Total_Communication_Bytes",
        "Total_Communication_MB",
        "Total_Training_Time_Sec",
        "Server_Aggregation_Time_Sec",
        "CPU_Time_Sec",
        "Peak_Memory_MB",
        "Eval_ROC_AUC",
        "Eval_F1",
    ]
    available_cols = [c for c in display_cols if c in summary_df.columns]
    st.dataframe(summary_df[available_cols], use_container_width=True, hide_index=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Download Summary CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="communication_overhead_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Full Telemetry JSON",
            data=json.dumps(payload, indent=2).encode("utf-8"),
            file_name="communication_overhead_results.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl3:
        if not round_df.empty:
            st.download_button(
                "Download Per-Round Logs CSV",
                data=round_df.to_csv(index=False).encode("utf-8"),
                file_name="communication_round_logs.csv",
                mime="text/csv",
                use_container_width=True,
            )

    five_client_payload = _load_five_client_profiling()
    if five_client_payload and five_client_payload.get("methods"):
        st.markdown("#### Five-Client Per-Client Resource & Communication Profiling")
        st.caption(
            f"Measured 5-client execution ({int(five_client_payload.get('train_samples', 0)):,} training samples, "
            f"{int(five_client_payload.get('rounds', 0))} rounds, seed={five_client_payload.get('seed', 42)}). "
            "SCAFFOLD includes serialized server/client control variates (`c` and `delta_c`) in upload/download payloads; "
            "memory uses Python `tracemalloc` peak when `psutil` is unavailable."
        )
        fc_methods_df = pd.DataFrame(five_client_payload["methods"])
        method_cols = [
            "Algorithm",
            "Clients",
            "Rounds",
            "Total_Upload_Bytes",
            "Total_Download_Bytes",
            "Total_Communication_Bytes",
            "Total_Training_Time_Sec",
            "CPU_Time_Sec",
            "Peak_Tracemalloc_MB",
        ]
        avail_method_cols = [c for c in method_cols if c in fc_methods_df.columns]
        st.dataframe(fc_methods_df[avail_method_cols], use_container_width=True, hide_index=True)

        client_rows = five_client_payload.get("client_summaries", [])
        if client_rows:
            fc_client_df = pd.DataFrame(client_rows)
            selected_algo = st.selectbox(
                "Inspect Per-Client Resource & Payload Breakdown:",
                options=fc_methods_df["Algorithm"].tolist(),
                index=0,
                key="comm_five_client_algo_select",
            )
            filtered_clients = fc_client_df[fc_client_df["Algorithm"] == selected_algo].copy()
            client_cols = [
                "Client",
                "Samples",
                "Rounds_Participated",
                "Total_Train_Time_Sec",
                "Avg_Train_Time_Per_Round_Sec",
                "Total_CPU_Time_Sec",
                "Total_Upload_Bytes",
                "Total_Download_Bytes",
                "Avg_Upload_Bytes_Per_Round",
                "Avg_Download_Bytes_Per_Round",
            ]
            avail_client_cols = [c for c in client_cols if c in filtered_clients.columns]
            st.dataframe(filtered_clients[avail_client_cols], use_container_width=True, hide_index=True)
