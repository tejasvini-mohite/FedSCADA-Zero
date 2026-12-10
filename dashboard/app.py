"""
Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks
Main Application Entrypoint & Navigation Router
"""
import sys
from pathlib import Path

# Add project root to Python module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import base64

# Configure Streamlit page settings
st.set_page_config(
    page_title="Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply unified dark navy cybersecurity theme
from dashboard.config.theme import apply_theme

BANNER_IMG_PATH = PROJECT_ROOT / "dashboard" / "assets" / "images" / "scada_hero_banner.jpg"

@st.cache_data
def get_banner_base64():
    """Cache base64-encoded AI banner artwork to ensure fast rendering."""
    if BANNER_IMG_PATH.exists():
        with open(BANNER_IMG_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return None

# Import Section Renderers
from dashboard.sections.overview import render_overview_section
from dashboard.sections.model_comparison import render_model_comparison_section
from dashboard.sections.attack_categories import render_attack_categories_section
from dashboard.sections.robustness import render_robustness_section
from dashboard.sections.shap_explainability import render_shap_section
from dashboard.sections.communication_cost import render_communication_cost_section
from dashboard.sections.live_detection import render_live_detection_section

# Professional Navigation Dictionary
NAV_PAGES = {
    "📊 1. Project Overview": "overview",
    "⚖️ 2. Model Performance": "performance",
    "🎯 3. Attack Analysis": "attacks",
    "🌪️ 4. Robustness Evaluation": "robustness",
    "🔍 5. Explainable AI (SHAP)": "shap",
    "📡 6. Communication Efficiency": "communication",
    "⚡ 7. Live Attack Detection": "live"
}

PAGE_KEYS = list(NAV_PAGES.values())
PAGE_LABELS = list(NAV_PAGES.keys())

def set_page(page_key: str):
    """Callback to switch active page."""
    st.session_state["current_page"] = page_key

def prev_page():
    """Callback to navigate to previous section."""
    curr_key = st.session_state.get("current_page", "overview")
    curr_idx = PAGE_KEYS.index(curr_key) if curr_key in PAGE_KEYS else 0
    if curr_idx > 0:
        st.session_state["current_page"] = PAGE_KEYS[curr_idx - 1]

def next_page():
    """Callback to navigate to next section."""
    curr_key = st.session_state.get("current_page", "overview")
    curr_idx = PAGE_KEYS.index(curr_key) if curr_key in PAGE_KEYS else 0
    if curr_idx < len(PAGE_KEYS) - 1:
        st.session_state["current_page"] = PAGE_KEYS[curr_idx + 1]

def main():
    # Inject unified theme and floating Antigravity ambient orbs on every rerun
    apply_theme()

    # Initialize active page state
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "overview"

    current_page = st.session_state["current_page"]
    active_idx = PAGE_KEYS.index(current_page) if current_page in PAGE_KEYS else 0
    current_label = PAGE_LABELS[active_idx]

    # ── Sidebar Navigation ────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 10px 0 16px 0; border-bottom: 1px solid rgba(0, 245, 212, 0.20); margin-bottom: 16px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <div style="font-size: 2.0rem; line-height: 1;">🛡️</div>
                    <div>
                        <div style="font-size: 1.02rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em; line-height: 1.25;">
                            Zero-Day IDS
                        </div>
                        <div style="font-size: 0.72rem; color: #00f5d4; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;">
                            Federated SCADA/IIoT
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; "
            "color: #94a3b8; margin: 0 0 10px 2px; font-weight: 700;'>Navigation Menu</p>",
            unsafe_allow_html=True
        )

        # Robust, Interactive Button-Based Navigation
        for label, page_key in NAV_PAGES.items():
            is_active = (current_page == page_key)
            st.button(
                label,
                key=f"sidebar_nav_{page_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                on_click=set_page,
                args=(page_key,)
            )

    # ── Top AI Cybersecurity Banner ──────────────────────────────────────
    banner_b64 = get_banner_base64()
    bg_style = (
        f"linear-gradient(90deg, rgba(6, 11, 24, 0.94) 0%, rgba(10, 22, 53, 0.80) 50%, rgba(6, 11, 24, 0.94) 100%), url('data:image/jpeg;base64,{banner_b64}')"
        if banner_b64 else
        "linear-gradient(135deg, rgba(16, 28, 62, 0.95) 0%, rgba(9, 17, 40, 0.98) 100%)"
    )

    st.markdown(
        f"""
        <div style="
            background: {bg_style};
            background-size: cover;
            background-position: center;
            border: 1px solid rgba(0, 245, 212, 0.35);
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 12px;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            position: relative;
            overflow: hidden;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
                <div style="flex: 1; min-width: 280px;">
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 3px;">
                        <span style="font-size: 1.5rem; filter: drop-shadow(0 0 8px rgba(0, 245, 212, 0.5));">🛡️</span>
                        <h2 style="margin: 0; font-size: 1.20rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em; line-height: 1.3;">
                            Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks
                        </h2>
                    </div>
                    <div style="font-size: 0.78rem; color: #94a3b8; margin-left: 36px;">
                        Edge-IIoTset Benchmark • 44 Numeric Features • 5 Federated Clients • Autoencoder Anomaly Detection
                    </div>
                </div>
                <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                    <span class="cyber-badge badge-green" style="font-size: 0.70rem; padding: 4px 10px;">● DEFENSE ACTIVE</span>
                    <span class="cyber-badge badge-cyan" style="font-size: 0.70rem; padding: 4px 10px;">3,964 PARAMS/MODEL</span>
                    <span class="cyber-badge badge-blue" style="font-size: 0.70rem; padding: 4px 10px;">5 CLIENTS</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ── Top Navigation Bar (Prev / Section Title / Next) ──────────────────
    top_c1, top_c2, top_c3 = st.columns([1.3, 4, 1.3], gap="small")

    with top_c1:
        if active_idx > 0:
            st.button("◀ Previous Section", key="top_prev_btn", on_click=prev_page, use_container_width=True)
        else:
            st.markdown("<div style='height: 38px;'></div>", unsafe_allow_html=True)

    with top_c2:
        st.markdown(
            f"""
            <div style="text-align: center; height: 38px; display: flex; align-items: center; justify-content: center; background: rgba(13, 23, 49, 0.75); border: 1px solid rgba(0, 245, 212, 0.25); border-radius: 8px; box-sizing: border-box;">
                <span style="color: #94a3b8; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em;">Active Section:</span>
                <b style="color: #00f5d4; font-size: 0.90rem; margin-left: 6px;">{current_label}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    with top_c3:
        if active_idx < len(PAGE_KEYS) - 1:
            st.button("Next Section ▶", key="top_next_btn", on_click=next_page, use_container_width=True)
        else:
            st.markdown("<div style='height: 38px;'></div>", unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1px solid rgba(0, 245, 212, 0.15); margin: 6px 0 20px 0;'>", unsafe_allow_html=True)

    # ── Section Routing ───────────────────────────────────────────────────
    if current_page == "overview":
        render_overview_section()
    elif current_page == "performance":
        render_model_comparison_section()
    elif current_page == "attacks":
        render_attack_categories_section()
    elif current_page == "robustness":
        render_robustness_section()
    elif current_page == "shap":
        render_shap_section()
    elif current_page == "communication":
        render_communication_cost_section()
    elif current_page == "live":
        render_live_detection_section()

    # ── Bottom Section Navigation ─────────────────────────────────────────
    st.markdown("<hr style='border:none; border-top:1px solid rgba(58, 134, 255, 0.20); margin: 30px 0 16px 0;'>", unsafe_allow_html=True)
    bot_c1, bot_c2, bot_c3 = st.columns([1.5, 3, 1.5], gap="small")

    with bot_c1:
        if active_idx > 0:
            st.button(f"◀ {PAGE_LABELS[active_idx - 1]}", key="bot_prev_btn", on_click=prev_page, use_container_width=True)

    with bot_c2:
        st.markdown(
            f"""
            <div style="text-align: center; font-size: 0.78rem; color: #94a3b8; padding-top: 8px;">
                Page {active_idx + 1} of 7 • Federated SCADA/IIoT Intrusion Detection
            </div>
            """,
            unsafe_allow_html=True
        )

    with bot_c3:
        if active_idx < len(PAGE_KEYS) - 1:
            st.button(f"{PAGE_LABELS[active_idx + 1]} ▶", key="bot_next_btn", on_click=next_page, use_container_width=True)

if __name__ == "__main__":
    from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
    if get_script_run_ctx() is None:
        # Launched directly via `python app.py` or double-clicking: bootstrap Streamlit
        import sys
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        sys.exit(stcli.main())
    else:
        main()
