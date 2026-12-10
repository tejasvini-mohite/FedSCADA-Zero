"""
Theme and custom styling for the Federated Learning Cybersecurity Dashboard.
Provides a modern, high-contrast, professional dark navy & cyan aesthetic.
"""
from pathlib import Path
import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "css" / "cyber_theme.css"

def render_ambient_orbs():
    """Renders futuristic Antigravity ambient glowing orbs floating in background."""
    st.markdown(
        """
        <div class="antigravity-ambient-container" aria-hidden="true">
            <div class="orb orb-cyan"></div>
            <div class="orb orb-blue"></div>
            <div class="orb orb-purple"></div>
            <div class="orb orb-pink"></div>
            <div class="orb orb-violet"></div>
        </div>
        """,
        unsafe_allow_html=True
    )

def apply_theme():
    """Injects high-contrast custom CSS styling and animated Antigravity glowing orbs."""
    if CSS_PATH.exists():
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            css_content = f.read()
            st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <style>
            html, body, [class*="css"] {
                color: #e2e8f0;
                background-color: #060b18;
            }
            </style>
            """,
            unsafe_allow_html=True
        )
    # Render ambient Antigravity glowing background orbs
    render_ambient_orbs()

def render_kpi(title, value, subtitle="", color="cyan"):
    """Renders a polished, high-contrast KPI metric card with auto-scaled font & strict alignment."""
    val_str = str(value)
    if len(val_str) > 16:
        font_style = "font-size: 1.25rem; line-height: 1.2;"
    elif len(val_str) > 10:
        font_style = "font-size: 1.45rem; line-height: 1.2;"
    else:
        font_style = "font-size: 1.65rem; line-height: 1.2;"

    st.markdown(
        f"""
        <div class="metric-tile">
            <div class="metric-title">{title}</div>
            <div class="metric-value {color}" style="{font_style}">{value}</div>
            <div class="metric-subtitle">{subtitle if subtitle else '&nbsp;'}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_section_header(title, description=""):
    """Renders a stylized, high-contrast section header."""
    st.markdown(
        f"""
        <div class="section-header" style="margin-bottom: 12px;">
            <div class="section-title">{title}</div>
            {f'<div class="section-desc">{description}</div>' if description else ''}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_ai_banner(image_filename: str, title: str, badge: str, subtitle: str = "", accent: str = "#00f5d4"):
    """Renders a pixel-aligned horizontal cyber banner with AI visual and highlighted research summary."""
    import base64

    assets_dir = Path(__file__).resolve().parent.parent / "assets"
    img_path = assets_dir / image_filename
    if not img_path.exists():
        img_path = assets_dir / "images" / image_filename
    if not img_path.exists():
        return

    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"

    st.markdown(
        f"""
        <div class="cyber-card" style="display: flex; align-items: stretch; gap: 18px; padding: 14px 16px; border-left: 4px solid {accent}; margin-bottom: 22px;">
            <img src="data:{mime};base64,{b64}" alt="{title}" style="width: 260px; height: 145px; object-fit: cover; border-radius: 10px; border: 1px solid rgba(58, 134, 255, 0.30); flex-shrink: 0;" />
            <div style="display: flex; flex-direction: column; justify-content: center; flex: 1; min-width: 0;">
                <div><span class="cyber-badge badge-cyan" style="margin-bottom: 6px; display: inline-block;">{badge}</span></div>
                <h4 style="color: #ffffff; margin: 2px 0 6px 0; font-size: 1.08rem;">{title}</h4>
                <p style="color: #cbd5e1; font-size: 0.86rem; line-height: 1.5; margin: 0;">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
