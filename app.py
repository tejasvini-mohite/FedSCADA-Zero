"""
Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks
Root Project Entrypoint.
Allows running `python app.py` or double-clicking `app.py` directly from the project root.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TARGET_APP = PROJECT_ROOT / "dashboard" / "app.py"

if __name__ == "__main__":
    from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
    if get_script_run_ctx() is None:
        # Bootstraps Streamlit if run directly or double-clicked
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(TARGET_APP), "--server.port=8501"]
        sys.exit(stcli.main())
    else:
        # If executed via `streamlit run app.py`
        from dashboard.app import main
        main()
