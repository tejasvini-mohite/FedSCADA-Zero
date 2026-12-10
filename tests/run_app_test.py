import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
at = AppTest.from_file(str(app_path), default_timeout=15)
at.run()
print('Initial run exceptions:', len(at.exception))
assert len(at.exception) == 0, f"Exceptions on startup: {at.exception}"

# 1. Test Sidebar navigation buttons
sidebar_buttons = [b for b in at.sidebar.button if "sidebar_nav_" in b.key]
print(f"Found {len(sidebar_buttons)} sidebar navigation buttons.")
assert len(sidebar_buttons) == 7, f"Expected 7 sidebar buttons, found {len(sidebar_buttons)}"

for b in sidebar_buttons:
    print(f"Clicking sidebar nav button: {b.label} (key={b.key})...")
    b.click().run()
    if len(at.exception) > 0:
        print(f"  ERROR on {b.label}:")
        for e in at.exception:
            print("   ", e.value)
    assert len(at.exception) == 0, f"Exception on {b.label}"
    print(f"  SUCCESS: {b.label} rendered with 0 exceptions.")

# 2. Test Forward Navigation via Next Section button
print("\nTesting sequential navigation via Next Section button...")
# Reset to overview
overview_btn = [b for b in at.sidebar.button if b.key == "sidebar_nav_overview"][0]
overview_btn.click().run()

for step in range(6):
    next_btns = [b for b in at.button if b.key in ("top_next_btn", "bottom_next_btn")]
    assert len(next_btns) > 0, "Next button not found!"
    print(f"Step {step+1}: Clicking top Next Section button...")
    next_btn = [b for b in at.button if b.key == "top_next_btn"][0]
    next_btn.click().run()
    assert len(at.exception) == 0, f"Exception during Next button traversal step {step+1}"

print("Sequential forward traversal completed with 0 exceptions.")

# 3. Test Backward Navigation via Prev Section button
print("\nTesting sequential navigation via Previous Section button...")
for step in range(6):
    prev_btns = [b for b in at.button if b.key == "top_prev_btn"]
    assert len(prev_btns) > 0, "Prev button not found!"
    print(f"Step {step+1}: Clicking top Previous Section button...")
    prev_btns[0].click().run()
    assert len(at.exception) == 0, f"Exception during Prev button traversal step {step+1}"

print("Sequential backward traversal completed with 0 exceptions.")

# 4. Test Live Detection section inference
print("\nTesting Live Detection page...")
live_nav_btn = [b for b in at.sidebar.button if b.key == "sidebar_nav_live"][0]
live_nav_btn.click().run()
assert len(at.exception) == 0, "Exception opening Live Detection"

benign_btn = [b for b in at.button if "Benign Telemetry" in b.label][0]
print("Clicking Benign Telemetry button...")
benign_btn.click().run()
assert len(at.exception) == 0, f"Exception after Benign click: {at.exception}"
print("  Benign inference SUCCESS with 0 exceptions.")

attack_btn = [b for b in at.button if "Held-Out Attack" in b.label][0]
print("Clicking Held-Out Attack button...")
attack_btn.click().run()
assert len(at.exception) == 0, f"Exception after Attack click: {at.exception}"
print("  Attack inference SUCCESS with 0 exceptions.")

print("\nALL APPTTEST SUITES PASSED FLAWLESSLY!")
