import sys
from pathlib import Path

# This folder's tools first (patched tree_engine / drafter_adapter), then Setting B's
# unchanged engine and its test fixtures (test_qwen_batch).
HERE = Path(__file__).resolve().parents[1]
SETTING_B = HERE.parent / "full_batch runs"
sys.path[:0] = [str(HERE / "tools"), str(SETTING_B / "tools"), str(SETTING_B / "tests")]
