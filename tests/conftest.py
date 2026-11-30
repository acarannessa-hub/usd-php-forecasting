import sys
from pathlib import Path

# The preprocessing scripts import each other as top-level modules, exactly as
# integration/build_prediction_dataset.py loads them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
