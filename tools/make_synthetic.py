"""Render two synthetic runs (TEST DATA ONLY): a double loop (mapping) and a repeat run (relocalisation).

    python tools/make_synthetic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slam.synthetic import generate  # noqa: E402

out = Path(__file__).resolve().parents[1] / "data" / "runs"
generate(out / "SYN_loop", ["WP0", "WP1", "WP2", "WP3", "WP0", "WP1", "WP2", "WP3", "WP0"], seed=1)
generate(out / "SYN_repeat", ["WP2", "WP1", "WP0", "WP3", "WP2"], seed=2)
print("done")
