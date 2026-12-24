"""Unified daily updater script for GitHub Actions & local refreshes."""
import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

def run(script):
    print(f"\n>>> Running {script} ...")
    res = subprocess.run([sys.executable, os.path.join(ROOT, script)], cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"{script} failed with exit code {res.returncode}")

if __name__ == "__main__":
    # Refresh all market datasets and rebuild docs/data.json + docs/data.js
    for s in [
        "fetch_data.py",
        "fetch_smallcaps.py",
        "fetch_multi_asset.py",
        "fetch_indices_vix.py",
        "build_gh_pages.py",
        "paper_trader.py",
        "opt4_paper_engine.py",
        "upstox_1m_cloud_dryrun.py",
    ]:
        run(s)
    print("\nAll live NSE/VIX datasets and GitHub Pages artifacts updated successfully!")
