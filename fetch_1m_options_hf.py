"""
fetch_1m_options_hf.py
----------------------
Parallel downloader for 1-minute historical NSE NIFTY (2023-07 to 2026-07, ~156 expiries)
and BSE SENSEX (2024-01 to 2026-07, ~130 expiries) Option Chains from public Hugging Face
dataset `thetrademarkk/india-index-options-1m`.

Uses macOS system `curl -fsSL` with full TLS verification and 12 parallel workers.
"""

import os
import json
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "intraday_1m")
CATALOG_JSON = "/Users/eliz.kotadia/.gemini/antigravity/brain/e086d1da-358f-45a1-8e62-d1f5b450c403/scratch/hf_tm.json"
HF_BASE = "https://huggingface.co/datasets/thetrademarkk/india-index-options-1m/resolve/main/"


def download_one(rel_path, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10_000:
        return rel_path, "cached", os.path.getsize(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    url = HF_BASE + rel_path
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["curl", "-fsSL", "--max-time", "60", url, "-o", tmp_path],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 5_000:
                os.replace(tmp_path, out_path)
                return rel_path, "ok", os.path.getsize(out_path)
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    if os.path.exists(tmp_path):
        try: os.remove(tmp_path)
        except Exception: pass
    return rel_path, "fail", 0


def main():
    t0 = time.time()
    d = json.load(open(CATALOG_JSON))
    files = [s["rfilename"] for s in d.get("siblings", [])]

    # Select NIFTY expiries 2023-07-01 .. 2026-07-05 and SENSEX 2024-01-01 .. 2026-07-05
    jobs = []
    for f in sorted(files):
        if f.startswith("options/NIFTY/") and f.endswith(".parquet"):
            dt_str = f.split("/")[-1].replace(".parquet", "")
            if "2023-07-01" <= dt_str <= "2026-07-05":
                jobs.append((f, os.path.join(DATA_DIR, "NIFTY", f"{dt_str}.parquet")))
        elif f.startswith("options/SENSEX/") and f.endswith(".parquet"):
            dt_str = f.split("/")[-1].replace(".parquet", "")
            if "2024-01-01" <= dt_str <= "2026-07-05":
                jobs.append((f, os.path.join(DATA_DIR, "SENSEX", f"{dt_str}.parquet")))

    print(f"Downloading {len(jobs)} 1-minute weekly expiry Parquet files (NIFTY 3Y + SENSEX 2.5Y)...")
    counts = {"ok": 0, "cached": 0, "fail": 0}
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(download_one, rel, out): rel for rel, out in jobs}
        done = 0
        for fut in as_completed(futs):
            rel, st, sz = fut.result()
            counts[st] += 1
            total_bytes += sz
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(
                    f"  Progress: {done}/{len(jobs)} ({time.time()-t0:.1f}s) | "
                    f"ok={counts['ok']} cached={counts['cached']} fail={counts['fail']} | "
                    f"size={total_bytes/(1024*1024):.1f} MB",
                    flush=True,
                )

    print(f"\nDONE in {time.time()-t0:.1f}s! Total downloaded: {total_bytes/(1024*1024):.1f} MB | {counts}")


if __name__ == "__main__":
    main()
