"""Analyze Scale-1 mechanism scan results (optionally unpacking a Colab zip first)."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "outputs" / "colab_run"
DEFAULT_FIG_DIR = ROOT / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Qwen0.5B->Smol360M mechanism scan.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--zip", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument(
        "--upstream-json",
        type=Path,
        default=ROOT / "upstream-platos-key-small-models" / "results" / "qwen05_to_smol360.json",
        help="Optional upstream CPU reference JSON for parity comparison.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    colab_out: Path = args.results_dir
    colab_out.mkdir(parents=True, exist_ok=True)

    if args.zip is not None:
        with zipfile.ZipFile(args.zip, "r") as zf:
            print("Zip contents:", zf.namelist())
            zf.extractall(colab_out)
        if (colab_out / "figures").exists():
            args.fig_dir.mkdir(parents=True, exist_ok=True)
            for p in (colab_out / "figures").glob("*.png"):
                shutil.copy2(p, args.fig_dir / p.name)

    d = json.loads((colab_out / "colab_qwen05_to_smol360_mechanism.json").read_text(encoding="utf-8"))
    print(f"Device: {d['device']} | GPU: {d['gpu_name']}")
    print(f"Selected layers: {d['selected_layers']} | mKNN at selected: {d['mknn_at_selected']}")
    print(f"mKNN peak layers: {d['mknn_peak_layers']} | mKNN at peak: {d['mknn_at_peak']}")
    print(f"mKNN peak Self-swap (%): {d['mknn_peak_self_swap_test_pct']}% | Rotation (%): {d['mknn_peak_rotation_test_pct']}%")

    if args.upstream_json.exists():
        upstream = json.loads(args.upstream_json.read_text(encoding="utf-8"))
        raw = d["raw_hits"]
        n = len(d["test_swaps"])
        print("\n--- Colab T4 GPU vs Upstream CPU Parity ---")
        key_map = {
            "rotation": "rotation",
            "self_swap": "self_swap",
            "rotation_at_mknn": "rotation_at_mknn_layers",
            "random_rotation": "random_rotation",
            "shuffled_rotation": "shuffled_rotation",
            "mean_key": "mean_key",
            "ridge": "ridge",
            "ridge_rescaled": "ridge_rescaled",
        }
        for k_colab, k_up in key_map.items():
            hc = sum(raw[k_colab])
            hu = sum(upstream["raw_hits"][k_up])
            exact_item_match = sum(a == b for a, b in zip(raw[k_colab], upstream["raw_hits"][k_up]))
            print(
                f"  {k_colab:20s}: Colab={hc:3d}/{n} ({100*hc/n:5.2f}%) | "
                f"Upstream={hu:3d}/{n} ({100*hu/n:5.2f}%) | Item-level match={exact_item_match}/{n}"
            )

    mds = d["matched_depth_scan"]
    rho_all_mknn_rot, p_all = spearmanr([r["mknn"] for r in mds], [r["rotation_test_pct"] for r in mds])
    rho_self_rot, p_sr = spearmanr([r["self_swap_test_pct"] for r in mds], [r["rotation_test_pct"] for r in mds])
    mid = [r for r in mds if r["recipient_layer"] <= 21]
    deep = [r for r in mds if r["recipient_layer"] >= 16]
    rho_mid, _ = spearmanr([r["mknn"] for r in mid], [r["rotation_test_pct"] for r in mid])
    rho_deep, _ = spearmanr([r["mknn"] for r in deep], [r["rotation_test_pct"] for r in deep])

    print("\n--- CORRELATION SUMMARY ON MATCHED DEPTH (31 LAYERS) ---")
    print(f"  Full 1..31:   Spearman(mKNN, Rotation)  = {rho_all_mknn_rot:+.4f} (p={p_all:.4g})")
    print(f"  Full 1..31:   Spearman(SelfSwap, Rot)   = {rho_self_rot:+.4f} (p={p_sr:.4g})")
    print(f"  Layers 1..21 (<=66% depth): Spearman(mKNN, Rotation) = {rho_mid:+.4f}")
    print(f"  Layers 16..31 (>=50% depth): Spearman(mKNN, Rotation) = {rho_deep:+.4f}")


if __name__ == "__main__":
    main()
