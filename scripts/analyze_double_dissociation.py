"""Analyze v2 Scale-1 Double Dissociation results (optionally unpacking a Colab zip first)."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "outputs" / "colab_run_v2"
DEFAULT_FIG_DIR = ROOT / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Scale-1 Qwen0.5B->Smol360M double dissociation.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--zip", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_v2: Path = args.results_dir
    out_v2.mkdir(parents=True, exist_ok=True)

    if args.zip is not None:
        with zipfile.ZipFile(args.zip, "r") as zf:
            print("Zip contents:", zf.namelist())
            zf.extractall(out_v2)
        if (out_v2 / "figures").exists():
            args.fig_dir.mkdir(parents=True, exist_ok=True)
            for p in (out_v2 / "figures").glob("*.png"):
                shutil.copy2(p, args.fig_dir / p.name)

    mech = json.loads((out_v2 / "colab_qwen05_to_smol360_mechanism.json").read_text(encoding="utf-8"))
    dd = json.loads((out_v2 / "colab_double_dissociation.json").read_text(encoding="utf-8"))

    print(f"\nDevice: {mech['device']} | GPU: {mech['gpu_name']}")
    print(f"Strict spatial separation (last_pos > subj_pos): {dd['strict_sep_count']}/{dd['total_test_swaps']}")
    print(f"Unseen donor-answer swaps in test: {dd['unseen_donor_answer_swaps']}/{dd['total_test_swaps']}")
    print(f"Crossover layer: {dd['crossover']}")
    print(f"Best last-token layer row: {dd['best_last_token_layer_row']}")
    print(
        f"Spearman(mKNN_last, Rot_last) across 31L:  rho={dd['spearman_last_mknn_vs_rot']['rho']:+.4f} "
        f"(p={dd['spearman_last_mknn_vs_rot']['p']:.3g})"
    )
    print(
        f"Spearman(Self_last, Rot_last) across 31L:  rho={dd['spearman_last_self_vs_rot']['rho']:+.4f} "
        f"(p={dd['spearman_last_self_vs_rot']['p']:.3g})"
    )

    scan = dd["last_token_scan"]
    rho_subj_all, _ = spearmanr([r["subj_mknn"] for r in scan], [r["subj_rotation_pct"] for r in scan])
    rho_subj_deep, _ = spearmanr([r["subj_mknn"] for r in scan[15:]], [r["subj_rotation_pct"] for r in scan[15:]])
    rho_last_deep, _ = spearmanr([r["mknn_last"] for r in scan[15:]], [r["rotation_last_pct"] for r in scan[15:]])
    print(f"Subject-token Spearman(mKNN, Rot): full={rho_subj_all:+.4f}, deep(L16..31)={rho_subj_deep:+.4f}")
    print(f"Final-token   Spearman(mKNN, Rot): full={dd['spearman_last_mknn_vs_rot']['rho']:+.4f}, deep(L16..31)={rho_last_deep:+.4f}")

    print("\n--- FULL 31-LAYER DOUBLE DISSOCIATION TABLE ---")
    print("  Pair(Q,S)  Depth%  | Subj_Self  Subj_Rot  Subj_mKNN | Last_Self  Last_Rot  Last_mKNN")
    for r in scan:
        print(
            f"  ({r['donor_layer']:2d},{r['recipient_layer']:2d})  {100*r['recipient_depth']:5.1f}%  | "
            f"{r['subj_self_swap_pct']:8.2f}%  {r['subj_rotation_pct']:7.2f}%   {r['subj_mknn']:.4f}   | "
            f"{r['self_swap_last_pct']:8.2f}%  {r['rotation_last_pct']:7.2f}%   {r['mknn_last']:.4f}"
        )

    for label, block in [
        ("AT mKNN PEAK CLIFF LAYER (L27)", dd["controls_at_mknn_peak_l27"]),
        ("AT BEST LAST-TOKEN LAYER", dd["controls_at_best_last_layer"]),
    ]:
        print(f"\n--- {label} {block['layers']} ---")
        for sub_k in ["all", "strict_sep_only", "language_only", "non_language_only", "seen_donor_answers", "unseen_donor_answers"]:
            st = block[sub_k]
            if st["n"] > 0:
                bc = max(st["random_rotation"]["pct"], st["shuffled_rotation"]["pct"], st["mean_key"]["pct"])
                ret = 100.0 * st["rotation"]["hits"] / st["self_swap"]["hits"] if st["self_swap"]["hits"] > 0 else 0.0
                print(
                    f"  {sub_k:22s} (n={st['n']:3d}): Rot={st['rotation']['hits']:3d} ({st['rotation']['pct']:5.2f}%) | "
                    f"Self={st['self_swap']['hits']:3d} ({st['self_swap']['pct']:5.2f}%) | Ret={ret:5.1f}% | "
                    f"Rand={st['random_rotation']['pct']:4.1f}% Shuf={st['shuffled_rotation']['pct']:4.1f}% "
                    f"Mean={st['mean_key']['pct']:4.1f}% (BestCtrl={bc:4.1f}%)"
                )


if __name__ == "__main__":
    main()
