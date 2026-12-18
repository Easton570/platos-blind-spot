"""Analyze all 4 completed v3 directions (optionally unpacking a Colab results zip first)."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "outputs" / "colab_run_v3_complete"
DEFAULT_FIG_DIR = ROOT / "figures" / "v3"

ORDER = [
    "v3_qwen05_to_smol360.json",
    "v3_smol360_to_qwen05.json",
    "v3_qwen3b_to_smol17b.json",
    "v3_smol17b_to_qwen3b.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tabulate 4-direction v3 cross-model alignment results.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing v3_*.json outputs (default: outputs/colab_run_v3_complete).",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=None,
        help="Optional path to platos_key_v3_complete_4pairs.zip to unpack into --results-dir first.",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="Optional directory to copy unpacked PNG figures into when --zip is provided.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.zip is not None:
        with zipfile.ZipFile(args.zip, "r") as zf:
            print("Zip contents:", zf.namelist())
            zf.extractall(out_dir)
        fig_src = out_dir / "figures"
        if fig_src.exists():
            args.fig_dir.mkdir(parents=True, exist_ok=True)
            for p in fig_src.glob("*.png"):
                shutil.copy2(p, args.fig_dir / p.name)

    # 1. Full breakdown of the 4th direction: SmolLM2-1.7B -> Qwen2.5-3B
    d4 = json.loads((out_dir / "v3_smol17b_to_qwen3b.json").read_text(encoding="utf-8"))
    print("\n" + "=" * 82)
    print(f"4TH DIRECTION DETAIL: {d4['pair_label']} ({d4['layers_donor']}L -> {d4['layers_recipient']}L)")
    print(
        f"  clean_joint_facts={d4['clean_joint_facts']} | strict_sep={d4['strict_sep_swaps']} "
        f"| shared_vocab_wu={d4['n_shared_vocab_wu']} | elapsed={d4['elapsed_sec']}s"
    )
    cx = d4["crossover"]
    if cx:
        print(
            f"  CROSSOVER: L=({cx['donor_layer']},{cx['recipient_layer']}) "
            f"depth={100*cx['recipient_depth']:.1f}% | SubjRot={cx['subj_rot']}% -> LastRot={cx['last_rot']}%"
        )
    bs, bl = d4["best_subj_row"], d4["best_last_row"]
    print(
        f"  BEST SUBJ: L=({bs['donor_layer']},{bs['recipient_layer']}) "
        f"depth={100*bs['recipient_depth']:.1f}% | Self={bs['subj_self']}% | Rot={bs['subj_rot']}%"
    )
    print(
        f"  BEST LAST: L=({bl['donor_layer']},{bl['recipient_layer']}) "
        f"depth={100*bl['recipient_depth']:.1f}% | Self={bl['last_self']}% | Rot={bl['last_rot']}%"
    )

    print("\n  [STATIC METRIC PEAKS]")
    for pos in ["subj", "last"]:
        print(f"    {pos.upper()}:")
        for m, info in d4["static_metric_peaks"][pos].items():
            print(
                f"      {m:10s}: peak L={info['peak_layers']} (depth={100*info['peak_depth']:4.1f}%, "
                f"val={info['peak_metric_val']:.4f}) -> Rot={info['rot_at_peak']:5.2f}%, Self={info['self_at_peak']:5.2f}%"
            )

    print("\n  [SPEARMAN CORRELATIONS]")
    for pos in ["subj", "last"]:
        c = d4["correlations"][pos]
        print(
            f"    {pos.upper()} ALL : Self={c['self']['rho']:+.4f} (p={c['self']['p']:.2g}) | "
            f"mKNN={c['mknn']['rho']:+.4f} | CKA_lin={c['cka_lin']['rho']:+.4f} | "
            f"CKA_deb={c['cka_deb']['rho']:+.4f} | RSA={c['rsa']['rho']:+.4f}"
        )
        print(
            f"    {pos.upper()} DEEP: mKNN={c['deep_mknn_rho']:+.4f} | "
            f"CKA_deb={c['deep_cka_deb_rho']:+.4f} | RSA={c['deep_rsa_rho']:+.4f}"
        )

    print("\n  [UNEMBEDDING DECOMPOSITION]")
    for kp in ["mid_subject_token", "late_final_token"]:
        dec = d4["unembedding_decomposition"][kp]
        print(f"    {kp} L={dec['layers']} (depth={100*dec['depth']:.1f}%):")
        for sk, lab in [
            ("subject_disjoint_all", "Subj-Disj ALL"),
            ("subject_disjoint_non_lang", "Subj-Disj NL "),
            ("answer_disjoint_100pct_unseen", "100% UnseenAn"),
        ]:
            st = dec[sk]
            print(
                f"      {lab} (n={st['n']:3d}): Self={st['self_swap']:5.2f}% | "
                f"HiddenRot={st['rotation_hidden']:5.2f}% | PureW_U={st['rotation_vocab_wu']:5.2f}% | "
                f"BestCtrl={st['best_control']:5.2f}%"
            )

    print("\n  [FULL 24-POINT TRAJECTORY FOR SMOL17B -> QWEN3B]")
    for r in d4["depth_scan"]:
        print(
            f"    L=({r['donor_layer']:2d},{r['recipient_layer']:2d}) {100*r['recipient_depth']:5.1f}% | "
            f"S_Self={r['subj_self']:5.1f} S_Rot={r['subj_rot']:5.1f} "
            f"[mK={r['subj_mknn']:.2f} CKAd={r['subj_cka_deb']:.2f} RSA={r['subj_rsa']:.2f}] | "
            f"L_Self={r['last_self']:5.1f} L_Rot={r['last_rot']:5.1f} "
            f"[mK={r['last_mknn']:.2f} CKAd={r['last_cka_deb']:.2f} RSA={r['last_rsa']:.2f}]"
        )

    # 2. Unified 4-Pair Master Summary
    print("\n" + "=" * 82)
    print("MASTER 4-DIRECTION COMPARISON SUMMARY")
    print("=" * 82)
    all_d = [json.loads((out_dir / f).read_text(encoding="utf-8")) for f in ORDER]
    for d in all_d:
        cx_d = f"{100*d['crossover']['recipient_depth']:.1f}%" if d["crossover"] else "N/A"
        ms = d["unembedding_decomposition"]["mid_subject_token"]
        ml = d["unembedding_decomposition"]["late_final_token"]
        print(
            f"{d['pair_label']:30s} | CX={cx_d:5s} | "
            f"MidSubj Rot={ms['subject_disjoint_all']['rotation_hidden']:5.1f}% "
            f"(W_U={ms['subject_disjoint_all']['rotation_vocab_wu']:4.1f}%, "
            f"Unseen={ms['answer_disjoint_100pct_unseen']['rotation_hidden']:4.1f}%) | "
            f"LateLast Rot={ml['subject_disjoint_all']['rotation_hidden']:5.1f}% "
            f"(W_U={ml['subject_disjoint_all']['rotation_vocab_wu']:4.1f}%, "
            f"Unseen={ml['answer_disjoint_100pct_unseen']['rotation_hidden']:4.1f}%, "
            f"UnseenW_U={ml['answer_disjoint_100pct_unseen']['rotation_vocab_wu']:4.1f}%)"
        )

    print("\nStatic Metric Peak Transfer Accuracies across all 4 pairs (Subj / Last):")
    for d in all_d:
        sp = d["static_metric_peaks"]["subj"]
        lp = d["static_metric_peaks"]["last"]
        print(
            f"{d['pair_label']:30s} | SUBJ best={d['best_subj_row']['subj_rot']:4.1f}% "
            f"vs peaks(mK={sp['mknn']['rot_at_peak']:4.1f}, CKAl={sp['cka_lin']['rot_at_peak']:4.1f}, "
            f"CKAd={sp['cka_deb']['rot_at_peak']:4.1f}, RSA={sp['rsa']['rot_at_peak']:4.1f}) "
            f"| LAST best={d['best_last_row']['last_rot']:4.1f}% "
            f"vs peaks(mK={lp['mknn']['rot_at_peak']:4.1f}, CKAl={lp['cka_lin']['rot_at_peak']:4.1f}, "
            f"CKAd={lp['cka_deb']['rot_at_peak']:4.1f}, RSA={lp['rsa']['rot_at_peak']:4.1f})"
        )


if __name__ == "__main__":
    main()
