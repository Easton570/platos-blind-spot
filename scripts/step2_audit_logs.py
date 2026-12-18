"""Step 2: Offline Statistical Audit & Relation-Stratified Ablation of Plato's Key Small Models.

This script inspects the published JSON results from `P0rt/platos-key-small-models` without
needing to load LLM weights yet. It verifies:
1. Exact pooled & per-pair accuracy across all 8 methods (Rotation, Self-swap, Controls, Ridge, mKNN-selected).
2. Full breakdown of ALL 8 methods after removing the 3 dominant language relations (P103, P37, P364),
   including cluster-bootstrapped 95% confidence intervals over donor answers.
3. Layer-space geometry vs. function analysis: comparing `mknn_grid`, `val_grid`, and `self_swap_val_by_layer`,
   plus the random mKNN baseline k/(n_val - 1) and comparison against `earlier_runs/`.
4. Concrete human-readable test swap examples from `Qwen2.5-0.5B -> SmolLM2-360M` (`qwen05_to_smol360.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_RESULTS = ROOT / "upstream-platos-key-small-models" / "results"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAIR_FILES = [
    ("Qwen2.5-0.5B -> SmolLM2-360M", "qwen05_to_smol360.json"),
    ("SmolLM2-360M -> Qwen2.5-0.5B", "smol360_to_qwen05.json"),
    ("Qwen2.5-1.5B -> Qwen2.5-0.5B", "qwen15_to_qwen05.json"),
    ("Qwen2.5-1.5B -> SmolLM2-360M", "qwen15_to_smol360.json"),
]

RELATION_NAMES = {
    "P103": "母语 (native language)",
    "P37": "官方语言 (official language)",
    "P364": "影视/作品原语言 (original language)",
    "P17": "所属国家 (country)",
    "P27": "国籍 (country of citizenship)",
    "P178": "开发者 (developer)",
    "P176": "制造商 (manufacturer)",
    "P937": "工作地点 (work location)",
    "P36": "首都 (capital)",
    "P495": "起源国 (country of origin)",
    "P449": "首播网络 (original network)",
}

LANG_RELATIONS = {"P103", "P37", "P364"}

METHODS = [
    "rotation",
    "self_swap",
    "rotation_at_mknn_layers",
    "ridge",
    "ridge_rescaled",
    "random_rotation",
    "shuffled_rotation",
    "mean_key",
]


def cluster_bootstrap_ci(hits: list[int], clusters: list[str], b_hits: list[int] | None = None, n_boot: int = 2000, seed: int = 1) -> list[float]:
    """Cluster bootstrap over donor answers (matching upstream `swap.py` methodology)."""
    if len(hits) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for idx, c in enumerate(clusters):
        groups.setdefault(c, []).append(idx)
    keys = list(groups.keys())
    a = np.asarray(hits, dtype=np.float64)
    b = np.asarray(b_hits, dtype=np.float64) if b_hits is not None else None
    vals = []
    for _ in range(n_boot):
        picks = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[j]] for j in picks])
        if b is not None:
            denom = b[idx].sum()
            if denom > 0:
                vals.append(float(a[idx].sum() / denom))
        else:
            vals.append(float(100.0 * a[idx].mean()))
    if not vals:
        return [0.0, 0.0]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def summarize_subset(swaps: list[list[str]], raw_hits: dict[str, list[int]], mask: list[bool]) -> dict:
    idxs = [i for i, keep in enumerate(mask) if keep]
    n = len(idxs)
    clusters = [swaps[i][2] for i in idxs]  # donor_answer
    method_stats = {}
    for m in METHODS:
        h = [raw_hits[m][i] for i in idxs]
        hits_sum = int(sum(h))
        acc = round(100.0 * hits_sum / n, 2) if n > 0 else 0.0
        ci = cluster_bootstrap_ci(h, clusters) if n > 0 else [0.0, 0.0]
        method_stats[m] = {"hits": hits_sum, "n": n, "acc_pct": acc, "cluster_ci95": ci}

    rot_hits = method_stats["rotation"]["hits"]
    self_hits = method_stats["self_swap"]["hits"]
    best_ctrl = max(
        method_stats["random_rotation"]["acc_pct"],
        method_stats["shuffled_rotation"]["acc_pct"],
        method_stats["mean_key"]["acc_pct"],
    )
    retention = round(rot_hits / self_hits, 3) if self_hits > 0 else None
    ret_ci = (
        cluster_bootstrap_ci(
            [raw_hits["rotation"][i] for i in idxs],
            clusters,
            b_hits=[raw_hits["self_swap"][i] for i in idxs],
        )
        if self_hits > 0
        else [0.0, 0.0]
    )
    return {
        "n_swaps": n,
        "distinct_donor_answers": len(set(clusters)),
        "methods": method_stats,
        "best_control_acc_pct": best_ctrl,
        "retention_vs_self_swap": retention,
        "retention_cluster_ci95": ret_ci,
    }


def main() -> None:
    report: dict = {"pairs": {}, "pooled": {}, "qwen05_to_smol360_deep_dive": {}}

    pooled_swaps: list[list[str]] = []
    pooled_raw: dict[str, list[int]] = {m: [] for m in METHODS}

    for label, fname in PAIR_FILES:
        data = json.loads((UPSTREAM_RESULTS / fname).read_text(encoding="utf-8"))
        swaps = data["test_swaps_list"]
        raw = data["raw_hits"]

        for i, sw in enumerate(swaps):
            # Namespace cluster by pair+answer or answer; use pair+answer so clusters stay pair-respecting,
            # and also store raw donor answer
            pooled_swaps.append([sw[0], sw[1], sw[2], sw[3], sw[4], label])
            for m in METHODS:
                pooled_raw[m].append(raw[m][i])

        all_mask = [True] * len(swaps)
        lang_mask = [sw[0] in LANG_RELATIONS for sw in swaps]
        non_lang_mask = [sw[0] not in LANG_RELATIONS for sw in swaps]

        # Correlate val_grid and mknn_grid over all evaluated validation layer pairs
        common_keys = sorted(set(data["val_grid"].keys()) & set(data["mknn_grid"].keys()))
        val_vals = [data["val_grid"][k] for k in common_keys]
        mknn_vals = [data["mknn_grid"][k] for k in common_keys]
        rho, pval = spearmanr(mknn_vals, val_vals)

        n_val_facts = data["facts_per_split"]["val"]
        mknn_random_baseline = round(10.0 / (n_val_facts - 1), 4)

        # Per-relation table for ALL key methods
        per_rel_detailed = {}
        rels_present = sorted({sw[0] for sw in swaps})
        for r in rels_present:
            rmask = [sw[0] == r for sw in swaps]
            r_idxs = [i for i, keep in enumerate(rmask) if keep]
            rn = len(r_idxs)
            per_rel_detailed[r] = {
                "name": RELATION_NAMES.get(r, r),
                "is_language_relation": r in LANG_RELATIONS,
                "n": rn,
                "rotation_hits": int(sum(raw["rotation"][i] for i in r_idxs)),
                "rotation_pct": round(100.0 * sum(raw["rotation"][i] for i in r_idxs) / rn, 1),
                "self_swap_hits": int(sum(raw["self_swap"][i] for i in r_idxs)),
                "self_swap_pct": round(100.0 * sum(raw["self_swap"][i] for i in r_idxs) / rn, 1),
                "mknn_layer_hits": int(sum(raw["rotation_at_mknn_layers"][i] for i in r_idxs)),
                "best_ctrl_hits": max(
                    int(sum(raw["random_rotation"][i] for i in r_idxs)),
                    int(sum(raw["shuffled_rotation"][i] for i in r_idxs)),
                    int(sum(raw["mean_key"][i] for i in r_idxs)),
                ),
            }

        report["pairs"][label] = {
            "layers_donor": data["layers_donor"],
            "layers_recipient": data["layers_recipient"],
            "selected_layers": data["selected_layers"],
            "selected_depth": data["selected_depth"],
            "mknn_at_selected": data["mknn_at_selected"],
            "mknn_peak_layers": data["mknn_layers"],
            "mknn_peak_depth": data["mknn_depth"],
            "mknn_peak_value": data["mknn_value"],
            "mknn_random_chance_baseline": mknn_random_baseline,
            "val_vs_mknn_spearman_on_searched_grid": {
                "n_layer_pairs": len(common_keys),
                "spearman_rho": round(float(rho), 4),
                "p_value": round(float(pval), 6),
            },
            "self_swap_val_by_layer": {
                int(k): {
                    "depth": round(int(k) / data["layers_recipient"], 3),
                    "val_acc_pct": round(100.0 * v, 1),
                }
                for k, v in sorted(data["self_swap_val_by_layer"].items(), key=lambda kv: int(kv[0]))
            },
            "all_relations": summarize_subset(swaps, raw, all_mask),
            "language_relations_only": summarize_subset(swaps, raw, lang_mask),
            "non_language_relations_only": summarize_subset(swaps, raw, non_lang_mask),
            "per_relation_detailed": per_rel_detailed,
        }

        if fname == "qwen05_to_smol360.json":
            # Extract concrete illustrative examples for learning-by-doing walkthrough
            examples = {
                "non_language_rotation_hits": [],
                "language_rotation_hits": [],
                "self_swap_hit_but_rotation_miss": [],
                "both_self_swap_and_rotation_miss": [],
            }
            for i, sw in enumerate(swaps):
                rel, d_subj, d_ans, r_subj, r_ans = sw
                item = {
                    "swap_index": i,
                    "relation": rel,
                    "relation_desc": RELATION_NAMES.get(rel, rel),
                    "donor_subject": d_subj,
                    "donor_answer_target": d_ans,
                    "recipient_subject_overwritten": r_subj,
                    "recipient_original_answer": r_ans,
                    "rotation_hit": raw["rotation"][i],
                    "self_swap_hit": raw["self_swap"][i],
                    "mknn_layer_hit": raw["rotation_at_mknn_layers"][i],
                    "random_hit": raw["random_rotation"][i],
                }
                if rel not in LANG_RELATIONS and raw["rotation"][i] == 1 and raw["random_rotation"][i] == 0:
                    if len(examples["non_language_rotation_hits"]) < 6:
                        examples["non_language_rotation_hits"].append(item)
                elif rel in LANG_RELATIONS and raw["rotation"][i] == 1 and raw["random_rotation"][i] == 0:
                    if len(examples["language_rotation_hits"]) < 4:
                        examples["language_rotation_hits"].append(item)
                elif raw["self_swap"][i] == 1 and raw["rotation"][i] == 0:
                    if len(examples["self_swap_hit_but_rotation_miss"]) < 4:
                        examples["self_swap_hit_but_rotation_miss"].append(item)
                elif raw["self_swap"][i] == 0 and raw["rotation"][i] == 0:
                    if len(examples["both_self_swap_and_rotation_miss"]) < 4:
                        examples["both_self_swap_and_rotation_miss"].append(item)

            # Also inspect earlier_runs comparison
            earlier_json = json.loads(
                (UPSTREAM_RESULTS / "earlier_runs" / "earlier_run_before_answer_in_subject_filter_qwen05_to_smol360.json").read_text(
                    encoding="utf-8"
                )
            )
            report["qwen05_to_smol360_deep_dive"] = {
                "examples": examples,
                "earlier_run_comparison": {
                    "before_lexical_filter_and_restricted_mknn_grid": {
                        "kept_facts": earlier_json["kept"],
                        "test_swaps": earlier_json["test_swaps"],
                        "selected_layers": earlier_json["selected_layers"],
                        "rotation_acc_pct": earlier_json["test"]["rotation"]["acc"],
                        "mknn_searched_only_upto_65pct_depth_layers": earlier_json["mknn_layers"],
                        "mknn_searched_only_upto_65pct_depth_value": earlier_json["mknn_value"],
                        "rotation_at_restricted_mknn_acc_pct": earlier_json["test"]["rotation_at_mknn_layers"]["acc"],
                    },
                    "final_clean_run_full_mknn_grid": {
                        "kept_facts": data["kept"],
                        "dropped_answer_in_subject": data["dropped_answer_in_subject"],
                        "dropped_first_token": data["dropped_first_token"],
                        "test_swaps": data["test_swaps"],
                        "selected_layers": data["selected_layers"],
                        "rotation_acc_pct": data["test"]["rotation"]["acc"],
                        "mknn_full_grid_peak_layers": data["mknn_layers"],
                        "mknn_full_grid_peak_value": data["mknn_value"],
                        "rotation_at_full_mknn_acc_pct": data["test"]["rotation_at_mknn_layers"]["acc"],
                    },
                },
            }

    # Pooled summary across all 4 model pairs
    all_p_mask = [True] * len(pooled_swaps)
    lang_p_mask = [sw[0] in LANG_RELATIONS for sw in pooled_swaps]
    non_lang_p_mask = [sw[0] not in LANG_RELATIONS for sw in pooled_swaps]
    report["pooled"] = {
        "all_relations": summarize_subset(pooled_swaps, pooled_raw, all_p_mask),
        "language_relations_only": summarize_subset(pooled_swaps, pooled_raw, lang_p_mask),
        "non_language_relations_only": summarize_subset(pooled_swaps, pooled_raw, non_lang_p_mask),
    }

    out_file = OUT_DIR / "step2_audit_report.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print concise console digest
    print("=== STEP 2 AUDIT COMPLETE ===")
    print(f"Saved full JSON report to: {out_file}\n")

    q = report["pairs"]["Qwen2.5-0.5B -> SmolLM2-360M"]
    print("--- 1. Target Pair: Qwen2.5-0.5B (24L) -> SmolLM2-360M (32L) ---")
    print(f"Functional selected layers: {q['selected_layers']} (depth {q['selected_depth']}), mKNN={q['mknn_at_selected']}")
    print(f"mKNN peak layers:           {q['mknn_peak_layers']} (depth {q['mknn_peak_depth']}), mKNN={q['mknn_peak_value']} (random chance={q['mknn_random_chance_baseline']})")
    print(f"Spearman(mKNN, ValTransfer) on searched grid ({q['val_vs_mknn_spearman_on_searched_grid']['n_layer_pairs']} pairs): "
          f"rho={q['val_vs_mknn_spearman_on_searched_grid']['spearman_rho']}, p={q['val_vs_mknn_spearman_on_searched_grid']['p_value']}")
    for split_name, key in [
        ("ALL (n=206)", "all_relations"),
        ("LANGUAGE ONLY (P103/P37/P364, n=133)", "language_relations_only"),
        ("NON-LANGUAGE ONLY (n=73)", "non_language_relations_only"),
    ]:
        sub = q[key]
        ms = sub["methods"]
        print(f"  [{split_name}]")
        print(f"    Rotation:          {ms['rotation']['hits']}/{sub['n_swaps']} = {ms['rotation']['acc_pct']}% (95% CI {ms['rotation']['cluster_ci95']})")
        print(f"    Self-swap ceiling: {ms['self_swap']['hits']}/{sub['n_swaps']} = {ms['self_swap']['acc_pct']}% | Retention={sub['retention_vs_self_swap']}")
        print(f"    Rotation@mKNN:     {ms['rotation_at_mknn_layers']['hits']}/{sub['n_swaps']} = {ms['rotation_at_mknn_layers']['acc_pct']}%")
        print(f"    Random / Shuffled / MeanKey: {ms['random_rotation']['acc_pct']}% / {ms['shuffled_rotation']['acc_pct']}% / {ms['mean_key']['acc_pct']}%")

    print("\n--- 2. Pooled Across All 4 Model Pairs (n=895) ---")
    for split_name, key in [
        ("ALL (n=895)", "all_relations"),
        ("LANGUAGE ONLY (n=569)", "language_relations_only"),
        ("NON-LANGUAGE ONLY (n=326)", "non_language_relations_only"),
    ]:
        sub = report["pooled"][key]
        ms = sub["methods"]
        print(f"  [{split_name}]")
        print(f"    Rotation:          {ms['rotation']['hits']}/{sub['n_swaps']} = {ms['rotation']['acc_pct']}% (95% CI {ms['rotation']['cluster_ci95']})")
        print(f"    Self-swap ceiling: {ms['self_swap']['hits']}/{sub['n_swaps']} = {ms['self_swap']['acc_pct']}% | Retention={sub['retention_vs_self_swap']}")
        print(f"    Rotation@mKNN:     {ms['rotation_at_mknn_layers']['hits']}/{sub['n_swaps']} = {ms['rotation_at_mknn_layers']['acc_pct']}%")
        print(f"    Random / Shuffled / MeanKey: {ms['random_rotation']['acc_pct']}% / {ms['shuffled_rotation']['acc_pct']}% / {ms['mean_key']['acc_pct']}%")

    print("\n--- 3. Concrete Non-Language Swap Hits (Qwen05 -> Smol360) ---")
    for ex in report["qwen05_to_smol360_deep_dive"]["examples"]["non_language_rotation_hits"]:
        print(f"  [{ex['relation']} {ex['relation_desc']}] Donor=({ex['donor_subject']} -> {ex['donor_answer_target']}) "
              f"injected into Recipient=({ex['recipient_subject_overwritten']}, orig={ex['recipient_original_answer']}) "
              f"=> Rot={ex['rotation_hit']}, Self={ex['self_swap_hit']}, mKNN_L={ex['mknn_layer_hit']}")


if __name__ == "__main__":
    main()
