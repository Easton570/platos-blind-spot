# Static Similarity Is Circuit-Blind

**Spatial-Depth Double Dissociation and Unembedding Decomposition of Cross-Model Latent Alignment**

[![Technical Report PDF](https://img.shields.io/badge/Technical%20Report-PDF-b31b1b.svg)](https://github.com/Easton570/platos-blind-spot/releases/latest/download/platos_blind_spot_report.pdf)
[![Open Main 4-Pair Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Easton570/platos-blind-spot/blob/main/colab/platos_key_v3_paper_upgrade.ipynb)
[![Open Fast 3B Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Easton570/platos-blind-spot/blob/main/colab/platos_key_v3_4th_dir_fast.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **TL;DR** — Across 4 cross-family directed LLM pairs (`Qwen2.5-0.5B/3B ↔ SmolLM2-360M/1.7B`), all four standard static geometric similarity metrics (**mKNN**, **Linear CKA**, **Debiased CKA**, **RSA**) fail symmetrically at selecting layers for zero-training orthogonal Procrustes activation transplantation. At the final prompt token, **15/16** metric peaks yield **0.0%** cross-model transfer even when CKA and RSA hit **0.97–0.99**, whereas within-model causal availability (`Self-swap`) tracks cross-model transfer at **ρ = +0.83 to +0.999** (*p* < 10⁻⁶).

<p align="center">
  <img src="figures/png/fig1_4pair_x_curves.png" alt="Universal Spatial-Depth Double Dissociation (X-Curve)" width="92%">
</p>

---

## Key Empirical Findings

### 1. Universal Spatial-Depth Double Dissociation (75–81% Depth)
Sweeping matched relative depths at two strictly separated residual-stream sites (`100%` of test swaps satisfy $t_{\text{last}} > t_{\text{subj}}$ on CounterFact) produces a conserved X-shaped handoff across all four directions and a $6\times$ parameter scale jump:

| Directed Pair ($L_A \to L_B$) | Clean Joint Facts | Mid-Layer Subject Best (Rot / Self) | Crossover Depth | Subject Cliff (`0.0%`) | Late Final-Token Best (Rot / Self) | $\rho(\text{Self}, \text{Rot})$ (Subj / Final) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B → SmolLM2-360M` (24→32) | 846 | 31.1% / 36.4% | **81.2%** | 84.4% | 82.0% / 88.8% | `+0.831` / `+0.999` |
| `SmolLM2-360M → Qwen2.5-0.5B` (32→24) | 846 | 33.0% / 43.2% | **75.0%** | 91.7% | 83.5% / 97.6% | `+0.929` / `+0.904` |
| `Qwen2.5-3B → SmolLM2-1.7B` (36→24) | 1,223 | **47.5%** / 55.8% | **79.2%** | 83.3% | 82.2% / 90.8% | `+0.966` / `+0.857` |
| `SmolLM2-1.7B → Qwen2.5-3B` (24→36) | 1,217 | 38.8% / 43.8% | **77.8%** | 91.7% | **91.8%** / 95.4% | `+0.829` / `+0.945` |

In `SmolLM2-1.7B → Qwen2.5-3B`, a **single transformer block** (`L27 → L28`) drops subject `Self-swap` from `41.8% → 5.9%` (`Rot: 34.5% → 5.6%`) while lifting final-token `Self-swap` from `2.3% → 66.5%` (`Rot: 2.6% → 55.6%`), peaking at **91.8%** at `L32`.

### 2. Symmetric Blind Spot Across All Four Static Geometric Metrics
- **Final prompt token (peaking too early — *template-syntax confound*):** **15/16** pair–metric peak selections yield **0.0%** transfer (and 1/16 yields `0.3%`), even while Linear CKA, Debiased CKA, and RSA reach **0.97–0.99** at 4–50% depth by clustering identical prompt endings (*"is"*, *"by"*, *"in"*). Once entity-specific answers arrive in deep layers, static similarity dips while causal transfer climbs to `>80%` (deep-layer $\rho \in [-0.54, -0.91]$).
- **Subject token (peaking too late — *retired semantic fossils*):** Every metric peaks at **71–92%** depth after downstream attention heads have already finished reading the subject (`mKNN` peak gives `0.0%` in 3/4 pairs; on `SmolLM2-1.7B → Qwen2.5-3B`, Linear CKA, Debiased CKA, and RSA all peak at `L30` yielding just `4.0%` vs. `38.8%` optimal).

<p align="center">
  <img src="figures/png/fig2_all_static_metrics_failure.png" alt="Dual Failure Mode of All Four Static Metrics" width="92%">
</p>

### 3. Unembedding Subspace Decomposition (`100% Answer-Disjoint` & Pure Static $W_U$)
Using strictly **100% Answer-Disjoint** splits ($n = 114\text{--}300$ target answers never seen during Procrustes fitting) and a zero-hidden-state **pure static unembedding rotation** ($R_{W_U}$ fit on 2,000 shared non-test English words over $W_{\text{lm\_head}} \odot \gamma_{\text{RMSNorm}}$):

- **Mid-layer subject space** is pre-unembedding semantic alignment: pure $R_{W_U}$ sits at the control floor (`0.0–1.6%` on non-language entities), whereas hidden-state rotation reaches **26.3–29.0%** on strictly unseen answers at 3B↔1.7B (`0.3–1.3%` controls).
- **Late-layer final token** generalizes to **39.5–64.0%** of strictly unseen target answers (**0.0%** controls across all four pairs), beating pure static $R_{W_U}$ (`4.3–25.9%`) by **+16.4 to +59.7 percentage points** in every pair (e.g., **64.0% vs. 4.3%** in `SmolLM2-1.7B → Qwen2.5-3B` at `L32/36`).

<p align="center">
  <img src="figures/png/fig3_unembedding_decomposition.png" alt="Unembedding Subspace Decomposition" width="92%">
</p>

---

## Technical Report & Reproducibility

- **Compiled Technical Report (PDF, 10 pages):** [Download `platos_blind_spot_report.pdf`](https://github.com/Easton570/platos-blind-spot/releases/latest/download/platos_blind_spot_report.pdf) (built cleanly from [`paper/main.tex`](paper/main.tex) with true vector PDF figures).

Everything runs end-to-end on a **free Google Colab T4 GPU (15 GB VRAM)** using open Apache-2.0 checkpoints (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-3B`, `HuggingFaceTB/SmolLM2-360M`, `HuggingFaceTB/SmolLM2-1.7B`) with zero model training.

### Option 1: Re-run Full GPU Sweeps in Google Colab
1. **Main 4-Direction + 4-Metric + Unembedding Notebook:** [colab/platos_key_v3_paper_upgrade.ipynb](colab/platos_key_v3_paper_upgrade.ipynb)
2. **Fast `fp32`-SVD Notebook for `SmolLM2-1.7B → Qwen2.5-3B` (~8 min on T4):** [colab/platos_key_v3_4th_dir_fast.ipynb](colab/platos_key_v3_4th_dir_fast.ipynb)
3. **Scale-1 Pilot & Full 31-Layer Double-Dissociation Notebook:** [colab/platos_key_colab_gpu.ipynb](colab/platos_key_colab_gpu.ipynb)

### Option 2: Verify Every Table & Figure Locally from Checked-In JSON Logs
```bash
git clone https://github.com/Easton570/platos-blind-spot.git
cd platos-blind-spot
pip install -r requirements.txt

# Tabulate all 4 directed pairs (X-curve, 4 static metrics, unembedding decomposition)
python3 scripts/analyze_v3_complete_4pairs.py

# Tabulate the full 31-layer Scale-1 double dissociation scan
python3 scripts/analyze_double_dissociation.py

# Regenerate all 4 vector PDF + high-DPI PNG figures from JSON logs (requires Chrome)
python3 scripts/generate_zlab_vector_figures.py
```

---

## Repository Structure

```text
platos-blind-spot/
├── paper/                          # Technical report LaTeX source (main.tex, references.bib, vector PDFs)
├── colab/                          # Self-contained Google Colab T4 notebooks
├── figures/
│   ├── pdf/                        # Publication vector PDF figures (fig1–fig4)
│   └── png/                        # High-DPI PNG mirrors rendered from the same vector sources
├── outputs/
│   ├── colab_run_v3_complete/      # Complete 4-direction JSON records (v3_*.json)
│   ├── colab_run_v2/               # Scale-1 31-layer mechanism & double-dissociation JSON logs
│   └── step2_audit_report.json     # Upstream 4-pair non-language ablation audit (n = 895)
├── scripts/                        # Analysis, notebook builder, and vector figure scripts
├── requirements.txt
└── LICENSE
```

## Scope & Caveats

This working draft evaluates single-hop factual recall on CounterFact, base models up to 3B parameters, and closed-form orthogonal Procrustes maps along matched relative-depth diagonals. Extending this four-metric double-dissociation protocol to larger scales (7B–70B), post-trained (SFT/RLHF) checkpoints, multi-hop reasoning, and Vision-Language Models is ongoing follow-up work.

## Citation

```bibtex
@misc{easton2026circuitblind,
  title={Static Similarity Is Circuit-Blind: Spatial-Depth Double Dissociation and Unembedding Decomposition of Cross-Model Latent Alignment},
  author={Easton},
  year={2026},
  howpublished={Technical Report, GitHub: Easton570/platos-blind-spot},
  url={https://github.com/Easton570/platos-blind-spot}
}
```

## Acknowledgments

Built upon the ideas and open-source artifacts of [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Stanford Hazy Research), the [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (Huh et al., ICML 2024), [P0rt/platos-key-small-models](https://github.com/P0rt/platos-key-small-models), and the open Apache-2.0 model families **Qwen2.5** and **SmolLM2**.
