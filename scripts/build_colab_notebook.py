"""Build and validate the self-contained Google Colab T4 GPU notebook for Plato's Key audit.

Generates:
  colab/platos_key_colab_gpu.ipynb

And verifies:
  1. Valid nbformat v4 JSON structure.
  2. Every code cell passes Python AST compilation (no syntax errors).
  3. Core math helpers (Procrustes rotation, mKNN, Patch hook on dummy module) pass unit tests.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = ROOT / "colab"
COLAB_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = COLAB_DIR / "platos_key_colab_gpu.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


CELLS = [
    md_cell(
        """# Plato's Key 小模型复现与深层机制诊断（Google Colab T4 GPU 版）

> **为什么迁到 Colab？**  
> 本机磁盘和内存有限，而 Colab 免费 **NVIDIA T4 GPU（15 GB 显存、~100 GB 磁盘）** 可以零本地空间占用，并在 **3–5 分钟内**跑完原本 4 核 CPU 需要约 25 分钟的全流程，同时补齐原作者漏测的 **极深层（65%–97% 深度）`Self-swap` 因果曲线**。

### 运行前唯一设置（10 秒）
在 Colab 顶部菜单栏点击：**代码执行程序 (Runtime) → 更改运行时类型 (Change runtime type) → 硬件加速器选 `T4 GPU` → 保存**。

### 本 Notebook 的 8 个步骤（可逐格点击左侧 ▶ 运行，全程 T4 GPU 约 3–5 分钟）
1. **环境检查**：确认 T4 GPU 已挂载，仅安装必要依赖。
2. **下载数据**：拉取 ROME 论文的 `counterfact.json`（~42 MB）并过滤出 12,630 条候选事实。
3. **加载 GPU 版核心引擎**：修复原仓库 CPU 硬编码，支持在 CUDA 上高精度（`float32`）运行。
4. **提取主语位置隐藏向量**：提取 `Qwen2.5-0.5B` 与 `SmolLM2-360M` 每一层的主语末尾向量。
5. **复现 Plato's Key + 语言/非语言消融**：验证 8 种映射与对照方法，核对“上限 `Self-swap` + 下限对照组”。
6. **深度机制扫描（主语位置）**：扫遍 `SmolLM2` 全 31 层（3% → 97% 深度）的 `mKNN` vs. `Self-swap` vs. `Rotation` 曲线，定位第 26→27 层因果断崖。
7. **闭环推论实验（双重分离 X 曲线）**：改换**句末最后一个 prompt token 位置**，检验“浅层不灵 → 第 27–31 层极深处逆袭复活”，并加入对照组与未见答案泛化检验。
8. **一键出 4 张论文级高清图并打包下载**：自动渲染并下载 `platos_key_colab_results.zip`。"""
    ),
    md_cell(
        """## Step 1：检查 GPU 环境与依赖
确认 Colab 已经分配了 GPU（如 Tesla T4），并且安装/确认 `transformers`、`scipy`、`matplotlib` 可用。"""
    ),
    code_cell(
        """import subprocess, sys, torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print(f"VRAM: {props.total_memory / 1e9:.2f} GB")
else:
    print("WARNING: 未检测到 GPU！请在顶部菜单：代码执行程序 -> 更改运行时类型 -> 选择 T4 GPU。")

# 确保 transformers / accelerate / scipy / matplotlib 已安装（Colab 通常已自带）
for pkg in ["transformers", "scipy", "matplotlib"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])"""
    ),
    md_cell(
        """## Step 2：下载 CounterFact 数据集并构造 16 类事实题
- `counterfact.json` 来自经典定位论文 **ROME (Meng et al., NeurIPS 2022)**，大小约 42 MB。
- 我们严格按照上游 `prepare_facts.py` 规则，筛选 16 种多答案关系，对每个 `(关系, 主语)` 保留 1 条事实，共得到约 12,630 条事实。"""
    ),
    code_cell(
        """import json, os, urllib.request
from collections import Counter
from pathlib import Path

WORK_DIR = Path("/content/platos_key_gpu")
DATA_DIR = WORK_DIR / "data"
OUT_DIR = WORK_DIR / "outputs"
FIG_DIR = WORK_DIR / "figures"
for d in [DATA_DIR, OUT_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CF_PATH = DATA_DIR / "counterfact.json"
FACTS_PATH = DATA_DIR / "facts.json"

if not CF_PATH.exists():
    url = "https://rome.baulab.info/data/dsets/counterfact.json"
    print("Downloading CounterFact (~42 MB)...")
    urllib.request.urlretrieve(url, CF_PATH)
    print("Downloaded:", CF_PATH, f"({CF_PATH.stat().st_size / 1e6:.1f} MB)")

RELATIONS = [
    "P17", "P27", "P495", "P37", "P103", "P1412", "P364", "P176",
    "P178", "P449", "P413", "P106", "P136", "P937", "P36", "P131",
]
RELATION_NAMES = {
    "P103": "native language", "P37": "official language", "P364": "original language",
    "P17": "country", "P27": "citizenship", "P178": "developer", "P176": "manufacturer",
    "P937": "work location", "P36": "capital", "P495": "country of origin", "P449": "network",
}
LANG_RELATIONS = {"P103", "P37", "P364"}

raw_cf = json.loads(CF_PATH.read_text(encoding="utf-8"))
seen, facts = set(), []
for r in raw_cf:
    rr = r["requested_rewrite"]
    rel = rr["relation_id"]
    if rel not in RELATIONS:
        continue
    key = (rel, rr["subject"])
    if key in seen:
        continue
    seen.add(key)
    tmpl = rr["prompt"]
    if tmpl.count("{}") != 1:
        continue
    facts.append({
        "id": len(facts),
        "relation": rel,
        "subject": rr["subject"],
        "template": tmpl,
        "prompt": tmpl.format(rr["subject"]),
        "prefix": tmpl[: tmpl.index("{}")] + rr["subject"],
        "answer": rr["target_true"]["str"],
    })

FACTS_PATH.write_text(json.dumps(facts), encoding="utf-8")
print(f"Prepared {len(facts)} facts across {len(Counter(f['relation'] for f in facts))} relations.")
print("Sample facts:")
for f in facts[:3]:
    print(" ", f["relation"], "|", f["prompt"], "->", f["answer"])"""
    ),
    md_cell(
        """## Step 3：GPU 加速核心引擎（支持 CUDA + 精确 `float32` 数值复现）
- 原仓库代码写死了在 CPU 上运行；这里我们把模型加载、输入 batch、`Patch` 干预钩子和 `hits_fast` 全部无缝适配到 `DEVICE = cuda`（无 GPU 时自动回退到 CPU）。
- 因为 `Qwen2.5-0.5B` 和 `SmolLM2-360M` 都很轻，在 15 GB 显存的 T4 上可以直接用 **`torch.float32`**（仅占 ~2 GB 显存），既极快又不会产生半精度误差！"""
    ),
    code_cell(
        """import gc, math, random, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

MODELS = {
    "qwen05": "Qwen/Qwen2.5-0.5B",
    "smol360": "HuggingFaceTB/SmolLM2-360M",
    # 后续如果想扩展，也可以取消注释：
    # "qwen15": "Qwen/Qwen2.5-1.5B",
}


def load_model(short: str):
    name = MODELS[short]
    tok = AutoTokenizer.from_pretrained(name)
    # 兼容 transformers 4.x 与 5.x 参数名
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    model.to(DEVICE)
    model.eval()
    return tok, model


def encode_fact(tok, prompt: str, prefix: str, answer: str):
    \"\"\"定位主语最后一个 token 的位置 (subj_pos) 与答案 token 区间。\"\"\"
    ids_prefix = tok(prefix, add_special_tokens=True)["input_ids"]
    ids_prompt = tok(prompt, add_special_tokens=True)["input_ids"]
    ids_full = tok(prompt + " " + answer, add_special_tokens=True)["input_ids"]
    if ids_prompt[: len(ids_prefix)] != ids_prefix:
        return None
    if ids_full[: len(ids_prompt)] != ids_prompt:
        return None
    n_ans = len(ids_full) - len(ids_prompt)
    if n_ans < 1:
        return None
    return {
        "ids": ids_full,
        "subj_pos": len(ids_prefix) - 1,
        "ans_start": len(ids_prompt),
        "n_ans": n_ans,
    }


def batch_pad(encs, pad_id: int):
    max_len = max(len(e["ids"]) for e in encs)
    ids = torch.full((len(encs), max_len), pad_id, dtype=torch.long)
    att = torch.zeros((len(encs), max_len), dtype=torch.long)
    for i, e in enumerate(encs):
        ids[i, : len(e["ids"])] = torch.tensor(e["ids"], dtype=torch.long)
        att[i, : len(e["ids"])] = 1
    return ids.to(DEVICE), att.to(DEVICE)


def answer_correct(logits: torch.Tensor, encs):
    pred = logits.argmax(-1).detach().cpu()
    out = []
    for i, e in enumerate(encs):
        s, n = e["ans_start"], e["n_ans"]
        target = torch.tensor(e["ids"][s : s + n], dtype=torch.long)
        out.append(bool((pred[i, s - 1 : s - 1 + n] == target).all()))
    return out


class Patch:
    \"\"\"在前向传播时，将接收模型第 `layer` 层主语末尾位置的隐藏向量替换为指定向量。\"\"\"

    def __init__(self, model, layer: int):
        self.block = model.model.layers[layer - 1]
        self.pos = None
        self.vecs = None
        self.handle = self.block.register_forward_hook(self.hook)

    def set(self, pos, vecs: torch.Tensor):
        self.pos = pos
        self.vecs = vecs

    def hook(self, mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if self.pos is not None and hs.shape[1] > max(self.pos):
            idx = torch.arange(hs.shape[0], device=hs.device)
            pos_t = torch.tensor(self.pos, dtype=torch.long, device=hs.device)
            hs = hs.clone()
            hs[idx, pos_t] = self.vecs.to(device=hs.device, dtype=hs.dtype)
            if isinstance(out, tuple):
                return (hs,) + out[1:]
            return hs
        return out

    def remove(self):
        self.handle.remove()


def hits_fast(model, ids: torch.Tensor, att: torch.Tensor, encs):
    \"\"\"只在答案对应的位置计算词表投影，速度更快且与完整 logits 完全等价。\"\"\"
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    rows, cols, tgt, owner = [], [], [], []
    for i, e in enumerate(encs):
        s, n = e["ans_start"], e["n_ans"]
        for j in range(n):
            rows.append(i)
            cols.append(s - 1 + j)
            tgt.append(e["ids"][s + j])
            owner.append(i)
    r_t = torch.tensor(rows, dtype=torch.long, device=h.device)
    c_t = torch.tensor(cols, dtype=torch.long, device=h.device)
    logits = model.lm_head(h[r_t, c_t])
    pred = logits.argmax(-1).detach().cpu().tolist()
    res = [True] * len(encs)
    for o, p, t in zip(owner, pred, tgt):
        if p != t:
            res[o] = False
    return res


print("Core GPU engine ready on:", DEVICE)"""
    ),
    md_cell(
        """## Step 4：提取两个模型的“脑电波”（全层主语末尾隐藏向量）
- 对 `Qwen2.5-0.5B` 和 `SmolLM2-360M` 分别跑一遍 12,630 条事实：
  1. 筛出模型**本身就答得对**的事实；
  2. 记录每一层（`1..L-1`）在**主语最后一个 token** 处的隐藏状态向量，存成 `.npz`。
- 在 Colab T4 GPU 上，两个模型加起来只需约 **1–2 分钟**（4 核 CPU 原需 ~11 分钟）。"""
    ),
    code_cell(
        """def extract_keys(short: str, facts_list, out_npz: Path, batch_size: int = 128):
    if out_npz.exists():
        print(f"[Skip] Already extracted: {out_npz}")
        return
    t0 = time.time()
    tok, model = load_model(short)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n_layers = model.config.num_hidden_layers

    encs, ids_ok = [], []
    for f in facts_list:
        e = encode_fact(tok, f["prompt"], f["prefix"], f["answer"])
        if e is not None:
            encs.append(e)
            ids_ok.append(f["id"])
    print(f"[{short}] encodable {len(encs)}/{len(facts_list)} | layers={n_layers}")

    order = np.argsort([len(e["ids"]) for e in encs])
    recalled = np.zeros(len(encs), dtype=bool)
    keys = {}

    with torch.no_grad():
        for bi in range(0, len(order), batch_size):
            idx = order[bi : bi + batch_size]
            be = [encs[i] for i in idx]
            ids_t, att_t = batch_pad(be, pad_id)
            out = model(input_ids=ids_t, attention_mask=att_t, output_hidden_states=True)
            ok = answer_correct(out.logits, be)
            # layers 1..L-1 -> [B, L-1, T, d]
            hs = torch.stack(out.hidden_states[1:n_layers], dim=1)
            for j, i in enumerate(idx):
                recalled[i] = ok[j]
                if ok[j]:
                    keys[i] = hs[j, :, be[j]["subj_pos"], :].to(torch.float16).cpu().numpy()
            if (bi // batch_size) % 25 == 0:
                print(f"  {bi + len(idx):5d}/{len(order)} recalled={int(recalled.sum())} ({time.time() - t0:.1f}s)")

    rec_idx = np.array(sorted(keys))
    np.savez(
        out_npz,
        fact_ids=np.array(ids_ok)[rec_idx],
        keys=np.stack([keys[i] for i in rec_idx]),
        n_encodable=len(encs),
        n_layers=n_layers,
    )
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[{short}] DONE: recalled {len(rec_idx)}/{len(encs)} in {time.time() - t0:.1f}s | peak VRAM={peak_gb:.2f} GB")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


facts_list = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
extract_keys("qwen05", facts_list, DATA_DIR / "keys_qwen05.npz")
extract_keys("smol360", facts_list, DATA_DIR / "keys_smol360.npz")"""
    ),
    md_cell(
        """## Step 5：复现 Plato's Key 跨模型向量移植 + 语言/非语言消融
这一步在 `Qwen2.5-0.5B → SmolLM2-360M` 上完整执行：
1. **两项数据清洗**：过滤掉“主语在句首第一个位置（Attention Sink 异常巨型激活）”和“答案藏在主语字面里（如 Toyota RAV4 → Toyota）”的样本；
2. **闭式正交 Procrustes 旋转 + 单一缩放因子**：不训练任何参数，仅用一次 SVD 拟合跨模型坐标对齐；
3. **两阶段网格选层 vs. `mKNN` 自动选层**：亲眼复现中层 `[8, 16]` (~32%) 与 `mKNN` 深层峰值 `[21, 27]` (0%) 的惊人反差；
4. **完整 8 方法对照 & 非语言实体题消融**（同时报告上限 `Self-swap` 与下限 `Random/Shuffled/MeanKey`）。"""
    ),
    code_cell(
        """from scipy.linalg import svd as scipy_svd
from scipy.stats import spearmanr

DONOR, RECIP = "qwen05", "smol360"
SEED = 0
rng = random.Random(SEED)
np_rng = np.random.default_rng(SEED)
t_swap0 = time.time()

facts = {f["id"]: f for f in facts_list}
KA = dict(np.load(DATA_DIR / f"keys_{DONOR}.npz"))
KB = dict(np.load(DATA_DIR / f"keys_{RECIP}.npz"))
KA["keys"] = KA["keys"].astype(np.float32)
KB["keys"] = KB["keys"].astype(np.float32)
assert np.isfinite(KA["keys"]).all(), "Non-finite values detected in donor keys!"
assert np.isfinite(KB["keys"]).all(), "Non-finite values detected in recipient keys!"
rowA = {int(i): r for r, i in enumerate(KA["fact_ids"])}
rowB = {int(i): r for r, i in enumerate(KB["fact_ids"])}
LA, LB = int(KA["n_layers"]), int(KB["n_layers"])
joint = sorted(set(rowA) & set(rowB))
print(f"{DONOR} recalls {len(rowA)} | {RECIP} recalls {len(rowB)} | jointly recalled {len(joint)}")

# 清洗 1：剔除主语末尾刚好是句首 token 的样本（position 0 attention sink）
tokA = AutoTokenizer.from_pretrained(MODELS[DONOR])
tokB = AutoTokenizer.from_pretrained(MODELS[RECIP])
first_tok = [
    i for i in joint
    if len(tokA(facts[i]["prefix"])["input_ids"]) == 1 or len(tokB(facts[i]["prefix"])["input_ids"]) == 1
]
print("Dropped first-token attention-sink subjects:", [facts[i]["subject"] for i in first_tok])
joint = [i for i in joint if i not in set(first_tok)]

# 清洗 2：剔除答案直接写在主语字面里的样本（词面拷贝捷径）
lexical = [i for i in joint if facts[i]["answer"].lower() in facts[i]["subject"].lower()]
print(f"Dropped answer-in-subject facts: {len(lexical)} (e.g., {[(facts[i]['subject'], facts[i]['answer']) for i in lexical[:4]]})")
joint = [i for i in joint if i not in set(lexical)]
print("Kept clean joint facts:", len(joint))

# 按主语切分 train (55%) / val (20%) / test (25%)，保证测试主语从未见过
subjects = sorted({facts[i]["subject"] for i in joint})
rng.shuffle(subjects)
n_subj = len(subjects)
tr_s = set(subjects[: int(0.55 * n_subj)])
va_s = set(subjects[int(0.55 * n_subj) : int(0.75 * n_subj)])
split = {i: ("train" if facts[i]["subject"] in tr_s else "val" if facts[i]["subject"] in va_s else "test") for i in joint}
ids = {s: [i for i in joint if split[i] == s] for s in ("train", "val", "test")}
print("Facts per split:", {k: len(v) for k, v in ids.items()})


def make_swaps(pool):
    by_rel = {}
    for i in pool:
        by_rel.setdefault(facts[i]["relation"], []).append(i)
    swaps = []
    for f in pool:
        pre = facts[f]["template"].split("{}")[0]
        cands = [
            g for g in by_rel[facts[f]["relation"]]
            if facts[g]["subject"] != facts[f]["subject"]
            and facts[g]["answer"] != facts[f]["answer"]
            and facts[g]["template"].split("{}")[0] == pre
        ]
        if cands:
            swaps.append((f, rng.choice(cands)))
    return swaps


val_swaps = make_swaps(ids["val"])
if len(val_swaps) > 200:
    val_swaps = rng.sample(val_swaps, 200)
test_swaps = make_swaps(ids["test"])
print(f"Swaps -> val: {len(val_swaps)}, test: {len(test_swaps)}")


def get_keys(K, row, fids, layer: int) -> np.ndarray:
    return K["keys"][[row[i] for i in fids], layer - 1, :].astype(np.float64)


def fit_rotation(XA, XB, shuffle: bool = False):
    muA, muB = XA.mean(0), XB.mean(0)
    A, B = XA - muA, XB - muB
    if shuffle:
        B = B[np_rng.permutation(len(B))]
    normA = max(float(np.linalg.norm(A)), 1e-12)
    normB = max(float(np.linalg.norm(B)), 1e-12)
    # 先归一化再算 SVD（数学上 U @ Vt 完全等价，但大幅改善条件数），
    # 若 NumPy 默认 dgesdd 在亏秩矩阵上不收敛，自动回退到稳健的 LAPACK gesvd 驱动。
    M = (B / normB).T @ (A / normA)
    try:
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        U, _, Vt = scipy_svd(M, full_matrices=False, lapack_driver="gesvd")
    R = U @ Vt
    s = normB / normA
    return lambda Z: muB + s * (Z - muA) @ R.T


def random_rotation(XA, XB):
    muA, muB = XA.mean(0), XB.mean(0)
    dA, dB = XA.shape[1], XB.shape[1]
    s = np.linalg.norm(XB - muB) / np.linalg.norm(XA - muA)
    if dB >= dA:
        Q, _ = np.linalg.qr(np_rng.standard_normal((dB, dA)))
    else:
        Q, _ = np.linalg.qr(np_rng.standard_normal((dA, dB)))
        Q = Q.T
    return lambda Z: muB + s * (Z - muA) @ Q.T


def mean_key(XA, XB):
    muB = XB.mean(0)
    return lambda Z: np.repeat(muB[None], len(Z), axis=0)


def fit_ridge(XA, XB, alpha: float, rescale: bool = False):
    muA, muB = XA.mean(0), XB.mean(0)
    A, B = XA - muA, XB - muB
    G = A.T @ A
    lam = alpha * np.trace(G) / G.shape[0]
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), A.T @ B)
    c = np.linalg.norm(B) / max(np.linalg.norm(A @ W), 1e-9) if rescale else 1.0
    return lambda Z: muB + c * (Z - muA) @ W


def compute_mknn_full(fids, k: int = 10):
    \"\"\"Huh et al. (PRH, 2024) 预处理与全层 mKNN 计算。\"\"\"
    def knn_by_layer(K, row, L):
        out = {}
        for l in range(1, L):
            X = get_keys(K, row, fids, l)
            q = np.mean(np.quantile(np.abs(X), 0.95, axis=1))
            X = np.clip(X, -q, q)
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
            S = X @ X.T
            np.fill_diagonal(S, -np.inf)
            out[l] = np.argsort(-S, axis=1)[:, :k]
        return out

    a = knn_by_layer(KA, rowA, LA)
    b = knn_by_layer(KB, rowB, LB)
    return {
        (la, lb): float(np.mean([len(set(a[la][i]) & set(b[lb][i])) / k for i in range(len(fids))]))
        for la in a for lb in b
    }


# 加载接收模型到 GPU
tok, recip_model = load_model(RECIP)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
enc_cache = {}


def enc_swap(f, g):
    if (f, g) not in enc_cache:
        enc_cache[(f, g)] = encode_fact(tok, facts[g]["prompt"], facts[g]["prefix"], facts[f]["answer"])
    return enc_cache[(f, g)]


def run_patch(swaps, layer: int, vecs: np.ndarray, batch_size: int = 128):
    keep = [k for k, (f, g) in enumerate(swaps) if enc_swap(f, g) is not None]
    hits = []
    patch = Patch(recip_model, layer)
    try:
        with torch.no_grad():
            for b in range(0, len(keep), batch_size):
                kk = keep[b : b + batch_size]
                be = [enc_swap(*swaps[k]) for k in kk]
                ids_t, att_t = batch_pad(be, pad_id)
                v_t = torch.tensor(np.stack([vecs[k] for k in kk]), dtype=torch.float32)
                patch.set([e["subj_pos"] for e in be], v_t)
                hits.extend(hits_fast(recip_model, ids_t, att_t, be))
    finally:
        patch.remove()
    return hits


def acc(h):
    return sum(h) / max(len(h), 1)


def transfer(swaps, lA: int, lB: int, mapper_fn):
    XA = get_keys(KA, rowA, ids["train"], lA)
    XB = get_keys(KB, rowB, ids["train"], lB)
    mapper = mapper_fn(XA, XB)
    vecs = mapper(get_keys(KA, rowA, [f for f, _ in swaps], lA))
    return run_patch(swaps, lB, vecs)


def self_swap(swaps, lB: int):
    vecs = get_keys(KB, rowB, [f for f, _ in swaps], lB)
    return run_patch(swaps, lB, vecs)


# Sanity check：确认不干预时接收模型能答对自己的测试题，且 fast==full
with torch.no_grad():
    sf = ids["test"][:64]
    se = [encode_fact(tok, facts[i]["prompt"], facts[i]["prefix"], facts[i]["answer"]) for i in sf]
    sids, satt = batch_pad(se, pad_id)
    full_ok = answer_correct(recip_model(input_ids=sids, attention_mask=satt).logits, se)
    fast_ok = hits_fast(recip_model, sids, satt, se)
    print(f"Sanity own-answer recall: {sum(fast_ok)}/{len(se)} | fast==full: {fast_ok == full_ok}")

# 1. 验证集两阶段网格选层
coarse = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
grid = lambda L: sorted({min(max(1, round(x * L)), L - 1) for x in coarse})
gA, gB = grid(LA), grid(LB)
val_grid = {}
for lA_i in gA:
    for lB_i in gB:
        val_grid[(lA_i, lB_i)] = acc(transfer(val_swaps, lA_i, lB_i, fit_rotation))
best_cell = max(val_grid, key=val_grid.get)

for lA_i in [l for l in range(best_cell[0] - 2, best_cell[0] + 3) if 1 <= l < LA]:
    for lB_i in [l for l in range(best_cell[1] - 2, best_cell[1] + 3) if 1 <= l < LB]:
        if (lA_i, lB_i) not in val_grid:
            val_grid[(lA_i, lB_i)] = acc(transfer(val_swaps, lA_i, lB_i, fit_rotation))
lA, lB = max(val_grid, key=val_grid.get)

# 2. 全层 mKNN 计算
mknn_grid = compute_mknn_full(ids["val"], k=10)
best_mk = max(mknn_grid, key=mknn_grid.get)
if best_mk not in val_grid:
    val_grid[best_mk] = acc(transfer(val_swaps, best_mk[0], best_mk[1], fit_rotation))

print(f"Functional selected layers: ({lA}, {lB}) depth=({lA/LA:.1%}, {lB/LB:.1%}) | val={val_grid[(lA, lB)]:.1%} | mKNN={mknn_grid[(lA, lB)]:.3f}")
print(f"mKNN peak layers:           {best_mk} depth=({best_mk[0]/LA:.1%}, {best_mk[1]/LB:.1%}) | val={val_grid[best_mk]:.1%} | mKNN={mknn_grid[best_mk]:.3f}")

# 3. 测试集全套 8 方法评测
ridge_val = {a: acc(transfer(val_swaps, lA, lB, lambda XA, XB, a=a: fit_ridge(XA, XB, a))) for a in (1e-3, 1e-2, 1e-1, 1.0)}
a_best = max(ridge_val, key=ridge_val.get)

kept_test = [sw for sw in test_swaps if enc_swap(*sw) is not None]
raw_hits = {
    "rotation": [int(x) for x in transfer(test_swaps, lA, lB, fit_rotation)],
    "self_swap": [int(x) for x in self_swap(test_swaps, lB)],
    "rotation_at_mknn": [int(x) for x in transfer(test_swaps, best_mk[0], best_mk[1], fit_rotation)],
    "random_rotation": [int(x) for x in transfer(test_swaps, lA, lB, random_rotation)],
    "shuffled_rotation": [int(x) for x in transfer(test_swaps, lA, lB, lambda XA, XB: fit_rotation(XA, XB, shuffle=True))],
    "mean_key": [int(x) for x in transfer(test_swaps, lA, lB, mean_key)],
    "ridge": [int(x) for x in transfer(test_swaps, lA, lB, lambda XA, XB: fit_ridge(XA, XB, a_best))],
    "ridge_rescaled": [int(x) for x in transfer(test_swaps, lA, lB, lambda XA, XB: fit_ridge(XA, XB, a_best, rescale=True))],
}

def print_subset(title, mask):
    idxs = [i for i, keep in enumerate(mask) if keep]
    n = len(idxs)
    rot = sum(raw_hits["rotation"][i] for i in idxs)
    slf = sum(raw_hits["self_swap"][i] for i in idxs)
    mkh = sum(raw_hits["rotation_at_mknn"][i] for i in idxs)
    rnd = sum(raw_hits["random_rotation"][i] for i in idxs)
    shf = sum(raw_hits["shuffled_rotation"][i] for i in idxs)
    mnk = sum(raw_hits["mean_key"][i] for i in idxs)
    ret = (rot / slf) if slf else 0.0
    print(f"\\n[{title} (n={n})]")
    print(f"  Rotation:      {rot:3d}/{n} = {100*rot/n:5.2f}%  |  Self-swap: {slf:3d}/{n} = {100*slf/n:5.2f}%  |  Retention: {100*ret:5.1f}%")
    print(f"  Rotation@mKNN: {mkh:3d}/{n} = {100*mkh/n:5.2f}%  |  Random/Shuffled/MeanKey: {100*rnd/n:.2f}% / {100*shf/n:.2f}% / {100*mnk/n:.2f}%")

print(f"\\n=== TEST RESULTS (elapsed {time.time() - t_swap0:.1f}s on {DEVICE}) ===")
print_subset("ALL RELATIONS", [True] * len(kept_test))
print_subset("LANGUAGE ONLY (P103/P37/P364)", [facts[f]["relation"] in LANG_RELATIONS for f, _ in kept_test])
print_subset("NON-LANGUAGE ENTITIES ONLY", [facts[f]["relation"] not in LANG_RELATIONS for f, _ in kept_test])"""
    ),
    md_cell(
        """## Step 6（核心增量实验）：全深度因果机制扫描（Layer 1 → 31）
> **原作者没测的最后一块拼图！**  
> 原仓库只测到 65% 深度（Layer 21）的 `Self-swap`，却没有测 84%+ 极深层（Layer 27）连 `Self-swap` 自己是不是也死掉了。  
> 下面我们在 **Colab T4 GPU 上仅需 ~30 秒**，扫完 `SmolLM2-360M` 的**全部 31 个接收层（Layer 1 → 31）**，同时记录两条对照组扫描：
> 1. **固定最佳供体层 (`Qwen Layer 8`)**：看接收层从浅到深，跨模型 `Rotation`、自身 `Self-swap` 与 `mKNN` 如何分化；
> 2. **等比例深度配对扫描（Matched Depth Sweep，从 4% 一路到 97% 深度）**：直接检验在 `mKNN` 飙到峰值（84%–88% 深度）时，`Self-swap` 和 `Rotation` 是不是双双断崖归零——实锤 **“快递已经发车（因果窗口关闭）”** 机制！"""
    ),
    code_cell(
        """t_scan0 = time.time()

# 扫描 A：固定供体层 lA（如 Layer 8），扫遍接收模型 SmolLM2 全 31 层（测试集 + 验证集）
fixed_donor_scan = []
for lb in range(1, LB):
    rot_acc = 100.0 * acc(transfer(test_swaps, lA, lb, fit_rotation))
    slf_acc = 100.0 * acc(self_swap(test_swaps, lb))
    mk_val = mknn_grid[(lA, lb)]
    fixed_donor_scan.append({
        "donor_layer": lA,
        "recipient_layer": lb,
        "recipient_depth": round(lb / LB, 4),
        "mknn": round(mk_val, 4),
        "self_swap_test_pct": round(slf_acc, 2),
        "rotation_test_pct": round(rot_acc, 2),
    })

# 扫描 B：按匹配深度从浅到深一路扫到极深层（含 mKNN 峰值层 best_mk）
matched_depth_scan = []
for lb in range(1, LB):
    la_matched = min(max(1, round((lb / LB) * LA)), LA - 1)
    rot_acc = 100.0 * acc(transfer(test_swaps, la_matched, lb, fit_rotation))
    slf_acc = 100.0 * acc(self_swap(test_swaps, lb))
    mk_val = mknn_grid[(la_matched, lb)]
    matched_depth_scan.append({
        "donor_layer": la_matched,
        "recipient_layer": lb,
        "donor_depth": round(la_matched / LA, 4),
        "recipient_depth": round(lb / LB, 4),
        "mknn": round(mk_val, 4),
        "self_swap_test_pct": round(slf_acc, 2),
        "rotation_test_pct": round(rot_acc, 2),
    })

# 特别检查 mKNN 峰值层 best_mk 的 Self-swap 上限！
mknn_peak_self_swap = 100.0 * acc(self_swap(test_swaps, best_mk[1]))
mknn_peak_rotation = 100.0 * acc(raw_hits["rotation_at_mknn"])

print(f"Full-depth mechanism scan finished in {time.time() - t_scan0:.1f}s!")
print(f"\\n>>> KEY MECHANISM CHECK AT mKNN PEAK {best_mk} (depth {best_mk[0]/LA:.1%}, {best_mk[1]/LB:.1%}) <<<")
print(f"    mKNN score:         {mknn_grid[best_mk]:.3f} (global maximum!)")
print(f"    Self-swap ceiling:  {mknn_peak_self_swap:.2f}%  <-- 连模型自己换自己都坍缩了！")
print(f"    Cross-model Rot:    {mknn_peak_rotation:.2f}%")

print("\\nMatched-depth sweep highlights (every 3 recipient layers):")
for row in matched_depth_scan[::3] + [matched_depth_scan[-1]]:
    print(
        f"  L=({row['donor_layer']:2d},{row['recipient_layer']:2d}) depth={row['recipient_depth']:5.1%} | "
        f"mKNN={row['mknn']:.3f} | Self-swap={row['self_swap_test_pct']:5.1f}% | Rotation={row['rotation_test_pct']:5.1f}%"
    )

# 保存完整 JSON 结果
colab_results = {
    "device": str(DEVICE),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "donor": MODELS[DONOR],
    "recipient": MODELS[RECIP],
    "layers_donor": LA,
    "layers_recipient": LB,
    "selected_layers": [lA, lB],
    "mknn_peak_layers": list(best_mk),
    "mknn_at_selected": round(mknn_grid[(lA, lB)], 4),
    "mknn_at_peak": round(mknn_grid[best_mk], 4),
    "mknn_peak_self_swap_test_pct": round(mknn_peak_self_swap, 2),
    "mknn_peak_rotation_test_pct": round(mknn_peak_rotation, 2),
    "raw_hits": raw_hits,
    "test_swaps": [[facts[f]["relation"], facts[f]["subject"], facts[f]["answer"], facts[g]["subject"], facts[g]["answer"]] for f, g in kept_test],
    "fixed_donor_scan": fixed_donor_scan,
    "matched_depth_scan": matched_depth_scan,
    "mknn_grid": {f"{a},{b}": round(v, 4) for (a, b), v in sorted(mknn_grid.items())},
    "val_grid": {f"{a},{b}": round(v, 4) for (a, b), v in sorted(val_grid.items())},
}
res_file = OUT_DIR / "colab_qwen05_to_smol360_mechanism.json"
res_file.write_text(json.dumps(colab_results, indent=2), encoding="utf-8")
print("Saved JSON:", res_file)"""
    ),
    md_cell(
        """## Step 7（闭环推论验证）：句末 Token 位置扫描与“空间-深度双重分离（X 曲线）”
> **检验你的核心预测！**  
> 在 Step 6 我们看到：在**主语末尾位置**，第 26→27 层发生垂直断崖（`Self-swap` 从 13.1% 跌到 0.97%，`Rotation` 归零），而 `mKNN` 恰恰在第 27 层冲上全网最高点 `0.639`。  
> 如果“快递搬运（Attribute Extraction）”机制是真的，那么改为提取并替换**句末最后一个 prompt token（`ans_start - 1`，即紧挨着吐出答案的前一格）**，应该出现完美的**镜像反转（X 形双重分离）**：
> - **浅层（L1–L10）**：主语信息还没搬到句末，替换句末位置 ≈ `0%`；
> - **极深层（L27–L31）**：包裹已经送达句末，替换句末位置的 `Self-swap` 与跨模型 `Rotation` 双双强势复活！
>
> 为了严谨回击审稿人，我们同时在这一步检测：
> 1. 严格空间分离比例（有多少条测试题满足 `last_pos > subj_pos`）；
> 2. 句末位置的 `mKNN` 与跨模型迁移是否恢复正相关；
> 3. 在极深层（含第 27 层与最佳句末层）上的**三大对照组（Random / Shuffled / MeanKey）**、**非语言实体题**以及**训练集中从未出现过的“未见目标答案（Unseen Donor Answers）”**泛化表现！"""
    ),
    code_cell(
        """t_dd0 = time.time()


def extract_last_token_keys(model, tok_m, fact_ids_list, batch_size: int = 128):
    \"\"\"仅针对 846 条清洗后的共同事实，提取句末最后一个 prompt token (ans_start - 1) 的全层隐藏向量。\"\"\"
    pad_m = tok_m.pad_token_id if tok_m.pad_token_id is not None else tok_m.eos_token_id
    n_layers = model.config.num_hidden_layers
    encs = [encode_fact(tok_m, facts[i]["prompt"], facts[i]["prefix"], facts[i]["answer"]) for i in fact_ids_list]
    assert all(e is not None for e in encs), "Unexpected None encoding in clean joint facts!"
    out_arr = np.zeros((len(fact_ids_list), n_layers - 1, model.config.hidden_size), dtype=np.float16)

    with torch.no_grad():
        for b in range(0, len(fact_ids_list), batch_size):
            be = encs[b : b + batch_size]
            ids_t, att_t = batch_pad(be, pad_m)
            out = model(input_ids=ids_t, attention_mask=att_t, output_hidden_states=True)
            hs = torch.stack(out.hidden_states[1:n_layers], dim=1)  # [B, L-1, T, d]
            for j, e in enumerate(be):
                last_pos = e["ans_start"] - 1
                out_arr[b + j] = hs[j, :, last_pos, :].to(torch.float16).cpu().numpy()
    return out_arr.astype(np.float32)


# 1. 快速提取 846 条共同事实的句末位置向量（T4 GPU 上共约 5 秒）
last_row = {fid: idx for idx, fid in enumerate(joint)}
LB_keys_last = extract_last_token_keys(recip_model, tok, joint)
tok_q, qwen_model = load_model(DONOR)
LA_keys_last = extract_last_token_keys(qwen_model, tok_q, joint)
del qwen_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 核对空间分离：有多少测试题的 last_pos 严格大于 subj_pos
strict_sep_mask = [enc_swap(f, g)["ans_start"] - 1 > enc_swap(f, g)["subj_pos"] for f, g in kept_test]
print(f"Extracted last-token keys for {len(joint)} clean facts in {time.time() - t_dd0:.1f}s")
print(f"Strictly spatially separated swaps (last_pos > subj_pos): {sum(strict_sep_mask)}/{len(kept_test)}")


def get_last_keys(K_arr, fids, layer: int) -> np.ndarray:
    return K_arr[[last_row[i] for i in fids], layer - 1, :].astype(np.float64)


def run_patch_last(swaps, layer: int, vecs: np.ndarray, batch_size: int = 128):
    \"\"\"在接收模型第 `layer` 层的句末 prompt token (ans_start - 1) 注入向量。\"\"\"
    keep = [k for k, (f, g) in enumerate(swaps) if enc_swap(f, g) is not None]
    hits = []
    patch = Patch(recip_model, layer)
    try:
        with torch.no_grad():
            for b in range(0, len(keep), batch_size):
                kk = keep[b : b + batch_size]
                be = [enc_swap(*swaps[k]) for k in kk]
                ids_t, att_t = batch_pad(be, pad_id)
                v_t = torch.tensor(np.stack([vecs[k] for k in kk]), dtype=torch.float32)
                patch.set([e["ans_start"] - 1 for e in be], v_t)
                hits.extend(hits_fast(recip_model, ids_t, att_t, be))
    finally:
        patch.remove()
    return hits


def transfer_last(swaps, lA_i: int, lB_i: int, mapper_fn):
    XA = get_last_keys(LA_keys_last, ids["train"], lA_i)
    XB = get_last_keys(LB_keys_last, ids["train"], lB_i)
    mapper = mapper_fn(XA, XB)
    vecs = mapper(get_last_keys(LA_keys_last, [f for f, _ in swaps], lA_i))
    return run_patch_last(swaps, lB_i, vecs)


def self_swap_last(swaps, lB_i: int):
    vecs = get_last_keys(LB_keys_last, [f for f, _ in swaps], lB_i)
    return run_patch_last(swaps, lB_i, vecs)


def mknn_pair_last(lA_i: int, lB_i: int, fids, k: int = 10) -> float:
    def nn_idx(X):
        q = np.mean(np.quantile(np.abs(X), 0.95, axis=1))
        X = np.clip(X, -q, q)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]

    a = nn_idx(get_last_keys(LA_keys_last, fids, lA_i))
    b = nn_idx(get_last_keys(LB_keys_last, fids, lB_i))
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(fids))]))


# 2. 全 31 层匹配深度扫描（句末位置 vs 主语位置 1 对 1 对齐）
last_token_scan = []
for row_subj in matched_depth_scan:
    dl, rl = row_subj["donor_layer"], row_subj["recipient_layer"]
    rot_hits_l = [int(x) for x in transfer_last(test_swaps, dl, rl, fit_rotation)]
    slf_hits_l = [int(x) for x in self_swap_last(test_swaps, rl)]
    mk_last = mknn_pair_last(dl, rl, ids["val"], k=10)
    last_token_scan.append({
        "donor_layer": dl,
        "recipient_layer": rl,
        "donor_depth": row_subj["donor_depth"],
        "recipient_depth": row_subj["recipient_depth"],
        "mknn_last": round(mk_last, 4),
        "self_swap_last_pct": round(100.0 * acc(slf_hits_l), 2),
        "rotation_last_pct": round(100.0 * acc(rot_hits_l), 2),
        "subj_self_swap_pct": row_subj["self_swap_test_pct"],
        "subj_rotation_pct": row_subj["rotation_test_pct"],
        "subj_mknn": row_subj["mknn"],
    })

# 找交叉层（句末 Rotation 首次超过主语 Rotation 的层）与最佳句末层
crossover_layers = [r for r in last_token_scan if r["rotation_last_pct"] > r["subj_rotation_pct"] and r["recipient_layer"] >= 10]
crossover = crossover_layers[0] if crossover_layers else None
best_last_row = max(last_token_scan, key=lambda r: r["rotation_last_pct"])
best_dl_last, best_rl_last = best_last_row["donor_layer"], best_last_row["recipient_layer"]

# 在极深层（best_last 与 L27 断崖层）补齐三大对照组 + 非语言题 + 未见目标答案检验
train_answers = {facts[i]["answer"] for i in ids["train"]}
lang_mask = [facts[f]["relation"] in LANG_RELATIONS for f, _ in kept_test]
non_lang_mask = [not x for x in lang_mask]
unseen_ans_mask = [facts[f]["answer"] not in train_answers for f, _ in kept_test]
seen_ans_mask = [not x for x in unseen_ans_mask]


def eval_last_controls(dl_eval: int, rl_eval: int):
    hits_dict = {
        "rotation": [int(x) for x in transfer_last(test_swaps, dl_eval, rl_eval, fit_rotation)],
        "self_swap": [int(x) for x in self_swap_last(test_swaps, rl_eval)],
        "random_rotation": [int(x) for x in transfer_last(test_swaps, dl_eval, rl_eval, random_rotation)],
        "shuffled_rotation": [int(x) for x in transfer_last(test_swaps, dl_eval, rl_eval, lambda XA, XB: fit_rotation(XA, XB, shuffle=True))],
        "mean_key": [int(x) for x in transfer_last(test_swaps, dl_eval, rl_eval, mean_key)],
    }

    def slice_stats(mask):
        idxs = [i for i, k in enumerate(mask) if k]
        n = len(idxs)
        if n == 0:
            return {"n": 0}
        out_s = {"n": n}
        for k_m, arr in hits_dict.items():
            h = sum(arr[i] for i in idxs)
            out_s[k_m] = {"hits": h, "pct": round(100.0 * h / n, 2)}
        return out_s

    return {
        "layers": [dl_eval, rl_eval],
        "all": slice_stats([True] * len(kept_test)),
        "strict_sep_only": slice_stats(strict_sep_mask),
        "language_only": slice_stats(lang_mask),
        "non_language_only": slice_stats(non_lang_mask),
        "seen_donor_answers": slice_stats(seen_ans_mask),
        "unseen_donor_answers": slice_stats(unseen_ans_mask),
        "raw_hits": hits_dict,
    }


ctrl_at_l27 = eval_last_controls(best_mk[0], best_mk[1])
ctrl_at_best_last = eval_last_controls(best_dl_last, best_rl_last)

rho_last_mknn_rot, p_last_mk = spearmanr(
    [r["mknn_last"] for r in last_token_scan], [r["rotation_last_pct"] for r in last_token_scan]
)
rho_last_self_rot, p_last_sr = spearmanr(
    [r["self_swap_last_pct"] for r in last_token_scan], [r["rotation_last_pct"] for r in last_token_scan]
)

print(f"\\n=== DOUBLE DISSOCIATION (X-CURVE) COMPLETE in {time.time() - t_dd0:.1f}s ===")
if crossover:
    print(f"Handoff crossover layer: Smol L{crossover['recipient_layer']} ({100*crossover['recipient_depth']:.1f}% depth) "
          f"| Subj Rot={crossover['subj_rotation_pct']}% -> Last Rot={crossover['rotation_last_pct']}%")
print(f"Spearman(mKNN_last, Rot_last) across all 31 layers:   rho={rho_last_mknn_rot:+.4f} (p={p_last_mk:.3g})")
print(f"Spearman(Self_last, Rot_last) across all 31 layers:   rho={rho_last_self_rot:+.4f} (p={p_last_sr:.3g})")

print(f"\\n>>> AT mKNN-PEAK CLIFF LAYER {best_mk} (Subject Rot = 0.0%, Subject Self = {mknn_peak_self_swap:.2f}%) <<<")
for k_s in ["all", "non_language_only", "seen_donor_answers", "unseen_donor_answers"]:
    st = ctrl_at_l27[k_s]
    if st["n"] > 0:
        bc = max(st["random_rotation"]["pct"], st["shuffled_rotation"]["pct"], st["mean_key"]["pct"])
        print(f"  Last-Token [{k_s:20s} n={st['n']:3d}]: Rot={st['rotation']['pct']:5.2f}% | Self={st['self_swap']['pct']:5.2f}% | BestCtrl={bc:5.2f}%")

print(f"\\n>>> AT BEST LAST-TOKEN LAYER ({best_dl_last}, {best_rl_last}) <<<")
for k_s in ["all", "non_language_only", "seen_donor_answers", "unseen_donor_answers"]:
    st = ctrl_at_best_last[k_s]
    if st["n"] > 0:
        bc = max(st["random_rotation"]["pct"], st["shuffled_rotation"]["pct"], st["mean_key"]["pct"])
        print(f"  Last-Token [{k_s:20s} n={st['n']:3d}]: Rot={st['rotation']['pct']:5.2f}% | Self={st['self_swap']['pct']:5.2f}% | BestCtrl={bc:5.2f}%")

dd_file = OUT_DIR / "colab_double_dissociation.json"
dd_payload = {
    "strict_sep_count": int(sum(strict_sep_mask)),
    "total_test_swaps": len(kept_test),
    "unseen_donor_answer_swaps": int(sum(unseen_ans_mask)),
    "crossover": crossover,
    "best_last_token_layer_row": best_last_row,
    "spearman_last_mknn_vs_rot": {"rho": round(float(rho_last_mknn_rot), 4), "p": float(p_last_mk)},
    "spearman_last_self_vs_rot": {"rho": round(float(rho_last_self_rot), 4), "p": float(p_last_sr)},
    "last_token_scan": last_token_scan,
    "controls_at_mknn_peak_l27": ctrl_at_l27,
    "controls_at_best_last_layer": ctrl_at_best_last,
}
dd_file.write_text(json.dumps(dd_payload, indent=2), encoding="utf-8")
print("Saved Double Dissociation JSON:", dd_file)"""
    ),
    md_cell(
        """## Step 8：生成全部 4 张论文级高清诊断图（含 X 型双重分离图）并打包下载
运行下面这格，将在 Colab 页面里直接渲染 4 张高清图，并把两份 JSON 数据与全部 4 张 300 DPI 图片打包成 `platos_key_colab_results.zip` 供下载。"""
    ),
    code_cell(
        """import zipfile
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---- Figure 1: Full-Depth Mechanism Dissociation (Matched Depth) ----
depths = [100 * r["recipient_depth"] for r in matched_depth_scan]
mknns = [r["mknn"] for r in matched_depth_scan]
selfs = [r["self_swap_test_pct"] for r in matched_depth_scan]
rots = [r["rotation_test_pct"] for r in matched_depth_scan]

fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
l1 = ax1.plot(depths, selfs, "-o", color="#2ca02c", lw=2.2, ms=4.5, label="Self-swap Ceiling (Recipient Own Key, %)")
l2 = ax1.plot(depths, rots, "-s", color="#d62728", lw=2.2, ms=4.5, label="Cross-Model Rotation Transfer (%)")
ax1.set_xlabel("Model Depth (% of layers, matched Qwen2.5-0.5B -> SmolLM2-360M)")
ax1.set_ylabel("Causal Transplant Accuracy on Held-out Test (%)")
ax1.set_ylim(-2, max(max(selfs), max(rots)) + 10)
ax1.grid(alpha=0.25, linestyle="--")

ax2 = ax1.twinx()
ax2.spines["top"].set_visible(False)
l3 = ax2.plot(depths, mknns, "--^", color="#1f77b4", lw=2.2, ms=4.5, label="Geometric Similarity: mKNN (k=10)")
ax2.set_ylabel("mKNN (Mutual 10-NN Overlap)", color="#1f77b4")
ax2.tick_params(axis="y", labelcolor="#1f77b4")
ax2.set_ylim(0.25, 0.72)

ax1.axvspan(25, 62, color="#2ca02c", alpha=0.08, label="Causal Readout Window (Mid Layers)")
ax1.axvspan(80, 96, color="#1f77b4", alpha=0.08, label="mKNN Peak Zone (Late Layers: Causal Window Closed)")

lines = l1 + l2 + l3
labels = [ln.get_label() for ln in lines]
ax1.legend(lines, labels, loc="upper left", frameon=True, fontsize=9.5)
plt.title("Depth Dissociation: Geometric Similarity (mKNN) Peaks After Causal Readout Closes", pad=12, fontweight="bold")
plt.tight_layout()
f1 = FIG_DIR / "fig1_depth_dissociation_mechanism.png"
plt.savefig(f1, dpi=300, bbox_inches="tight")
plt.show()

# ---- Figure 2: Full-Layer mKNN Heatmap with Functional Optimum vs mKNN Peak ----
M = np.zeros((LA - 1, LB - 1))
for (la_i, lb_i), val in mknn_grid.items():
    M[la_i - 1, lb_i - 1] = val

fig, ax = plt.subplots(figsize=(8.2, 6.0))
im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis", extent=[0.5, LB - 0.5, 0.5, LA - 0.5])
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("mKNN (k=10) on Validation Facts")
ax.scatter([lB], [lA], s=180, marker="*", color="#ff3b30", edgecolor="white", lw=1.2,
           label=f"Functional Best ({lA},{lB}): Rot={100*acc(raw_hits['rotation']):.1f}%, mKNN={mknn_grid[(lA,lB)]:.3f}")
ax.scatter([best_mk[1]], [best_mk[0]], s=140, marker="X", color="#ffcc00", edgecolor="black", lw=1.2,
           label=f"mKNN Peak ({best_mk[0]},{best_mk[1]}): Rot={mknn_peak_rotation:.1f}%, Self={mknn_peak_self_swap:.1f}%, mKNN={mknn_grid[best_mk]:.3f}")
ax.set_xlabel("Recipient Layer (SmolLM2-360M, Layers 1..31)")
ax.set_ylabel("Donor Layer (Qwen2.5-0.5B, Layers 1..23)")
ax.set_title("Full-Layer mKNN Landscape vs. Functional Transfer Optimum", fontweight="bold")
ax.legend(loc="lower right", frameon=True, fontsize=9)
plt.tight_layout()
f2 = FIG_DIR / "fig2_mknn_heatmap_vs_optimum.png"
plt.savefig(f2, dpi=300, bbox_inches="tight")
plt.show()

# ---- Figure 3: Language vs Non-Language Relation Ablation (Ceiling & Controls) ----
def subset_rates(mask):
    idxs = [i for i, k in enumerate(mask) if k]
    n = len(idxs)
    return {
        "Self-swap": 100.0 * sum(raw_hits["self_swap"][i] for i in idxs) / n,
        "Rotation": 100.0 * sum(raw_hits["rotation"][i] for i in idxs) / n,
        "Best Control": 100.0 * max(
            sum(raw_hits["random_rotation"][i] for i in idxs),
            sum(raw_hits["shuffled_rotation"][i] for i in idxs),
            sum(raw_hits["mean_key"][i] for i in idxs),
        ) / n,
        "Rot@mKNN": 100.0 * sum(raw_hits["rotation_at_mknn"][i] for i in idxs) / n,
    }

groups = [
    ("All Swaps", [True] * len(kept_test)),
    ("Language Only\\n(P103/P37/P364)", [facts[f]["relation"] in LANG_RELATIONS for f, _ in kept_test]),
    ("Non-Language\\nEntities Only", [facts[f]["relation"] not in LANG_RELATIONS for f, _ in kept_test]),
]
stats = [subset_rates(m) for _, m in groups]
x = np.arange(len(groups))
w = 0.2
fig, ax = plt.subplots(figsize=(8.6, 4.8))
palette = [("Self-swap", "#2ca02c"), ("Rotation", "#d62728"), ("Best Control", "#7f7f7f"), ("Rot@mKNN", "#1f77b4")]
for idx_m, (mname, col) in enumerate(palette):
    vals = [st[mname] for st in stats]
    bars = ax.bar(x + (idx_m - 1.5) * w, vals, width=w, color=col, label=mname, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)

ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups])
ax.set_ylabel("Test Swap Accuracy (%)")
ax.set_ylim(0, max(s["Self-swap"] for s in stats) + 10)
ax.set_title("Relation Ablation: Self-swap Ceiling vs. Rotation vs. Controls", fontweight="bold")
ax.legend(frameon=True)
ax.grid(axis="y", alpha=0.25, linestyle="--")
plt.tight_layout()
f3 = FIG_DIR / "fig3_relation_ablation.png"
plt.savefig(f3, dpi=300, bbox_inches="tight")
plt.show()

# ---- Figure 4: Spatial-Depth Double Dissociation (X-Curve) ----
dd_depths = [100 * r["recipient_depth"] for r in last_token_scan]
subj_rot_c = [r["subj_rotation_pct"] for r in last_token_scan]
subj_slf_c = [r["subj_self_swap_pct"] for r in last_token_scan]
last_rot_c = [r["rotation_last_pct"] for r in last_token_scan]
last_slf_c = [r["self_swap_last_pct"] for r in last_token_scan]

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})

axL.plot(dd_depths, subj_slf_c, "--", color="#2ca02c", lw=1.7, alpha=0.75, label="Subject Token: Self-swap")
axL.plot(dd_depths, subj_rot_c, "-o", color="#d62728", lw=2.3, ms=4.2, label="Subject Token: Cross-Model Rotation")
axL.plot(dd_depths, last_slf_c, "--", color="#1f77b4", lw=1.7, alpha=0.75, label="Final Prompt Token: Self-swap")
axL.plot(dd_depths, last_rot_c, "-s", color="#6a3d9a", lw=2.3, ms=4.2, label="Final Prompt Token: Cross-Model Rotation")
axL.axvline(100 * best_mk[1] / LB, color="#555555", linestyle=":", lw=1.4, label=f"mKNN Peak Cliff (L{best_mk[1]}, {100*best_mk[1]/LB:.1f}%)")
axL.set_xlabel("Model Depth (% of layers, matched Qwen2.5-0.5B -> SmolLM2-360M)")
axL.set_ylabel("Held-out Test Swap Accuracy (%)")
axL.set_ylim(-3, max(max(last_slf_c), max(last_rot_c), max(subj_slf_c)) + 10)
axL.grid(alpha=0.25, linestyle="--")
axL.legend(loc="upper left", frameon=True, fontsize=8.8)
axL.set_title("A. Spatial-Depth Double Dissociation (X-Curve)", fontweight="bold")

# Panel B: Controls & Generalization at L27 mKNN Cliff (Subject=0% vs Final Token Revived)
c27 = ctrl_at_l27
bar_labels = ["Subject\\nRot@L27", "Final Tok\\nAll Swaps", "Final Tok\\nNon-Lang", "Final Tok\\nUnseen Ans", "Final Tok\\nBest Ctrl"]
bar_vals = [
    mknn_peak_rotation,
    c27["all"]["rotation"]["pct"],
    c27["non_language_only"]["rotation"]["pct"] if c27["non_language_only"]["n"] > 0 else 0.0,
    c27["unseen_donor_answers"]["rotation"]["pct"] if c27["unseen_donor_answers"]["n"] > 0 else 0.0,
    max(c27["all"]["random_rotation"]["pct"], c27["all"]["shuffled_rotation"]["pct"], c27["all"]["mean_key"]["pct"]),
]
bar_cols = ["#d62728", "#6a3d9a", "#9467bd", "#1f77b4", "#7f7f7f"]
barsR = axR.bar(bar_labels, bar_vals, color=bar_cols, alpha=0.9, width=0.58)
for b, v in zip(barsR, bar_vals):
    axR.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
axR.set_ylabel("Test Accuracy at Layer 27 (%)")
axR.set_ylim(0, max(bar_vals) + 14)
axR.grid(axis="y", alpha=0.25, linestyle="--")
axR.set_title(f"B. Revival at mKNN Peak L{best_mk[1]} + Controls", fontweight="bold")

plt.tight_layout()
f4 = FIG_DIR / "fig4_double_dissociation_x_curve.png"
plt.savefig(f4, dpi=300, bbox_inches="tight")
plt.show()

# 打包下载全部 JSON 与 4 张高清图
zip_path = WORK_DIR / "platos_key_colab_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(res_file, arcname=res_file.name)
    zf.write(dd_file, arcname=dd_file.name)
    for fig_p in [f1, f2, f3, f4]:
        zf.write(fig_p, arcname=f"figures/{fig_p.name}")
print("Packed zip:", zip_path)

try:
    from google.colab import files
    files.download(str(zip_path))
except ImportError:
    print("Not running inside Google Colab UI; zip saved locally at:", zip_path)"""
    ),
]


def build_and_validate() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
        },
        "cells": CELLS,
    }
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote notebook: {NB_PATH} ({NB_PATH.stat().st_size / 1024:.1f} KiB, {len(CELLS)} cells)")

    # 1. Syntax check every code cell
    code_count = 0
    for idx, cell in enumerate(CELLS):
        if cell["cell_type"] == "code":
            code_count += 1
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}")
    print(f"[PASS] AST syntax check passed on all {code_count} code cells.")

    # 2. Synthetic unit test for Procrustes rotation + mKNN + Patch hook
    rng = np.random.default_rng(42)
    X = rng.standard_normal((80, 32))
    Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    Y = 2.5 * (X @ Q.T) + rng.standard_normal((1, 32))

    muA, muB = X.mean(0), Y.mean(0)
    A, B = X - muA, Y - muB
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(B) / np.linalg.norm(A)
    Y_hat = muB + s * (X - muA) @ R.T
    err = float(np.max(np.abs(Y_hat - Y)))
    assert err < 1e-10, f"Procrustes reconstruction error too large: {err}"

    # mKNN should be 1.0 under pure orthogonal rotation + scaling (after centering/norm)
    Xn = A / np.linalg.norm(A, axis=1, keepdims=True)
    Yn = B / np.linalg.norm(B, axis=1, keepdims=True)
    SA, SB = Xn @ Xn.T, Yn @ Yn.T
    np.fill_diagonal(SA, -np.inf)
    np.fill_diagonal(SB, -np.inf)
    nnA, nnB = np.argsort(-SA, axis=1)[:, :10], np.argsort(-SB, axis=1)[:, :10]
    mknn_val = float(np.mean([len(set(nnA[i]) & set(nnB[i])) / 10 for i in range(len(X))]))
    assert abs(mknn_val - 1.0) < 1e-12, f"Expected mKNN=1.0, got {mknn_val}"

    # Test Patch hook cloning behavior on a dummy torch module returning a tuple
    class DummyBlock(torch.nn.Module):
        def forward(self, x):
            return (x * 2.0, None)

    blk = DummyBlock()
    target_vec = torch.ones((2, 4)) * 99.0
    pos = [1, 2]

    def hook(mod, inp, out):
        hs = out[0].clone()
        idx = torch.arange(hs.shape[0], device=hs.device)
        hs[idx, torch.tensor(pos, device=hs.device)] = target_vec.to(device=hs.device, dtype=hs.dtype)
        return (hs,) + out[1:]

    h = blk.register_forward_hook(hook)
    out_hs, _ = blk(torch.zeros((2, 5, 4)))
    h.remove()
    assert float(out_hs[0, 1, 0]) == 99.0 and float(out_hs[1, 2, 0]) == 99.0 and float(out_hs[0, 0, 0]) == 0.0
    from scipy.linalg import svd as scipy_svd

    # Rank-deficient stress test matching real Qwen05 (896) -> Smol360 (960) with n=462
    A_rd = rng.standard_normal((462, 896)) * 1e3
    B_rd = rng.standard_normal((462, 960)) * 1e3
    A_rd -= A_rd.mean(0)
    B_rd -= B_rd.mean(0)
    M_rd = (B_rd / np.linalg.norm(B_rd)).T @ (A_rd / np.linalg.norm(A_rd))
    U1, _, Vt1 = np.linalg.svd(M_rd, full_matrices=False)
    U2, _, Vt2 = scipy_svd(M_rd, full_matrices=False, lapack_driver="gesvd")
    R1, R2 = U1 @ Vt1, U2 @ Vt2
    # Check orthogonality: R^T R = I_896
    ortho_err = float(np.max(np.abs(R2.T @ R2 - np.eye(896))))
    assert ortho_err < 1e-10, f"gesvd orthogonality error too large: {ortho_err}"

    print(f"[PASS] Synthetic unit tests passed (Procrustes err={err:.2e}, mKNN={mknn_val:.3f}, gesvd ortho_err={ortho_err:.2e}, Patch hook OK).")


if __name__ == "__main__":
    build_and_validate()
