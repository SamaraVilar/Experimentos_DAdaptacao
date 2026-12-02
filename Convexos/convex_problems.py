"""
Instalação dos pacotes:
    pip install numpy torch dadaptation
    pip install scikit-learn

Uso no terminal:
    Comparação entre Adam e D-Adapt Adam: nohup python -u convex_problems.py > comparacao.log 2>&1 &
    Sensibilidade a d0: nohup python -u convex_problems.py --mode d0_sensitivity > sensibilidade_d0.log 2>&1 &
    Teste rápido: nohup python -u convex_problems.py --datasets iris wine glass --seeds 3 --outdir ./teste_rapido > teste_rapido.log 2>&1 &
"""

import argparse, os, time
import bz2, io, lzma, shutil, urllib.request

import numpy as np
import torch
import torch.nn as nn

from sklearn.datasets import load_svmlight_file

from dadaptation import DAdaptAdam

LIBSVM_BASE = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"

DATASETS = {  # só o arquivo de treino de cada conjunto
    "sensorless": "Sensorless.scale",
    "aloi": "aloi.bz2",
    "dna": "dna.scale",
    "glass": "glass.scale",
    "iris": "iris.scale",
    "letter": "letter.scale",
    "pendigits": "pendigits",
    "smallnorb": "smallNORB.xz",
    "usps": "usps.bz2",
    "vehicle": "vehicle.scale",
    "vowel": "vowel.scale",
    "wine": "wine.scale",
}

def download(url, dest):
    if os.path.exists(dest):
        return
    print(f"baixando {url}...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)
    except Exception:
        if os.path.exists(dest):
            os.remove(dest)
        raise

def load_libsvm_file(fname, cache_dir):
    local_path = os.path.join(cache_dir, fname)
    download(LIBSVM_BASE + fname, local_path)

    if fname.endswith(".bz2"):
        with bz2.BZ2File(local_path, "rb") as f:
            raw = f.read()
        return load_svmlight_file(io.BytesIO(raw))
    elif fname.endswith(".xz"):
        with lzma.open(local_path, "rb") as f:
            raw = f.read()
        return load_svmlight_file(io.BytesIO(raw))
    else:
        return load_svmlight_file(local_path)

def load_dataset(name, cache_dir="./data"):
    os.makedirs(cache_dir, exist_ok=True)
    X_raw, y_raw = load_libsvm_file(DATASETS[name], cache_dir)
    X = X_raw.toarray().astype(np.float32)  

    classes = np.unique(y_raw)
    remap = {c: i for i, c in enumerate(classes)}  # rótulos viram 0..K-1 (exigência da CrossEntropyLoss)
    y = np.array([remap[v] for v in y_raw], dtype=np.int64)

    return X, y, len(classes)

class LogisticRegression(nn.Module):
    def __init__(self, n_features, n_classes):
        super().__init__()
        self.linear = nn.Linear(n_features, n_classes)

    def forward(self, x):
        return self.linear(x)

def make_optimizer(kind, params, lr, d0=1e-6):
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    return DAdaptAdam(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0, decouple=False, d0=d0)

def train_one_run(X, y, n_classes, optimizer_kind, lr, epochs, batch_size, device, seed, d0=1e-6):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LogisticRegression(X.shape[1], n_classes).to(device)
    optimizer = make_optimizer(optimizer_kind, model.parameters(), lr, d0=d0)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80, 95], gamma=0.1)  # marcos da seção 7.1 do artigo
    criterion = nn.CrossEntropyLoss()

    X_t = torch.from_numpy(X).to(device)
    y_t = torch.from_numpy(y).to(device)
    n = X_t.shape[0]

    curve = []
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        model.train()
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            acc = (model(X_t).argmax(dim=1) == y_t).float().mean().item()
        curve.append(acc * 100)

    if optimizer_kind == "dadapt_adam":
        final_lr = optimizer.param_groups[0]["d"] * lr  # no D-Adapt o passo efetivo é d*lr
    else:
        final_lr = lr
    return curve, final_lr

def grid_search_lr(X, y, n_classes, epochs, batch_size, device, seed, grid):
    best_lr, best_acc, best_curve = None, -1, None
    for lr in grid:
        curve, _ = train_one_run(X, y, n_classes, "adam", lr, epochs, batch_size, device, seed)
        if curve[-1] > best_acc:
            best_lr, best_acc, best_curve = lr, curve[-1], curve
    return best_lr, best_curve

def atomic_savez(path, **arrays):
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_path, path)

def run_comparison(name, epochs, batch_size, seeds, device, grid, outdir):  # Figura 4 do artigo
    X, y, n_classes = load_dataset(name)
    print(f"\n{name}: m={X.shape[0]}, n={X.shape[1]}, K={n_classes}")

    ckpt_path = os.path.join(outdir, f"_checkpoint_compare_adam_{name}.npz")
    done, base_curves, dadapt_curves, base_lrs, dadapt_lrs = [], [], [], [], []

    if os.path.exists(ckpt_path):
        ck = np.load(ckpt_path)
        done = ck["seeds"].tolist()
        base_curves, dadapt_curves = list(ck["baseline_curves"]), list(ck["dadapt_curves"])
        base_lrs, dadapt_lrs = list(ck["baseline_lrs"]), list(ck["dadapt_final_lrs"])
        print(f"checkpoint: sementes {done} já feitas")

    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        best_lr, base_curve = grid_search_lr(X, y, n_classes, epochs, batch_size, device, seed, grid)
        dadapt_curve, dadapt_lr = train_one_run(X, y, n_classes, "dadapt_adam", 1.0, epochs, batch_size, device, seed)  # D-Adapt sem busca, lr=1

        print(f"semente {seed}: Adam (lr={best_lr:g}) {base_curve[-1]:.2f}%, D-Adapt Adam {dadapt_curve[-1]:.2f}% ({time.time() - t0:.0f} s)")

        done.append(seed)
        base_curves.append(base_curve)
        dadapt_curves.append(dadapt_curve)
        base_lrs.append(best_lr)
        dadapt_lrs.append(dadapt_lr)
        atomic_savez(ckpt_path, seeds=np.array(done), baseline_curves=np.array(base_curves), dadapt_curves=np.array(dadapt_curves),
                     baseline_lrs=np.array(base_lrs), dadapt_final_lrs=np.array(dadapt_lrs))

    pos = [done.index(s) for s in seeds]  
    return {"baseline_curves": np.array(base_curves)[pos], "dadapt_curves": np.array(dadapt_curves)[pos],
            "baseline_lrs": np.array(base_lrs)[pos], "dadapt_final_lrs": np.array(dadapt_lrs)[pos]}

DEFAULT_D0_GRID = (1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)  # Figura 5 do artigo

def run_d0_sensitivity(name, epochs, batch_size, seeds, device, d0_grid, outdir):
    X, y, n_classes = load_dataset(name)
    print(f"\n{name}")

    ckpt_path = os.path.join(outdir, f"_checkpoint_d0_adam_{name}.npz")
    final_accs = np.full((len(d0_grid), len(seeds)), np.nan)

    if os.path.exists(ckpt_path):
        final_accs = np.load(ckpt_path)["final_accs"]
        print(f"checkpoint: {int(np.sum(~np.isnan(final_accs)))} de {final_accs.size} já feitos")

    for i, d0 in enumerate(d0_grid):
        for j, seed in enumerate(seeds):
            if not np.isnan(final_accs[i, j]):
                continue
            curve, _ = train_one_run(X, y, n_classes, "dadapt_adam", 1.0, epochs, batch_size, device, seed, d0=d0)
            final_accs[i, j] = curve[-1]
            atomic_savez(ckpt_path, final_accs=final_accs)
        print(f"d0={d0:.0e}: {np.nanmean(final_accs[i]):.2f}%")

    return final_accs

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["compare", "d0_sensitivity"], default="compare")
    parser.add_argument("--datasets", nargs="+", default=["all"])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--outdir", default="./results")
    args = parser.parse_args()

    args.epochs = 100  # protocolo do artigo, seção 7.1
    args.batch_size = 16
    args.grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]  # grade do Adam (baseline)
    args.d0_grid = list(DEFAULT_D0_GRID)
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    seeds = list(range(args.seeds))
    names = list(DATASETS.keys()) if args.datasets == ["all"] else args.datasets
    os.makedirs(args.outdir, exist_ok=True)
    print(f"dispositivo: {args.device}, sementes: {seeds}")

    saida = {}
    if args.mode == "d0_sensitivity":
        saida["d0_grid"] = np.array(args.d0_grid)
        for name in names:
            saida[f"{name}_final_accs"] = run_d0_sensitivity(name, args.epochs, args.batch_size, seeds, args.device, args.d0_grid, args.outdir)
        outpath = os.path.join(args.outdir, "raw_d0_sensitivity_adam.npz")
    else:
        for name in names:
            r = run_comparison(name, args.epochs, args.batch_size, seeds, args.device, args.grid, args.outdir)
            saida[f"{name}_baseline"] = r["baseline_curves"]
            saida[f"{name}_dadapt"] = r["dadapt_curves"]
            saida[f"{name}_baseline_lrs"] = r["baseline_lrs"]
            saida[f"{name}_dadapt_lrs"] = r["dadapt_final_lrs"]
        outpath = os.path.join(args.outdir, "raw_results_adam.npz")
    np.savez(outpath, **saida)
    print(f"\nsalvo em {outpath}")

if __name__ == "__main__":
    main()