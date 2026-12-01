"""PAIRS analysis for HH -> bb tautau simulated jet CSV files.

Requires: numpy, pandas, matplotlib, torch, scikit-learn
Place HH-rw.csv, top.csv, higgs.csv alongside this script.
"""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

# ========================== SETTINGS ==========================
FILES = {"HH": "HH-rw.csv", "top": "top.csv", "higgs": "higgs.csv"}
SEED = 42
N_FOLDS = 3                 # Change to 5 for five-fold cross-validation
N_STAGE1 = 2               # Original PAIRS: two collision events per set
N_STAGE2 = 10              # Frozen NN1: ten collision events per set
EMBED_DIM = 32
EPOCHS_STAGE1 = 20
EPOCHS_STAGE2 = 20
BATCHES_PER_EPOCH = 100
BATCH_SIZE = 128            # Number of sets, not individual events
EVAL_SETS_PER_CLASS = 1500
LEARNING_RATE = 0.001
CHUNK_SIZE = 200_000
OUTPUT = Path("hh_pairs_results")
OUTPUT.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(SEED)
torch.manual_seed(SEED)

# ========================== RECONSTRUCTION ==========================
def pair_mass(p):
    """Invariant mass of two jets, using massless-jet approximation (GeV)."""
    energies = np.linalg.norm(p, axis=1)
    total = p.sum(axis=0)
    return float(np.sqrt(max(0.0, energies.sum()**2 - total @ total)))


def reconstruct_event(event):
    """One collision -> 10 features and one nominal event weight.

    Exclusive truth-flavour priority: b > c > tau. A jet cannot be both
    a selected b jet and a selected tau jet. Take leading-pT two of each.
    """
    b = event["btagged"].to_numpy() == 1
    c = (~b) & (event["ctagged"].to_numpy() == 1)
    tau = (~b) & (~c) & (event["tautagged"].to_numpy() == 1)
    if b.sum() < 2 or tau.sum() < 2:
        return None

    p = event[["px", "py", "pz"]].to_numpy(dtype=np.float64)
    pt = np.hypot(p[:, 0], p[:, 1])
    bi = np.flatnonzero(b)
    ti = np.flatnonzero(tau)
    bi = bi[np.argsort(-pt[bi], kind="stable")[:2]]
    ti = ti[np.argsort(-pt[ti], kind="stable")[:2]]
    # Fixed input ordering: b1,b2,tau1,tau2 sorted by decreasing pT.
    m_bb = pair_mass(p[bi])
    m_tt = pair_mass(p[ti])
    four = np.concatenate((bi, ti))
    p4 = p[four]
    m_4j = float(np.sqrt(max(0.0, np.linalg.norm(p4, axis=1).sum()**2
                               - p4.sum(axis=0) @ p4.sum(axis=0))))
    # Input features: masses, transverse momenta and pseudorapidity-free angles.
    # dphi is the wrapped azimuthal difference between the two selected jets.
    phi = np.arctan2(p[:, 1], p[:, 0])
    def delta_phi(i, j):
        return float(np.abs(np.arctan2(np.sin(phi[i]-phi[j]),
                                       np.cos(phi[i]-phi[j]))))
    features = [m_bb, m_tt, m_4j,
                pt[bi[0]], pt[bi[1]], pt[ti[0]], pt[ti[1]],
                delta_phi(bi[0], bi[1]), delta_phi(ti[0], ti[1]),
                float(np.linalg.norm(p4.sum(axis=0)))]
    weight = float(event["weight_nom"].iloc[0])
    if not np.isfinite(features).all() or not np.isfinite(weight):
        return None
    return features, weight


def load_process(filename):
    """Read large files in chunks; keep whole events at chunk boundaries.

    Assumes eventnumber is nondecreasing and each event's rows are contiguous.
    """
    rows, weights = [], []
    leftover = None
    total = 0
    previous_last = None
    for chunk in pd.read_csv(filename, chunksize=CHUNK_SIZE,
                             usecols=["eventnumber", "btagged", "ctagged",
                                      "tautagged", "px", "py", "pz", "weight_nom"]):
        if previous_last is not None and chunk["eventnumber"].iloc[0] < previous_last:
            raise ValueError(f"{filename}: eventnumber is not sorted")
        previous_last = chunk["eventnumber"].iloc[-1]
        if leftover is not None:
            chunk = pd.concat([leftover, chunk], ignore_index=True)
        last_id = chunk["eventnumber"].iloc[-1]
        boundary = np.flatnonzero(chunk["eventnumber"].to_numpy() == last_id)[0]
        complete = chunk.iloc[:boundary]
        leftover = chunk.iloc[boundary:].copy()
        if complete.empty:
            continue
        grouped = complete.groupby("eventnumber", sort=False)
        total += grouped.ngroups
        counts = grouped[["btagged", "ctagged", "tautagged"]].sum()
        # Fast prefilter. The final selection enforces exclusive flavour priority.
        candidates = counts.index[(counts.btagged >= 2) & (counts.tautagged >= 2)]
        for _, event in complete[complete.eventnumber.isin(candidates)].groupby("eventnumber", sort=False):
            result = reconstruct_event(event)
            if result is not None:
                x, w = result
                rows.append(x)
                weights.append(w)
    if leftover is not None and not leftover.empty:
        total += 1
        result = reconstruct_event(leftover)
        if result is not None:
            x, w = result
            rows.append(x)
            weights.append(w)
    X = np.asarray(rows, dtype=np.float32).reshape(-1, 10)
    W = np.asarray(weights, dtype=np.float64)
    print(f"  {filename}: total={total:,}, selected={len(X):,}, "
          f"efficiency={100*len(X)/max(total,1):.3f}%, sum weights={W.sum():.4f}")
    return X, W

# ========================== PAIRS NETWORKS ==========================
class tw_network_1(nn.Module):
    def __init__(self, input_dim, tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, tw_dim))

    def forward(self, x):
        return self.net(x)


class g_network_2(nn.Module):
    def __init__(self, tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tw_dim, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


class PairsModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.NN1_tw = tw_network_1(input_dim, EMBED_DIM)
        self.NN2_g = g_network_2(EMBED_DIM)

    def forward(self, event_sets):
        # (batch, N, features) -> (batch, N, 32) -> (batch, 32) -> logits
        tw = self.NN1_tw(event_sets)
        Tw = tw.mean(dim=1)
        return self.NN2_g(Tw).squeeze(-1)

# ========================== SAMPLING / TRAINING ==========================
def sample_sets(X, weights, indices, N, count, rng):
    """Sample N collision events from one class, weighted within that class."""
    w = weights[indices]
    if (w < 0).any():
        raise ValueError("Negative nominal weights detected: cannot use as sampling probabilities. "
                         "Discuss signed-weight handling before proceeding.")
    if w.sum() <= 0:
        raise ValueError("No positive nominal weights in this split")
    probabilities = w / w.sum()
    choices = rng.choice(indices, size=(count, N), replace=True, p=probabilities)
    return X[choices]


def make_batch(X, W, y, indices, N, pairs_per_class, rng):
    sig = indices[y[indices] == 1]
    bkg = indices[y[indices] == 0]
    a = sample_sets(X, W, sig, N, pairs_per_class, rng)
    b = sample_sets(X, W, bkg, N, pairs_per_class, rng)
    xb = np.concatenate((a, b), axis=0)
    yb = np.concatenate((np.ones(pairs_per_class),
                         np.zeros(pairs_per_class))).astype(np.float32)
    order = rng.permutation(len(yb))
    return (torch.from_numpy(xb[order]).to(DEVICE),
            torch.from_numpy(yb[order]).to(DEVICE))


def train_stage(model, X, W, y, train_idx, val_idx, mean, std,
                N, epochs, frozen_nn1, rng):
    for p in model.NN1_tw.parameters():
        p.requires_grad_(not frozen_nn1)
    if frozen_nn1:
        model.NN1_tw.eval()
        parameters = model.NN2_g.parameters()
    else:
        parameters = model.parameters()
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    history_train, history_val = [], []
    val_x, val_y = make_batch(X, W, y, val_idx, N, 500, rng)
    val_x = (val_x - mean) / std

    for epoch in range(epochs):
        model.train()
        if frozen_nn1:
            model.NN1_tw.eval()
        running = 0.0
        for _ in range(BATCHES_PER_EPOCH):
            xb, yb = make_batch(X, W, y, train_idx, N, BATCH_SIZE//2, rng)
            xb = (xb - mean) / std
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_x), val_y).item()
        history_train.append(running/BATCHES_PER_EPOCH)
        history_val.append(val_loss)
        print(f"    N={N} epoch {epoch+1:02d}/{epochs}: "
              f"train={history_train[-1]:.4f} val={val_loss:.4f}")
    return history_train, history_val


def evaluate(model, X, W, y, test_idx, mean, std, N, rng):
    model.eval()
    xs, ys = make_batch(X, W, y, test_idx, N, EVAL_SETS_PER_CLASS, rng)
    scores = []
    with torch.no_grad():
        for batch in xs.split(512):
            scores.append(model((batch-mean)/std).cpu().numpy())
    scores = np.concatenate(scores)
    labels = ys.cpu().numpy().astype(int)
    return scores, labels, roc_auc_score(labels, scores)

# ========================== MAIN ==========================
def main():
    Xparts, Wparts, yparts = [], [], []
    print("Reading and reconstructing events...")
    for name, filename in FILES.items():
        if not Path(filename).exists():
            raise FileNotFoundError(f"Missing {filename}; place it beside this script")
        Xp, Wp = load_process(filename)
        if len(Xp) < N_FOLDS:
            raise ValueError(f"Too few selected events in {filename}")
        Xparts.append(Xp)
        Wparts.append(Wp)
        yparts.append(np.full(len(Xp), int(name == "HH"), dtype=int))

    X = np.concatenate(Xparts)
    W = np.concatenate(Wparts)
    y = np.concatenate(yparts)
    if (W < 0).any():
        raise ValueError("Negative weights found; weighted sampling needs a signed-weight strategy")
    print(f"\nSelected events total: {len(X):,}; features per event: {X.shape[1]}")
    print("Device:", DEVICE)
    print("Note: folds split distinct collision events BEFORE constructing PAIRS sets.")

    # Stratified folds by class. Background mixture within a fold is sampled
    # in proportion to nominal weight, not to the raw number of events.
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                 random_state=SEED).split(X, y))
    aucs = []
    for fold, (development_idx, test_idx) in enumerate(folds, 1):
        print(f"\n========== FOLD {fold}/{N_FOLDS} ==========")
        rng = np.random.default_rng(SEED + fold)
        # Separate validation from training; do not use test fold for tuning.
        train_parts, val_parts = [], []
        for label in (0, 1):
            ids = rng.permutation(development_idx[y[development_idx] == label])
            cut = max(1, int(0.1*len(ids)))
            val_parts.append(ids[:cut])
            train_parts.append(ids[cut:])
        train_idx = np.concatenate(train_parts)
        val_idx = np.concatenate(val_parts)
        # Fit feature scaling ONLY on the training events.
        mean_np = X[train_idx].mean(axis=0).astype(np.float32)
        std_np = X[train_idx].std(axis=0).astype(np.float32)
        std_np[std_np < 1e-6] = 1.0
        mean = torch.tensor(mean_np, device=DEVICE)
        std = torch.tensor(std_np, device=DEVICE)

        model = PairsModel(X.shape[1]).to(DEVICE)
        print("  Stage 1: jointly train NN1 and NN2 with N=2")
        h1, v1 = train_stage(model, X, W, y, train_idx, val_idx,
                             mean, std, N_STAGE1, EPOCHS_STAGE1, False, rng)
        # Store original N=2 network for an independent N=2 evaluation.
        model_n2 = copy.deepcopy(model)
        score2, label2, auc2 = evaluate(model_n2, X, W, y, test_idx,
                                        mean, std, N_STAGE1, rng)
        print(f"  Held-out N=2 AUC: {auc2:.4f}")

        print("  Stage 2: freeze NN1 and train NN2 with N=10")
        h2, v2 = train_stage(model, X, W, y, train_idx, val_idx,
                             mean, std, N_STAGE2, EPOCHS_STAGE2, True, rng)
        score10, label10, auc10 = evaluate(model, X, W, y, test_idx,
                                           mean, std, N_STAGE2, rng)
        print(f"  Held-out N=10 AUC: {auc10:.4f}")
        aucs.append((auc2, auc10))

        torch.save({"NN1": model.NN1_tw.state_dict(),
                    "NN2_N10": model.NN2_g.state_dict(),
                    "NN2_N2": model_n2.NN2_g.state_dict(),
                    "feature_mean": mean_np, "feature_std": std_np,
                    "feature_names": ["m_bb", "m_tautau_visible", "m_4jets",
                                      "pt_b1", "pt_b2", "pt_tau1", "pt_tau2",
                                      "dphi_bb", "dphi_tautau", "p_4jets"],
                    "N_stage1": N_STAGE1, "N_stage2": N_STAGE2},
                   OUTPUT / f"pairs_fold{fold}.pth")

        fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
        axes[0].plot(h1, label="Train N=2")
        axes[0].plot(v1, label="Validation N=2")
        axes[0].plot(np.arange(len(h2))+len(h1), h2, label="Train N=10")
        axes[0].plot(np.arange(len(v2))+len(v1), v2, label="Validation N=10")
        axes[0].axhline(np.log(2), ls="--", color="gray", label="ln(2)")
        axes[0].set(title="PAIRS loss", xlabel="Epoch", ylabel="BCE loss")
        axes[0].legend(fontsize=8)
        axes[1].hist(score10[label10 == 1], bins=50, density=True,
                     histtype="step", label="HH signal", color="red")
        axes[1].hist(score10[label10 == 0], bins=50, density=True,
                     histtype="step", label="Background", color="blue")
        axes[1].set(title="Held-out PAIRS scores (N=10)",
                    xlabel="NN2 logit", ylabel="Density")
        axes[1].legend()
        fpr2, tpr2, _ = roc_curve(label2, score2)
        fpr10, tpr10, _ = roc_curve(label10, score10)
        axes[2].plot(fpr2, tpr2, label=f"N=2, AUC={auc2:.3f}")
        axes[2].plot(fpr10, tpr10, label=f"N=10, AUC={auc10:.3f}")
        axes[2].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[2].set(title="Held-out ROC", xlabel="Background acceptance",
                    ylabel="Signal efficiency")
        axes[2].legend()
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUT / f"pairs_fold{fold}_plots.png", dpi=180)
        plt.close(fig)

    aucs = np.asarray(aucs)
    print("\n=========== K-FOLD SUMMARY ===========")
    for i, (a2, a10) in enumerate(aucs, 1):
        print(f"Fold {i}: AUC N=2 {a2:.4f} | AUC N=10 {a10:.4f}")
    print(f"Mean AUC N=2:  {aucs[:,0].mean():.4f} +/- {aucs[:,0].std(ddof=1):.4f}")
    print(f"Mean AUC N=10: {aucs[:,1].mean():.4f} +/- {aucs[:,1].std(ddof=1):.4f}")
    pd.DataFrame(aucs, columns=["AUC_N2", "AUC_N10"]).to_csv(
        OUTPUT / "cross_validation_auc.csv", index=False)
    print(f"Saved models, plots and AUC table in: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
