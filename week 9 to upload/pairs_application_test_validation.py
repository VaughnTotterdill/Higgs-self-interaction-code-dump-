import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from pathlib import Path

# Settings
number_events_N = 2
# Choose ONE signal hypothesis; do not mix alternative HH simulations.
SIGNAL_PROCESS = 'HH-kl5'  # 'HH' or 'HH-kl5'
SIGNAL_WEIGHT = 'weight_nom'  # alternative weights only after verification
number_of_dimensions = 12
number_of_outputs_for_tw = 32
number_of_pairs = 10000  # per class, per epoch
number_of_test_pairs = 10000
number_of_validation_pairs = 10000
validation_fraction = 0.1875  # 15% of total, taken from original 80% training split
number_epochs = 100
learning_rate = 0.001
batch_size = 512
seed = 42
FEATURES = [f'{jet}_{p}' for jet in ['b1','b2','tau1','tau2'] for p in ['px','py','pz']]

class tw_network_1(nn.Module):
    def __init__(self, input_dim, tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim,64), nn.ReLU(),
                                 nn.Linear(64,64), nn.ReLU(), nn.Linear(64,tw_dim))
    def forward(self,x):
        return self.net(x)

class g_network_2(nn.Module):
    def __init__(self,tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tw_dim,64), nn.ReLU(),
                                 nn.Linear(64,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self,x):
        return self.net(x)

# Prepare sampling pools once, rather than filtering the CSV every epoch.
def make_pools(data, mean, std):
    pools = {}
    for label in (0,1):
        selected = data[data['label'] == label]
        x = ((selected[FEATURES].to_numpy(dtype=np.float64)-mean)/std).astype(np.float32)
        w = selected['weight_nom'].to_numpy(dtype=np.float64)
        if not len(w) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
            raise ValueError('Each class needs finite nonnegative weights with positive sum.')
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite momentum features found.')
        pools[label] = (x,w/w.sum())
    return pools

def generate_training_data(pools, number_events_N, number_of_pairs, rng):
    groups = []
    for label in (1,0):
        x,p = pools[label]
        indices = rng.choice(len(x), size=(number_of_pairs,number_events_N), replace=True,p=p)
        groups.append(x[indices])
    X = torch.from_numpy(np.concatenate(groups))
    Y = torch.cat([torch.ones(number_of_pairs),torch.zeros(number_of_pairs)])
    order = torch.from_numpy(rng.permutation(len(Y)))
    return X[order],Y[order]

def predict(NN1_tw, NN2_g, X):
    tw_output = NN1_tw(X)
    Tw = torch.mean(tw_output,dim=1)
    return NN2_g(Tw).squeeze(-1)

def closure_test(X, labels, scores, mean, std, out):
    # Test groups were already sampled with nominal MC weights.
    # Do not apply those weights a second time.
    sig = labels == 1
    bkg = labels == 0
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite logits')
    # Stable exponentiation; retain the absolute normalization diagnostic.
    from scipy.special import logsumexp
    log_forward = scores[bkg].astype(np.float64)
    log_reverse = -scores[sig].astype(np.float64)
    wb = np.exp(log_forward - logsumexp(log_forward))
    ws = np.exp(log_reverse - logsumexp(log_reverse))
    rows = []
    for name, logs, weights in [('background_to_signal', log_forward, wb),
                                ('signal_to_background', log_reverse, ws)]:
        log_mean = logsumexp(logs) - np.log(len(logs))
        ess = 1 / np.sum(weights**2)
        rows.append(dict(direction=name, log_mean_ratio=log_mean,
                         effective_sample_size=ess, sampled_groups=len(logs)))
        print(f'{name}: log(mean ratio)={log_mean:.5g} (ideal 0), ESS={ess:.1f}/{len(logs)}')
    pd.DataFrame(rows).to_csv(out/'closure_summary.csv', index=False)
    # Recover physical momenta, shape: groups x N x 4 jets x 3 components.
    jets = (X.numpy().astype(np.float64)*std + mean).reshape(len(X), -1, 4, 3)
    def mass(j):
        energy = np.linalg.norm(j, axis=-1).sum(axis=-1)
        momentum = j.sum(axis=-2)
        return np.sqrt(np.maximum(energy**2 - np.sum(momentum**2, axis=-1), 0))
    observables = {'LLR': scores, 'm_bb': mass(jets[:, :, :2]),
                   'm_tautau': mass(jets[:, :, 2:]), 'm_4j': mass(jets),
                   'b1_pt': np.linalg.norm(jets[:, :, 0, :2], axis=-1),
                   'tau1_pt': np.linalg.norm(jets[:, :, 2, :2], axis=-1)}
    observable_titles = {
        "LLR": "Log-likelihood ratio (LLR)",
        "m_bb": "Two b-jet invariant mass",
        "m_tautau": "Two tau-jet invariant mass",
        "m_4j": "Four-jet invariant mass",
        "b1_pt": "Leading b-jet transverse momentum",
        "tau1_pt": "Leading tau-jet transverse momentum",
    }
    for name, values in observables.items():
        # For physical observables average over all N members of each group.
        values = values.reshape(len(X), -1)
        n = values.shape[1]
        bins = np.histogram_bin_edges(values.ravel(), bins=60)
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
        for ax, source, target, weights, direction in [
            (axes[0], bkg, sig, wb, 'Background to signal'),
            (axes[1], sig, bkg, ws, 'Signal to background')]:
            for mask, w, label, color in [(source, np.ones(source.sum())/source.sum(), 'Original source', 'gray'),
                                           (target, np.ones(target.sum())/target.sum(), 'Target', 'red'),
                                           (source, weights, 'Reweighted source', 'blue')]:
                ax.hist(values[mask].ravel(), bins=bins, weights=np.repeat(w/n, n),
                        density=True, histtype='step', linewidth=1.8, label=label, color=color)
            ax.set_title(f"{observable_titles[name]}\n{direction}"); ax.set_ylabel('Probability density'); ax.legend(); ax.grid(alpha=.3)
        axes[-1].set_xlabel(name if name == 'LLR' else name + ' (input momentum units)')
        fig.tight_layout(); fig.savefig(out/f'closure_{name}.png', dpi=200)
    # Save group weights for further diagnostics.
    weights = np.empty(len(labels)); weights[bkg] = wb; weights[sig] = ws
    pd.DataFrame({'label': labels, 'logit': scores, 'normalized_closure_weight': weights}).to_csv(out/'closure_weights.csv', index=False)

def main():
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test_rng = np.random.default_rng(seed+1)
    val_rng = np.random.default_rng(seed+2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = Path(__file__).resolve().parent
    out = root/'hh_pairs_results'/f'{SIGNAL_PROCESS}_{SIGNAL_WEIGHT}_N{number_events_N}_validation'
    out.mkdir(exist_ok=True, parents=True)
    train = pd.read_csv(root/'hh_prepared_data/train.csv')
    test = pd.read_csv(root/'hh_prepared_data/test.csv')
    def select_hypothesis(data):
        data = data[(data.label == 0) | (data.process == SIGNAL_PROCESS)].copy()
        mask = data.label == 1
        if not mask.any():
            raise ValueError('Selected signal process is missing')
        data.loc[mask, 'weight_nom'] = data.loc[mask, SIGNAL_WEIGHT]
        return data
    train, test = select_hypothesis(train), select_hypothesis(test)
    for data in (train,test):
        if not data['label'].isin([0,1]).all():
            raise ValueError('Expected binary labels.')
        if data.duplicated(['process','eventnumber']).any():
            raise ValueError('Duplicate collision event IDs.')
    if set(zip(train.process,train.eventnumber)) & set(zip(test.process,test.eventnumber)):
        raise ValueError('Training/testing event overlap detected.')
    train, validation = train_test_split(train, test_size=validation_fraction,
                                         random_state=seed, stratify=train.process)
    raw = train[FEATURES].to_numpy(dtype=np.float64)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std==0] = 1
    train_pools = make_pools(train,mean,std)
    test_pools = make_pools(test,mean,std)
    val_pools = make_pools(validation,mean,std)
    X_val,Y_val = generate_training_data(val_pools,number_events_N,number_of_validation_pairs,val_rng)
    print(f"Validation events: {len(validation)}")
    print(f'Device: {device}; training events: {len(train)}; testing events: {len(test)}')
    NN1_tw = tw_network_1(number_of_dimensions,number_of_outputs_for_tw).to(device)
    NN2_g = g_network_2(number_of_outputs_for_tw).to(device)
    BCE_loss_function = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(list(NN1_tw.parameters())+list(NN2_g.parameters()),lr=learning_rate)
    loss_history = []
    validation_history = []
    for epoch in range(number_epochs):
        NN1_tw.train(); NN2_g.train()
        X,Y = generate_training_data(train_pools,number_events_N,number_of_pairs,rng)
        total_loss = 0.0
        for xb,yb in zip(X.split(batch_size),Y.split(batch_size)):
            xb,yb = xb.to(device),yb.to(device)
            optimizer.zero_grad()
            loss = BCE_loss_function(predict(NN1_tw,NN2_g,xb),yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(yb)
        loss_history.append(total_loss/len(Y))
        NN1_tw.eval(); NN2_g.eval()
        val_total = 0.0
        with torch.no_grad():
            for xb,yb in zip(X_val.split(batch_size),Y_val.split(batch_size)):
                xb,yb = xb.to(device),yb.to(device)
                val_total += BCE_loss_function(predict(NN1_tw,NN2_g,xb),yb).item()*len(yb)
        validation_history.append(val_total/len(Y_val))
        print(f'Epoch {epoch+1}/{number_epochs}: Training BCE={loss_history[-1]:.6f}, Validation BCE={validation_history[-1]:.6f}',flush=True)

    # Evaluate only after training, on held-out collision events.
    NN1_tw.eval(); NN2_g.eval()
    X_test,Y_test = generate_training_data(test_pools,number_events_N,number_of_test_pairs,test_rng)
    with torch.no_grad():
        logits = torch.cat([predict(NN1_tw,NN2_g,xb.to(device)).cpu() for xb in X_test.split(batch_size)])
    test_loss = BCE_loss_function(logits,Y_test).item()
    scores = logits.numpy(); labels = Y_test.numpy()
    auc = roc_auc_score(labels,scores)
    fpr,tpr,_ = roc_curve(labels,scores)
    print(f'Test BCE: {test_loss:.6f}')
    print(f'Pair ROC AUC: {auc:.6f}')
    print(f'Pair accuracy at zero logit: {np.mean((scores>=0)==labels):.4f}')
    print(f'Signal mean LLR estimate: {scores[labels==1].mean():.6f}')
    print(f'Background mean LLR estimate: {scores[labels==0].mean():.6f}')

    torch.save(NN1_tw.state_dict(),out/'pairs_NN1_tw.pth')
    torch.save(NN2_g.state_dict(),out/'pairs_NN2_g.pth')
    np.savez(out/'normalization.npz',mean=mean,std=std,features=FEATURES,N=number_events_N)
    pd.DataFrame({'label':labels,'logit':scores}).to_csv(out/'test_scores.csv',index=False)
    pd.DataFrame({'epoch':np.arange(1,number_epochs+1),'loss':loss_history,'validation_loss':validation_history}).to_csv(out/'loss_history.csv',index=False)

    plt.figure(figsize=(8,5))
    plt.plot(range(1,number_epochs+1),loss_history,label='Training BCE')
    plt.plot(range(1,number_epochs+1),validation_history,label='Validation BCE')
    plt.axhline(np.log(2),color='red',linestyle='--',label='ln(2): uninformative')
    plt.xlabel('Epoch'); plt.ylabel('BCE loss'); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out/'training_loss.png',dpi=200)
    plt.figure(figsize=(8,5))
    bins = np.histogram_bin_edges(scores,bins=80)
    for label,name,color in [(1,'HH signal','red'),(0,'Combined background','blue')]:
        plt.hist(scores[labels==label],bins=bins,density=True,histtype='step',linewidth=2,label=name,color=color)
    plt.xlabel('Estimated pair LLR'); plt.ylabel('Probability density'); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out/'LLR_distributions.png',dpi=200)
    plt.figure(figsize=(6,6))
    plt.plot(fpr,tpr,label=f'PAIRS (AUC={auc:.4f})')
    plt.plot([0,1],[0,1],'--',label='Random classifier')
    plt.xlabel('Background pair efficiency'); plt.ylabel('Signal pair efficiency'); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out/'ROC.png',dpi=200)
    closure_test(X_test, labels, scores, mean, std, out)
    print(f'Results saved in {out}')
    plt.show()

if __name__ == '__main__':
    main()
