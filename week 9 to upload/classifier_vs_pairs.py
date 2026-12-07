import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from classifier_25d import train_classifier, predict_llr, analytical_llr

# Same architectures as Manual_pairs_attempt and pairs_stage3.
class tw_network_1(nn.Module):
    def __init__(self, input_dim=1, tw_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim,64), nn.ReLU(),
                                 nn.Linear(64,64), nn.ReLU(), nn.Linear(64,tw_dim))
    def forward(self,x):
        return self.net(x)

class g_network_2(nn.Module):
    def __init__(self, tw_dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tw_dim,64), nn.ReLU(),
                                 nn.Linear(64,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self,x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-dir', type=Path, default=Path('.'))
    parser.add_argument('--samples', type=int, default=100000)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    N, mu, sigma = 10, 0.15, 1.
    paths = [args.weights_dir / name for name in ('pairs_NN1_tw.pth', 'pairs_NN2_g_N10.pth')]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f'Missing {path}. Run Manual_pairs_attempt, pairs_stage2 and pairs_stage3 in order first.')
    nn1, nn2 = tw_network_1(), g_network_2()
    for model, path in zip((nn1,nn2), paths):
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval()
    # Fixed parameters match PAIRS training. The parameterized classifier
    # retains its two theta inputs, but they are constant for this benchmark.
    classifier, _ = train_classifier(1, args.samples, args.epochs,
                                     mu_range=(mu,mu), sigma_range=(sigma,sigma))
    rng = np.random.default_rng(2026)
    count = 10000
    X = np.concatenate((rng.normal(0,1,(count,N,1)), rng.normal(mu,sigma,(count,N,1))))
    Y = np.repeat([0.,1.], count)
    exact = analytical_llr(X,mu,sigma).sum(axis=1)
    direct = predict_llr(classifier,X.reshape(-1,1),mu,sigma).reshape(-1,N).sum(axis=1)
    with torch.no_grad():
        pairs = nn2(nn1(torch.tensor(X,dtype=torch.float32)).mean(dim=1)).squeeze(-1).numpy()
    scores = {'Analytical':exact, 'Classifier':direct, 'PAIRS Stage 3':pairs}
    for name, score in scores.items():
        bce = np.mean(np.logaddexp(0,score)-Y*score)
        print(f'{name}: BCE={bce:.6f}, MSE={np.mean((score-exact)**2):.6f}, '
              f'MAE={np.mean(abs(score-exact)):.6f}, Pearson={np.corrcoef(exact,score)[0,1]:.6f}')
    fig, ax = plt.subplots(2,2,figsize=(13,10))
    lo = min(s.min() for s in scores.values()); hi = max(s.max() for s in scores.values())
    bins = np.linspace(lo,hi,80)
    for name, score in list(scores.items())[1:]:
        ax[0,0].scatter(exact,score,s=4,alpha=.2,label=name)
    ax[0,0].plot([lo,hi],[lo,hi],'k--',label='Perfect agreement')
    ax[0,0].set(xlabel='Analytical LLR',ylabel='Predicted LLR',title='Agreement with analytical result')
    ax[0,1].scatter(direct,pairs,s=4,alpha=.2,label='Same test groups')
    ax[0,1].plot([lo,hi],[lo,hi],'k--',label='Perfect agreement')
    ax[0,1].set(xlabel='Classifier LLR',ylabel='PAIRS LLR',title='Direct method comparison')
    for a, label, title in [(ax[1,0],0,'Background'),(ax[1,1],1,'Signal')]:
        for name,score in scores.items():
            a.hist(score[Y==label],bins=bins,density=True,histtype='step',linewidth=1.8,label=name)
        a.set(xlabel='Group LLR',ylabel='Probability density',title=title+' LLR distribution')
    for a in ax.flat:
        a.legend(); a.grid(alpha=.3)
    fig.suptitle('1D classifier vs PAIRS Stage 3 — N=10')
    fig.tight_layout(); fig.savefig('classifier_vs_pairs.png',dpi=200)
    plt.show()

if __name__ == '__main__':
    main()
