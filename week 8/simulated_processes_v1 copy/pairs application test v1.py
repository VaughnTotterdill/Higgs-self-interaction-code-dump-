import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from pathlib import Path

# Settings
number_events_N = 2
number_of_dimensions = 12
number_of_outputs_for_tw = 32
number_of_pairs = 10000  # per class, per epoch
number_of_test_pairs = 10000
number_epochs = 30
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

def main():
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test_rng = np.random.default_rng(seed+1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = Path(__file__).resolve().parent
    out = root/'hh_pairs_results'
    out.mkdir(exist_ok=True)
    train = pd.read_csv(root/'hh_prepared_data/train.csv')
    test = pd.read_csv(root/'hh_prepared_data/test.csv')
    for data in (train,test):
        if not data['label'].isin([0,1]).all():
            raise ValueError('Expected binary labels.')
        if data.duplicated(['process','eventnumber']).any():
            raise ValueError('Duplicate collision event IDs.')
    if set(zip(train.process,train.eventnumber)) & set(zip(test.process,test.eventnumber)):
        raise ValueError('Training/testing event overlap detected.')
    raw = train[FEATURES].to_numpy(dtype=np.float64)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std==0] = 1
    train_pools = make_pools(train,mean,std)
    test_pools = make_pools(test,mean,std)
    print(f'Device: {device}; training events: {len(train)}; testing events: {len(test)}')
    NN1_tw = tw_network_1(number_of_dimensions,number_of_outputs_for_tw).to(device)
    NN2_g = g_network_2(number_of_outputs_for_tw).to(device)
    BCE_loss_function = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(list(NN1_tw.parameters())+list(NN2_g.parameters()),lr=learning_rate)
    loss_history = []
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
        print(f'Epoch {epoch+1}/{number_epochs}: BCE={loss_history[-1]:.6f}',flush=True)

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
    pd.DataFrame({'epoch':np.arange(1,number_epochs+1),'loss':loss_history}).to_csv(out/'loss_history.csv',index=False)

    plt.figure(figsize=(8,5))
    plt.plot(range(1,number_epochs+1),loss_history,label='Training BCE')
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
    print(f'Results saved in {out}')
    plt.show()

if __name__ == '__main__':
    main()
