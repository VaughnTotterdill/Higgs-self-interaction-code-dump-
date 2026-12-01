import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path

# Settings: use the original Stage 1 checkpoints for every N.
N_values = [2, 10, 100]
number_of_pairs = 10000  # sets per class, training
number_of_test_pairs = 10000  # independent sets per class
number_epochs = 300
learning_rate = 0.001
signal_mean, signal_std = 0.15, 1.0
background_mean, background_std = 0.0, 1.0
number_of_dimensions_of_gaussian = 1
number_of_outputs_for_tw = 32
embedding_batch_size = 256  # memory control only; not mini-batch training
np.random.seed(42)
torch.manual_seed(42)
folder = Path(__file__).resolve().parent

class tw_network_1(nn.Module):
    def __init__(self, input_dim, tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, tw_dim))
    def forward(self, x):
        return self.net(x)

class g_network_2(nn.Module):
    def __init__(self, tw_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tw_dim, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        return self.net(x)

def generate_training_data(N, count):
    shape = (count, N, number_of_dimensions_of_gaussian)
    signal = torch.tensor(np.random.normal(signal_mean, signal_std, shape), dtype=torch.float32)
    background = torch.tensor(np.random.normal(background_mean, background_std, shape), dtype=torch.float32)
    X = torch.cat((signal, background))
    Y = torch.cat((torch.ones(count), torch.zeros(count)))
    indices = torch.randperm(len(Y))
    return X[indices], Y[indices]

def analytical_LLR(X):
    individual = (np.log(background_std / signal_std)
                  + (X-background_mean)**2/(2*background_std**2)
                  - (X-signal_mean)**2/(2*signal_std**2))
    return individual.sum(dim=(1, 2))

def calculate_embeddings(X, NN1_tw):
    # NN1 is frozen. Process chunks to avoid allocating huge hidden tensors.
    with torch.no_grad():
        return torch.cat([NN1_tw(chunk).mean(dim=1) for chunk in X.split(embedding_batch_size)])

def main():
    NN1_tw = tw_network_1(number_of_dimensions_of_gaussian, number_of_outputs_for_tw)
    NN1_tw.load_state_dict(torch.load(folder/'pairs_NN1_tw.pth', map_location='cpu', weights_only=True))
    NN1_tw.requires_grad_(False)
    NN1_tw.eval()
    original_NN2 = torch.load(folder/'pairs_NN2_g.pth', map_location='cpu', weights_only=True)
    BCE_loss_function = nn.BCEWithLogitsLoss()
    fig_loss, ax_loss = plt.subplots(figsize=(9, 6))
    fig_scatter, axes_scatter = plt.subplots(1, len(N_values), figsize=(5*len(N_values), 5), squeeze=False)
    fig_hist, axes_hist = plt.subplots(1, len(N_values), figsize=(5*len(N_values), 5), squeeze=False)
    fig_mean, ax_mean = plt.subplots(figsize=(9, 6))
    neural_losses, exact_losses = [], []
    for i, N in enumerate(N_values):
        # Stage 2: generate balanced sets and cache their embeddings once.
        X, Y = generate_training_data(N, number_of_pairs)
        Tw = calculate_embeddings(X, NN1_tw)
        del X
        # Stage 3: start each experiment from the same original N=2 head.
        NN2_g = g_network_2(number_of_outputs_for_tw)
        NN2_g.load_state_dict(original_NN2)
        optimizer = optim.Adam(NN2_g.parameters(), lr=learning_rate)
        history = []
        NN2_g.train()
        for epoch in range(number_epochs):
            optimizer.zero_grad()
            loss = BCE_loss_function(NN2_g(Tw).squeeze(-1), Y)
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            if (epoch+1)%10 == 0:
                print(f'N={N}, epoch {epoch+1}/{number_epochs}: {loss.item():.6f}')
        line, = ax_loss.plot(range(1, number_epochs+1), history, label=f'N={N}')
        # Independent testing: no training on these sets.
        X_test, Y_test = generate_training_data(N, number_of_test_pairs)
        NN2_g.eval()
        with torch.no_grad():
            neural = NN2_g(calculate_embeddings(X_test, NN1_tw)).squeeze(-1)
            exact = analytical_LLR(X_test)
            neural_loss = BCE_loss_function(neural, Y_test).item()
            exact_loss = BCE_loss_function(exact, Y_test).item()
        neural_losses.append(neural_loss)
        exact_losses.append(exact_loss)
        ax_loss.axhline(exact_loss, color=line.get_color(), linestyle=':', alpha=.8, label=f'N={N} exact test BCE')
        a, b, y = exact.numpy(), neural.numpy(), Y_test.numpy()
        print(f'N={N}: test BCE={neural_loss:.6f}, exact test BCE={exact_loss:.6f}, MSE={np.mean((a-b)**2):.6f}, MAE={np.mean(np.abs(a-b)):.6f}, Pearson={np.corrcoef(a,b)[0,1]:.6f}')
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        ax = axes_scatter[0,i]
        ax.scatter(a,b,s=3,alpha=.15)
        ax.plot([lo,hi],[lo,hi],'r--',label='Perfect agreement')
        ax.set(xlabel='Analytical LLR',ylabel='Neural LLR',title=f'N={N}',xlim=(lo,hi),ylim=(lo,hi))
        ax.set_aspect('equal', adjustable='box'); ax.legend(); ax.grid(alpha=.2)
        ax = axes_hist[0,i]
        bins = np.linspace(lo,hi,80)
        for label, color, name in [(1,'green','Signal'),(0,'blue','Background')]:
            mask = y==label
            ax.hist(a[mask],bins=bins,density=True,histtype='step',color=color,label=f'{name} analytical')
            ax.hist(b[mask],bins=bins,density=True,histtype='step',color=color,linestyle='--',label=f'{name} neural')
        ax.set(xlabel='LLR',ylabel='Probability density',title=f'N={N}'); ax.legend(fontsize=8); ax.grid(alpha=.2)
        # Controlled slice: all events equal x, so sample mean = x.
        x = torch.linspace(-.5,.65,300)
        X_slice = x[:,None,None].expand(-1,N,number_of_dimensions_of_gaussian)
        with torch.no_grad():
            pred = NN2_g(calculate_embeddings(X_slice,NN1_tw)).squeeze(-1)
        ax_mean.plot(x.numpy(),analytical_LLR(X_slice).numpy(),color=line.get_color(),label=f'N={N} analytical')
        ax_mean.plot(x.numpy(),pred.numpy(),color=line.get_color(),linestyle='--',label=f'N={N} neural')
    ax_loss.axhline(np.log(2),color='red',linestyle='--',label='ln(2)')
    ax_loss.set(xlabel='Epoch',ylabel='BCE loss',title='Frozen NN1: training loss for different N'); ax_loss.legend(); ax_loss.grid(alpha=.3)
    fig_scatter.suptitle('Independent test: analytical vs neural LLR')
    fig_hist.suptitle('Independent test: LLR distributions')
    ax_mean.set(xlabel='Sample mean (all events equal)',ylabel='LLR',title='Controlled LLR slice for different N'); ax_mean.legend(); ax_mean.grid(alpha=.3)
    fig_test, ax_test = plt.subplots(figsize=(7,5))
    ax_test.plot(N_values,neural_losses,'o-',label='Neural test BCE')
    ax_test.plot(N_values,exact_losses,'s--',label='Analytical test BCE')
    ax_test.set(xscale='log',xlabel='N',ylabel='BCE loss',title='Independent testing loss vs N'); ax_test.set_xticks(N_values,labels=[str(n) for n in N_values]); ax_test.legend(); ax_test.grid(alpha=.3)
    for fig,name in [(fig_loss,'loss'),(fig_scatter,'LLR_scatter'),(fig_hist,'LLR_histograms'),(fig_mean,'LLR_slice'),(fig_test,'test_loss')]:
        fig.tight_layout(); fig.savefig(folder/f'pairs_different_N_{name}.png',dpi=200)
    plt.show()

if __name__ == '__main__':
    main()
