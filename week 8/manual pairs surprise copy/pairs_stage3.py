import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


#=================================
#       NN2 architecture
#=================================

class g_network_2(nn.Module):

    def __init__(self, tw_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(tw_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.net(x)


#=================================
#       Load stored embeddings
#=================================

data = torch.load(
    "pairs_embeddings_N10.pth",
    map_location="cpu",
    weights_only=True
)

Tw_large = data["Tw"]

Y_large = data["Y"]

number_events_N = data["N"]


#=================================
#       Initialise NN2
#=================================

number_of_outputs_for_tw = 32

NN2_g = g_network_2(
    tw_dim=number_of_outputs_for_tw
)


# Load previously trained NN2

NN2_g.load_state_dict(
    torch.load(
        "pairs_NN2_g.pth",
        map_location="cpu",
        weights_only=True
    )
)


#=================================
#       Loss and optimiser
#=================================

BCE_loss_function = nn.BCEWithLogitsLoss()

learning_rate = 0.001

optimizer_NN2 = optim.Adam(
    NN2_g.parameters(),
    lr=learning_rate
)


#=================================
#       Training settings
#=================================

number_epochs = 100

loss_history = []

NN2_g.train()


#=================================
#       Train NN2 only
#=================================

for epoch in range(number_epochs):

    optimizer_NN2.zero_grad()

    # Apply NN2 directly to stored embeddings

    g_output = NN2_g(Tw_large)

    g_output = g_output.squeeze(-1)

    # Calculate loss

    loss = BCE_loss_function(
        g_output,
        Y_large
    )

    # Backpropagation

    loss.backward()

    # Update NN2 only

    optimizer_NN2.step()

    loss_history.append(loss.item())

    print(
        f"Epoch {epoch + 1}/{number_epochs}, "
        f"Loss: {loss.item():.6f}"
    )


#=================================
#       Save updated NN2
#=================================

torch.save(
    NN2_g.state_dict(),
    "pairs_NN2_g_N10.pth"
)


#=================================
#       Plot loss history
#=================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, number_epochs + 1),
    loss_history,
    label="NN2 training loss"
)

plt.axhline(
    y=np.log(2),
    color="red",
    linestyle="--",
    label="ln(2) - Uninformative classifier"
)

plt.xlabel("Epoch")

plt.ylabel("BCE Loss")

plt.title(
    f"PAIRS Stage 3 - Frozen NN1, N={number_events_N}"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig("pairs_stage3_loss_N10.png", dpi=300)

plt.show()