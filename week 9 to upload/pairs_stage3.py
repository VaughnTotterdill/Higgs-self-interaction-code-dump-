import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

'''

Three files and what they're doing: 

Manual_pairs_event.py - this sets up the architecture and does the initial training of NN1 and NN2 together. Ie pretraining stage 

Pairs_stage2.py - freezes NN1 and calculates Tw for N=10 
Isn't doing any loss or optimisation 
Is just a data preparation stage 

Pairs_stage3.py - Retrain only NN2 


LLR = N(0.15*mean - 0.01125) 

The LLR depends on the mean and also N (number of points in a pair) 
NN1 learned to encode the mean. NN2 needs to interpret this differently depending on N 
With higher N the same mean more clearly predicts whether something is signal or background. 
With just two points in a pair then a high mean could just be a rare background edge case. But with N=10 thats way more unlikely 

Why are stage 2 and 3 seperate. For computational efficiency. Other than that theres no reaosn not to combine them. 



'''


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
#   Training and validation split
#=================================

torch.manual_seed(42)

validation_fraction = 0.2

number_of_samples = len(Tw_large)

number_validation = int(
    validation_fraction * number_of_samples
)

# Randomly shuffle indices

indices = torch.randperm(number_of_samples)

validation_indices = indices[:number_validation]

training_indices = indices[number_validation:]


# Training dataset

Tw_train = Tw_large[training_indices]

Y_train = Y_large[training_indices]


# Validation dataset

Tw_val = Tw_large[validation_indices]

Y_val = Y_large[validation_indices]


print("Training samples:", len(Tw_train))

print("Validation samples:", len(Tw_val))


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

validation_loss_history = []


#=================================
#       Train NN2 only
#=================================

for epoch in range(number_epochs):

    #=================================
    #          Training
    #=================================

    NN2_g.train()

    optimizer_NN2.zero_grad()

    # Apply NN2 directly to training embeddings

    g_output = NN2_g(Tw_train)

    g_output = g_output.squeeze(-1)

    # Calculate training loss

    loss = BCE_loss_function(
        g_output,
        Y_train
    )

    # Backpropagation

    loss.backward()

    # Update NN2 only

    optimizer_NN2.step()


    #=================================
    #          Validation
    #=================================

    NN2_g.eval()

    with torch.no_grad():

        # Calculate training loss after the weight update
        # so both losses use the same network weights

        g_output_train = NN2_g(Tw_train)

        g_output_train = g_output_train.squeeze(-1)

        training_loss = BCE_loss_function(
            g_output_train,
            Y_train
        )

        # Apply NN2 to validation embeddings

        g_output_val = NN2_g(Tw_val)

        g_output_val = g_output_val.squeeze(-1)

        # Calculate validation loss

        validation_loss = BCE_loss_function(
            g_output_val,
            Y_val
        )


    # Store training and validation losses

    loss_history.append(
        training_loss.item()
    )

    validation_loss_history.append(
        validation_loss.item()
    )


    # Print results

    print(
        f"Epoch {epoch + 1}/{number_epochs}, "
        f"Training Loss: {training_loss.item():.6f}, "
        f"Validation Loss: {validation_loss.item():.6f}"
    )


#=================================
#       Save updated NN2
#=================================

torch.save(
    NN2_g.state_dict(),
    "pairs_NN2_g_N10.pth"
)

print("\nUpdated NN2 weights saved.")


#=================================
#       Final loss comparison
#=================================

print("\n--- Final Loss Comparison ---")

print(
    f"Training loss: "
    f"{loss_history[-1]:.6f}"
)

print(
    f"Validation loss: "
    f"{validation_loss_history[-1]:.6f}"
)

print(
    f"Minimum validation loss: "
    f"{min(validation_loss_history):.6f}"
)

print(
    f"Epoch of minimum validation loss: "
    f"{np.argmin(validation_loss_history) + 1}"
)

print(
    f"ln(2): {np.log(2):.6f}"
)


#=================================
#   Training vs validation loss
#=================================

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, number_epochs + 1),
    loss_history,
    color="blue",
    label="Training loss"
)

plt.plot(
    range(1, number_epochs + 1),
    validation_loss_history,
    color="orange",
    label="Validation loss"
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
    f"PAIRS Stage 3 - Training vs Validation Loss, "
    f"N={number_events_N}"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"pairs_stage3_training_validation_N{number_events_N}.png",
    dpi=300
)

plt.show()