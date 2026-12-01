
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pairs_classifier import PAIRSClassifier


# ============================================================
# SECTION 7: FINE-TUNE THE COMPLETE PAIRS CLASSIFIER
# ============================================================
#
# Previously:
#
#   PAIRS encoder       -> frozen
#   Classification head -> trainable
#
# Now:
#
#   PAIRS encoder       -> trainable
#   Classification head -> trainable
#
# We start from the classifier trained in Section 6.
#
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

n_dimensions = 25
n_samples = 200000

batch_size = 256
n_epochs = 30

# Different learning rates for the two components.
encoder_learning_rate = 0.0001
classifier_learning_rate = 0.001

print("Using device:", device)


# ------------------------------------------------------------
# STEP 2: GENERATE NEW EVENTS (REUSABLE FUNCTION)
# ------------------------------------------------------------

def generate_events(n_pairs):
    """Generate n_pairs background events and n_pairs signal events."""
    mu_s = 0.05 + 0.15 * torch.rand(n_pairs, 1)
    sigma_s = 0.95 + 0.10 * torch.rand(n_pairs, 1)
    theta = torch.cat([mu_s, sigma_s], dim=1)

    X_background = torch.randn(n_pairs, n_dimensions)
    X_signal = mu_s + sigma_s * torch.randn(n_pairs, n_dimensions)

    X = torch.cat([X_background, X_signal], dim=0)
    theta_all = torch.cat([theta, theta], dim=0)
    Y = torch.cat([
        torch.zeros(n_pairs, 1), torch.ones(n_pairs, 1)
    ], dim=0)
    return X, theta_all, Y


# ------------------------------------------------------------
# STEP 3: CREATE A FIXED, INDEPENDENT VALIDATION SET
# ------------------------------------------------------------
# Validation data are generated once and never used for training.
# Keep the original 80/20 split size: 40,000 pairs for validation.

n_train_pairs = int(0.8 * n_samples)
n_val_pairs = n_samples - n_train_pairs

val_X, val_theta, val_Y = generate_events(n_val_pairs)
val_dataset = TensorDataset(val_X, val_theta, val_Y)
val_loader = DataLoader(val_dataset, batch_size=1024, shuffle=False)

print(f"New training events per epoch: {2 * n_train_pairs}")
print(f"Fixed validation events: {len(val_dataset)}")


# ------------------------------------------------------------
# # STEP 6: LOAD THE PREVIOUSLY TRAINED CLASSIFIER
# ------------------------------------------------------------

# This checkpoint contains:
#
# 1. The pretrained PAIRS encoder.
# 2. The classification head trained in Section 6.
#
# We continue training from these weights.

model = PAIRSClassifier(
    embedding_dim=32
).to(device)

model.load_state_dict(
    torch.load(
        "pairs_classifier_trained.pth",
        map_location=device,
        weights_only=True
    )
)

print("Previously trained PAIRS classifier loaded.")


# ------------------------------------------------------------
# STEP 7: UNFREEZE THE ENCODER
# ------------------------------------------------------------

# In Section 6, the encoder parameters had:
#
# parameter.requires_grad = False
#
# We now change this to True.
#
# This allows gradients to update the encoder weights.

for parameter in model.encoder.parameters():

    parameter.requires_grad = True

print("PAIRS encoder unfrozen.")
print("Encoder and classification head are now trainable.")


# ------------------------------------------------------------
# STEP 8: DEFINE LOSS AND OPTIMIZER
# ------------------------------------------------------------

# Same classification loss as before.

criterion = nn.BCEWithLogitsLoss()


# We give the encoder and classification head
# different learning rates.

optimizer = torch.optim.Adam(

    [
        {
            "params": model.encoder.parameters(),
            "lr": encoder_learning_rate
        },

        {
            "params": model.classifier.parameters(),
            "lr": classifier_learning_rate
        }
    ]

)


# ------------------------------------------------------------
# STEP 9: FINE-TUNE THE COMPLETE NETWORK
# ------------------------------------------------------------

train_losses = []
val_losses = []

# ------------------------------------------------------------
# FIXED 1D LLR SLICE FOR EPOCH-BY-EPOCH COMPARISON
# ------------------------------------------------------------
# Vary x_0 while holding the other 24 coordinates at zero.
# Fix the signal hypothesis so all epochs use the same inputs.
# This is a 1D slice through the 25D log-likelihood function.

slice_x0 = torch.linspace(-3.0, 3.0, 301)
slice_X = torch.zeros(len(slice_x0), n_dimensions)
slice_X[:, 0] = slice_x0

slice_mu = 0.15
slice_sigma = 1.0
slice_theta = torch.tensor([[slice_mu, slice_sigma]]).repeat(len(slice_x0), 1)

# Exact log p(signal | theta) / p(background) for independent Gaussians.
analytical_slice_llr = (
    -n_dimensions * torch.log(slice_theta[:, 1])
    - 0.5 * torch.sum(
        ((slice_X - slice_theta[:, 0:1]) / slice_theta[:, 1:2]) ** 2
        - slice_X ** 2,
        dim=1
    )
).numpy()

slice_predictions = []


# Track the best validation result.
best_val_loss = float("inf")

for epoch in range(n_epochs):

    # Enable training mode.
    model.train()

    # Fresh Gaussian parameters AND fresh event measurements each epoch.
    # The validation dataset above remains unchanged.
    train_X, train_theta, train_Y = generate_events(n_train_pairs)
    train_dataset = TensorDataset(train_X, train_theta, train_Y)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    total_train_loss = 0.0

    for batch_X, batch_theta, batch_Y in train_loader:

        # Move the current batch onto the device.

        batch_X = batch_X.to(device)
        batch_theta = batch_theta.to(device)
        batch_Y = batch_Y.to(device)


        # Clear gradients from the previous batch.

        optimizer.zero_grad()


        # Forward pass.
        #
        # Gradients can now flow through BOTH:
        #
        # - The classification head.
        # - The PAIRS encoder.

        logits = model(
            batch_X,
            batch_theta
        )


        # Calculate binary cross-entropy loss.

        loss = criterion(
            logits,
            batch_Y
        )


        # Calculate gradients for all trainable weights.

        loss.backward()


        # Update encoder and classification head.

        optimizer.step()


        # Accumulate loss across training events.

        total_train_loss += (
            loss.item() * len(batch_X)
        )


    average_train_loss = (
        total_train_loss / len(train_dataset)
    )

    train_losses.append(average_train_loss)

    # Drop references to the epoch's training tensors before the next epoch.
    del train_loader, train_dataset, train_X, train_theta, train_Y

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for batch_X, batch_theta, batch_Y in val_loader:

            batch_X = batch_X.to(device)
            batch_theta = batch_theta.to(device)
            batch_Y = batch_Y.to(device)

            logits = model(
                batch_X,
                batch_theta
            )

            loss = criterion(
                logits,
                batch_Y
            )

            total_val_loss += (
                loss.item() * len(batch_X)
            )


    average_val_loss = (
        total_val_loss / len(val_dataset)
    )

    val_losses.append(average_val_loss)

    # Record the model's LLR on exactly the same slice each epoch.
    model.eval()
    with torch.no_grad():
        slice_logits = model(
            slice_X.to(device),
            slice_theta.to(device)
        )
    slice_predictions.append(slice_logits.cpu().numpy().flatten())


    # --------------------------------------------------------
    # SAVE THE BEST MODEL
    # --------------------------------------------------------

    # Rather than only saving the final epoch,
    # save the model whenever validation improves.

    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss

        torch.save(
            model.state_dict(),
            "pairs_classifier_finetuned.pth"
        )


    print(
        f"Epoch {epoch + 1}/{n_epochs}, "
        f"Train Loss = {average_train_loss:.6f}, "
        f"Val Loss = {average_val_loss:.6f}"
    )


# ------------------------------------------------------------
# STEP 10: PRINT FINAL RESULTS
# ------------------------------------------------------------

print("\nFine-tuning complete.")

print(
    f"Best validation loss: {best_val_loss:.6f}"
)

print(
    "Best model saved to pairs_classifier_finetuned.pth"
)


# ------------------------------------------------------------
# STEP 11: PLOT LOSS HISTORY
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, n_epochs + 1),
    train_losses,
    label="Training loss"
)

plt.plot(
    range(1, n_epochs + 1),
    val_losses,
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy loss")

plt.title(
    "PAIRS Classifier: Full Network Fine-Tuning"
)

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 12: VISUALISE HOW THE LLR CHANGES WITH EACH EPOCH
# ------------------------------------------------------------
# All 30 epoch curves share the same x inputs and signal parameters.
# Darker lines correspond to later epochs.

import numpy as np

plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.12, 0.95, len(slice_predictions)))

for i, predicted in enumerate(slice_predictions):
    plt.plot(
        slice_x0.numpy(), predicted,
        color=colors[i], linewidth=1.1, alpha=0.7
    )

plt.plot(
    slice_x0.numpy(), analytical_slice_llr,
    'k--', linewidth=2.5, label='Analytical LLR'
)

sm = plt.cm.ScalarMappable(
    cmap=plt.cm.viridis,
    norm=plt.Normalize(vmin=1, vmax=n_epochs)
)
sm.set_array([])
plt.colorbar(sm, ax=plt.gca(), label='Training epoch')
plt.xlabel('First event coordinate $x_1$ (other 24 fixed at 0)')
plt.ylabel('Log-likelihood ratio')
plt.title('LLR evolution during classifier fine-tuning')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pairs_llr_epoch_evolution.png', dpi=200)
plt.show()
