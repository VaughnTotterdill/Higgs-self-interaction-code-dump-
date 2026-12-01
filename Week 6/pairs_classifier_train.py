
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from pairs_model import PAIRSModel
from pairs_classifier import PAIRSClassifier


# ============================================================
# SECTION 6: TRAIN THE PAIRS LIKELIHOOD-RATIO CLASSIFIER
# ============================================================
#
# Goal:
#
# Train a classifier to distinguish between:
#
# Background: N(0, 1) in 25 dimensions.
# Signal:     N(mu_s, sigma_s^2) in 25 dimensions.
#
# We reuse the encoder trained in PAIRS Stage 1.
#
# The encoder is FROZEN.
# Only the new classification head is trained.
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

# Number of signal events and background events.
n_samples = 200000

batch_size = 256
n_epochs = 30
learning_rate = 0.001

print("Using device:", device)


# ------------------------------------------------------------
# STEP 2: GENERATE SIGNAL PARAMETERS
# ------------------------------------------------------------

# Each signal/background pair uses the same mu_s
# and sigma_s, as in our original project.

mu_s = 0.05 + 0.15 * torch.rand(n_samples, 1)

sigma_s = 0.95 + 0.10 * torch.rand(n_samples, 1)

theta = torch.cat([mu_s, sigma_s], dim=1)

# theta.shape = (200000, 2)


# ------------------------------------------------------------
# STEP 3: GENERATE BACKGROUND EVENTS
# ------------------------------------------------------------

# Each measurement follows N(0, 1).

X_background = torch.randn(
    n_samples,
    n_dimensions
)

# Shape: (200000, 25)


# ------------------------------------------------------------
# STEP 4: GENERATE SIGNAL EVENTS
# ------------------------------------------------------------

# Each signal event follows N(mu_s, sigma_s^2).
#
# Broadcasting applies the appropriate mu_s and
# sigma_s to all 25 dimensions of each event.

X_signal = (
    mu_s
    + sigma_s * torch.randn(
        n_samples,
        n_dimensions
    )
)

# Shape: (200000, 25)


# ------------------------------------------------------------
# STEP 5: CREATE LABELS
# ------------------------------------------------------------

# Background events have label 0.
# Signal events have label 1.

Y_background = torch.zeros(n_samples, 1)
Y_signal = torch.ones(n_samples, 1)


# ------------------------------------------------------------
# STEP 6: COMBINE THE DATA
# ------------------------------------------------------------

# Combine background and signal events.

X = torch.cat(
    [X_background, X_signal],
    dim=0
)

Y = torch.cat(
    [Y_background, Y_signal],
    dim=0
)

# Both classes use the corresponding signal parameters.
#
# These parameters specify the signal hypothesis
# against which the event is being compared.

theta_all = torch.cat(
    [theta, theta],
    dim=0
)

print("X shape:", X.shape)
print("Theta shape:", theta_all.shape)
print("Labels shape:", Y.shape)


# ------------------------------------------------------------
# STEP 7: SPLIT INTO TRAINING AND VALIDATION SETS
# ------------------------------------------------------------

# We split the original signal/background pairs
# together, so matching events do not get separated
# across training and validation sets.

indices = torch.randperm(n_samples)

n_train = int(0.8 * n_samples)

train_indices = indices[:n_train]
val_indices = indices[n_train:]

# Background indices run from 0 to n_samples - 1.
# Signal indices run from n_samples to 2*n_samples - 1.

train_indices = torch.cat(
    [train_indices, train_indices + n_samples]
)

val_indices = torch.cat(
    [val_indices, val_indices + n_samples]
)


train_dataset = TensorDataset(
    X[train_indices],
    theta_all[train_indices],
    Y[train_indices]
)

val_dataset = TensorDataset(
    X[val_indices],
    theta_all[val_indices],
    Y[val_indices]
)


train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1024,
    shuffle=False
)


# ------------------------------------------------------------
# STEP 8: LOAD THE PRETRAINED PAIRS ENCODER
# ------------------------------------------------------------

# First load the model from Stage 1.
#
# This contains:
#   - The pretrained encoder.
#   - The original posterior head.
#
# We only need the encoder weights.

pretrained_model = PAIRSModel(
    embedding_dim=32
)

pretrained_model.load_state_dict(
    torch.load(
        "pairs_pretrained.pth",
        map_location="cpu",
        weights_only=True
    )
)

print("Pretrained PAIRS model loaded.")


# ------------------------------------------------------------
# STEP 9: CREATE THE NEW CLASSIFIER
# ------------------------------------------------------------

model = PAIRSClassifier(
    embedding_dim=32
)

# Copy the pretrained encoder weights into
# the new classifier's encoder.

model.encoder.load_state_dict(
    pretrained_model.encoder.state_dict()
)

# Freeze the encoder.
#
# Its weights will remain unchanged during training.

for parameter in model.encoder.parameters():
    parameter.requires_grad = False

model = model.to(device)

print("Pretrained encoder loaded and frozen.")


# ------------------------------------------------------------
# STEP 10: DEFINE LOSS AND OPTIMIZER
# ------------------------------------------------------------

# Binary cross-entropy with logits.
#
# This combines sigmoid and binary cross-entropy
# in a numerically stable calculation.

criterion = nn.BCEWithLogitsLoss()

# Only train the classification head.
#
# The encoder remains frozen.

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=learning_rate
)


# ------------------------------------------------------------
# STEP 11: TRAIN THE CLASSIFIER
# ------------------------------------------------------------

train_losses = []
val_losses = []

for epoch in range(n_epochs):

    model.train()

    total_train_loss = 0.0

    for batch_X, batch_theta, batch_Y in train_loader:

        # Move the batch onto the chosen device.

        batch_X = batch_X.to(device)
        batch_theta = batch_theta.to(device)
        batch_Y = batch_Y.to(device)

        # Clear gradients from the previous update.

        optimizer.zero_grad()

        # Forward pass.
        #
        # Encoder -> learned features -> classifier.
        #
        # Output shape: (batch_size, 1)

        logits = model(batch_X, batch_theta)

        # Compare predictions against true labels.

        loss = criterion(logits, batch_Y)

        # Calculate gradients for the classification head.

        loss.backward()

        # Update the classification head weights.

        optimizer.step()

        total_train_loss += loss.item() * len(batch_X)


    # Average training loss across all events.

    average_train_loss = (
        total_train_loss / len(train_dataset)
    )

    train_losses.append(average_train_loss)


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

            logits = model(batch_X, batch_theta)

            loss = criterion(logits, batch_Y)

            total_val_loss += loss.item() * len(batch_X)


    average_val_loss = (
        total_val_loss / len(val_dataset)
    )

    val_losses.append(average_val_loss)


    print(
        f"Epoch {epoch + 1}/{n_epochs}, "
        f"Train Loss = {average_train_loss:.6f}, "
        f"Val Loss = {average_val_loss:.6f}"
    )


# ------------------------------------------------------------
# STEP 12: SAVE THE TRAINED CLASSIFIER
# ------------------------------------------------------------

torch.save(
    model.state_dict(),
    "pairs_classifier_trained.pth"
)

print("\nTraining complete.")
print("Classifier saved to pairs_classifier_trained.pth")


# ------------------------------------------------------------
# STEP 13: PLOT THE LOSS HISTORY
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Training loss"
)

plt.plot(
    val_losses,
    label="Validation loss"
)

plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy loss")
plt.title("PAIRS Classifier Training Loss")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
