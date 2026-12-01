
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pairs_model import PAIRSModel


# ============================================================
# PAIRS STAGE 3: FINE-TUNE THE POSTERIOR HEAD
# ============================================================
#
# Stage 1: Train encoder + posterior head on N = 1 or 2.
# Stage 2: Freeze encoder and cache large-dataset embeddings.
# Stage 3: Train ONLY the posterior head using cached data.
#
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

embedding_dim = 32
batch_size = 256
n_epochs = 100
learning_rate = 0.001


# ------------------------------------------------------------
# STEP 2: LOAD THE PRETRAINED MODEL
# ------------------------------------------------------------

model = PAIRSModel(embedding_dim=embedding_dim).to(device)

model.load_state_dict(
    torch.load(
        "pairs_pretrained.pth",
        map_location=device,
        weights_only=True
    )
)

print("Pretrained PAIRS model loaded.")


# ------------------------------------------------------------
# STEP 3: FREEZE THE ENCODER
# ------------------------------------------------------------

for parameter in model.encoder.parameters():
    parameter.requires_grad = False

print("Encoder frozen.")


# ------------------------------------------------------------
# STEP 4: LOAD CACHED DATA
# ------------------------------------------------------------

data = torch.load(
    "pairs_cached_embeddings.pth",
    map_location="cpu",
    weights_only=True
)

embeddings = data["embeddings"]
alpha = data["alpha"]
theta = data["theta"]
N = data["N"]

print("Cached embeddings loaded.")


# ------------------------------------------------------------
# STEP 5: SPLIT INTO TRAINING AND VALIDATION SETS
# ------------------------------------------------------------

n_total = len(embeddings)

# Randomly shuffle dataset indices.
indices = torch.randperm(n_total)

# Use 80% for training and 20% for validation.
n_train = int(0.8 * n_total)

train_indices = indices[:n_train]
val_indices = indices[n_train:]


# ------------------------------------------------------------
# STEP 6: DEFINE POSTERIOR LOSS
# ------------------------------------------------------------

def posterior_loss(output, true_alpha):

    # Convert raw network outputs to positive
    # Beta distribution parameters.

    a = F.softplus(output[:, 0:1]) + 1e-4
    b = F.softplus(output[:, 1:2]) + 1e-4

    posterior = torch.distributions.Beta(a, b)

    # Negative log-likelihood of the true alpha.
    return -posterior.log_prob(true_alpha).mean()


# ------------------------------------------------------------
# STEP 7: CREATE THE OPTIMIZER
# ------------------------------------------------------------

# IMPORTANT:
# Only optimize the posterior head.
#
# The encoder will not change during Stage 3.

optimizer = torch.optim.Adam(
    model.head.parameters(),
    lr=learning_rate
)


# ------------------------------------------------------------
# STEP 8: TRAIN THE POSTERIOR HEAD
# ------------------------------------------------------------

train_losses = []
val_losses = []

for epoch in range(n_epochs):

    model.head.train()

    # Shuffle training indices each epoch.
    shuffled = train_indices[
        torch.randperm(len(train_indices))
    ]

    epoch_train_loss = 0.0

    for start in range(0, len(shuffled), batch_size):

        batch_indices = shuffled[start:start + batch_size]

        # Load a batch of cached representations.
        pooled = embeddings[batch_indices].to(device)
        batch_alpha = alpha[batch_indices].to(device)
        batch_theta = theta[batch_indices].to(device)
        batch_N = N[batch_indices].to(device)

        # Construct the head input.
        #
        # 32 pooled embedding features
        #  1 dataset-size feature
        #  2 signal parameters
        #
        # Total = 35 features.

        log_N = torch.log(batch_N.float())

        features = torch.cat(
            [pooled, log_N, batch_theta],
            dim=1
        )

        optimizer.zero_grad()

        # We call model.head directly because
        # the embeddings have already been computed.
        output = model.head(features)

        loss = posterior_loss(output, batch_alpha)

        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item() * len(batch_indices)

    epoch_train_loss /= len(train_indices)
    train_losses.append(epoch_train_loss)


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.head.eval()

    epoch_val_loss = 0.0

    with torch.no_grad():

        for start in range(0, len(val_indices), batch_size):

            batch_indices = val_indices[start:start + batch_size]

            pooled = embeddings[batch_indices].to(device)
            batch_alpha = alpha[batch_indices].to(device)
            batch_theta = theta[batch_indices].to(device)
            batch_N = N[batch_indices].to(device)

            log_N = torch.log(batch_N.float())

            features = torch.cat(
                [pooled, log_N, batch_theta],
                dim=1
            )

            output = model.head(features)

            loss = posterior_loss(output, batch_alpha)

            epoch_val_loss += loss.item() * len(batch_indices)

    epoch_val_loss /= len(val_indices)
    val_losses.append(epoch_val_loss)


    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch {epoch + 1}/{n_epochs}, "
            f"Train Loss = {epoch_train_loss:.6f}, "
            f"Val Loss = {epoch_val_loss:.6f}"
        )


# ------------------------------------------------------------
# STEP 9: SAVE THE FINE-TUNED MODEL
# ------------------------------------------------------------

torch.save(
    model.state_dict(),
    "pairs_finetuned.pth"
)

print("\nStage 3 complete.")
print("Model saved to pairs_finetuned.pth")


# ------------------------------------------------------------
# STEP 10: PLOT TRAINING AND VALIDATION LOSS
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training loss")
plt.plot(val_losses, label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("Negative log-likelihood")
plt.title("PAIRS Stage 3: Posterior Head Fine-Tuning")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
