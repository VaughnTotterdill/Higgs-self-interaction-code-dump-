
import torch

from pairs_model import PAIRSModel
from pairs_data import generate_batch

# ============================================================
# PAIRS STAGE 2: CACHE AGGREGATED EMBEDDINGS
# ============================================================
#
# In Stage 1:
#   We trained the encoder and posterior head together.
#
# In Stage 2:
#   We freeze the encoder.
#   We generate much larger Gaussian-mixture datasets.
#   We encode the events and average their embeddings.
#   We save the resulting representations.
#
# NO TRAINING takes place in Stage 2.
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

embedding_dim = 32

# Number of independent datasets to generate.
n_datasets = 10000

# Number of datasets processed at once.
batch_size = 64

# Dataset sizes to investigate.
dataset_sizes = [100, 1000]


# ------------------------------------------------------------
# STEP 2: LOAD THE PRETRAINED NETWORK
# ------------------------------------------------------------

model = PAIRSModel(
    embedding_dim=embedding_dim
).to(device)

# Load the weights learned during Stage 1.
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

# Set requires_grad=False for every encoder parameter.
#
# This prevents the encoder weights from being updated.
#
# The representation learned in Stage 1 will remain fixed.

for parameter in model.encoder.parameters():
    parameter.requires_grad = False

# Evaluation mode.
model.eval()

print("Encoder frozen.")


# ------------------------------------------------------------
# STEP 4: GENERATE AND CACHE EMBEDDINGS
# ------------------------------------------------------------

# We will store:
#
# 1. The 32D representation of each dataset.
# 2. The true signal fraction alpha.
# 3. The signal parameters mu_s and sigma_s.
# 4. The number of events N.
#
# These are the inputs and targets needed for Stage 3.

all_embeddings = []
all_alpha = []
all_theta = []
all_N = []


# Disable gradient calculations.
#
# This saves memory and computation because we are
# not training the network during Stage 2.

with torch.no_grad():

    for N in dataset_sizes:

        print(f"\nGenerating datasets with N = {N}")

        # Number of datasets generated so far.
        generated = 0

        while generated < n_datasets:

            # Handle the final batch if it is smaller
            # than the normal batch size.

            current_batch_size = min(
                batch_size,
                n_datasets - generated
            )


            # ------------------------------------------------
            # GENERATE GAUSSIAN-MIXTURE DATASETS
            # ------------------------------------------------

            # Reuse the same generator from Stage 1.
            #
            # X.shape = (batch_size, N, 25)
            #
            # theta.shape = (batch_size, 2)
            #
            # alpha.shape = (batch_size, 1)

            X, theta, alpha = generate_batch(
                current_batch_size,
                N,
                device
            )


            # ------------------------------------------------
            # ENCODE EVERY EVENT
            # ------------------------------------------------

            # Apply our pretrained encoder.
            #
            # For N = 1000:
            #
            # Input:  (64, 1000, 25)
            # Output: (64, 1000, 32)

            embeddings = model.encoder(X)


            # ------------------------------------------------
            # MEAN POOLING
            # ------------------------------------------------

            # Average across the event dimension.
            #
            # Input:  (64, 1000, 32)
            # Output: (64, 32)
            #
            # Each dataset is now represented by
            # just 32 learned features.

            pooled = embeddings.mean(dim=1)


            # ------------------------------------------------
            # SAVE THE RESULTS IN MEMORY
            # ------------------------------------------------

            # Move the tensors to CPU so we do not
            # fill up GPU memory.

            all_embeddings.append(pooled.cpu())
            all_alpha.append(alpha.cpu())
            all_theta.append(theta.cpu())

            # Save N for each dataset.
            all_N.append(
                torch.full(
                    (current_batch_size, 1),
                    N,
                    dtype=torch.long
                )
            )


            # Update the number of generated datasets.

            generated += current_batch_size

        print(
            f"Finished generating {n_datasets} "
            f"datasets with N = {N}"
        )


# ------------------------------------------------------------
# STEP 5: COMBINE THE SAVED BATCHES
# ------------------------------------------------------------

# Each list contains tensors from many batches.
#
# torch.cat combines them into one tensor.

cached_embeddings = torch.cat(
    all_embeddings,
    dim=0
)

cached_alpha = torch.cat(
    all_alpha,
    dim=0
)

cached_theta = torch.cat(
    all_theta,
    dim=0
)

cached_N = torch.cat(
    all_N,
    dim=0
)


# ------------------------------------------------------------
# STEP 6: SAVE THE CACHED DATA
# ------------------------------------------------------------

torch.save(
    {
        "embeddings": cached_embeddings,
        "alpha": cached_alpha,
        "theta": cached_theta,
        "N": cached_N
    },
    "pairs_cached_embeddings.pth"
)

print("\nStage 2 complete.")
print("Cached data saved to pairs_cached_embeddings.pth")


# ------------------------------------------------------------
# STEP 7: CHECK THE OUTPUT SHAPES
# ------------------------------------------------------------

print("\nSaved tensor shapes:")

print("Embeddings:", cached_embeddings.shape)
print("Alpha:", cached_alpha.shape)
print("Theta:", cached_theta.shape)
print("N:", cached_N.shape)
