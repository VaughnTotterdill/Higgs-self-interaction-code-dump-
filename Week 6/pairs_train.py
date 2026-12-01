
import torch
import torch.nn.functional as F

from pairs_model import PAIRSModel
from pairs_data import generate_batch


# ============================================================
# SECTION 3: PAIRS PRETRAINING
# ============================================================
#
# Stage 1 of the PAIRS algorithm:
#
# 1. Generate Gaussian-mixture datasets.
# 2. Each dataset contains N = 1 or N = 2 events.
# 3. Encode the events using our PAIRS encoder.
# 4. Predict a posterior distribution over alpha.
# 5. Calculate the negative log-likelihood loss.
# 6. Update the encoder and posterior head together.
#
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET TRAINING PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(42)

n_dimensions = 25

# Number of independent datasets in one training batch.
batch_size = 256

# Number of gradient updates.
n_steps = 5000

learning_rate = 0.001

# Use GPU if available, otherwise CPU.
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# STEP 2: GENERATE GAUSSIAN-MIXTURE DATASETS
# ------------------------------------------------------------

from pairs_data import generate_batch

# ------------------------------------------------------------
# STEP 3: DEFINE THE POSTERIOR LOSS FUNCTION
# ------------------------------------------------------------

def posterior_loss(network_output, true_alpha):

    # The network produces two raw values per dataset.
    #
    # network_output.shape = (batch_size, 2)
    #
    # These are NOT probabilities yet.
    #
    # We convert them into the two positive parameters
    # of a Beta distribution.

    raw_a = network_output[:, 0:1]
    raw_b = network_output[:, 1:2]


    # Beta distribution parameters must be positive.
    #
    # Softplus transforms real numbers into positive
    # numbers while remaining differentiable.

    a = F.softplus(raw_a) + 1e-4
    b = F.softplus(raw_b) + 1e-4


    # Construct the predicted posterior distribution.
    #
    # This describes what the network believes about
    # the signal fraction alpha.

    posterior = torch.distributions.Beta(a, b)


    # Calculate the log probability density assigned
    # to the true alpha used to generate each dataset.
    #
    # Shape: (batch_size, 1)

    log_probability = posterior.log_prob(true_alpha)


    # Negative log-likelihood:
    #
    # We want the network to assign HIGH probability
    # density to the true generating alpha.
    #
    # Minimizing negative log-likelihood encourages this.

    loss = -log_probability.mean()

    return loss


# ------------------------------------------------------------
# STEP 4: INITIALISE THE MODEL
# ------------------------------------------------------------

model = PAIRSModel(embedding_dim=32).to(device)

# Adam optimizer updates all trainable model parameters.
#
# During Stage 1, BOTH the encoder and posterior head
# are trained together.

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# ------------------------------------------------------------
# STEP 5: TRAIN THE NETWORK
# ------------------------------------------------------------

loss_history = []

model.train()

for step in range(n_steps):

    # Choose whether this batch contains datasets
    # with one or two events.
    #
    # This follows PAIRS pretraining with N <= 2.

    N = 1 if step % 2 == 0 else 2


    # Generate a fresh batch of simulated datasets.

    X, theta, true_alpha = generate_batch(
        batch_size, N, device
    )


    # Clear gradients from the previous update.

    optimizer.zero_grad()


    # Forward pass through the network.
    #
    # Encoder -> mean pooling -> posterior head.
    #
    # Output shape: (batch_size, 2)

    network_output = model(X, theta)


    # Calculate the posterior negative log-likelihood.

    loss = posterior_loss(
        network_output,
        true_alpha
    )


    # Backpropagation calculates gradients for
    # both the encoder and posterior head.

    loss.backward()


    # Update all trainable weights.

    optimizer.step()


    # Record the loss for later plotting.

    loss_history.append(loss.item())


    # Print progress every 500 steps.

    if (step + 1) % 500 == 0:

        print(
            f"Step {step + 1}/{n_steps}, "
            f"N = {N}, "
            f"Loss = {loss.item():.6f}"
        )


# ------------------------------------------------------------
# STEP 6: SAVE THE TRAINED MODEL
# ------------------------------------------------------------

torch.save(
    model.state_dict(),
    "pairs_pretrained.pth"
)

print("Pretraining complete.")
print("Model saved to pairs_pretrained.pth")


# ------------------------------------------------------------
# STEP 7: PLOT THE LOSS HISTORY
# ------------------------------------------------------------

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.xlabel("Training step")
plt.ylabel("Negative log-likelihood")
plt.title("PAIRS Stage 1: Pretraining Loss")

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# STEP 8: VALIDATE THE PRETRAINED MODEL
# ============================================================

# Switch to evaluation mode.
model.eval()

# Disable gradient calculations during evaluation.
with torch.no_grad():

    for N in [1, 2]:

        # Generate new datasets that were not used
        # during training.
        X, theta, true_alpha = generate_batch(
            batch_size=10000,
            N=N,
            device=device
        )

        # Predict the posterior parameters.
        output = model(X, theta)

        # Calculate the negative log-likelihood.
        validation_loss = posterior_loss(
            output,
            true_alpha
        )

        # Convert raw network outputs into positive
        # Beta distribution parameters.
        a = F.softplus(output[:, 0:1]) + 1e-4
        b = F.softplus(output[:, 1:2]) + 1e-4

        # Predicted posterior mean of alpha.
        predicted_alpha = a / (a + b)

        # Mean absolute error of the posterior mean.
        mae = torch.mean(
            torch.abs(predicted_alpha - true_alpha)
        )

        print(f"\nValidation for N = {N}")
        print(f"Negative log-likelihood: {validation_loss.item():.6f}")
        print(f"Mean absolute error: {mae.item():.6f}")