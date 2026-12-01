
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from pairs_model import PAIRSModel
from pairs_data import generate_batch


# ============================================================
# SECTION 4: TEST THE FINE-TUNED PAIRS MODEL
# ============================================================
#
# We want to investigate:
#
# 1. How accurately does the network estimate alpha?
# 2. Does performance improve with larger datasets?
# 3. Are the predicted uncertainties reasonable?
#
# We test on NEW simulated datasets, not the cached
# datasets used during Stage 3.
#
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(123)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

embedding_dim = 32

# Number of independent datasets to test for each N.
n_test = 2000

# Process datasets in batches to avoid excessive memory use.
batch_size = 64

# Compare two different dataset sizes.
dataset_sizes = [100, 1000]


# ------------------------------------------------------------
# STEP 2: LOAD THE TRAINED MODEL
# ------------------------------------------------------------

model = PAIRSModel(
    embedding_dim=embedding_dim
).to(device)

model.load_state_dict(
    torch.load(
        "pairs_finetuned.pth",
        map_location=device,
        weights_only=True
    )
)

# Evaluation mode disables training-specific behaviour.
model.eval()

print("Fine-tuned PAIRS model loaded.")


# ------------------------------------------------------------
# STEP 3: DEFINE THE TESTING FUNCTION
# ------------------------------------------------------------

def evaluate_model(N):

    # Store predictions from all test batches.
    true_values = []
    predicted_values = []
    uncertainties = []
    nll_values = []

    # We do not need gradients during testing.
    with torch.no_grad():

        for start in range(0, n_test, batch_size):

            current_batch_size = min(
                batch_size,
                n_test - start
            )

            # Generate NEW Gaussian-mixture datasets.
            #
            # X.shape = (batch_size, N, 25)
            # theta.shape = (batch_size, 2)
            # alpha.shape = (batch_size, 1)

            X, theta, true_alpha = generate_batch(
                current_batch_size,
                N,
                device
            )

            # Run the complete network.
            #
            # Encoder -> mean pooling -> posterior head.
            #
            # Output shape: (batch_size, 2)

            output = model(X, theta)


            # Convert raw network outputs into positive
            # Beta distribution parameters.

            a = F.softplus(output[:, 0:1]) + 1e-4
            b = F.softplus(output[:, 1:2]) + 1e-4


            # Calculate the predicted posterior mean.
            #
            # This is our estimate of the signal fraction.

            predicted_alpha = a / (a + b)


            # Calculate the predicted posterior variance.

            variance = (
                a * b
                / ((a + b)**2 * (a + b + 1))
            )

            # Posterior standard deviation.
            predicted_std = torch.sqrt(variance)


            # Calculate negative log-likelihood for each
            # test dataset.

            posterior = torch.distributions.Beta(a, b)

            nll = -posterior.log_prob(true_alpha)


            # Store results on CPU for plotting.

            true_values.append(true_alpha.cpu())
            predicted_values.append(predicted_alpha.cpu())
            uncertainties.append(predicted_std.cpu())
            nll_values.append(nll.cpu())


    # Combine the results from all batches.

    true_values = torch.cat(true_values).numpy().flatten()
    predicted_values = torch.cat(predicted_values).numpy().flatten()
    uncertainties = torch.cat(uncertainties).numpy().flatten()
    nll_values = torch.cat(nll_values).numpy().flatten()


    # --------------------------------------------------------
    # CALCULATE PERFORMANCE METRICS
    # --------------------------------------------------------

    # Mean absolute error.
    mae = np.mean(
        np.abs(predicted_values - true_values)
    )

    # Mean squared error.
    mse = np.mean(
        (predicted_values - true_values)**2
    )

    # Average negative log-likelihood.
    mean_nll = np.mean(nll_values)


    # --------------------------------------------------------
    # UNCERTAINTY CALIBRATION
    # --------------------------------------------------------

    # Check how often the true alpha lies inside
    # the model's predicted mean +/- one standard deviation.
    #
    # For an approximately Gaussian posterior,
    # we might expect roughly 68% coverage.
    #
    # The Beta posterior is not always Gaussian,
    # so this is only an approximate diagnostic.

    within_one_sigma = (
        np.abs(predicted_values - true_values)
        <= uncertainties
    )

    coverage = np.mean(within_one_sigma)


    print(f"\nResults for N = {N}")
    print(f"Mean Absolute Error: {mae:.6f}")
    print(f"Mean Squared Error: {mse:.6f}")
    print(f"Negative Log-Likelihood: {mean_nll:.6f}")
    print(f"Mean predicted uncertainty: {np.mean(uncertainties):.6f}")
    print(f"Coverage within 1 sigma: {coverage:.4f}")


    return (
        true_values,
        predicted_values,
        uncertainties
    )


# ------------------------------------------------------------
# STEP 4: EVALUATE BOTH DATASET SIZES
# ------------------------------------------------------------

results = {}

for N in dataset_sizes:

    results[N] = evaluate_model(N)


# ------------------------------------------------------------
# STEP 5: PLOT PREDICTED VS TRUE SIGNAL FRACTION
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, N in zip(axes, dataset_sizes):

    true_alpha, predicted_alpha, uncertainty = results[N]

    # Plot each dataset as one point.
    ax.scatter(
        true_alpha,
        predicted_alpha,
        alpha=0.2,
        s=8
    )

    # Perfect prediction would lie on this line.
    ax.plot(
        [0, 1],
        [0, 1],
        "r--",
        label="Perfect prediction"
    )

    ax.set_xlabel("True signal fraction")
    ax.set_ylabel("Predicted signal fraction")
    ax.set_title(f"N = {N}")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.grid(True, alpha=0.3)
    ax.legend()

plt.suptitle("PAIRS: Predicted vs True Signal Fraction")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 6: PLOT PREDICTION ERRORS
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

for N in dataset_sizes:

    true_alpha, predicted_alpha, uncertainty = results[N]

    errors = predicted_alpha - true_alpha

    plt.hist(
        errors,
        bins=50,
        alpha=0.5,
        density=True,
        label=f"N = {N}"
    )

plt.xlabel("Predicted alpha - True alpha")
plt.ylabel("Probability density")
plt.title("PAIRS: Signal Fraction Prediction Errors")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 7: PLOT PREDICTED UNCERTAINTIES
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

for N in dataset_sizes:

    true_alpha, predicted_alpha, uncertainty = results[N]

    plt.hist(
        uncertainty,
        bins=50,
        alpha=0.5,
        density=True,
        label=f"N = {N}"
    )

plt.xlabel("Predicted posterior standard deviation")
plt.ylabel("Probability density")
plt.title("PAIRS: Predicted Uncertainty")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
