
import torch
import numpy as np
import matplotlib.pyplot as plt

from pairs_classifier import PAIRSClassifier


# ============================================================
# TEST THE PAIRS LIKELIHOOD-RATIO CLASSIFIER
# ============================================================
#
# Compare the neural network's predicted log-likelihood
# ratio against the analytical calculation.
#
# We will calculate:
#
# 1. Mean squared error (MSE)
# 2. Mean absolute error (MAE)
# 3. Pearson correlation
# 4. Scatter plot: analytical vs neural LLR
# 5. Histograms of signal and background LLRs
#
# ============================================================


# ------------------------------------------------------------
# STEP 1: SET PARAMETERS
# ------------------------------------------------------------

torch.manual_seed(123)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

n_dimensions = 25
n_samples = 20000


# ------------------------------------------------------------
# STEP 2: LOAD THE TRAINED CLASSIFIER
# ------------------------------------------------------------

model = PAIRSClassifier(
    embedding_dim=32
).to(device)

model.load_state_dict(
    torch.load(
        "pairs_classifier_finetuned.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Trained PAIRS classifier loaded.")


# ------------------------------------------------------------
# STEP 3: GENERATE NEW SIGNAL PARAMETERS
# ------------------------------------------------------------

mu_s = 0.05 + 0.15 * torch.rand(n_samples, 1)

sigma_s = 0.95 + 0.10 * torch.rand(n_samples, 1)

theta = torch.cat([mu_s, sigma_s], dim=1)


# ------------------------------------------------------------
# STEP 4: GENERATE NEW BACKGROUND AND SIGNAL EVENTS
# ------------------------------------------------------------

X_background = torch.randn(
    n_samples,
    n_dimensions
)

X_signal = (
    mu_s
    + sigma_s * torch.randn(
        n_samples,
        n_dimensions
    )
)

# Combine the events and repeat the corresponding theta.

X = torch.cat(
    [X_background, X_signal],
    dim=0
)

theta_all = torch.cat(
    [theta, theta],
    dim=0
)


# ------------------------------------------------------------
# STEP 5: CALCULATE THE ANALYTICAL LLR
# ------------------------------------------------------------

def analytical_llr(x, theta):

    # Extract the signal mean and standard deviation.

    mu = theta[:, 0:1]
    sigma = theta[:, 1:2]

    # Log likelihood ratio for 25 independent Gaussians.
    #
    # Background: N(0, 1)
    # Signal:     N(mu, sigma^2)

    llr = (
        -n_dimensions * torch.log(sigma)
        - 0.5 * torch.sum(
            ((x - mu) / sigma)**2 - x**2,
            dim=1,
            keepdim=True
        )
    )

    return llr


# Calculate the exact analytical values.

true_llr = analytical_llr(X, theta_all)


# ------------------------------------------------------------
# STEP 6: CALCULATE THE NEURAL NETWORK LLR
# ------------------------------------------------------------

# The network outputs logits.
#
# Because we trained with balanced signal/background
# classes, these approximate the log-likelihood ratio.

with torch.no_grad():

    predicted_llr = model(
        X.to(device),
        theta_all.to(device)
    ).cpu()


# ------------------------------------------------------------
# STEP 7: CALCULATE PERFORMANCE METRICS
# ------------------------------------------------------------

true_values = true_llr.numpy().flatten()
predicted_values = predicted_llr.numpy().flatten()

mse = np.mean(
    (predicted_values - true_values)**2
)

mae = np.mean(
    np.abs(predicted_values - true_values)
)

pearson = np.corrcoef(
    true_values,
    predicted_values
)[0, 1]

print("\n--- PAIRS LLR Comparison ---")

print(f"Mean Squared Error: {mse:.6f}")
print(f"Mean Absolute Error: {mae:.6f}")
print(f"Pearson Correlation: {pearson:.6f}")


# ------------------------------------------------------------
# STEP 8: PLOT ANALYTICAL VS NEURAL LLR
# ------------------------------------------------------------

plt.figure(figsize=(7, 6))

plt.scatter(
    true_values,
    predicted_values,
    alpha=0.15,
    s=5
)

# Perfect agreement corresponds to y = x.

limits = [
    min(true_values.min(), predicted_values.min()),
    max(true_values.max(), predicted_values.max())
]

plt.plot(
    limits,
    limits,
    "r--",
    label="Perfect agreement"
)

plt.xlabel("Analytical log-likelihood ratio")
plt.ylabel("PAIRS neural log-likelihood ratio")
plt.title("PAIRS: Analytical vs Neural LLR")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 9: COMPARE SIGNAL AND BACKGROUND DISTRIBUTIONS
# ------------------------------------------------------------

# First half of the events are background.
# Second half are signal.

true_background = true_values[:n_samples]
true_signal = true_values[n_samples:]

pred_background = predicted_values[:n_samples]
pred_signal = predicted_values[n_samples:]


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Background LLR distributions.

axes[0].hist(
    true_background,
    bins=60,
    density=True,
    alpha=0.5,
    label="Analytical"
)

axes[0].hist(
    pred_background,
    bins=60,
    density=True,
    alpha=0.5,
    label="PAIRS neural"
)

axes[0].set_title("Background events")
axes[0].set_xlabel("Log-likelihood ratio")
axes[0].set_ylabel("Probability density")
axes[0].legend()


# Signal LLR distributions.

axes[1].hist(
    true_signal,
    bins=60,
    density=True,
    alpha=0.5,
    label="Analytical"
)

axes[1].hist(
    pred_signal,
    bins=60,
    density=True,
    alpha=0.5,
    label="PAIRS neural"
)

axes[1].set_title("Signal events")
axes[1].set_xlabel("Log-likelihood ratio")
axes[1].set_ylabel("Probability density")
axes[1].legend()

plt.suptitle("PAIRS: LLR Distributions")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# STEP 10: PRINT CLASS MEANS
# ------------------------------------------------------------

print("\n--- Separate Event Classes ---")

print(
    "Background mean analytical LLR:",
    np.mean(true_background)
)

print(
    "Background mean PAIRS LLR:",
    np.mean(pred_background)
)

print(
    "Signal mean analytical LLR:",
    np.mean(true_signal)
)

print(
    "Signal mean PAIRS LLR:",
    np.mean(pred_signal)
)
