
"""Visualise two slices through the trained 25D PAIRS classifier.

Run:
    python pairs_visualise.py

Outputs:
    pairs_25d_visualisation.png
    pairs_25d_slice_comparison.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pairs_classifier import PAIRSClassifier


# ============================================================
# SECTION 1: SETTINGS
# ============================================================

# Signal Gaussian parameters.
MU_SIGNAL = 0.125
SIGMA_SIGNAL = 1.0

# Background Gaussian is N(0, 1) in every dimension.
N_DIMENSIONS = 25

# Original slice: vary x_1, hold other coordinates fixed.
FIXED_OTHER_COORDINATES = 0.0
X_MIN = -3.0
X_MAX = 3.0

# New slice: all 25 coordinates vary together.
DIAGONAL_MIN = -1.0
DIAGONAL_MAX = 1.0

N_POINTS = 600

CHECKPOINT = Path("pairs_classifier_finetuned.pth")

OUTPUT = "pairs_25d_visualisation.png"
COMPARISON_OUTPUT = "pairs_25d_slice_comparison.png"


# ============================================================
# SECTION 2: ANALYTICAL GAUSSIAN DISTRIBUTIONS
# ============================================================

def gaussian_pdf(x, mean, std):
    """Calculate a one-dimensional Gaussian probability density."""

    return (
        np.exp(-0.5 * ((x - mean) / std) ** 2)
        / (std * np.sqrt(2 * np.pi))
    )


def analytical_llr(x, mu_signal, sigma_signal):
    """
    Calculate the exact analytical log-likelihood ratio.

    Background:
        x_i ~ N(0, 1)

    Signal:
        x_i ~ N(mu_signal, sigma_signal^2)

    x shape: (number_of_points, 25)

    Output:
        One analytical LLR for each 25D event.
    """

    per_coordinate = (
        -np.log(sigma_signal)
        - (x - mu_signal) ** 2 / (2.0 * sigma_signal ** 2)
        + x ** 2 / 2.0
    )

    # Independent Gaussian dimensions:
    # log of a product becomes a sum.
    return per_coordinate.sum(axis=1)


# ============================================================
# SECTION 3: LOAD THE TRAINED PAIRS CLASSIFIER
# ============================================================

def load_classifier(path):
    """Load the trained neural network."""

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path}. Run from your PAIRS project folder."
        )

    model = PAIRSClassifier()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    # Support common checkpoint formats.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)

    # Evaluation mode: no training.
    model.eval()

    return model


# ============================================================
# SECTION 4: NEURAL NETWORK LLR PREDICTION
# ============================================================

def predict_llr(model, events):
    """
    Pass 25D events through the trained classifier.

    Input:
        events shape = (number_of_points, 25)

    Output:
        Neural log-likelihood ratio for every event.

    The classifier produces raw logits.

    With equal signal/background training priors,
    these logits approximate log[p_signal(x)/p_background(x)].
    """

    # The classifier is parameterised by signal mean and std.
    theta = np.tile(
        np.array(
            [MU_SIGNAL, SIGMA_SIGNAL],
            dtype=np.float32
        ),
        (len(events), 1)
    )

    # No gradients required during testing.
    with torch.no_grad():

        logits = model(
            torch.from_numpy(events),
            torch.from_numpy(theta)
        )

    return logits.detach().cpu().numpy().reshape(-1)


# ============================================================
# SECTION 5: ERROR METRICS
# ============================================================

def print_errors(name, analytical, neural):
    """Compare the analytical and neural LLR values."""

    mse = np.mean((analytical - neural) ** 2)
    mae = np.mean(np.abs(analytical - neural))

    print(f"\n{name}")
    print(f"Mean Squared Error: {mse:.6f}")
    print(f"Mean Absolute Error: {mae:.6f}")


# ============================================================
# SECTION 6: ORIGINAL SLICE - ONLY x_1 VARIES
# ============================================================

def main():

    model = load_classifier(CHECKPOINT)

    print("Fine-tuned PAIRS classifier loaded.")

    # x_1 varies between -3 and 3.
    x1 = np.linspace(X_MIN, X_MAX, N_POINTS)

    # Create 600 events, each containing 25 coordinates.
    # Initially every coordinate is fixed to zero.
    events = np.full(
        (N_POINTS, N_DIMENSIONS),
        FIXED_OTHER_COORDINATES,
        dtype=np.float32
    )

    # Only the first coordinate varies.
    events[:, 0] = x1

    # Exact analytical LLR.
    true_llr = analytical_llr(
        events.astype(np.float64),
        MU_SIGNAL,
        SIGMA_SIGNAL
    )

    # Predicted LLR from our PAIRS classifier.
    learned_llr = predict_llr(model, events)

    # The one-dimensional marginal Gaussian densities.
    background_pdf = gaussian_pdf(x1, 0.0, 1.0)

    signal_pdf = gaussian_pdf(
        x1,
        MU_SIGNAL,
        SIGMA_SIGNAL
    )

    # Create the original two-panel figure.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # LEFT: Gaussian densities.
    axes[0].plot(
        x1,
        background_pdf,
        color="blue",
        linewidth=2.5,
        label="Background"
    )

    axes[0].plot(
        x1,
        signal_pdf,
        color="orange",
        linewidth=2.5,
        label="Signal"
    )

    axes[0].set_title("25D model: 1D Gaussian marginals")
    axes[0].set_xlabel("$x_1$")
    axes[0].set_ylabel("Probability density")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # RIGHT: Analytical versus neural LLR.
    axes[1].plot(
        x1,
        true_llr,
        "k--",
        linewidth=2.5,
        label="Analytical LLR"
    )

    axes[1].plot(
        x1,
        learned_llr,
        color="crimson",
        linewidth=2.2,
        label="PAIRS classifier LLR"
    )

    axes[1].set_title(
        "25D LLR slice: other 24 coordinates fixed"
    )
    axes[1].set_xlabel("$x_1$")
    axes[1].set_ylabel("Log-likelihood ratio")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(
        "PAIRS: Gaussian signal vs background",
        fontsize=15
    )

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=250)

    print(f"\nSaved: {OUTPUT}")

    print_errors(
        "Original slice: only x_1 varies",
        true_llr,
        learned_llr
    )

    # ========================================================
    # SECTION 7: NEW SLICE - ALL 25 COORDINATES VARY
    # ========================================================

    # t varies between -1 and 1.
    t = np.linspace(
        DIAGONAL_MIN,
        DIAGONAL_MAX,
        N_POINTS
    )

    # Every 25D event is:
    # x = (t, t, t, ..., t)
    #
    # Example:
    # t = 0.5
    # x = (0.5, 0.5, ..., 0.5)

    diagonal_events = np.repeat(
        t[:, None],
        N_DIMENSIONS,
        axis=1
    ).astype(np.float32)

    # Calculate the exact analytical LLR.
    diagonal_true = analytical_llr(
        diagonal_events.astype(np.float64),
        MU_SIGNAL,
        SIGMA_SIGNAL
    )

    # Calculate the neural LLR.
    diagonal_neural = predict_llr(
        model,
        diagonal_events
    )

    # ========================================================
    # SECTION 8: COMPARE BOTH SLICES
    # ========================================================

    fig2, panels = plt.subplots(
        1, 2,
        figsize=(14, 5.5)
    )

    # LEFT: only one coordinate changes.
    panels[0].plot(
        x1,
        true_llr,
        "k--",
        linewidth=2.5,
        label="Analytical LLR"
    )

    panels[0].plot(
        x1,
        learned_llr,
        color="crimson",
        linewidth=2.2,
        label="PAIRS classifier LLR"
    )

    panels[0].set_title(
        "Only x1 varies (24 coordinates fixed)"
    )
    panels[0].set_xlabel("$x_1$")

    # RIGHT: all 25 coordinates change together.
    panels[1].plot(
        t,
        diagonal_true,
        "k--",
        linewidth=2.5,
        label="Analytical LLR"
    )

    panels[1].plot(
        t,
        diagonal_neural,
        color="crimson",
        linewidth=2.2,
        label="PAIRS classifier LLR"
    )

    panels[1].set_title(
        "All 25 coordinates vary: x = (t, ..., t)"
    )
    panels[1].set_xlabel("$t$")

    # Apply consistent formatting.
    for panel in panels:
        panel.set_ylabel("Log-likelihood ratio")
        panel.grid(alpha=0.25)
        panel.legend()

    fig2.suptitle(
        "PAIRS: Comparing two directions through 25D space",
        fontsize=15
    )

    fig2.tight_layout()

    fig2.savefig(
        COMPARISON_OUTPUT,
        dpi=250
    )

    print(f"\nSaved: {COMPARISON_OUTPUT}")

    print_errors(
        "Diagonal slice: all 25 coordinates vary",
        diagonal_true,
        diagonal_neural
    )

    plt.show()


if __name__ == "__main__":
    main()
