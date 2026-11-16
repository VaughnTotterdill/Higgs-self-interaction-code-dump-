import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from model import ParameterizedLRClassifier

def analytical_log_likelihood_ratio(x, mu_s, sigma_s):
    """
    Calculate the analytical log likelihood ratio
    for independent 25D Gaussian signal and background.
    """

    log_lr_per_dimension = (
        -np.log(sigma_s)
        - (x - mu_s)**2 / (2 * sigma_s**2)
        + x**2 / 2
    )

    return np.sum(log_lr_per_dimension, axis=1)



def test_model():

    # ==========================================
    # 1. LOAD TRAINED MODEL
    # ==========================================

    checkpoint_path = "checkpoints/best_model.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = ParameterizedLRClassifier(input_dim=27)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    print(f"Loaded weights from {checkpoint_path}")

    # ==========================================
    # 2. GENERATE RANDOM 25D TEST EVENTS
    # ==========================================

    np.random.seed(123)

    n_test = 10000
    n_dimensions = 25

    test_mu_s = 0.125
    test_sigma_s = 1.0

    # Generate background events
    x_bkg = np.random.normal(
        loc=0.0,
        scale=1.0,
        size=(n_test, n_dimensions)
    )

    # Generate signal events
    x_sig = np.random.normal(
        loc=test_mu_s,
        scale=test_sigma_s,
        size=(n_test, n_dimensions)
    )

    # Combine events
    x_test = np.vstack([x_bkg, x_sig])

    # Add signal parameters to every event
    theta = np.tile(
        [test_mu_s, test_sigma_s],
        (2 * n_test, 1)
    )

    x_full = np.hstack([x_test, theta])

    x_tensor = torch.tensor(x_full, dtype=torch.float32)

    # ==========================================
    # 3. CALCULATE ANALYTICAL LLR
    # ==========================================

    analytical_llr = analytical_log_likelihood_ratio(
        x_test,
        test_mu_s,
        test_sigma_s
    )

    # ==========================================
    # 4. NEURAL NETWORK PREDICTIONS
    # ==========================================

    with torch.no_grad():
        predictions = model(x_tensor).numpy().flatten()

    predictions = np.clip(predictions, 1e-7, 1 - 1e-7)

    learned_llr = np.log(
        predictions / (1 - predictions)
    )

    # ==========================================
    # 5. COMPARE RESULTS
    # ==========================================

    mse = np.mean((learned_llr - analytical_llr)**2)
    mae = np.mean(np.abs(learned_llr - analytical_llr))
    correlation = np.corrcoef(
        learned_llr,
        analytical_llr
    )[0, 1]

    print("\n--- Random 25D Event Comparison ---")
    print(f"Mean Squared Error: {mse:.6f}")
    print(f"Mean Absolute Error: {mae:.6f}")
    print(f"Pearson Correlation: {correlation:.6f}")

    # Compare signal and background separately
    print("\n--- Separate Event Classes ---")

    print(
        "Background mean analytical LLR:",
        np.mean(analytical_llr[:n_test])
    )
    print(
        "Background mean neural network LLR:",
        np.mean(learned_llr[:n_test])
    )

    print(
        "Signal mean analytical LLR:",
        np.mean(analytical_llr[n_test:])
    )
    print(
        "Signal mean neural network LLR:",
        np.mean(learned_llr[n_test:])
    )

    # ==========================================
    # 6. PLOT NEURAL NETWORK VS ANALYTICAL
    # ==========================================

    # Plot a random subset to keep the graph readable
    plot_indices = np.random.choice(
        len(analytical_llr),
        size=3000,
        replace=False
    )

    plt.figure(figsize=(8, 7))

    plt.scatter(
        analytical_llr[plot_indices],
        learned_llr[plot_indices],
        alpha=0.3,
        s=10
    )

    # Ideal prediction: neural network = analytical
    lower = min(
        analytical_llr.min(),
        learned_llr.min()
    )
    upper = max(
        analytical_llr.max(),
        learned_llr.max()
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="Perfect agreement"
    )

    plt.xlabel("Analytical Log Likelihood Ratio")
    plt.ylabel("Neural Network Log Likelihood Ratio")
    plt.title("25D Random Events: Analytical vs Neural Network")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("llr_25d_random_comparison.png", dpi=300)
    plt.show()


        # ==========================================
    # 7. BACKGROUND LLR DISTRIBUTION
    # ==========================================

    analytical_bkg = analytical_llr[:n_test]
    learned_bkg = learned_llr[:n_test]

    plt.figure(figsize=(9, 6))

    plt.hist(
        analytical_bkg,
        bins=60,
        density=True,
        alpha=0.5,
        label="Analytical LLR"
    )

    plt.hist(
        learned_bkg,
        bins=60,
        density=True,
        alpha=0.5,
        label="Neural Network LLR"
    )


        # Theoretical distribution of the background log LLR
    theoretical_mean = -0.5 * n_dimensions * test_mu_s**2
    theoretical_std = np.sqrt(n_dimensions) * abs(test_mu_s)

    t_values = np.linspace(
        min(analytical_bkg.min(), learned_bkg.min()),
        max(analytical_bkg.max(), learned_bkg.max()),
        500
    )

    theoretical_pdf = (
        1.0 / (theoretical_std * np.sqrt(2 * np.pi))
        * np.exp(
            -0.5 * ((t_values - theoretical_mean) / theoretical_std)**2
        )
    )

    plt.plot(
        t_values,
        theoretical_pdf,
        "k--",
        linewidth=2.5,
        label="Theoretical Gaussian"
    )






    plt.xlabel("Log Likelihood Ratio")
    plt.ylabel("Probability Density")
    plt.title("25D Background Events: LLR Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("llr_25d_background_distribution.png", dpi=300)
    plt.show()



    # ==========================================
    # 8. SIGNAL LLR DISTRIBUTION
    # ==========================================

    analytical_sig = analytical_llr[n_test:]
    learned_sig = learned_llr[n_test:]

    plt.figure(figsize=(9, 6))

    # Common bins for both histograms
    bins = np.linspace(
        min(analytical_sig.min(), learned_sig.min()),
        max(analytical_sig.max(), learned_sig.max()),
        61
    )

    plt.hist(
        analytical_sig,
        bins=bins,
        density=True,
        alpha=0.45,
        label="Analytical LLR"
    )

    plt.hist(
        learned_sig,
        bins=bins,
        density=True,
        alpha=0.45,
        label="Neural Network LLR"
    )

    # Theoretical Gaussian distribution
    theoretical_mean_sig = (
        0.5 * n_dimensions * test_mu_s**2
    )

    theoretical_std_sig = (
        np.sqrt(n_dimensions) * abs(test_mu_s)
    )

    t_values = np.linspace(bins[0], bins[-1], 500)

    theoretical_pdf_sig = (
        np.exp(
            -0.5 * (
                (t_values - theoretical_mean_sig)
                / theoretical_std_sig
            )**2
        )
        / (theoretical_std_sig * np.sqrt(2 * np.pi))
    )

    plt.plot(
        t_values,
        theoretical_pdf_sig,
        "k--",
        linewidth=2.5,
        label="Theoretical Gaussian",
        zorder=10
    )

    plt.xlabel("Log Likelihood Ratio")
    plt.ylabel("Probability Density")
    plt.title("25D Signal Events: LLR Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("llr_25d_signal_distribution.png", dpi=300)
    plt.show()






        # ==========================================
    # 8. ONE-DIMENSIONAL SLICE THROUGH 25D
    # ==========================================

    n_points = 500

    # Vary x1 from -3 to 3
    x1_grid = np.linspace(-3, 3, n_points)

    # Fix remaining 24 dimensions to zero
    x_slice = np.zeros((n_points, n_dimensions))
    x_slice[:, 0] = x1_grid

    # Append signal parameters
    theta_slice = np.tile(
        [test_mu_s, test_sigma_s],
        (n_points, 1)
    )

    x_slice_full = np.hstack([x_slice, theta_slice])

    x_slice_tensor = torch.tensor(
        x_slice_full,
        dtype=torch.float32
    )

    # Neural network prediction
    with torch.no_grad():
        p_slice = model(x_slice_tensor).numpy().flatten()

    p_slice = np.clip(p_slice, 1e-7, 1 - 1e-7)

    learned_slice = np.log(
        p_slice / (1 - p_slice)
    )

    # Analytical prediction
    analytical_slice = analytical_log_likelihood_ratio(
        x_slice,
        test_mu_s,
        test_sigma_s
    )

    # Plot
    plt.figure(figsize=(10, 6))

    plt.plot(
        x1_grid,
        analytical_slice,
        "--",
        linewidth=2.5,
        label="Analytical LLR"
    )

    plt.plot(
        x1_grid,
        learned_slice,
        linewidth=2,
        label="Neural Network LLR"
    )

    plt.xlabel("$x_1$")
    plt.ylabel("Log Likelihood Ratio")
    plt.title("25D Likelihood Ratio: One-Dimensional Slice")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("llr_25d_comparison.png", dpi=300)
    plt.show()




    # ==========================================
    # 9. COMPARE SIGNAL AND BACKGROUND LLRs
    # ==========================================

    plt.figure(figsize=(10, 6))

    # Shared histogram bins
    all_llrs = np.concatenate([
        analytical_bkg,
        analytical_sig,
        learned_bkg,
        learned_sig
    ])

    bins = np.linspace(all_llrs.min(), all_llrs.max(), 70)

    # Analytical histograms
    plt.hist(
        analytical_bkg,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="blue",
        label="Background (Analytical)"
    )

    plt.hist(
        analytical_sig,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="red",
        label="Signal (Analytical)"
    )

    # Neural network histograms
    plt.hist(
        learned_bkg,
        bins=bins,
        density=True,
        histtype="step",
        linestyle="--",
        linewidth=2,
        color="blue",
        label="Background (Neural Network)"
    )

    plt.hist(
        learned_sig,
        bins=bins,
        density=True,
        histtype="step",
        linestyle="--",
        linewidth=2,
        color="red",
        label="Signal (Neural Network)"
    )

    plt.xlabel("Log Likelihood Ratio")
    plt.ylabel("Probability Density")
    plt.title("25D Signal vs Background: LLR Distributions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("llr_25d_signal_vs_background.png", dpi=300)
    plt.show()



if __name__ == "__main__":
    test_model()
