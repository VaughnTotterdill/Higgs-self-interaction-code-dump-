import argparse
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt


# ==========================================
# 1. DEFINE PARAMETERIZED NEURAL NETWORK
# ==========================================

class ParameterizedLRClassifier(nn.Module):

    def __init__(self, number_dimensions=25):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(number_dimensions + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.net(x).squeeze(-1)


# ==========================================
# 2. ANALYTICAL LLR
# ==========================================

def analytical_llr(x, mu_s, sigma_s):

    # Background parameters
    mu_b = 0.0
    sigma_b = 1.0

    # Calculate LLR for each dimension
    llr_individual = (
        np.log(sigma_b / sigma_s)

        + (x - mu_b)**2 / (2 * sigma_b**2)

        - (x - mu_s)**2 / (2 * sigma_s**2)
    )

    # Sum over all Gaussian dimensions
    return llr_individual.sum(axis=-1)


# ==========================================
# 3. GENERATE TRAINING DATA
# ==========================================

def generate_data(
    number_dimensions,
    n_samples,
    mu_range,
    sigma_range,
    rng
):

    mu_b = 0.0
    sigma_b = 1.0

    # Random signal parameters

    mu_s_train = rng.uniform(
        *mu_range,
        size=(n_samples, 1)
    )

    sigma_s_train = rng.uniform(
        *sigma_range,
        size=(n_samples, 1)
    )

    theta_train = np.hstack(
        [mu_s_train, sigma_s_train]
    )

    # Generate background events

    x_bkg = rng.normal(
        loc=mu_b,
        scale=sigma_b,
        size=(n_samples, number_dimensions)
    )

    # Generate signal events

    x_sig = rng.normal(
        loc=mu_s_train,
        scale=sigma_s_train,
        size=(n_samples, number_dimensions)
    )

    # Attach Gaussian parameters to both classes

    X_bkg_full = np.hstack(
        [x_bkg, theta_train]
    )

    X_sig_full = np.hstack(
        [x_sig, theta_train]
    )

    # Assign labels

    Y_bkg = np.zeros(n_samples)
    Y_sig = np.ones(n_samples)

    # Combine signal and background

    X = np.vstack(
        [X_bkg_full, X_sig_full]
    )

    Y = np.concatenate(
        [Y_bkg, Y_sig]
    )

    # Convert to tensors

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    Y_tensor = torch.tensor(
        Y,
        dtype=torch.float32
    )

    return X_tensor, Y_tensor


# ==========================================
# 4. TRAIN CLASSIFIER
# ==========================================

def train_classifier(
    number_dimensions=25,
    n_samples=200000,
    epochs=12,
    learning_rate=0.001,
    mu_range=(0.05, 0.20),
    sigma_range=(0.95, 1.05),
    seed=42
):

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Generate training data

    X_train, Y_train = generate_data(
        number_dimensions,
        n_samples,
        mu_range,
        sigma_range,
        rng
    )

    # Generate independent validation data

    X_val, Y_val = generate_data(
        number_dimensions,
        20000,
        mu_range,
        sigma_range,
        rng
    )

    train_dataset = torch.utils.data.TensorDataset(
        X_train,
        Y_train
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    # Initialise neural network

    model = ParameterizedLRClassifier(
        number_dimensions
    )

    # Loss function

    criterion = nn.BCEWithLogitsLoss()

    # Optimiser

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    training_loss_history = []
    validation_loss_history = []

    print("\nTraining parameterized classifier")
    print(f"Dimensions: {number_dimensions}")
    print(f"Training events: {len(train_dataset)}")

    # ==========================================
    # Training loop
    # ==========================================

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for batch_x, batch_y in train_loader:

            optimizer.zero_grad()

            outputs = model(batch_x)

            loss = criterion(
                outputs,
                batch_y
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(batch_y)

        training_loss = total_loss / len(train_dataset)

        training_loss_history.append(training_loss)

        # Validation

        model.eval()

        with torch.no_grad():

            validation_outputs = model(X_val)

            validation_loss = criterion(
                validation_outputs,
                Y_val
            ).item()

        validation_loss_history.append(
            validation_loss
        )

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Training loss: {training_loss:.6f}, "
            f"Validation loss: {validation_loss:.6f}"
        )

    model.eval()

    # Store validation history without changing
    # the return format used by classifier_vs_pairs.py

    model.validation_loss_history = validation_loss_history

    return model, training_loss_history


# ==========================================
# 5. PREDICT LLR
# ==========================================

@torch.no_grad()
def predict_llr(model, x, mu_s, sigma_s):

    x = np.asarray(x)

    # Attach signal parameters to each event

    theta = np.tile(
        [mu_s, sigma_s],
        (len(x), 1)
    )

    x_full = np.hstack(
        [x, theta]
    )

    x_tensor = torch.tensor(
        x_full,
        dtype=torch.float32
    )

    model.eval()

    # Network directly outputs LLR

    learned_llr = model(x_tensor)

    return learned_llr.cpu().numpy()


# ==========================================
# 6. MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dimensions",
        type=int,
        default=25
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=200000
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=12
    )

    args = parser.parse_args()

    number_dimensions = args.dimensions

    # ==========================================
    # Training settings
    # ==========================================

    model, loss_history = train_classifier(
        number_dimensions=number_dimensions,
        n_samples=args.samples,
        epochs=args.epochs,
        learning_rate=0.001,
        mu_range=(0.05, 0.20),
        sigma_range=(0.95, 1.05)
    )

    # Save trained weights

    torch.save(
        model.state_dict(),
        f"classifier_{number_dimensions}d.pth"
    )

    # ==========================================
    # 7. TEST GAUSSIAN PARAMETERS
    # ==========================================

    test_mu_s = 0.15
    test_sigma_s = 1.0

    mu_b = 0.0
    sigma_b = 1.0

    print("\nTesting classifier")
    print(f"Signal mean: {test_mu_s}")
    print(f"Signal std: {test_sigma_s}")

    # ==========================================
    # 8. LLR SLICE
    # ==========================================

    # Vary the first coordinate and fix
    # all remaining coordinates at zero

    x_grid = np.linspace(-4, 4, 500)

    x_slice = np.zeros(
        (len(x_grid), number_dimensions)
    )

    x_slice[:, 0] = x_grid

    analytical_slice = analytical_llr(
        x_slice,
        test_mu_s,
        test_sigma_s
    )

    neural_slice = predict_llr(
        model,
        x_slice,
        test_mu_s,
        test_sigma_s
    )

    # ==========================================
    # 9. GENERATE INDEPENDENT TEST EVENTS
    # ==========================================

    rng = np.random.default_rng(123)

    number_test_events = 20000

    x_test_bkg = rng.normal(
        loc=mu_b,
        scale=sigma_b,
        size=(number_test_events, number_dimensions)
    )

    x_test_sig = rng.normal(
        loc=test_mu_s,
        scale=test_sigma_s,
        size=(number_test_events, number_dimensions)
    )

    X_test = np.vstack(
        [x_test_bkg, x_test_sig]
    )

    Y_test = np.concatenate(
        [
            np.zeros(number_test_events),
            np.ones(number_test_events)
        ]
    )

    # ==========================================
    # 10. ANALYTICAL AND NEURAL TEST LLR
    # ==========================================

    LLR_analytical = analytical_llr(
        X_test,
        test_mu_s,
        test_sigma_s
    )

    LLR_neural = predict_llr(
        model,
        X_test,
        test_mu_s,
        test_sigma_s
    )

    signal_mask = Y_test == 1

    background_mask = Y_test == 0

    # ==========================================
    # 11. NUMERICAL COMPARISON
    # ==========================================

    MSE = np.mean(
        (LLR_neural - LLR_analytical)**2
    )

    MAE = np.mean(
        np.abs(LLR_neural - LLR_analytical)
    )

    pearson_correlation = np.corrcoef(
        LLR_analytical,
        LLR_neural
    )[0, 1]

    slice_MSE = np.mean(
        (neural_slice - analytical_slice)**2
    )

    slice_MAE = np.mean(
        np.abs(neural_slice - analytical_slice)
    )

    # Calculate analytical and neural BCE

    criterion = nn.BCEWithLogitsLoss()

    Y_test_tensor = torch.tensor(
        Y_test,
        dtype=torch.float32
    )

    analytical_BCE = criterion(
        torch.tensor(
            LLR_analytical,
            dtype=torch.float32
        ),
        Y_test_tensor
    ).item()

    neural_BCE = criterion(
        torch.tensor(
            LLR_neural,
            dtype=torch.float32
        ),
        Y_test_tensor
    ).item()

    print("\n--- Random Event Comparison ---")

    print(f"Mean Squared Error: {MSE:.6f}")
    print(f"Mean Absolute Error: {MAE:.6f}")
    print(f"Pearson Correlation: {pearson_correlation:.6f}")

    print("\n--- LLR Slice Comparison ---")

    print(f"Slice MSE: {slice_MSE:.6f}")
    print(f"Slice MAE: {slice_MAE:.6f}")

    print("\n--- Signal Events ---")

    print(
        "Analytical mean LLR:",
        LLR_analytical[signal_mask].mean()
    )

    print(
        "Neural mean LLR:",
        LLR_neural[signal_mask].mean()
    )

    print("\n--- Background Events ---")

    print(
        "Analytical mean LLR:",
        LLR_analytical[background_mask].mean()
    )

    print(
        "Neural mean LLR:",
        LLR_neural[background_mask].mean()
    )

    print("\n--- BCE Comparison ---")

    print(f"Analytical BCE: {analytical_BCE:.6f}")
    print(f"Neural BCE: {neural_BCE:.6f}")
    print(f"ln(2): {np.log(2):.6f}")

    # ==========================================
    # 12. PLOT GAUSSIAN DISTRIBUTIONS
    # ==========================================

    pdf_bkg = (
        1 / (sigma_b * np.sqrt(2 * np.pi))
        * np.exp(
            -0.5 * ((x_grid - mu_b) / sigma_b)**2
        )
    )

    pdf_sig = (
        1 / (test_sigma_s * np.sqrt(2 * np.pi))
        * np.exp(
            -0.5 * (
                (x_grid - test_mu_s) / test_sigma_s
            )**2
        )
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(19, 10)
    )

    # ==========================================
    # Plot 1: Gaussian distributions
    # ==========================================

    axes[0, 0].plot(
        x_grid,
        pdf_bkg,
        color="blue",
        label="Background"
    )

    axes[0, 0].plot(
        x_grid,
        pdf_sig,
        color="orange",
        label="Signal"
    )

    axes[0, 0].set_title(
        "First-coordinate marginal PDFs"
    )

    axes[0, 0].set_xlabel("x1")
    axes[0, 0].set_ylabel("Probability density")

    # ==========================================
    # Plot 2: LLR slice
    # ==========================================

    axes[0, 1].plot(
        x_grid,
        analytical_slice,
        color="black",
        linestyle="--",
        linewidth=2,
        label="Analytical LLR"
    )

    axes[0, 1].plot(
        x_grid,
        neural_slice,
        color="crimson",
        linewidth=2,
        label="Classifier LLR"
    )

    axes[0, 1].set_title(
        f"{number_dimensions}D LLR slice"
    )

    axes[0, 1].set_xlabel("x1 (other coordinates = 0)")
    axes[0, 1].set_ylabel("LLR")

    # ==========================================
    # Plot 3: Analytical vs neural LLR
    # ==========================================

    minimum_LLR = min(
        LLR_analytical.min(),
        LLR_neural.min()
    )

    maximum_LLR = max(
        LLR_analytical.max(),
        LLR_neural.max()
    )

    axes[0, 2].scatter(
        LLR_analytical,
        LLR_neural,
        alpha=0.15,
        s=5,
        label="Test events"
    )

    axes[0, 2].plot(
        [minimum_LLR, maximum_LLR],
        [minimum_LLR, maximum_LLR],
        color="black",
        linestyle="--",
        label="Perfect agreement"
    )

    axes[0, 2].set_title(
        "Analytical vs Neural LLR"
    )

    axes[0, 2].set_xlabel("Analytical LLR")
    axes[0, 2].set_ylabel("Classifier LLR")

    axes[0, 2].set_aspect(
        "equal",
        adjustable="box"
    )

    # ==========================================
    # Plot 4: Training and validation loss
    # ==========================================

    epoch_numbers = range(
        1,
        len(loss_history) + 1
    )

    axes[1, 0].plot(
        epoch_numbers,
        loss_history,
        label="Training BCE"
    )

    axes[1, 0].plot(
        epoch_numbers,
        model.validation_loss_history,
        label="Validation BCE"
    )

    axes[1, 0].axhline(
        np.log(2),
        color="black",
        linestyle="--",
        label="ln(2)"
    )

    axes[1, 0].set_title("Classifier Training Loss")

    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("BCE Loss")

    # ==========================================
    # Plot 5: LLR distributions
    # ==========================================

    bins = np.linspace(
        minimum_LLR,
        maximum_LLR,
        80
    )

    axes[1, 1].hist(
        LLR_analytical[signal_mask],
        bins=bins,
        density=True,
        histtype="step",
        color="green",
        linewidth=2,
        label="Analytical signal"
    )

    axes[1, 1].hist(
        LLR_neural[signal_mask],
        bins=bins,
        density=True,
        histtype="step",
        color="green",
        linestyle="--",
        linewidth=2,
        label="Neural signal"
    )

    axes[1, 1].hist(
        LLR_analytical[background_mask],
        bins=bins,
        density=True,
        histtype="step",
        color="blue",
        linewidth=2,
        label="Analytical background"
    )

    axes[1, 1].hist(
        LLR_neural[background_mask],
        bins=bins,
        density=True,
        histtype="step",
        color="blue",
        linestyle="--",
        linewidth=2,
        label="Neural background"
    )

    axes[1, 1].set_title(
        "Signal and Background LLR Distributions"
    )

    axes[1, 1].set_xlabel("LLR")
    axes[1, 1].set_ylabel("Probability density")

    # ==========================================
    # Plot 6: LLR residuals
    # ==========================================

    residuals = LLR_neural - LLR_analytical

    axes[1, 2].scatter(
        LLR_analytical,
        residuals,
        s=5,
        alpha=0.15,
        label="LLR residual"
    )

    axes[1, 2].axhline(
        0,
        color="black",
        linestyle="--",
        label="Perfect agreement"
    )

    axes[1, 2].set_title("LLR Estimation Error")

    axes[1, 2].set_xlabel("Analytical LLR")
    axes[1, 2].set_ylabel("Neural LLR - Analytical LLR")

    # ==========================================
    # Final plotting settings
    # ==========================================

    for ax in axes.flat:

        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"{number_dimensions}D Parameterized Classifier",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        f"classifier_{number_dimensions}d_results.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":

    main()