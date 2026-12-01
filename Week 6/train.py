import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import ParameterizedLRClassifier
import matplotlib.pyplot as plt

def generate_data(n_samples, n_dimensions=25):

    mu_b, sigma_b = 0.0, 1.0

    # Random signal parameters
    mu_s = np.random.uniform(0.05, 0.20, size=(n_samples, 1))
    sigma_s = np.random.uniform(0.95, 1.05, size=(n_samples, 1))

    theta = np.hstack([mu_s, sigma_s])

    # Generate background and signal events
    x_bkg = np.random.normal(
        loc=mu_b,
        scale=sigma_b,
        size=(n_samples, n_dimensions)
    )

    x_sig = np.random.normal(
        loc=mu_s,
        scale=sigma_s,
        size=(n_samples, n_dimensions)
    )

    X_bkg = np.hstack([x_bkg, theta])
    X_sig = np.hstack([x_sig, theta])

    X = np.vstack([X_bkg, X_sig])

    Y = np.vstack([
        np.zeros((n_samples, 1)),
        np.ones((n_samples, 1))
    ])

    # Shuffle events
    idx = np.random.permutation(len(X))

    return X[idx], Y[idx]


def train_model():
    # Reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    # ==========================================
    # 1. GENERATE 25D PARAMETERIZED TRAINING DATA
    # ==========================================

    n_samples = 200000
    n_dimensions = 25

    # Generate a fixed validation dataset
    X_val, Y_val = generate_data(20000, n_dimensions)

    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    Y_val_tensor = torch.tensor(Y_val, dtype=torch.float32)

    val_dataset = torch.utils.data.TensorDataset(
        X_val_tensor,
        Y_val_tensor
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1024,
        shuffle=False
    )



    # ==========================================
    # 2. INITIALIZE MODEL & OPTIMIZER
    # ==========================================
    model = ParameterizedLRClassifier(input_dim=27) #need to change this when change number dimensions 
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Directory for saving weights
    os.makedirs("checkpoints", exist_ok=True)

    # ==========================================
    # 3. TRAINING LOOP WITH CHECKPOINTING
    # ==========================================
    epochs = 30 #goes through all samples per epoch - reducing epoch means less training however its still exposed to all the data 
    save_every = 3  # Save weights to disk every 3 epochs
    loss_history = []
    val_loss_history = []
    print("Training 25D parameterized neural network...")

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):

        # Generate new independent training events every epoch
        X_train, Y_train = generate_data(n_samples, n_dimensions)

        X_tensor = torch.tensor(X_train, dtype=torch.float32)
        Y_tensor = torch.tensor(Y_train, dtype=torch.float32)

        train_dataset = torch.utils.data.TensorDataset(
            X_tensor,
            Y_tensor
        )

        dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=512,
            shuffle=True
        )

        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)

        # Average training loss
        epoch_loss = epoch_loss / len(train_dataset)
        loss_history.append(epoch_loss)

        # Calculate validation loss
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)

        val_loss = val_loss / len(val_dataset)
        val_loss_history.append(val_loss)

                # Save the model with the lowest validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pth"
            )

            print(
                f"  -> New best model saved "
                f"(validation loss: {val_loss:.6f})"
            )

        # Print training progress every epoch
        print(
            f"Epoch [{epoch}/{epochs}], "
            f"Training Loss: {epoch_loss:.6f}, "
            f"Validation Loss: {val_loss:.6f}"
        )

        # Plot training and validation losses
        plt.figure(figsize=(8, 5))

        plt.plot(loss_history, label="Training Loss")
        plt.plot(val_loss_history, label="Validation Loss")

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("25D Neural Network Training Progress")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("training_loss.png", dpi=200)
        plt.close()

        # Save model weights to disk
        if epoch % save_every == 0 or epoch == epochs:
            ckpt_path = os.path.join("checkpoints", f"model_epoch_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved checkpoint: {ckpt_path}")

    print("Training complete and weights saved successfully!\n")

if __name__ == "__main__":
    train_model()