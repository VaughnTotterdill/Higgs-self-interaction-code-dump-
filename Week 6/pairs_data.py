import torch

n_dimensions = 25

def generate_batch(batch_size, N, device):

    # Each dataset has its own signal fraction alpha.
    #
    # We sample alpha uniformly between 0 and 1.
    #
    # Shape: (batch_size, 1)
    #
    # Clamp away from exactly 0 and 1 because the
    # Beta log probability is evaluated on (0, 1).

    fixed_signal_fraction = None  # Change to None for random alpha

    if fixed_signal_fraction is not None:
        alpha = torch.full((batch_size, 1), fixed_signal_fraction, device=device)
        alpha = alpha.clamp(1e-5, 1.0 - 1e-5)
    else:
        # Sample alpha uniformly between min and max
        min_alpha = 0.0
        max_alpha = 1.0
        
        alpha = min_alpha + (max_alpha - min_alpha) * torch.rand(batch_size, 1, device=device)
        alpha = alpha.clamp(min_alpha + 1e-5, max_alpha - 1e-5)



    # Generate signal parameters for each dataset.
    #
    # These are the same ranges as in our original project.
    #
    # mu_s ranges from 0.05 to 0.20.
    # sigma_s ranges from 0.95 to 1.05.

    mu_s = 0.05 + 0.15 * torch.rand(
        batch_size, 1, device=device
    )

    sigma_s = 0.95 + 0.10 * torch.rand(
        batch_size, 1, device=device
    )

    # Combine the signal parameters.
    #
    # theta.shape = (batch_size, 2)

    theta = torch.cat([mu_s, sigma_s], dim=1)


    # Generate background events.
    #
    # Every measurement follows N(0, 1).
    #
    # Shape: (batch_size, N, 25)

    x_background = torch.randn(
        batch_size, N, n_dimensions, device=device
    )


    # Generate signal events.
    #
    # Every measurement follows N(mu_s, sigma_s^2).
    #
    # Broadcasting allows each dataset to have its
    # own signal mean and standard deviation.

    x_signal = (
        mu_s.unsqueeze(-1)
        + sigma_s.unsqueeze(-1)
        * torch.randn(
            batch_size, N, n_dimensions, device=device
        )
    )


    # Decide whether each event is signal or background.
    #
    # Each event independently has probability alpha
    # of being signal.
    #
    # Shape: (batch_size, N, 1)
    #
    # The final dimension lets us select all 25
    # measurements of an event together.

    is_signal = (
        torch.rand(batch_size, N, 1, device=device)
        < alpha.unsqueeze(1)
    )


    # Construct the mixture dataset.
    #
    # Where is_signal is True, use the signal event.
    # Otherwise, use the background event.

    X = torch.where(
        is_signal,
        x_signal,
        x_background
    )

    # X.shape     = (batch_size, N, 25)
    # theta.shape = (batch_size, 2)
    # alpha.shape = (batch_size, 1)

    return X, theta, alpha

