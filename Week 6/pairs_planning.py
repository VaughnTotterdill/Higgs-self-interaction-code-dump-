
import torch
import torch.nn as nn


# ============================================================
# Encoder 
# ============================================================
#
'''
Individual events contain 25 numbers 
Encoder takes one event and transforms into new vector of "embedded dimension" numbers 
These numbers are what the neural network learns to calculate 
For gaussian it has mean and variance so in theory only need two embedding dimensions 
every event goes through same encoder 


'''
# ============================================================

class PAIRSEncoder(nn.Module):

    def __init__(self, embedding_dim=32):

        # Initialise PyTorch's neural network machinery.
        super().__init__()

        # Define the layers of our encoder.
        #
        # nn.Linear(a, b):
        #   Takes a input numbers and produces b output numbers.
        #
        # Each output is a weighted sum of the inputs plus a bias.
        #
        # nn.ReLU():
        #   Applies max(0, x) to each number.
        #   This introduces nonlinearity, allowing the network
        #   to learn more complicated relationships.

        self.network = nn.Sequential(

            # LAYER 1
            #
            # Input: 25 values from one Gaussian event.
            # Output: 64 values.
            #
            # Each of the 64 neurons combines all 25 inputs
            # using its own trainable weights and bias.
            nn.Linear(25, 64),

            # Replace negative outputs with zero.
            # Without nonlinear activations, several linear
            # layers would be equivalent to one linear layer.
            nn.ReLU(),

            # LAYER 2
            #
            # Input: 64 values from the previous layer.
            # Output: 64 new values.
            #
            # The network can now combine features learned
            # by the first layer into more complex features.
            nn.Linear(64, 64),

            nn.ReLU(),

            # LAYER 3
            #
            # Input: 64 values.
            # Output: 32 values.
            #
            # This is our embedding vector.
            #
            # The network is learning a representation of
            # each event, rather than directly predicting
            # the Gaussian parameters.
            nn.Linear(64, embedding_dim)
        )

    def forward(self, x):

        # x contains one or more events.
        #
        # Example:
        # x.shape = (1000, 25)
        #
        # This means:
        # 1000 events, each containing 25 measurements.
        #
        # PyTorch automatically applies the same network
        # to each of the 1000 events.
        #
        # Output shape = (1000, 32).

        return self.network(x)



# ============================================================
# OVERALL PAIRS-STYLE MODEL
# ============================================================
#
#
# 1. Take an entire dataset of Gaussian events.
# 2. Encode each event separately.
# 3. Average all the embeddings.
# 4. Include the number of observations.
# 5. Pass the result into another neural network.
# 6. Predict the unknown Gaussian parameters.
#
# ============================================================

class PAIRSModel(nn.Module):

    def __init__(self, embedding_dim=32):

        super().__init__()

        # Create our encoder from Part 1.
        #
        # This will be responsible for transforming
        # each 25D event into a 32D embedding.
        self.encoder = PAIRSEncoder(embedding_dim)

        # Define the second neural network, called the head.
        #
        # The head receives a summary of the ENTIRE dataset,
        # rather than receiving each event separately.
        #
        # We have:
        #   32 values from the averaged embeddings
        #    1 value containing log(N)
        #
        # Total = 33 input values.

        self.head = nn.Sequential(

            # Combine the 33 summary values.
            # Produce 64 hidden features.
            nn.Linear(embedding_dim + 1, 64),

            # Add nonlinearity.
            nn.ReLU(),

            # Produce two output numbers.
            #
            # For our simplified example:
            # output 1 = predicted Gaussian mean
            # output 2 = predicted Gaussian width
            #
            # IMPORTANT:
            # This is only a point-estimate head.
            # It does NOT estimate a posterior distribution.
            nn.Linear(64, 2)
        )

    def forward(self, x):

        # ----------------------------------------------------
        # STEP 1: RECEIVE A DATASET
        # ----------------------------------------------------
        #
        # x.shape = (batch_size, N, 25)
        #
        # batch_size:
        #   Number of separate simulated datasets processed
        #   at once during training.
        #
        # N:
        #   Number of events in EACH dataset.
        #
        # 25:
        #   Number of measurements per event.
        #
        # Example:
        # x.shape = (16, 1000, 25)
        #
        # We have 16 separate datasets.
        # Each dataset contains 1000 events.
        # Every event contains 25 numbers.


        # ----------------------------------------------------
        # STEP 2: ENCODE EVERY EVENT
        # ----------------------------------------------------

        embeddings = self.encoder(x)

        # The same encoder processes every event.
        #
        # Input:
        #   (16, 1000, 25)
        #
        # Output:
        #   (16, 1000, 32)
        #
        # Each event has been transformed from
        # 25 measurements into 32 learned features.
        #
        # The encoder's weights are shared across events.


        # ----------------------------------------------------
        # STEP 3: COMBINE THE EVENTS
        # ----------------------------------------------------

        pooled = embeddings.mean(dim=1)

        # dim=1 refers to the event dimension (N).
        #
        # We average the embeddings across all events
        # within each dataset.
        #
        # Before:
        #   (16, 1000, 32)
        #
        # After:
        #   (16, 32)
        #
        # Each dataset is now represented by 32 numbers.
        #
        # The order of the events no longer matters.
        #
        # This is the Deep Sets aggregation step.


        # ----------------------------------------------------
        # STEP 4: INCLUDE THE DATASET SIZE
        # ----------------------------------------------------

        N = x.shape[1]

        # N = 1000 in our example.
        #
        # Why do we need N?
        #
        # A dataset with 10 events generally gives us less
        # information than a dataset with 10000 events.
        #
        # But averaging the embeddings removes information
        # about how many events were averaged.
        #
        # Therefore we explicitly tell the head N.

        log_N = torch.log(
            pooled.new_full((x.shape[0], 1), float(N))
        )

        # Instead of N, we use log(N).
        #
        # This makes the numerical scale less extreme
        # when N varies from 1 to 100000.
        #
        # Shape of log_N = (16, 1).
        #
        # This is a practical design choice, not a
        # requirement of the PAIRS theorem.


        # ----------------------------------------------------
        # STEP 5: COMBINE SUMMARY AND DATASET SIZE
        # ----------------------------------------------------

        features = torch.cat([pooled, log_N], dim=1)

        # torch.cat joins tensors together.
        #
        # pooled contains 32 numbers per dataset.
        # log_N contains 1 number per dataset.
        #
        # Therefore:
        # (16, 32) + (16, 1) -> (16, 33)
        #
        # The head now receives:
        #   32 learned summary features
        #    1 dataset-size feature


        # ----------------------------------------------------
        # STEP 6: PREDICT THE PARAMETERS
        # ----------------------------------------------------

        return self.head(features)

        # The head converts the 33 inputs into 2 outputs.
        #
        # Output shape = (16, 2).
        #
        # For each of our 16 datasets, it predicts:
        #
        #   predicted_mu
        #   predicted_sigma
        #
        # During training, we compare these predictions
        # against the TRUE parameters used to generate
        # each dataset.
        #
        # The loss function determines how wrong we are.
        #
        # Backpropagation then updates the trainable
        # weights of both the encoder and the head.





# ============================================================
# PAIRS TRAINING PROCEDURE — PSEUDOCODE
# ============================================================

# STAGE 1: PRETRAIN USING SMALL DATASETS

for each training step:

    # Randomly select Gaussian parameters.
    choose mu and sigma

    # Choose a small dataset size.
    choose N = 1 or N = 2

    # Generate N independent 25D Gaussian events
    # using the SAME mu and sigma.
    generate dataset X

    # Pass events through encoder.
    embeddings = encoder(X)

    # Average embeddings.
    summary = mean(embeddings)

    # Predict posterior distribution of mu and sigma.
    posterior = posterior_head(summary, N)

    # Calculate negative log probability assigned
    # to the true generating parameters.
    loss = -log(posterior_probability(true_mu, true_sigma))

    # Update encoder AND posterior head.
    backpropagate(loss)


# STAGE 2: FREEZE THE ENCODER

freeze encoder weights

for each simulated large dataset:

    choose mu and sigma

    # Generate larger sets, e.g. N=100 or N=1000.
    generate dataset X

    # Encode each event without updating the encoder.
    embeddings = encoder(X)

    # Average embeddings into one vector.
    summary = mean(embeddings)

    # Store the summary, set size and true parameters.
    save(summary, N, mu, sigma)


# STAGE 3: FINE-TUNE THE POSTERIOR HEAD

for each saved training example:

    # Load the already-computed embedding.
    load(summary, N, true_mu, true_sigma)

    # Predict posterior distribution.
    posterior = posterior_head(summary, N)

    # Evaluate posterior probability of true parameters.
    loss = -log(posterior_probability(true_mu, true_sigma))

    # Update ONLY the posterior head.
    backpropagate(loss)

















#Loss function 

import torch

# True parameter used to generate our simulated dataset
true_mean = torch.tensor(0.15)

# Outputs from the neural network
predicted_mean = torch.tensor(0.14)
predicted_std = torch.tensor(0.03)

# Construct the posterior distribution predicted by the network.
#
# We are saying:
# "Given the observed dataset, the network thinks
#  the unknown mean follows N(0.14, 0.03^2)."

posterior = torch.distributions.Normal(
    loc=predicted_mean,
    scale=predicted_std
)

# Evaluate the log probability density of the true mean.
log_probability = posterior.log_prob(true_mean)

# Convert to negative log-likelihood.
loss = -log_probability

print("Log probability density:", log_probability.item())
print("Loss:", loss.item())




import torch
import torch.nn.functional as F

def posterior_loss(network_output, true_parameters):

    # network_output.shape = (batch_size, 4)
    #
    # Four outputs for each simulated dataset:
    #
    # 0: predicted posterior mean for mu
    # 1: predicted posterior mean for sigma
    # 2: raw value for posterior std of mu
    # 3: raw value for posterior std of sigma

    predicted_means = network_output[:, :2]

    # Standard deviations must be positive.
    # softplus converts arbitrary real numbers into
    # positive values.
    predicted_stds = (
        F.softplus(network_output[:, 2:]) + 1e-6
    )

    # Construct independent Gaussian distributions
    # for mu and sigma.
    posterior = torch.distributions.Normal(
        loc=predicted_means,
        scale=predicted_stds
    )

    # true_parameters.shape = (batch_size, 2)
    #
    # Column 0: true mu used to generate the dataset
    # Column 1: true sigma used to generate the dataset

    # Log density for each of the two parameters.
    log_probs = posterior.log_prob(true_parameters)

    # Sum the two log densities for each dataset.
    log_prob_per_dataset = log_probs.sum(dim=1)

    # Average negative log-likelihood over the batch.
    loss = -log_prob_per_dataset.mean()

    return loss




#updating the weights 

# Initialise the model.
model = PAIRSModel(embedding_dim=32)

# For the Gaussian posterior example, the head must
# output four values, as described above.

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Example training step:
#
# X.shape = (16, 2, 25)
# true_parameters.shape = (16, 2)
#
# There are 16 simulated datasets.
# Each contains 2 Gaussian events.
# Each dataset has its own true mu and sigma.

optimizer.zero_grad()

# Forward pass:
# Encoder -> mean pooling -> posterior head.
network_output = model(X)

# Calculate how well the predicted posterior
# describes the true generating parameters.
loss = posterior_loss(
    network_output,
    true_parameters
)

# Calculate gradients of the loss with respect
# to all trainable weights.
loss.backward()

# Update the encoder and posterior head.
optimizer.step()



