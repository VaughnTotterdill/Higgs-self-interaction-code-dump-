import torch
import torch.nn as nn


# ============================================================
# 1. PAIRS ENCODER
# ============================================================
#
# Each event contains 25 measurements.
#
# The encoder takes an individual event and transforms it
# into a vector of learned features (an embedding).
#
# We use 32 embedding dimensions.
#
# For our Gaussian distributions, useful features include
# information about the mean and variance.
#
# However, we do not explicitly tell the network to
# calculate these quantities. It learns useful features
# during training.
#
# The SAME encoder is applied to every event.
# ============================================================

class PAIRSEncoder(nn.Module):

    def __init__(self, embedding_dim=32):

        super().__init__()

        # Define the neural network that encodes each event.
        self.network = nn.Sequential(

            # LAYER 1
            # Takes 25 measurements and produces 64 features.
            nn.Linear(25, 64),
            nn.ReLU(),

            # LAYER 2
            # Combines the 64 features into 64 new features.
            nn.Linear(64, 64),
            nn.ReLU(),

            # LAYER 3
            # Produces our final 32-dimensional representation.
            nn.Linear(64, embedding_dim)
        )

    def forward(self, x):

        # Example:
        #
        # x.shape = (16, 2, 25)
        #
        # 16 independent datasets.
        # 2 events in each dataset.
        # 25 measurements per event.
        #
        # The network processes each event independently.
        #
        # Output shape = (16, 2, 32).

        return self.network(x)



# ============================================================
# 2. OVERALL PAIRS MODEL
# ============================================================
#
# The PAIRS model consists of:
#
# 1. An encoder that processes each 25D event.
# 2. Mean pooling to combine information from all events.
# 3. A posterior head that predicts the signal fraction.
#
# The signal fraction alpha is between 0 and 1.
#
# Rather than predicting alpha directly, the network
# predicts two parameters of a Beta distribution.
#
# This allows us to describe both the likely value
# of alpha and our uncertainty about it.
# ============================================================

class PAIRSModel(nn.Module):

    def __init__(self, embedding_dim=32):

        super().__init__()

        # ----------------------------------------------------
        # STEP 1: CREATE THE ENCODER
        # ----------------------------------------------------

        # Use the PAIRSEncoder defined in Section 1.
        #
        # It converts each 25D event into a vector
        # containing 32 learned features.

        self.encoder = PAIRSEncoder(embedding_dim)


        # ----------------------------------------------------
        # STEP 2: CREATE THE POSTERIOR HEAD
        # ----------------------------------------------------

        # The posterior head receives:
        #
        # 32 values from the averaged embeddings.
        #  1 value containing log(N).
        #  2 values containing mu_s and sigma_s.
        #
        # Total = 35 input values.
        #
        # We include mu_s and sigma_s because the
        # signal distribution changes during training.

        self.head = nn.Sequential(

            # Combine the 35 input features.
            nn.Linear(embedding_dim + 3, 64),

            # Introduce nonlinearity.
            nn.ReLU(),

            # Produce two output values.
            #
            # These are RAW values which we will later
            # convert into positive Beta parameters.
            #
            # The Beta distribution describes our
            # uncertainty about the signal fraction alpha.
            nn.Linear(64, 2)
        )


    def forward(self, x, theta):

        # ----------------------------------------------------
        # STEP 3: RECEIVE THE INPUT DATASET
        # ----------------------------------------------------

        # x.shape = (batch_size, N, 25)
        #
        # Example:
        # x.shape = (16, 2, 25)
        #
        # 16 independent datasets.
        # 2 events per dataset.
        # 25 measurements per event.
        #
        # theta.shape = (batch_size, 2)
        #
        # Each dataset has its own signal parameters:
        # theta[:, 0] = mu_s
        # theta[:, 1] = sigma_s


        # ----------------------------------------------------
        # STEP 4: ENCODE EVERY EVENT
        # ----------------------------------------------------

        embeddings = self.encoder(x)

        # Before: (16, 2, 25)
        # After:  (16, 2, 32)
        #
        # Every event is processed by the same encoder.


        # ----------------------------------------------------
        # STEP 5: AVERAGE THE EMBEDDINGS
        # ----------------------------------------------------

        pooled = embeddings.mean(dim=1)

        # Mean pooling averages across the N events.
        #
        # Before: (16, 2, 32)
        # After:  (16, 32)
        #
        # We now have one 32D representation
        # for each complete dataset.
        #
        # The order of events does not matter.


        # ----------------------------------------------------
        # STEP 6: INCLUDE THE DATASET SIZE
        # ----------------------------------------------------

        N = x.shape[1]

        # Averaging removes information about how many
        # events contributed to the representation.
        #
        # We include log(N) so the posterior head can
        # learn that larger datasets usually provide
        # more precise information about alpha.

        log_N = torch.log(
            pooled.new_full((x.shape[0], 1), float(N))
        )

        # Shape: (16, 1)


        # ----------------------------------------------------
        # STEP 7: COMBINE THE FEATURES
        # ----------------------------------------------------

        features = torch.cat(
            [pooled, log_N, theta],
            dim=1
        )

        # 32 embedding features
        #  1 dataset-size feature
        #  2 signal parameters
        #
        # Total shape: (16, 35)


        # ----------------------------------------------------
        # STEP 8: PREDICT POSTERIOR PARAMETERS
        # ----------------------------------------------------

        output = self.head(features)

        # Shape: (16, 2)
        #
        # Each dataset produces two raw values.
        #
        # During training, these will be converted
        # into the positive parameters a and b of
        # a Beta distribution.
        #
        # We will use the paper's negative
        # log-likelihood objective to train them.

        return output


'''
# ============================================================
# TEST THE MODEL
# ============================================================

if __name__ == "__main__":

    model = PAIRSModel(embedding_dim=32)

    # 16 datasets, each containing 2 events of 25 values.
    X = torch.randn(16, 2, 25)

    # Each dataset has signal parameters mu_s and sigma_s.
    theta = torch.tensor([[0.15, 1.0]]).repeat(16, 1)

    # Run the data through the model.
    output = model(X, theta)

    print("Input shape:", X.shape)
    print("Signal parameters shape:", theta.shape)
    print("Output shape:", output.shape)

'''