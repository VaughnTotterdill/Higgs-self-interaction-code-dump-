
import torch
import torch.nn as nn

from pairs_model import PAIRSEncoder


# ============================================================
# SECTION 5: PAIRS LIKELIHOOD-RATIO CLASSIFIER
# ============================================================
#
# Goal:
#
# Given one 25D event and the signal parameters,
# predict the probability that the event is signal.
#
# We reuse the encoder trained during PAIRS Stage 1.
#
# The encoder transforms 25 measurements into
# 32 learned features.
#
# We then use a new classification head to predict
# the probability of signal.
#
# ============================================================


class PAIRSClassifier(nn.Module):

    def __init__(self, embedding_dim=32):

        super().__init__()


        # ----------------------------------------------------
        # STEP 1: CREATE THE PAIRS ENCODER
        # ----------------------------------------------------

        # This has the same architecture as the encoder
        # used in PAIRS Stage 1.
        #
        # We will load its pretrained weights later.
        #
        # Input:  25 measurements
        # Output: 32 learned features

        self.encoder = PAIRSEncoder(
            embedding_dim=embedding_dim
        )


        # ----------------------------------------------------
        # STEP 2: CREATE THE CLASSIFICATION HEAD
        # ----------------------------------------------------

        # The classifier receives:
        #
        # 32 learned features from the encoder.
        #  1 signal mean mu_s.
        #  1 signal standard deviation sigma_s.
        #
        # Total = 34 input features.
        #
        # The final layer outputs one raw value
        # called a logit.

        self.classifier = nn.Sequential(

            nn.Linear(embedding_dim + 2, 64),

            nn.ReLU(),

            nn.Linear(64, 1)
        )


    def forward(self, x, theta):

        # ----------------------------------------------------
        # STEP 3: RECEIVE INPUTS
        # ----------------------------------------------------

        # x.shape = (batch_size, 25)
        #
        # theta.shape = (batch_size, 2)
        #
        # theta[:, 0] = mu_s
        # theta[:, 1] = sigma_s


        # ----------------------------------------------------
        # STEP 4: ENCODE THE EVENT
        # ----------------------------------------------------

        # Convert the 25 measurements into 32 features.
        #
        # Example:
        #
        # Input:  (64, 25)
        # Output: (64, 32)

        embeddings = self.encoder(x)


        # ----------------------------------------------------
        # STEP 5: INCLUDE THE SIGNAL PARAMETERS
        # ----------------------------------------------------

        # Concatenate the 32 learned features with
        # the two known signal parameters.
        #
        # Shape: (64, 34)

        features = torch.cat(
            [embeddings, theta],
            dim=1
        )


        # ----------------------------------------------------
        # STEP 6: PREDICT THE LOGIT
        # ----------------------------------------------------

        # The classifier outputs one raw number
        # for each event.
        #
        # We do not apply sigmoid here because
        # PyTorch's BCEWithLogitsLoss applies the
        # appropriate transformation internally
        # in a numerically stable way.

        logits = self.classifier(features)

        # Shape: (64, 1)

        return logits


    def predict_probability(self, x, theta):

        # Convert the logit into a probability.
        #
        # Sigmoid maps any real number into (0, 1).

        logits = self.forward(x, theta)

        probability = torch.sigmoid(logits)

        return probability


# ============================================================
# TEST THE CLASSIFIER ARCHITECTURE
# ============================================================

if __name__ == "__main__":

    model = PAIRSClassifier(embedding_dim=32)

    # Create 64 example 25D events.
    X = torch.randn(64, 25)

    # Provide signal parameters for each event.
    theta = torch.tensor(
        [[0.15, 1.0]]
    ).repeat(64, 1)

    # Raw classifier output.
    logits = model(X, theta)

    # Convert into probabilities.
    probabilities = model.predict_probability(X, theta)

    print("Input shape:", X.shape)
    print("Signal parameters shape:", theta.shape)
    print("Logits shape:", logits.shape)
    print("Probabilities shape:", probabilities.shape)

    print(
        "First five probabilities:",
        probabilities[:5].detach().flatten()
    )
