import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


'''

Three files and what they're doing: 

Manual_pairs_event.py - this sets up the architecture and does the initial training of NN1 and NN2 together. Ie pretraining stage 

Pairs_stage2.py - freezes NN1 and calculates Tw for N=10 
Isn't doing any loss or optimisation 
Is just a data preparation stage 

Pairs_stage3.py - Retrain only NN2 


LLR = N(0.15*mean - 0.01125) 

The LLR depends on the mean and also N (number of points in a pair) 
NN1 learned to encode the mean. NN2 needs to interpret this differently depending on N 
With higher N the same mean more clearly predicts whether something is signal or background. 
With just two points in a pair then a high mean could just be a rare background edge case. But with N=10 thats way more unlikely 

Why are stage 2 and 3 seperate. For computational efficiency. Other than that theres no reaosn not to combine them. 




'''






#tw network - NN1 
class tw_network_1(nn.Module):
    def __init__(self, input_dim, tw_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, tw_dim),
            #nn.Sigmoid()     inclusion or not shouldnt change results 
        )
    def forward(self, x):
        return self.net(x)

#tw network has inputs of one event 
#outputs magic model information about event 

#g network - NN2 
class g_network_2(nn.Module):
    def __init__(self, tw_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(tw_dim, 64),   
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),   #single output LLR - no sigmoid function compared to NN1 as LLR is not limited to 0 to 1 
        )
    def forward(self, x):
        return self.net(x)

#g network has inputs of Tw and outputs the LLR 
#Tw is a combination of N events - all signal or all background 

#===========================
#      Data Generation 
#===========================

signal_mean = 0.15
signal_std = 1

background_mean = 0
background_std = 1

#loss thoeretical = 0.68755

def signal_event_generation(signal_mean,signal_std,number_dimensions,number_events): 
    #Generates a random point on the signal function gaussian 
    signal_one_dimensional_gaussian = np.random.normal(loc=signal_mean, scale=signal_std, size=(number_events, number_dimensions))
    return signal_one_dimensional_gaussian

    #output has number of rows=number_events
    #number of columns = number_dimensions 
    #so array of size number_events, number_dimensions 

    #To have different means and std for each dimension 
    #loc and scale can be 1D input arrays of length number_dimensions 

    #Equation for a guassian
    #x = np.linspace(-2, 6, 500)
    #pdf = (1.0 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)


    #output example 
    #print(signal_event_generation(signal_mean,signal_std,2,4))
    #[[ 0.64671415  0.0117357 ]
    # [ 0.79768854  1.67302986]
    # [-0.08415337 -0.08413696]
    # [ 1.72921282  0.91743473]]

def background_event_generation(background_mean,background_std,number_dimensions,number_events): 
    #same as signal 

    #Generates a random point on the signal function gaussian 
        background_one_dimensional_gaussian = np.random.normal(loc=background_mean, scale=background_std, size=(number_events, number_dimensions))
        return background_one_dimensional_gaussian
    
        #To have different means and std for each dimension 
        #loc and scale can be 1D input arrays of length number_dimensions 
    
        #Equation for a guassian
        #x = np.linspace(-2, 6, 500)
        #pdf = (1.0 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)


def generate_training_data(signal_mean, signal_std, background_mean, background_std, number_of_dimensions_of_gaussian, number_events_N, number_of_pairs):

    # Generate individual signal events

    X_i_for_NN1_signal = signal_event_generation(
        signal_mean,
        signal_std,
        number_dimensions=number_of_dimensions_of_gaussian,
        number_events=number_events_N * number_of_pairs
    )

    # Generate individual background events

    X_i_for_NN1_background = background_event_generation(
        background_mean,
        background_std,
        number_dimensions=number_of_dimensions_of_gaussian,
        number_events=number_events_N * number_of_pairs
    )


    # Arrange the individual events into pairs

    signal_pairs_xi_grouped = X_i_for_NN1_signal.reshape(
        number_of_pairs,
        number_events_N,
        number_of_dimensions_of_gaussian
    )

    background_pairs_xi_grouped = X_i_for_NN1_background.reshape(
        number_of_pairs,
        number_events_N,
        number_of_dimensions_of_gaussian
    )


    # Assign one label to each pair

    y_i_signal = np.ones(number_of_pairs)

    y_i_background = np.zeros(number_of_pairs)


    # Combine signal and background pairs

    X = np.concatenate(
        [signal_pairs_xi_grouped, background_pairs_xi_grouped],
        axis=0
    )

    Y = np.concatenate(
        [y_i_signal, y_i_background],
        axis=0
    )


    # Convert to tensors

    X = torch.tensor(X, dtype=torch.float32)

    Y = torch.tensor(Y, dtype=torch.float32)


    # Shuffle pairs and corresponding labels

    indices = torch.randperm(len(X))

    X_events_shuffled_tensor = X[indices]

    Y_index_for_shuffled_events_tensor = Y[indices]


    # Return the data and corresponding labels

    return (
        X_events_shuffled_tensor,
        Y_index_for_shuffled_events_tensor
    )

'''generate_training_data returns: 

return (
        X_events_shuffled_tensor,
        Y_index_for_shuffled_events_tensor
    )

Every time call function get a new dataset 
'''


#=================================
#       Stage 2 settings
#=================================

signal_mean = 0.15
signal_std = 1

background_mean = 0
background_std = 1

number_of_dimensions_of_gaussian = 1

number_of_outputs_for_tw = 32

# Increase N from 2 to 10

number_events_N = 10

number_of_pairs = 10000


#=================================
#       Load trained NN1
#=================================

NN1_tw = tw_network_1(
    input_dim=number_of_dimensions_of_gaussian,
    tw_dim=number_of_outputs_for_tw
)

NN1_tw.load_state_dict(
    torch.load(
        "pairs_NN1_tw.pth",
        map_location="cpu",
        weights_only=True
    )
)


#=================================
#          Freeze NN1
#=================================

for parameter in NN1_tw.parameters():

    parameter.requires_grad = False


NN1_tw.eval()


#=================================
#      Generate larger sets
#=================================

X_large, Y_large = generate_training_data(
    signal_mean,
    signal_std,
    background_mean,
    background_std,
    number_of_dimensions_of_gaussian,
    number_events_N,
    number_of_pairs
)

#=================================
#      Calculate embeddings
#=================================

with torch.no_grad():

    tw_output_large = NN1_tw(X_large)

    Tw_large = torch.mean(
        tw_output_large,
        dim=1
    )


#=================================
#       Save the embeddings
#=================================

torch.save(
    {
        "Tw": Tw_large,
        "Y": Y_large,
        "N": number_events_N
    },
    "pairs_embeddings_N10.pth"
)

print("Embeddings saved successfully.")