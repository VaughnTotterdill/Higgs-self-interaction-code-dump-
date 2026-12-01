import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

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




#To get a signal event use number of events = 1 
#single data point from signal_event_generation(signal_mean,signal_std,number_dimensions=1,number_events=1) 

#changed the model description so its not hard coded for input_dimension = 25 and tw_output = 32
#       So need to specify this here 

number_events_N = 2
number_of_dimensions_of_gaussian = 1
number_of_outputs_for_tw = 32 

number_of_pairs = 1000 

#Generate xi, xj .. xN 

X_i_for_NN1_signal = signal_event_generation(signal_mean,signal_std,number_dimensions=number_of_dimensions_of_gaussian,number_events=number_events_N * number_of_pairs)

X_i_for_NN1_background = background_event_generation(background_mean,background_std,number_dimensions=number_of_dimensions_of_gaussian,number_events=number_events_N * number_of_pairs)


#Currently this produces number of events number_events_N * number_of_pairs 
#but its just a list. We want to order them into groups of pairs 
#Using pairs as want to calculate Tw seperately for each pair 

signal_pairs_xi_grouped = X_i_for_NN1_signal.reshape(number_of_pairs, number_events_N, number_of_dimensions_of_gaussian) 

background_pairs_xi_grouped = X_i_for_NN1_background.reshape(number_of_pairs, number_events_N, number_of_dimensions_of_gaussian) 

''' How pairs look after reshaping: 
Before for 6 events generated - 3 lots of pairs of 2 

[
    [0.65],
    [0.82],
    [-0.42],
    [0.13],
    [0.23],
    [-0.17]
]


Now it looks like 

[
    [[0.65], [0.82]],   # Pair 1

    [[-0.42], [0.13]],  # Pair 2

    [[0.23], [-0.17]]   # Pair 3
]


Here its 1D event 

'''

#Generate labels - 1 or 0 depending on if event or background - This is used later in the loss function 

y_i_signal = np.ones(number_of_pairs) 
y_i_background = np.zeros(number_of_pairs)

#Combine signal and background pairs together in same order as labels  
X = np.concatenate(
    [signal_pairs_xi_grouped, background_pairs_xi_grouped],
    axis=0
)

Y = np.concatenate(
    [y_i_signal, y_i_background],
    axis=0
)

#Labels linked to data by position in array - ie X[2] contains the pair of events and Y[2] the label 
#As pairs are all events of the same type Y[2] is just a single number 

#[2] is the index - tells the pairs and event classification so can reshuffle order of indexs without affecting the data of a pair 

''' How it looks: 

Index	X (pair of events)	Y (label)
0	0.65, 0.82	1
1	−0.42, 0.13	1
2	0.23, −0.17	1
3	−0.81, 0.12	0
4	−0.32, 0.51	0
5	0.21, −1.24	0

'''

#Generate a random order of indexs. ie 1,2,3,4,5 goes to 4,2,1,3,5 

indices = torch.randperm(len(X)) 

X_shuffled = X[indices]
Y_shuffled = Y[indices]

#NN1 has inputs of a tensor so first need to convert into a tensor 

#Dont need these seperate tensors as signal and background pairs are now in the same list 
#signal_events_tensor = torch.tensor(X_i_for_NN1_signal, dtype=torch.float32)
#background_events_tensor = torch.tensor(X_i_for_NN1_background, dtype=torch.float32)

X_events_shuffled_tensor = torch.tensor(X_shuffled, dtype=torch.float32)
Y_index_for_shuffled_events_tensor = torch.tensor(Y_shuffled, dtype=torch.float32)

#apply NN1 to event - outputs number of values tw_dim 

NN1_tw = tw_network_1(input_dim = number_of_dimensions_of_gaussian , tw_dim = number_of_outputs_for_tw) #create the neural network NN1 

#apply NN to event - tw_output has dimensions tw_dim 

tw_output = NN1_tw(X_events_shuffled_tensor)



#pytorch treats each row seperately - NN1 is applied to each event seperately


#Merge tw outputs together into Tw 
#Tw = 1/N sum tw 

Tw = torch.mean(tw_output,dim=1)
    

''' Explanation of dim=1 

Operation	                    Output shape	    What it averages
torch.mean(tw_output, dim=0)	(2, 32)	            All 2,000 pairs
torch.mean(tw_output, dim=1)	(2000, 32)	        The two events within each pair
torch.mean(tw_output, dim=2)	(2000, 2)	        The 32 embedding features

dim=0 means averaging over units as opposed to averaging over 32 embedded values 

Want dim=1 as want a seperate Tw for each pair 
Note pair doesnt just have to be N=2 it could be any N but the key is that each pair has an individual Tw 

'''

#Apply Tw to NN2 g 

NN2_g = g_network_2( tw_dim = number_of_outputs_for_tw) #create NN2 

#apply g to Tw 

g_output = NN2_g(Tw) #outputs LLR 

g_output = g_output.squeeze(-1)

'''Reason for squeeze: 

NN2 produces a label for every pair 

output looks like: 
[
    [0.12],
    [-0.23],
    [0.08]
]

labels however look like: 

[1, 0, 1]

BCEWithLogitsLoss() requires prediction (the output of NN2 - the LLR) and labels to have the same shape 

So remove the dimension of size 1 to give 

[0.12, -0.23, 0.08]

'''

#   NN2 guess of if a point is a signal or background 
#   Dont need this as are using BCEWithLogitsLoss which converts with a sigmoid automatically 

#   signal_probability = torch.sigmoid(g_output_signal)
#   background_probability = torch.sigmoid(g_output_background)

#=============================
#    Training the networks 
#=============================

# Loss function - use BCE 
''' How loss function works: 

BCE_loss_function = - y_i*ln(p) - (1-y_i)*ln(1-p) 

true label yi has a value between 0 and 1 
p is the predicted possibility 

here is a signal and background event so use a true label 0 and 1 
0 - background 
1 - signal 

So for a true signal event - yi = 1 
the loss is - ln(p) 
ln(1) = 0 , ln(0)->-infinity 
so the further off it is from predicting the correct value the more it needs to be adjusted 

def BCE_loss_function( true_value , predicted_possibility): 
    y_i = true_value
    p = predicted_possibility
    BCE = - y_i*torch.log(p) - (1-y_i)*torch.log(1-p) 
    return BCE

Problem with this is that can have a value of ln(0) which will break it 

So use BCE_loss_function = nn.BCEWithLogitsLoss() 
as it solves these problems 
 
'''
#apply BCE to NN2 output 

BCE_loss_function = nn.BCEWithLogitsLoss() 

#Create list of 1's and 0's to compare to 

#y_i_signal = torch.ones_like(g_output_signal)

#y_i_background = torch.zeros_like(g_output_background)

loss = BCE_loss_function( g_output, Y_index_for_shuffled_events_tensor)


#=====================
#      Optimiser 
#=====================

#Want to change weights to reduce the loss 

'''Types of optimiser to use: 

Optimiser	            Description
SGD	Basic               stochastic gradient descent
SGD with momentum	    Takes previous update directions into account
Adam	                Uses adaptive parameter updates based on gradient history
AdamW	                A variation of Adam with decoupled weight decay

'''

learning_rate = 0.001

optimizer = optim.Adam(
    list(NN1_tw.parameters()) +
    list(NN2_g.parameters()),
    lr= learning_rate
)

#parameters runs iteratively over all trainable paramters 
#as have two neural networks have a list for both 
#its weights/biases for each network so can combine them as updating the weights for NN2 doesnt change the weights for NN1 

optimizer.zero_grad() #clear previous gradients before calculating new ones 

loss.backward() #calculate derivative(gradients) of loss with respect to trainable parameter 

optimizer.step() #update weights / biases using gradients calculated 

#Recalculate loss to see if prediction has improved 

with torch.no_grad(): #no_grad prevents gradient tracking - can make predictions but doesnt update the model 

    tw_output = NN1_tw(X_events_shuffled_tensor) 
    Tw = torch.mean(tw_output, dim=1)
    g_output = NN2_g(Tw)
    g_output = g_output.squeeze(-1)
    loss_after_optimisation = BCE_loss_function( g_output, Y_index_for_shuffled_events_tensor)

