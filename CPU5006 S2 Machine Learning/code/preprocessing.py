# ==================================================
# Imports
# ==================================================
from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt

# ==================================================
# Preprocessing Function
# ==================================================
# this is a function that preprocesses the data for the Fashion MNIST dataset. 
# It loads the dataset, normalizes the pixel values, 
# reshapes the data for both fully connected and convolutional neural networks
# and visualizes some sample images.
def preprocess_data(): 
    
