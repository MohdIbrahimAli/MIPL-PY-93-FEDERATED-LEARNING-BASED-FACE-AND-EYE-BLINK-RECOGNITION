"""
Federated Learning Model for Face and Blink Recognition
Implements trainable neural networks with FedAvg aggregation
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os


class FaceBlinkModel:
    """
    Neural network model for face and blink recognition.
    Trainable locally on each client and aggregatable on server.
    """
    
    def __init__(self, num_classes=10, learning_rate=0.001):
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.model = self._build_model()
        
    def _build_model(self):
        """Build the neural network architecture"""
        model = keras.Sequential([
            # Input layer expects 128-dim face encodings
            layers.Dense(64, activation='relu', input_dim=128),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.2),
            
            # Output layer for classification (person identity)
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def get_weights(self):
        """Extract model weights for transmission/aggregation"""
        return [w.numpy() for w in self.model.weights]
    
    def set_weights(self, weights):
        """Set model weights (after aggregation)"""
        for i, w in enumerate(weights):
            self.model.weights[i].assign(w)
    
    def train_local(self, encodings, labels, epochs=5, batch_size=8, validation_split=0.2):
        """
        Train model locally on client data
        
        Args:
            encodings: List of 128-dim face encoding vectors
            labels: One-hot encoded labels for each encoding
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data to use for validation
            
        Returns:
            Training history
        """
        if len(encodings) == 0:
            print("No training data available")
            return None
        
        X_train = np.array(encodings)
        y_train = np.array(labels)
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=min(batch_size, len(X_train)),
            verbose=0,
            validation_split=validation_split if len(X_train) > 4 else 0.0
        )
        
        return history
    
    def predict(self, encoding):
        """
        Predict class for a single face encoding
        
        Args:
            encoding: 128-dim face encoding vector
            
        Returns:
            Predicted class probabilities
        """
        X = np.array([encoding])
        return self.model.predict(X, verbose=0)[0]
    
    def save_weights(self, filepath):
        """Save model weights to file"""
        weights = self.get_weights()
        np.save(filepath, weights, allow_pickle=True)
    
    def load_weights(self, filepath):
        """Load model weights from file"""
        if os.path.exists(filepath):
            weights = np.load(filepath, allow_pickle=True)
            self.set_weights(weights)
            return True
        return False


def federated_average(client_weights_list, client_data_sizes):
    """
    FedAvg (Federated Averaging) algorithm
    Aggregates model weights from multiple clients weighted by data size
    
    Args:
        client_weights_list: List of weight lists from each client
        client_data_sizes: List of data sizes for each client (for weighting)
        
    Returns:
        Aggregated global weights
    """
    total_size = sum(client_data_sizes)
    
    # Initialize aggregated weights with zeros
    aggregated_weights = None
    
    for client_idx, weights in enumerate(client_weights_list):
        weight_scalar = client_data_sizes[client_idx] / total_size
        
        if aggregated_weights is None:
            aggregated_weights = [w * weight_scalar for w in weights]
        else:
            aggregated_weights = [
                agg_w + (w * weight_scalar)
                for agg_w, w in zip(aggregated_weights, weights)
            ]
    
    return aggregated_weights


def serialize_weights(weights):
    """
    Serialize weights for transmission over network
    
    Args:
        weights: List of numpy arrays
        
    Returns:
        Dictionary with serialized weights
    """
    return {
        'shapes': [w.shape for w in weights],
        'dtypes': [str(w.dtype) for w in weights],
        'weights': weights
    }


def deserialize_weights(serialized):
    """
    Deserialize weights received from network
    
    Args:
        serialized: Dictionary with serialized weights
        
    Returns:
        List of numpy arrays
    """
    return serialized['weights']
