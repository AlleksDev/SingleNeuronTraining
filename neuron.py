import numpy as np
from numpy import linalg as la


class Neuron:
    
    def __init__(self, random_state=None):
        self.random_state = random_state
        self.w_ = None                  # Weight matrix (n_features + 1, 1)
        self.w_initial_ = None          # Initial weights (for report)
        self.X_ = None                  # Feature matrix
        self.y_ = None                  # Label vector
        self.n_features_ = None         # Number of features
        self.n_samples_ = None          # Number of samples
        self.error_history_ = []        # Errors per epoch
        self.weight_history_ = []       # Weights per epoch

    def load_data(self, data):
        if not isinstance(data, np.matrix):
            data = np.matrix(data)
        
        self.n_samples_, n_cols = data.shape
        self.n_features_ = n_cols - 1
        
        # Separate features and labels
        self.X_ = data[:, :self.n_features_]
        self.y_ = np.asarray(data[:, -1]).flatten()
        
        return self
    
    def normalize_data(self):
        """
        Normaliza las features (X_) al rango [0, 1] usando Min-Max scaling.
        Fórmula: x_n = (x_i - x_min) / (x_max - x_min)
        
        Nota: Llamar DESPUÉS de load_data() y ANTES de train_perceptron().
        """
        if self.X_ is None:
            raise ValueError("Must load data before normalizing.")
        
        X_array = np.asarray(self.X_)
        x_min = X_array.min(axis=0)
        x_max = X_array.max(axis=0)
        
        # Evitar división por cero si x_max == x_min
        range_vals = x_max - x_min
        range_vals[range_vals == 0] = 1
        
        X_normalized = (X_array - x_min) / range_vals
        self.X_ = np.matrix(X_normalized)
        
        return self
    
    def initialize_weights(self):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Weight matrix: (n_features + 1, 1) - includes bias
        self.w_ = np.matrix(
            np.random.uniform(-0.5, 0.5, size=(self.n_features_ + 1, 1))
        )
        
        # Save copy of initial weights for report
        self.w_initial_ = self.w_.copy()
        
        # Reset histories
        self.error_history_ = []
        self.weight_history_ = []
        
        return self
    
    def compute_net_input(self, xi):
        if not isinstance(xi, np.matrix):
            xi = np.matrix(xi)
        
        z = xi @ self.w_[1:, 0] + self.w_[0, 0]
        return float(np.asarray(z).flatten()[0])
    
    def _activation_function(self, z):
        """
        Función de activación. Modifica SOLO este método para cambiar el comportamiento.
        
        OPCIONES DISPONIBLES (descomenta la que necesites):
        
        # ESCALÓN (Step) - Actual - Para clasificación binaria
        return 1 if z >= 0.0 else 0
        
        # LINEAL (Identidad) - Para regresión
        # return z
        
        # ReLU (Rectified Linear Unit) - Popular en redes profundas
        # return max(0, z)
        
        # SIGMOIDE (Función S) - Salida entre 0 y 1
        # return 1 / (1 + np.exp(-z))
        
        # TANH (Tangente hiperbólica) - Salida entre -1 y 1
        # return np.tanh(z)
        
        # GAUSSIANA - Campana centrada en 0
        # return np.exp(-z**2)
        
        # SOFTPLUS - Versión suave de ReLU
        # return np.log(1 + np.exp(z))
        
        # LEAKY ReLU - ReLU con pendiente pequeña para negativos
        # return z if z >= 0 else 0.01 * z
        """
        # Escalón (Step) - Función actual
        return 1 if z >= 0.0 else 0
    
    def compute_output(self, xi):
        z = self.compute_net_input(xi)
        return self._activation_function(z)
    

    def compute_error(self, y_real, y_computed):
        # Error como y_computed - y_real para que delta_w = -lr * error funcione
        return y_computed - y_real
    
    def update_weights(self, xi, error, lr):
        # delta_w = -lambda * error * xi^T
        delta_w = -lr * error * xi.T
        
        # Update feature weights
        self.w_[1:, 0] = self.w_[1:, 0] + delta_w
        
        # Update bias
        self.w_[0, 0] = self.w_[0, 0] + (-lr * error)
    
    def save_weight_state(self):
        self.weight_history_.append(self.w_.copy())

    def train_perceptron(self, lr=0.1, n_iter=10):

        if self.X_ is None or self.y_ is None:
            raise ValueError("Must load data before training.")
        
        if self.w_ is None:
            self.initialize_weights()
        
        # Save initial state
        self.save_weight_state()
        
        for epoch in range(n_iter):
            epoch_errors = 0
            
            for i in range(self.n_samples_):
                xi = self.X_[i, :]
                y_real = self.y_[i]
                
                y_computed = self.compute_output(xi)
                error = self.compute_error(y_real, y_computed)
                
                if error != 0:
                    self.update_weights(xi, error, lr)
                    epoch_errors += 1
            
            self.error_history_.append(epoch_errors)
            self.save_weight_state()
        
        return self

    def get_weights(self):
        return self.w_
    
    def get_initial_weights(self):
        return self.w_initial_
    
    def get_weight_norm(self):
        return la.norm(self.w_[1:, 0])
    
    def get_error_norm(self):
        return la.norm(np.array(self.error_history_))
    
    def get_error_history(self):
        return self.error_history_
    
    def get_weight_history(self):
        return self.weight_history_
