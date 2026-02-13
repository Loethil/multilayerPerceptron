import numpy as np
import time as time

from mlp.utils import plot_acc_train_valid, plot_loss_train_valid, save_model_params
from mlp.activations import ReLU, ReLU_deriv, sigmoid, sigmoid_deriv, softmax
from mlp.losses import binaryCrossEntropy, categoricalCrossEntropy


ACTIVATIONS = {
    "sigmoid": sigmoid,
    "sigmoid_deriv": sigmoid_deriv,
    "ReLU": ReLU,
    "ReLU_deriv": ReLU_deriv,
    "softmax": softmax
}


LOSS = {
    "binaryCrossEntropy": binaryCrossEntropy,
    "categoricalCrossEntropy": categoricalCrossEntropy
}

#CCE == sigmoid hidden softmax output
#BCE == relu hidden sigmoid output

class multilayerPerceptron:
    def __init__(self, n_shape: list, hid_act_f: str, out_act_f: str, 
                 loss: str, epochs: int, batch_size: int, learning_rate: float,
                 weights_init: str, feature_names: list,train_mean: np.ndarray, 
                 train_std: np.ndarray, seed: int | None = None):
        #model
        self.n_shape = n_shape
        self.nb_l = len(self.n_shape) - 1 # -1 because layer 0 exist
        self.hid_act_f = hid_act_f
        self.out_act_f = out_act_f
        self.loss_name = loss
        self.loss = LOSS[loss]
        self.epochs = epochs # epochs 0 exist
        self.batch_size = batch_size
        self.lr = learning_rate
        self.rng = np.random.default_rng(seed)
        self.weights = self.create_weights(weights_init)
        self.biases = self.create_biases(weights_init)
        self.feature_names = feature_names
        self.A: list[np.ndarray] = []
        #metrics
        self.loss_train_hist = []
        self.loss_valid_hist = []
        self.acc_train = []
        self.acc_valid = []
        #early stopping
        self.best_loss = np.inf
        self.patience = 10
        self.early_stopping_counter = 0
        self.min_delta = 1e-4
        self.best_weights = [w.copy() for w in self.weights]
        self.best_biases = [b.copy() for b in self.biases]
        #predict
        self.train_mean = train_mean
        self.train_std = train_std


    def create_weights(self, weights_init: str) -> list[np.ndarray]:
        """Create weights with the shape of the MLP
        --> You can choose the methods to initialise with weights_init arg\n
            -RandN\n
            -heUniform"""
        if weights_init not in ("randN", "heUniform"):
            raise ValueError(f"weights_init invalide: {weights_init}")
        weights: list[np.ndarray] = []
        for i in range(self.nb_l):
            fan_in = self.n_shape[i]
            fan_out = self.n_shape[i + 1]
            if weights_init == "heUniform":
                limit = np.sqrt(6.0 / fan_in)
                w = self.rng.uniform(-limit, limit, (fan_out, fan_in))
            else:
                w = self.rng.standard_normal((fan_out, fan_in))
            weights.append(w)
        return weights


    def create_biases(self, biases_init: str) -> list[np.ndarray]:
        """Create biases with the shape of the MLP
        --> You can choose the methods to initialise with biases_init arg\n
            -RandN\n
            -heUniform"""
        if biases_init not in ("randN", "heUniform"):
            raise ValueError(f"biases invalide: {biases_init}")
        biases: list[np.ndarray] = []
        for i in range(self.nb_l):
            fan_out = self.n_shape[i + 1]
            if biases_init == "heUniform":
                b = np.zeros((fan_out, 1)) #0 for heUniform
            else:
                b = self.rng.standard_normal((fan_out, 1))
            biases.append(b)
        return biases


    def metrics(self, X: np.ndarray, y: np.ndarray, X_valid: np.ndarray,
                y_valid: np.ndarray, epoch: int, epoch_loss: float, n_samples: int):
        epoch_loss /= n_samples
        self.loss_train_hist.append(epoch_loss)

        y_valid_hat = self.forward(X_valid)
        valid_loss = self.loss(y_valid_hat, y_valid.reshape(-1, 1))
        self.loss_valid_hist.append(valid_loss)

        if self.loss_name == "binaryCrossEntropy":
            train_pred = (self.forward(X) > 0.5).astype(int).ravel()
            train_acc = np.mean(train_pred == y.ravel()) * 100
            self.acc_train.append(train_acc)

            valid_pred = (y_valid_hat > 0.5).astype(int).ravel()
            valid_acc = np.mean(valid_pred == y_valid.ravel()) * 100
            self.acc_valid.append(valid_acc)
        #categoricalCrossEntropy
        else:
            train_pred = np.argmax(self.forward(X), axis=1).astype(int).ravel()
            train_acc = np.mean(train_pred == y.ravel()) * 100
            self.acc_train.append(train_acc)

            valid_pred = np.argmax(y_valid_hat, axis=1).astype(int).ravel()
            valid_acc = np.mean(valid_pred == y_valid.ravel()) * 100
            self.acc_valid.append(valid_acc)

        print(f"epoch {epoch:4d} / {self.epochs:4d}"
                f"- loss_train {epoch_loss:.4f} - loss_valid {valid_loss:.4f} "
                f"- acc_train {train_acc:.2f}% - acc_valid {valid_acc:.2f}%")
        
        #Early stopping
        if self.best_loss - valid_loss > self.min_delta:
            self.best_loss = valid_loss
            self.early_stopping_counter = 0
            self.best_weights = [w.copy() for w in self.weights]
            self.best_biases = [b.copy() for b in self.biases]
        else:
            self.early_stopping_counter += 1


    def forward(self, X: np.ndarray) -> np.ndarray:
        self.A = [X]
        self.Z = []
        act_layer_n = X
        for i in range(self.nb_l):
            act_name = self.out_act_f if i == self.nb_l - 1 else self.hid_act_f
            try:
                act_fn = ACTIVATIONS[act_name]
            except KeyError:
                raise ValueError(f"Unknown activation: {act_name}")
            Z_l = np.dot(act_layer_n, self.weights[i].T) + self.biases[i].T
            self.Z.append(Z_l)
            act_layer_n = act_fn(Z_l)
            self.A.append(act_layer_n)
        return self.A[-1]


    def backward(self, X: np.ndarray, y: np.ndarray):
        m = X.shape[0]
        last_A = self.A[-1]
        delta_prev_A = 0
        # Convert y to one-hot encoding for CCE
        if self.loss_name == "categoricalCrossEntropy":
            y_one_hot = np.zeros_like(last_A)
            y_one_hot[np.arange(m), y] = 1
            delta_Z = last_A - y_one_hot
        else: # binaryCrossEntropy
            delta_Z = last_A - y.reshape(-1, 1)

        for layer in reversed(range(self.nb_l)):
            prev_A = self.A[layer]
            # Gradients
            delta_W = np.dot(delta_Z.T, prev_A) / m
            delta_B = np.mean(delta_Z, axis=0, keepdims=True).T
            if layer > 0:
                # calculate deriv for layer n-1 
                delta_prev_A = np.dot(delta_Z, self.weights[layer])
                if self.hid_act_f == "ReLU":
                    deriv = ReLU_deriv(self.Z[layer - 1])
                else: #vanishing gradient exemple
                    deriv = sigmoid_deriv(self.Z[layer - 1])
                delta_Z = delta_prev_A * deriv
            # Update
            self.weights[layer] -= self.lr * delta_W
            self.biases[layer] -= self.lr * delta_B


    def training(self, X: np.ndarray, y: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray, show_graphs: bool):
        n_samples = X.shape[0]
        start_time = time.perf_counter()

        for epoch in range(1, self.epochs + 1):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            epoch_loss = 0.0
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                y_hat = self.forward(X_batch)
                batch_loss = self.loss(y_hat, y_batch.reshape(-1, 1))
                epoch_loss += batch_loss * (end - start)

                self.backward(X_batch, y_batch)
            self.metrics(X, y, X_valid, y_valid, epoch, epoch_loss, n_samples)

            if self.early_stopping_counter >= self.patience:
                    end_time = time.perf_counter()
                    execution_time = end_time - start_time
                    print(f"Training time: {execution_time:.4f}s")
                    print(f"\n--- Early stopping triggered at epoch {epoch} ---")
                    print(f"Restoring best weights and biases with validation loss: {self.best_loss:.4f}")
                    self.weights = self.best_weights
                    self.biases = self.best_biases
                    save_model_params("./saved_model/best_model.npz", "numpy",self)
                    break
            elif epoch == self.epochs:
                end_time = time.perf_counter()
                execution_time = end_time - start_time
                print(f"Training time: {execution_time:.4f}s")
                print(f"\n--- No early stopping triggered for {self.epochs} epochs ---")
                print(f"Keep last weights and biases with validation loss: {self.best_loss:.4f}")
                save_model_params("./saved_model/best_model.npz", "numpy",self)

        save_model_params("./train_hist/last_train_hist.csv", "csv",self)
        if show_graphs is True:
            plot_loss_train_valid(self.loss_train_hist, self.loss_valid_hist)
            plot_acc_train_valid(self.acc_train, self.acc_valid)
