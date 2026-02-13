import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from typing import TYPE_CHECKING

# Cette condition est VRAIE pour les analyseurs de type, mais FAUSSE à l'exécution
if TYPE_CHECKING:
    from mlp.multilayerPerceptron import multilayerPerceptron

def save_to_csv(dataset: pd.DataFrame, filename: str):
    dataset.to_csv(filename, index=False)
    print(f"Dataset saved in {filename}")


def split_features_and_target(dataset: pd.DataFrame):
    """Split the given dataset to X and y and return them"""
    y = dataset['diagnosis'].to_numpy()
    X = dataset.drop(['id', 'diagnosis'], axis=1).to_numpy()
    return X, y


def standardize_train(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize features and return standardized data, mean, and std."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1 # / 0
    return (X - mean) / std, mean, std

def standardize_predict(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize features using pre-computed mean and std."""
    return (X - mean) / std


def plot_loss_train_valid(loss_train, loss_valid):
    plt.figure()
    plt.plot(range(len(loss_train)), loss_train, label="Train")
    if loss_valid:
        plt.plot(range(len(loss_valid)), loss_valid, label="Valid")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training / Validation loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_acc_train_valid(acc_train, acc_valid):
    plt.figure()
    plt.plot(range(len(acc_train)), acc_train, label="Train")
    if acc_valid:
        plt.plot(range(len(acc_valid)), acc_valid, label="Valid")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Training / Validation accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()


def save_model_params(filename: str, flag: str ,mlp: "multilayerPerceptron"):
    """Saves model weights, biases, and standardization parameters."""
    filepath = Path(filename)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if flag == "numpy":
        np.savez(filename, 
                weights=np.array(mlp.best_weights, dtype=object), 
                biases=np.array(mlp.best_biases, dtype=object),
                layer=mlp.n_shape,
                hid_act_f=mlp.hid_act_f,
                out_act_f=mlp.out_act_f,
                loss_name=mlp.loss_name,
                feature_names=mlp.feature_names,
                mean=mlp.train_mean,
                std=mlp.train_std)
        print(f"Best model parameters saved to {filename}")
    elif flag == "csv":
        history_data = {
            'train_loss': mlp.loss_train_hist,
            'valid_loss': mlp.loss_valid_hist,
            'train_acc': mlp.acc_train,
            'valid_acc': mlp.acc_valid,
        }
        df_history = pd.DataFrame(history_data)

        df_history['lr'] = mlp.lr
        df_history['batch_size'] = mlp.batch_size
        df_history['layer'] = str(mlp.n_shape) 
        df_history['hid_act_f'] = mlp.hid_act_f
        df_history['out_act_f'] = mlp.out_act_f
        df_history['loss'] = mlp.loss_name
        
        df_history.to_csv(filename, index_label='epoch')
        print(f"Training history saved to {filename}")
    else:
        raise ValueError("Flag not found for save_model_param")

def load_model_params(filename: str) -> "multilayerPerceptron":
    """Loads model weights, biases, and standardization parameters."""
    from mlp.multilayerPerceptron import multilayerPerceptron

    data = np.load(filename, allow_pickle=True)
    
    loaded_mlp = multilayerPerceptron(
        n_shape=data['layer'].tolist(),
        hid_act_f=str(data['hid_act_f'].item()),
        out_act_f=str(data['out_act_f'].item()),
        loss=str(data['loss_name'].item()),
        epochs=0,
        batch_size=0,
        learning_rate=0,
        weights_init='randN',
        feature_names=data['feature_names'],
        train_mean=data['mean'],
        train_std=data['std']
    )

    loaded_mlp.weights = data['weights']
    loaded_mlp.biases = data['biases']
    
    return loaded_mlp
