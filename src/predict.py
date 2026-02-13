import sys as sys
import argparse as argparse
import pandas as pd
import numpy as np


from mlp.utils import load_model_params, standardize_predict
from mlp.multilayerPerceptron import multilayerPerceptron
from split_data import create_dataset


def predict(dt_pred: pd.DataFrame, saved_model: str):
    mlp_pred: multilayerPerceptron = load_model_params(saved_model)

    has_target = 'diagnosis' in dt_pred.columns

    if has_target:
        y_pred = dt_pred['diagnosis'].to_numpy()
        X_pred = dt_pred[mlp_pred.feature_names].to_numpy()
    else:
        X_pred = dt_pred[mlp_pred.feature_names].to_numpy()

    X_pred = standardize_predict(X_pred, mlp_pred.train_mean, mlp_pred.train_std)

    y_pred_hat = mlp_pred.forward(X_pred)
    if mlp_pred.out_act_f == "softmax":
        fnl_pred = np.argmax(y_pred_hat, axis=1)
    else:
        fnl_pred = (y_pred_hat > 0.5).astype(int).ravel()

    # Predictor Mode
    print("Predictions:")
    if 'id' in dt_pred.columns:
        for patient_id, prediction in zip(dt_pred['id'], fnl_pred):
            print(f"  - Patient ID {patient_id}: {'Malignant' if prediction == 1 else 'Benign'}")
    else:
        print(fnl_pred)

    # If diagnosis --> Evaluation Mode
    if has_target:
        if mlp_pred.loss_name == "categoricalCrossEntropy":
            y_one_hot = np.zeros((y_pred.size, 2)) # type: ignore
            y_one_hot[np.arange(y_pred.size), y_pred] = 1 # type: ignore
            pred_loss = mlp_pred.loss(y_pred_hat, y_one_hot)
        else: # binaryCrossEntropy
            pred_loss = mlp_pred.loss(y_pred_hat, y_pred.reshape(-1, 1)) # type: ignore
        pred_acc = np.mean(fnl_pred == y_pred.ravel()) * 100 # type: ignore
        print("\nEvaluation Metrics:")
        print(f"  - Loss: {pred_loss:.4f}")
        print(f"  - Accuracy: {pred_acc:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Help Predict mode", add_help=False)
    parser.add_argument('-h', '--help', action='help', default=argparse.SUPPRESS, help='Show this help message and quit')
    parser.add_argument('--pred_dataset', type=str, default='./data/predict.csv', help='Select the dataset containing the wanted results')
    parser.add_argument('--saved_model', type=str, default='./saved_model/best_model.npz', help='Select the weights and bias saved from training')
    args = parser.parse_args()
    print(args)

    try:
        dt_pred = create_dataset(args.pred_dataset)
        predict(dt_pred, args.saved_model)

    except FileNotFoundError as f:
        print(f"FileNotFoundError: {f}")
        return (None)


if __name__ == "__main__":
    main()
