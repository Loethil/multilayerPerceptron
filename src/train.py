import sys as sys
import argparse as argparse
import numpy as np
import pandas as pd

from mlp.utils import standardize_train, standardize_predict,split_features_and_target
from mlp.multilayerPerceptron import multilayerPerceptron
    

def train(X: np.ndarray, y: np.ndarray, X_valid: np.ndarray, y_valid: np.ndarray, feature_names: list,args: argparse.Namespace):
    X, mean, std = standardize_train(X)
    X_valid = standardize_predict(X_valid, mean, std)
    temp_hid_act_f, temp_out_act_f = "", ""
    if args.loss == "binaryCrossEntropy":
        temp_hid_act_f, temp_out_act_f = "ReLU", "sigmoid"
        args.layer = [X.shape[1]] + [int(x) for x in args.layer.split(sep=' ')] + [1]
    else:
        temp_hid_act_f, temp_out_act_f = "sigmoid", "softmax"
        args.layer = [X.shape[1]] + [int(x) for x in args.layer.split(sep=' ')] + [2]
    mlp = multilayerPerceptron(n_shape=args.layer,
                               hid_act_f=temp_hid_act_f,
                               out_act_f=temp_out_act_f,
                               loss=args.loss,
                               epochs=args.epochs,
                               batch_size=args.batch_size,
                               learning_rate=args.learning_rate,
                               weights_init=args.weights_init,
                               feature_names=feature_names,
                               seed=args.seed,
                               train_mean=mean,
                               train_std=std,
                               )
    mlp.training(X, y, X_valid, y_valid, args.show_graphs)


def main():
    parser = argparse.ArgumentParser(description="Help Train mode", add_help=False)
    parser.add_argument('-h', '--help', action='help', default=argparse.SUPPRESS, help='Show this help message and quit')
    parser.add_argument('--layer', type=str, default='24 24 24', help='Number of Layer')
    parser.add_argument('--epochs', type=int, default=84, help='Number of time the model train itself')
    parser.add_argument('--loss', type=str, choices=['binaryCrossEntropy','categoricalCrossEntropy'],default='binaryCrossEntropy', help='Methods of calculate loss')
    parser.add_argument('--batch_size', type=int, default=8, help='Number of samples propagate through the network')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Speed of adjustments for the model')
    parser.add_argument('--weights_init', type=str, choices=['randN', 'heUniform'], default='heUniform', help='Choose the algorithm to initialise the weights')
    parser.add_argument('--show_graphs', action='store_true', help='Show the learning curves at the end of training')
    parser.add_argument('--seed', type=int, default=None, help='Seed for training reproducibility')
    parser.add_argument('--train_path', type=str, default='./data/train.csv', help='Path to train dataset')
    parser.add_argument('--val_path', type=str, default='./data/val.csv', help='Path to validation dataset')
    args = parser.parse_args()
    print(args)

    try:
        dt_train = pd.read_csv(args.train_path)
        dt_valid = pd.read_csv(args.val_path)
        if dt_train.empty or dt_valid.empty:
            return
        map_diag = {"B": 0, "M": 1} #imposer par le sujet de correction
        if dt_train['diagnosis'].dtype == 'object':
            dt_train["diagnosis"] = dt_train["diagnosis"].map(map_diag)
        if dt_valid['diagnosis'].dtype == 'object':
            dt_valid["diagnosis"] = dt_valid["diagnosis"].map(map_diag)
        feature_names = dt_train.drop(['id', 'diagnosis'], axis=1).columns.to_list()
        X, y = split_features_and_target(dt_train)
        X_valid, y_valid = split_features_and_target(dt_valid)
        train(X, y, X_valid, y_valid, feature_names, args)
    except ValueError as v:
        print(f"ValueError: {v}")
    except FileNotFoundError as f:
        print(f"FileNotFoundError: {f}")


if __name__ == "__main__":
    main()


#BONUS
#faire les graphiques pour le bonus