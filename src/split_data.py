import pandas as pd
import argparse as argparse
from mlp.utils import save_to_csv

def create_dataset(filename: str) -> pd.DataFrame:
    """Read the given dataset and return it as a pandas DataFrame."""
    try:
        temp_dataset = pd.read_csv(filename)
        return get_column_names(temp_dataset)

    except FileNotFoundError:
        raise
    except Exception as e:
        print(f"An error occurred in create_dataset: {e}")
        raise ValueError("Failed to process the dataset.")


def get_column_names(temp_db: pd.DataFrame):
    temp_db.columns = ["id", "diagnosis",
        "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
        "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
        "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
        "compactness_se", "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se",
        "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
        "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"]
    temp_db["diagnosis"] = temp_db["diagnosis"].map({"B": 0, "M":1})
    return (temp_db)


def separate_dataset(dataset: pd.DataFrame, seed: int, train_ratio: float = 0.8):
    dataset = dataset.sample(frac=1, random_state=seed)
    split_index = int(len(dataset) * train_ratio)
    train_dt = dataset.iloc[:split_index]
    validation_dt = dataset.iloc[split_index:]
    return (train_dt, validation_dt)


def main():
    parser = argparse.ArgumentParser(description="Help Separate mode", add_help=False)
    parser.add_argument('-h', '--help', action='help', default=argparse.SUPPRESS, help='Show this help message and quit')
    parser.add_argument('--dataset', type=str, default='./data/data.csv',help='Path to Dataset')
    parser.add_argument('--mode', type=str, choices=['graph', 'separate'], default='separate', help='Execution Mode')
    parser.add_argument('--seed', type=int, default=1349, help='Seed to separate dataset')
    args = parser.parse_args()
    try:
        dataset = create_dataset(args.dataset)
        train_dt, validation_dt = separate_dataset(dataset, args.seed)
        save_to_csv(train_dt, "./data/train.csv")
        save_to_csv(validation_dt, "./data/val.csv")
    except FileNotFoundError:
        print(f"File : {args.dataset} does not exist or wrong path to dataset.")
    except ValueError:
        print(f"Error while reading csv {args.dataset}")


if __name__ == "__main__":
    main()