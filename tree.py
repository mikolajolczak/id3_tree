import math
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
import sys
from typing import Tuple, List, Dict


def get_data(file: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset into training, validation, and test sets.

    Args:
        file (str): Path to the CSV file containing the dataset.

    Returns:
        tuple: Three DataFrames (train, validate, test).
    """
    raw_data: pd.DataFrame = pd.read_csv(file, sep=',', header=None)
    randomized_data: pd.DataFrame = shuffle(raw_data)
    train: pd.DataFrame = randomized_data.head(math.floor(randomized_data.shape[0] * 0.6))
    randomized_data = randomized_data.drop(train.index)
    validate: pd.DataFrame = randomized_data.head(round(randomized_data.shape[0] * 0.5))
    randomized_data = randomized_data.drop(validate.index)
    test: pd.DataFrame = randomized_data
    train = train.reset_index(drop=True)
    validate = validate.reset_index(drop=True)
    test = test.reset_index(drop=True)
    return train, validate, test


def calc_entropy(data: pd.DataFrame, target_column: str) -> float:
    """
    Calculates the entropy of the target column in the dataset.

    Args:
        data (DataFrame): The dataset.
        target_column (str): The name of the target column.

    Returns:
        float: The entropy value.
    """
    total_rows: int = len(data)
    target_values: np.ndarray = data[target_column].unique()
    entropy: float = 0
    for value in target_values:
        value_count: int = len(data[data[target_column] == value])
        proportion: float = value_count / total_rows
        entropy -= proportion * np.log2(proportion)
    return entropy


def calc_information_gain(data: pd.DataFrame, feature: str, target_column: str) -> float:
    """
    Calculates the information gain for a feature relative to the target column.

    Args:
        data (DataFrame): The dataset.
        feature (str): The feature column name.
        target_column (str): The target column name.

    Returns:
        float: The information gain value.
    """
    total_entropy: float = calc_entropy(data, target_column)
    unique_values: np.ndarray = data[feature].unique()
    weighted_entropy: float = 0
    for value in unique_values:
        subset: pd.DataFrame = data[data[feature] == value]
        proportion: float = len(subset) / len(data)
        weighted_entropy += proportion * calc_entropy(subset, target_column)
    information_gain: float = total_entropy - weighted_entropy
    return information_gain


def id3(data: pd.DataFrame, target_column: str, features: List[str], depth: int, max_depth: int) -> Dict | str:
    """
    Implements the ID3 algorithm to build a decision tree.

    Args:
        data (DataFrame): The dataset.
        target_column (str): The target column name.
        features (list): List of feature column names.
        depth (int): Current depth of the tree.
        max_depth (int): Maximum depth of the tree.

    Returns:
        dict or str: The decision tree or the predicted label.
    """
    if depth >= max_depth:
        return data[target_column].mode().iloc[0]
    if len(data[target_column].unique()) == 1:
        return data[target_column].iloc[0]
    if len(features) == 0:
        return data[target_column].mode().iloc[0]
    best_feature: str = max(features, key=lambda x: calc_information_gain(data, x, target_column))
    tree: Dict = {best_feature: {}}

    features = [f for f in features if f != best_feature]
    for value in data[best_feature].unique():
        subset: pd.DataFrame = data[data[best_feature] == value]
        tree[best_feature][value] = id3(subset, target_column, features, depth + 1, max_depth)
    return tree


def predict(tree: Dict | str, instance: pd.Series) -> str:
    """
    Predicts the label for a given instance using the decision tree.

    Args:
        tree (dict): The decision tree.
        instance (Series): The instance to predict.

    Returns:
        str: The predicted label.
    """
    if not isinstance(tree, dict):
        return tree
    else:
        root_node: str = next(iter(tree))
        feature_value = instance[root_node]
        if feature_value in tree[root_node]:
            return predict(tree[root_node][feature_value], instance)
        else:
            return most_common(tree)


def most_common(tree: Dict | str) -> str:
    """
    Finds the most common label in the tree.

    Args:
        tree (dict): The decision tree.

    Returns:
        str: The most common label.
    """
    if not isinstance(tree, dict):
        return tree
    else:
        label_counts: Dict[str, int] = {}
        for branch in tree.values():
            label: str = most_common(branch)
            label_counts[label] = label_counts.get(label, 0) + 1
        most_common_label: str = max(label_counts, key=label_counts.get)
        return most_common_label


def evaluate(tree: Dict | str, test_data_m: pd.DataFrame, label: str) -> Tuple[float, pd.DataFrame]:
    """
    Evaluates the decision tree on the test dataset.

    Args:
        tree (dict): The decision tree.
        test_data_m (DataFrame): The test dataset.
        label (str): The target column name.

    Returns:
        tuple: Accuracy and confusion matrix.
    """
    last_column: pd.DataFrame = test_data_m.iloc[:, -1:]
    unique_values: np.ndarray = last_column[last_column.columns[0]].unique()
    conf_matrix: List[List[int]] = [[0 for _ in unique_values] for _ in unique_values]
    conf_matrix_df: pd.DataFrame = pd.DataFrame(data=conf_matrix, index=[value for value in unique_values],
                                                columns=[value for value in unique_values])
    for index, row in test_data_m.iterrows():
        result: str = predict(tree, test_data_m.iloc[index])
        actual_label: str = test_data_m[label].iloc[index]
        if result in conf_matrix_df.index and actual_label in conf_matrix_df.columns:
            before_change: int = conf_matrix_df.at[result, actual_label]
            conf_matrix_df.at[result, actual_label] = before_change + 1
    true_values: int = pd.Series(np.diag(conf_matrix_df), index=[conf_matrix_df.index, conf_matrix_df.columns]).sum()
    all_values: int = conf_matrix_df.sum().sum()
    accuracy: float = true_values / all_values if all_values > 0 else 0.0
    return accuracy, conf_matrix_df


if __name__ == '__main__':
    """
    Entry point for the script. Builds and evaluates decision trees.
    """
    filename: str = sys.argv[1]
    max_depth_limit: int = int(sys.argv[2])
    output_file_name: str = sys.argv[3]
    max_depth: int = 1
    matrices: List = []
    output_file = open(output_file_name, 'w')
    for i in range(50):
        train, validate, test = get_data(filename)
        fits: List[float] = []
        for max_depth in range(1, max_depth_limit + 1):
            tree = id3(train, train.columns[len(train.columns) - 1], train.columns[:-1].tolist(), 0, max_depth)
            fit, matrix = evaluate(tree, validate, validate.columns[len(validate.columns) - 1])
            fits.append(fit)
        tree = id3(train, train.columns[len(train.columns) - 1], train.columns[:-1].tolist(), 0, fits.index(max(fits)) + 1)
        fit, matrix = evaluate(tree, test, test.columns[len(test.columns) - 1])
        matrix.columns = pd.MultiIndex.from_product([['Predicted\\Actual'], matrix.columns])
        output_file.write(f'depth: {fits.index(max(fits)) + 1}\n')
        output_file.write(f'confusion matrix:\n {matrix}\n')
        output_file.write(f'fit: {fit}\n')
    output_file.close()