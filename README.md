# Decision Tree Project

## Overview
This project implements a decision tree algorithm using the ID3 method. It includes functions for calculating entropy, information gain, and building decision trees. The project also evaluates the decision tree's performance using accuracy and confusion matrices.

## Features
- **Data Splitting**: Splits the dataset into training, validation, and test sets.
- **Entropy Calculation**: Computes the entropy of the target column.
- **Information Gain**: Calculates the information gain for features.
- **ID3 Algorithm**: Builds decision trees based on the ID3 method.
- **Prediction**: Predicts labels for instances using the decision tree.
- **Evaluation**: Evaluates the decision tree using accuracy and confusion matrices.

## File Structure
- `tree.py`: Contains all the logic for building and evaluating decision trees.

## How to Run
1. Install the required Python packages:
   ```
   pip install numpy pandas scikit-learn
   ```
2. Run the script using the command:
   ```
   python tree.py <dataset_file> <max_depth> <output_file>
   ```
   Replace `<dataset_file>` with the path to your dataset, `<max_depth>` with the maximum depth for the tree, and `<output_file>` with the name of the output file.

## Requirements
- Python 3.13 or higher
- Required Python packages:
  - numpy
  - pandas
  - scikit-learn