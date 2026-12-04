### Assignment Objective
In this assignment, we will build a custom data pipeline in PyTorch (`Dataset` and `DataLoader`) for the **Diabetes** tabular dataset, and use it to train, evaluate, and compare deep neural networks for classification and regression tasks.

### Notebook Contents (Sections 1–15)
* **Loading and Preprocessing (1–4):** Loading the dataset from a CSV file (without using `sklearn` to load the data), calculating the deciles of the target variable `Y`, and adding the classification column `Class` (values 1–10).
* **Building `Dataset` and `DataLoader` (5–7):** Implementing a class inheriting from `Dataset` (using `pandas.read_csv`), wrapping it in a `DataLoader` with `batch_size=10`, and printing a sample batch.
* **Training and Evaluating Classification Networks (8–11):** Training deep networks to predict `Class` (with and without `Y`, requiring at least 10% accuracy), testing them on a random 20% test set, and analyzing the performance differences.
* **Transitioning to Percentiles (12–14):** Dividing `Y` into 100 percentiles, retraining and re-evaluating (requiring at least 0.5% accuracy), and comparing the use of percentiles versus deciles.
* **Regression Network (15):** Training a neural network to predict the continuous `Y` value directly (without `Y` and `Class` in the input), and evaluating its performance using the root MSE (RMSE) metric.
