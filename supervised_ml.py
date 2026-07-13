# Import the required libraries
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main():
    """Train and evaluate a logistic regression model."""

    # Load the dataset from the CSV file
    dataset = pd.read_csv("exampledataset1.csv")

    # Display basic information so we can verify the dataset loaded correctly
    print("Dataset preview:")
    print(dataset.head())

    print("\nDataset columns:")
    print(dataset.columns.tolist())

    # Separate the dataset into features and target
    #
    # This assumes that the LAST column in the CSV is the target variable.
    # All columns before it are used as features.
    X = dataset.iloc[:, :-1]
    y = dataset.iloc[:, -1]

    print(f"\nFeature columns: {X.columns.tolist()}")
    print(f"Target column: {y.name}")

    # Split the dataset into training and testing data
    #
    # 80% of the data is used to train the model.
    # 20% is used to test the model.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Create the logistic regression model
    model = LogisticRegression(max_iter=1000)

    # Train the model using the training data
    model.fit(X_train, y_train)

    # Make predictions using the testing features
    predictions = model.predict(X_test)

    # Calculate the model's accuracy
    accuracy = accuracy_score(y_test, predictions)

    # Print the accuracy score
    print(f"\nAccuracy score: {accuracy:.4f}")
    print(f"Accuracy percentage: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()