import os
from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train_ridge, save_model
from src.evaluate import save_predictions

def main():
    # Paths
    train_path = os.path.join("data", "train.csv")
    test_path = os.path.join("data", "test.csv")

    # Load data
    train_df, test_df = load_data(train_path, test_path)

    # Correct target column from dataset
    target_col = "air_pollution_index"

    # Preprocess
    X_train, X_val, y_train, y_val, X_test, scaler = preprocess_data(
        train_df, test_df, target_col
    )

    # Train model with Ridge Regression (L2)
    model = train_ridge(X_train, y_train, X_val, y_val, alpha=10.0)

    # Save model
    save_model(model, "models/ridge_model.pkl")

    # Save predictions
    save_predictions(model, X_test, "outputs/predictions.csv")

if __name__ == "__main__":
    main()
