import pandas as pd

def save_predictions(model, X_test, output_path="outputs/predictions.csv"):
    preds = model.predict(X_test)
    submission = pd.DataFrame({"AirIndex_Prediction": preds})
    submission.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
