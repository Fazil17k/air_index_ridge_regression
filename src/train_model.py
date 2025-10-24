import pickle
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

def train_ridge(X_train, y_train, X_val, y_val, alpha=1.0):
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    mse = mean_squared_error(y_val, y_pred)

    print(f"Validation MSE: {mse:.4f}")
    return model

def save_model(model, path="models/ridge_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)

def load_model(path="models/ridge_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
