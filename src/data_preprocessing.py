import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def preprocess_data(train_df, test_df, target_col):
    # Separate features & target
    X = train_df.drop(columns=[target_col])
    y = train_df[target_col]

    # Handle categorical variables (convert to dummy/one-hot encoding)
    X = pd.get_dummies(X, drop_first=True)
    test_df = pd.get_dummies(test_df, drop_first=True)

    # Align train & test (ensure same columns)
    X, test_df = X.align(test_df, join="left", axis=1, fill_value=0)

    # Fill missing values (numeric only)
    X = X.fillna(X.mean(numeric_only=True))
    test_df = test_df.fillna(test_df.mean(numeric_only=True))

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Standardize numerical features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(test_df)

    return X_train, X_val, y_train, y_val, X_test, scaler
