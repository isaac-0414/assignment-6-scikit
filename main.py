import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


def load_data():
    """
    Load the concrete dataset from Excel file using pandas.
    
    Returns:
        pd.DataFrame: DataFrame containing the concrete data
    """
    df = pd.read_excel('data/concrete_data.xlsx')
    
    return df


def explore_data(df):
    """
    Explore the dataset using pandas operations.
    
    Args:
        df: DataFrame containing the data
        
    Returns:
        str: Name of the feature most correlated with concrete strength
    """
    print("DATA EXPLORATION")
    
    print(f"Dataset shape: {df.shape}")
    
    print(f"Column names:")
    for col in df.columns:
        print(f"  - {col}")
    
    print("Summary Statistics:")
    print(df.describe())
    
    target = 'Concrete Compressive Strength'
    target_corr = df.corr()[target].drop(target)
    print("Correlations:")
    print(target_corr.sort_values(ascending=False))
    
    most_correlated_feature = target_corr.abs().idxmax()
    
    print(f"\nMost correlated feature with strength: {most_correlated_feature}")
    
    return most_correlated_feature


def preprocess_data(df, test_size=0.2, random_state=42):
    """
    Preprocess the data using pandas operations.
    
    Args:
        df: DataFrame containing the data
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names)
    """
    target = 'Concrete Compressive Strength'
    X = df.drop(columns=[target])
    y = df[target]
    
    # Store feature names
    feature_names = X.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Fit on the training set only so the test set does not leak into training
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train a Random Forest Regressor.
    
    Args:
        X_train: Training features
        y_train: Training target
        n_estimators: Number of trees in the forest
        random_state: Random seed
        
    Returns:
        RandomForestRegressor: Trained model
    """
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    
    model.fit(X_train, y_train)
    
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model and return metrics.
    
    Args:
        model: Trained model
        X_test: Testing features
        y_test: Testing target
        
    Returns:
        dict: Dictionary with 'mse' and 'r2' keys
    """
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    
    r2 = r2_score(y_test, y_pred)
    
    return {'mse': mse, 'r2': r2}


def get_feature_importance(model, feature_names, top_n=3):
    """
    Get the top N most important features as a pandas DataFrame.
    
    Args:
        model: Trained Random Forest model
        feature_names: List of feature names
        top_n: Number of top features to return
        
    Returns:
        pd.DataFrame: DataFrame with columns ['Feature', 'Importance'] sorted by importance
    """
    importances = model.feature_importances_
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    top_features_df = importance_df.sort_values(by='Importance', ascending=False).head(top_n)
    
    return top_features_df


def main():
    """Main function to run the entire pipeline."""
    print("Concrete Strength Prediction - Assignment 6")
    
    # Load data
    print("\n1. Loading data from Excel file...")
    df = load_data()
    print(f"   Loaded {len(df)} samples from Excel")
    
    # Explore data with pandas
    print("\n2. Exploring data with pandas...")
    most_correlated = explore_data(df)
    
    # Preprocess data
    print("\n3. Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train model
    print("\n4. Training Random Forest model...")
    model = train_model(X_train, y_train)
    print("   Model trained successfully")
    
    # Evaluate model
    print("\n5. Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)
    print(f"   Mean Squared Error: {metrics['mse']:.2f}")
    print(f"   R-squared Score: {metrics['r2']:.4f}")
    
    # Feature importance as DataFrame
    print("\n6. Top 3 Most Important Features (pandas DataFrame):")
    top_features_df = get_feature_importance(model, feature_names)
    print(top_features_df.to_string(index=False))
    
if __name__ == "__main__":
    main()
