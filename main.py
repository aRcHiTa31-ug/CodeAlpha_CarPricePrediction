"""
Car Price Prediction with Machine Learning
--------------------------------------------
Predicts the selling price of used cars using features such as brand,
present (ex-showroom) price, age of the car, kilometers driven, fuel type,
seller type, transmission and ownership history.

Pipeline:
    1. Load data
    2. Preprocess / clean
    3. Feature engineering
    4. Train/test split
    5. Train multiple regression models
    6. Evaluate and compare models
    7. Visualize results
    8. Save the best model

"""

import argparse
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
CURRENT_YEAR = 2025


def load_data(path: str) -> pd.DataFrame:
    """Load the raw car dataset from a CSV file."""
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the data and engineer useful features."""
    df = df.copy()

    # Drop exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # Feature engineering: car age is more informative than year of purchase
    df["Car_Age"] = CURRENT_YEAR - df["Year"]
    df = df.drop(columns=["Year"])

    # Brand goodwill proxy: extract manufacturer/brand from Car_Name
    # (dataset only has model names, so we treat the first word as brand)
    df["Brand"] = df["Car_Name"].apply(lambda x: str(x).split(" ")[0].lower())
    df = df.drop(columns=["Car_Name"])

    # Simple ratio feature: how much value the car has retained relative
    # to its current (ex-showroom) price -- useful signal for the model
    df["Price_Per_Km"] = df["Present_Price"] / (df["Driven_kms"] + 1)

    return df


def build_pipeline(numeric_features, categorical_features, model):
    """Build a preprocessing + model pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def evaluate_model(name, pipeline, X_test, y_test):
    """Evaluate a fitted pipeline and return a dict of metrics."""
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  R2   : {r2:.3f}")

    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "y_pred": y_pred}


def plot_results(results, y_test, output_dir):
    """Generate comparison and diagnostic plots and save them to disk."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Model comparison bar chart (R2 score)
    plt.figure(figsize=(8, 5))
    names = [r["model"] for r in results]
    r2_scores = [r["R2"] for r in results]
    sns.barplot(x=r2_scores, y=names, hue=names, palette="viridis", legend=False)
    plt.xlabel("R2 Score")
    plt.title("Model Comparison - R2 Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison_r2.png"), dpi=150)
    plt.close()

    # 2. Actual vs predicted for the best model
    best = max(results, key=lambda r: r["R2"])
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, best["y_pred"], alpha=0.6, edgecolor="k")
    lims = [min(y_test.min(), best["y_pred"].min()), max(y_test.max(), best["y_pred"].max())]
    plt.plot(lims, lims, "r--", label="Perfect Prediction")
    plt.xlabel("Actual Selling Price (lakhs)")
    plt.ylabel("Predicted Selling Price (lakhs)")
    plt.title(f"Actual vs Predicted - {best['model']}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    print(f"\nPlots saved to '{output_dir}/'")
    return best


def plot_feature_correlation(df, output_dir):
    """Save a correlation heatmap of the numeric features."""
    os.makedirs(output_dir, exist_ok=True)
    numeric_df = df.select_dtypes(include=[np.number])

    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Car Price Prediction ML Pipeline")
    parser.add_argument(
        "--data", type=str, default="data/car_data.csv", help="Path to the input CSV dataset"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Directory to save plots and model"
    )
    args = parser.parse_args()

    # 1. Load
    df = load_data(args.data)

    # 2 & 3. Preprocess + feature engineering
    df = preprocess_data(df)
    print("\nProcessed feature preview:")
    print(df.head())

    plot_feature_correlation(df, args.output_dir)

    # Define feature groups
    target = "Selling_Price"
    numeric_features = ["Present_Price", "Driven_kms", "Owner", "Car_Age", "Price_Per_Km"]
    categorical_features = ["Brand", "Fuel_Type", "Selling_type", "Transmission"]

    X = df[numeric_features + categorical_features]
    y = df[target]

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"\nTrain size: {len(X_train)}  Test size: {len(X_test)}")

    # 5. Train multiple models
    models = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=0.1, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE
        ),
    }

    results = []
    fitted_pipelines = {}
    for name, model in models.items():
        pipeline = build_pipeline(numeric_features, categorical_features, model)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        results.append(evaluate_model(name, pipeline, X_test, y_test))

    # 6 & 7. Compare + visualize
    best = plot_results(results, y_test, args.output_dir)
    print(f"\nBest model: {best['model']} (R2 = {best['R2']:.3f})")

    # 8. Save the best model pipeline
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "best_car_price_model.pkl")
    joblib.dump(fitted_pipelines[best["model"]], model_path)
    print(f"Best model saved to '{model_path}'")

    # Summary table
    summary_df = pd.DataFrame(results)[["model", "MAE", "RMSE", "R2"]]
    summary_df = summary_df.sort_values("R2", ascending=False).reset_index(drop=True)
    print("\nFinal Model Comparison:")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(os.path.join(args.output_dir, "model_comparison.csv"), index=False)


if __name__ == "__main__":
    main()