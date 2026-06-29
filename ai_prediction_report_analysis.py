"""
AI Prediction Report Analysis System

This beginner-friendly project can:
1. Load CSV or Excel report data.
2. Clean missing values and duplicate records.
3. Detect regression or classification from the target column.
4. Train and compare two machine learning models.
5. Evaluate the best model and create charts.
6. Generate a simple English prediction analysis report.

Run without arguments to generate sample data and demonstrate both:
    python ai_prediction_report_analysis.py

Run with your own data:
    python ai_prediction_report_analysis.py --file report.csv --target Profit
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

# Keep Matplotlib's cache inside the project. This avoids permission warnings
# on classroom, managed, or sandboxed computers.
os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))

import matplotlib

# Use a non-interactive backend so charts can be saved in VS Code, terminals,
# servers, and Jupyter environments without requiring a desktop window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


RANDOM_STATE = 42
DEFAULT_OUTPUT_DIRECTORY = Path("outputs")
SAMPLE_DATA_FILE = Path("sample_business_report.csv")


def create_sample_business_dataset(
    output_path: Path = SAMPLE_DATA_FILE,
    number_of_rows: int = 500,
) -> pd.DataFrame:
    """Create a realistic sample business report and save it as a CSV file."""

    rng = np.random.default_rng(RANDOM_STATE)

    departments = np.array(
        ["Sales", "Marketing", "Operations", "IT", "Finance"]
    )
    department = rng.choice(
        departments,
        size=number_of_rows,
        p=[0.28, 0.18, 0.24, 0.16, 0.14],
    )

    # Create dates covering approximately the last two years.
    dates = pd.date_range("2024-01-01", periods=number_of_rows, freq="D")
    month = dates.month.to_numpy()

    # Generate connected business values so the model can learn real patterns.
    customer_count = rng.integers(70, 550, size=number_of_rows)
    department_sales_bonus = pd.Series(department).map(
        {
            "Sales": 18000,
            "Marketing": 9000,
            "Operations": 7000,
            "IT": 12000,
            "Finance": 5000,
        }
    ).to_numpy()
    seasonal_bonus = np.where(np.isin(month, [10, 11, 12]), 16000, 0)
    sales = (
        25000
        + customer_count * 145
        + department_sales_bonus
        + seasonal_bonus
        + rng.normal(0, 8500, number_of_rows)
    )
    sales = np.maximum(sales, 10000).round(2)

    expense_ratio = rng.uniform(0.48, 0.82, number_of_rows)
    department_expense = pd.Series(department).map(
        {
            "Sales": 4000,
            "Marketing": 11000,
            "Operations": 14000,
            "IT": 9000,
            "Finance": 6000,
        }
    ).to_numpy()
    expenses = (
        sales * expense_ratio
        + department_expense
        + rng.normal(0, 3500, number_of_rows)
    )
    expenses = np.maximum(expenses, 5000).round(2)

    profit = (sales - expenses).round(2)
    profit_margin = profit / sales
    performance_score = (
        52
        + profit_margin * 95
        + customer_count / 35
        + rng.normal(0, 5, number_of_rows)
    )
    performance_score = np.clip(performance_score, 20, 100).round(1)

    status = np.where(
        (profit > 24000) & (performance_score >= 70),
        "Success",
        "Needs Improvement",
    )
    risk_level = np.select(
        [
            (profit_margin < 0.12) | (performance_score < 55),
            (profit_margin < 0.24) | (performance_score < 72),
        ],
        ["High", "Medium"],
        default="Low",
    )

    sample_data = pd.DataFrame(
        {
            "Date": dates,
            "Department": department,
            "Sales": sales,
            "Expenses": expenses,
            "Profit": profit,
            "Customer_Count": customer_count,
            "Performance_Score": performance_score,
            "Status": status,
            "Risk_Level": risk_level,
        }
    )

    # Add a small number of missing values to demonstrate data cleaning.
    missing_columns = [
        "Department",
        "Sales",
        "Expenses",
        "Customer_Count",
        "Performance_Score",
    ]
    for column in missing_columns:
        missing_rows = rng.choice(
            sample_data.index,
            size=max(2, number_of_rows // 100),
            replace=False,
        )
        sample_data.loc[missing_rows, column] = np.nan

    # Add duplicate records so the duplicate-removal step is visible.
    duplicate_rows = sample_data.sample(
        n=min(5, number_of_rows),
        random_state=RANDOM_STATE,
    )
    sample_data = pd.concat([sample_data, duplicate_rows], ignore_index=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_data.to_csv(output_path, index=False)
    print(f"\nSample dataset created: {output_path.resolve()}")
    return sample_data


def load_report_data(file_path: Path) -> pd.DataFrame:
    """Load a report from a CSV or modern Excel workbook."""

    if not file_path.exists():
        raise FileNotFoundError(f"Data file was not found: {file_path}")

    extension = file_path.suffix.lower()
    if extension == ".csv":
        return pd.read_csv(file_path)
    if extension in {".xlsx", ".xlsm"}:
        return pd.read_excel(file_path, engine="openpyxl")
    if extension == ".xls":
        raise ValueError(
            "Old .xls files require the optional xlrd package. "
            "Save the file as .xlsx or CSV and try again."
        )

    raise ValueError("Supported file types are .csv, .xlsx, and .xlsm.")


def display_dataset_summary(data: pd.DataFrame) -> None:
    """Print the first records and an easy-to-read dataset summary."""

    print("\n" + "=" * 72)
    print("REPORT DATA PREVIEW")
    print("=" * 72)
    print(data.head().to_string(index=False))

    print("\nREPORT SUMMARY")
    print(f"Total rows: {data.shape[0]}")
    print(f"Total columns: {data.shape[1]}")
    print(f"Duplicate rows: {data.duplicated().sum()}")

    summary = pd.DataFrame(
        {
            "Data Type": data.dtypes.astype(str),
            "Missing Values": data.isna().sum(),
            "Unique Values": data.nunique(dropna=True),
        }
    )
    print("\nColumn information:")
    print(summary.to_string())

    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = data.select_dtypes(exclude=np.number).columns.tolist()
    print(f"\nNumeric columns: {numeric_columns}")
    print(f"Categorical columns: {categorical_columns}")


def clean_dataset(
    data: pd.DataFrame,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove duplicates and fill missing feature values."""

    cleaned_data = data.copy()
    original_rows = len(cleaned_data)
    duplicate_count = int(cleaned_data.duplicated().sum())
    cleaned_data = cleaned_data.drop_duplicates().reset_index(drop=True)

    # A model cannot learn from rows where the expected target is unknown.
    missing_target_rows = 0
    if target_column and target_column in cleaned_data.columns:
        missing_target_rows = int(cleaned_data[target_column].isna().sum())
        cleaned_data = cleaned_data.dropna(subset=[target_column]).reset_index(
            drop=True
        )

    numeric_columns = cleaned_data.select_dtypes(include=np.number).columns
    categorical_columns = cleaned_data.select_dtypes(exclude=np.number).columns

    # Fill numeric values with the median, which is less affected by outliers.
    for column in numeric_columns:
        if cleaned_data[column].isna().any():
            cleaned_data[column] = cleaned_data[column].fillna(
                cleaned_data[column].median()
            )

    # Fill text values with the most frequent value.
    for column in categorical_columns:
        if cleaned_data[column].isna().any():
            mode = cleaned_data[column].mode(dropna=True)
            replacement = mode.iloc[0] if not mode.empty else "Unknown"
            cleaned_data[column] = cleaned_data[column].fillna(replacement)

    cleaning_details = {
        "original_rows": original_rows,
        "duplicates_removed": duplicate_count,
        "missing_target_rows_removed": missing_target_rows,
        "final_rows": len(cleaned_data),
        "remaining_missing_values": int(cleaned_data.isna().sum().sum()),
    }
    return cleaned_data, cleaning_details


def identify_date_columns(data: pd.DataFrame, feature_columns: list[str]) -> list[str]:
    """Find columns that are dates or mostly contain date-like text."""

    date_columns: list[str] = []
    for column in feature_columns:
        series = data[column]

        if pd.api.types.is_datetime64_any_dtype(series):
            date_columns.append(column)
            continue

        name_looks_like_date = any(
            word in column.lower() for word in ["date", "time", "year"]
        )
        if name_looks_like_date and not pd.api.types.is_numeric_dtype(series):
            converted = pd.to_datetime(series, errors="coerce")
            if converted.notna().mean() >= 0.8:
                date_columns.append(column)

    return date_columns


def prepare_feature_data(
    data: pd.DataFrame,
    original_feature_columns: list[str],
    date_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert date fields into useful numeric year, month, and day features."""

    features = data.reindex(columns=original_feature_columns).copy()
    if date_columns is None:
        date_columns = identify_date_columns(features, original_feature_columns)

    for column in date_columns:
        converted_date = pd.to_datetime(features[column], errors="coerce")
        features[f"{column}_Year"] = converted_date.dt.year
        features[f"{column}_Month"] = converted_date.dt.month
        features[f"{column}_Day"] = converted_date.dt.day
        features[f"{column}_DayOfWeek"] = converted_date.dt.dayofweek
        features = features.drop(columns=column)

    return features, date_columns


def detect_problem_type(target: pd.Series) -> str:
    """Use regression for numeric targets and classification for text targets."""

    if pd.api.types.is_numeric_dtype(target):
        return "regression"
    return "classification"


def build_preprocessor(features: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create preprocessing steps for numeric and categorical input columns."""

    numeric_columns = features.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = features.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_columns, categorical_columns


def find_default_features(data: pd.DataFrame, target_column: str) -> tuple[list[str], list[str]]:
    """Choose useful features while ignoring obvious identifier columns."""

    selected_features: list[str] = []
    ignored_columns: list[str] = []

    for column in data.columns:
        if column == target_column:
            continue

        unique_ratio = data[column].nunique(dropna=True) / max(len(data), 1)
        looks_like_id = (
            column.lower() in {"id", "index"}
            or column.lower().endswith("_id")
            or column.lower().startswith("id_")
        )
        high_cardinality_text = (
            not pd.api.types.is_numeric_dtype(data[column])
            and unique_ratio > 0.85
            and "date" not in column.lower()
        )

        if looks_like_id or high_cardinality_text:
            ignored_columns.append(column)
        else:
            selected_features.append(column)

    return selected_features, ignored_columns


def create_target_distribution_chart(
    target: pd.Series,
    target_column: str,
    problem_type: str,
    output_directory: Path,
) -> None:
    """Save a histogram or category count chart for the target column."""

    plt.figure(figsize=(8, 5))
    if problem_type == "regression":
        plt.hist(target, bins=25, color="#3b82f6", edgecolor="white")
        plt.ylabel("Number of records")
    else:
        target.value_counts().plot(
            kind="bar",
            color=["#3b82f6", "#f59e0b", "#10b981", "#ef4444"],
        )
        plt.ylabel("Number of records")
        plt.xticks(rotation=20, ha="right")

    plt.title(f"Distribution of {target_column}")
    plt.xlabel(target_column)
    plt.tight_layout()
    plt.savefig(output_directory / "01_target_distribution.png", dpi=150)
    plt.close()


def create_correlation_chart(
    features: pd.DataFrame,
    target: pd.Series,
    target_column: str,
    output_directory: Path,
) -> None:
    """Save a correlation heatmap using Matplotlib."""

    numeric_data = features.select_dtypes(include=np.number).copy()
    if pd.api.types.is_numeric_dtype(target):
        numeric_data[target_column] = pd.to_numeric(target, errors="coerce")

    # Keep the chart readable if the uploaded report has many numeric columns.
    numeric_data = numeric_data.iloc[:, :12]
    if numeric_data.shape[1] < 2:
        return

    correlations = numeric_data.corr()
    figure_size = max(7, correlations.shape[1] * 0.75)
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    image = axis.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlations.columns)))
    axis.set_yticks(range(len(correlations.columns)))
    axis.set_xticklabels(correlations.columns, rotation=45, ha="right")
    axis.set_yticklabels(correlations.columns)

    if correlations.shape[1] <= 10:
        for row in range(correlations.shape[0]):
            for column in range(correlations.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{correlations.iloc[row, column]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )

    axis.set_title("Numeric Feature Correlation Heatmap")
    figure.colorbar(image, ax=axis, shrink=0.8, label="Correlation")
    figure.tight_layout()
    figure.savefig(output_directory / "02_correlation_heatmap.png", dpi=150)
    plt.close(figure)


def get_feature_importance(
    trained_pipeline: Pipeline,
) -> pd.DataFrame:
    """Get feature importance from a random forest or model coefficients."""

    preprocessor = trained_pipeline.named_steps["preprocessor"]
    model = trained_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importance_values = model.feature_importances_
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_)
        if coefficients.ndim == 1:
            importance_values = np.abs(coefficients)
        else:
            importance_values = np.abs(coefficients).mean(axis=0)
    else:
        importance_values = np.zeros(len(feature_names))

    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importance_values,
        }
    )
    importance["Feature"] = (
        importance["Feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )
    return importance.sort_values("Importance", ascending=False).reset_index(
        drop=True
    )


def create_feature_importance_chart(
    importance: pd.DataFrame,
    output_directory: Path,
) -> None:
    """Save a horizontal chart of the ten most important model features."""

    top_features = importance.head(10).sort_values("Importance")
    plt.figure(figsize=(9, 6))
    plt.barh(
        top_features["Feature"],
        top_features["Importance"],
        color="#10b981",
    )
    plt.title("Top 10 Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_directory / "04_feature_importance.png", dpi=150)
    plt.close()


def run_regression_analysis(
    features: pd.DataFrame,
    target: pd.Series,
    output_directory: Path,
) -> dict[str, Any]:
    """Train, compare, and evaluate regression models."""

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []

    for model_name, model in models.items():
        preprocessor, _, _ = build_preprocessor(features)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted_values = pipeline.predict(x_test)

        trained_models[model_name] = pipeline
        predictions[model_name] = predicted_values
        metric_rows.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(y_test, predicted_values),
                "MSE": mean_squared_error(y_test, predicted_values),
                "RMSE": np.sqrt(mean_squared_error(y_test, predicted_values)),
                "R2": r2_score(y_test, predicted_values),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("R2", ascending=False)
    best_model_name = str(metrics.iloc[0]["Model"])
    best_pipeline = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    # Chart 3: actual values against predictions from the best model.
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.65, color="#3b82f6")
    minimum = min(float(np.min(y_test)), float(np.min(best_predictions)))
    maximum = max(float(np.max(y_test)), float(np.max(best_predictions)))
    plt.plot([minimum, maximum], [minimum, maximum], "r--", label="Perfect prediction")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"Actual vs Predicted: {best_model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_directory / "03_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Chart 5: compare the main performance score of both models.
    plt.figure(figsize=(8, 5))
    colors = ["#10b981" if name == best_model_name else "#94a3b8" for name in metrics["Model"]]
    bars = plt.bar(metrics["Model"], metrics["R2"], color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("R2 Score (higher is better)")
    plt.title("Regression Model Performance Comparison")
    plt.xticks(rotation=10)
    for bar, value in zip(bars, metrics["R2"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.savefig(output_directory / "05_model_comparison.png", dpi=150)
    plt.close()

    prediction_table = pd.DataFrame(
        {
            "Actual": np.asarray(y_test),
            "Predicted": best_predictions,
            "Absolute_Error": np.abs(np.asarray(y_test) - best_predictions),
        }
    )

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "metrics": metrics,
        "predictions": prediction_table,
        "sample_actual": float(np.asarray(y_test)[0]),
        "sample_prediction": float(best_predictions[0]),
    }


def run_classification_analysis(
    features: pd.DataFrame,
    target: pd.Series,
    output_directory: Path,
) -> dict[str, Any]:
    """Train, compare, and evaluate classification models."""

    target_encoder = LabelEncoder()
    encoded_target = target_encoder.fit_transform(target.astype(str))

    class_counts = pd.Series(encoded_target).value_counts()
    stratify_values = encoded_target if class_counts.min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_target,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=250,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    trained_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []

    for model_name, model in models.items():
        preprocessor, _, _ = build_preprocessor(features)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted_classes = pipeline.predict(x_test)

        trained_models[model_name] = pipeline
        predictions[model_name] = predicted_classes
        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predicted_classes),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values(
        "Accuracy",
        ascending=False,
    )
    best_model_name = str(metrics.iloc[0]["Model"])
    best_pipeline = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    all_labels = np.arange(len(target_encoder.classes_))
    report = classification_report(
        y_test,
        best_predictions,
        labels=all_labels,
        target_names=target_encoder.classes_,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, best_predictions, labels=all_labels)

    # Chart 3: confusion matrix showing actual and predicted categories.
    figure, axis = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=target_encoder.classes_,
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title(f"Actual vs Predicted: {best_model_name}")
    figure.tight_layout()
    figure.savefig(output_directory / "03_actual_vs_predicted.png", dpi=150)
    plt.close(figure)

    # Chart 5: compare classification accuracy.
    plt.figure(figsize=(8, 5))
    colors = ["#10b981" if name == best_model_name else "#94a3b8" for name in metrics["Model"]]
    bars = plt.bar(metrics["Model"], metrics["Accuracy"], color=colors)
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy (higher is better)")
    plt.title("Classification Model Performance Comparison")
    plt.xticks(rotation=10)
    for bar, value in zip(bars, metrics["Accuracy"]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1%}",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.savefig(output_directory / "05_model_comparison.png", dpi=150)
    plt.close()

    actual_labels = target_encoder.inverse_transform(np.asarray(y_test))
    predicted_labels = target_encoder.inverse_transform(best_predictions)
    prediction_table = pd.DataFrame(
        {
            "Actual": actual_labels,
            "Predicted": predicted_labels,
            "Correct": actual_labels == predicted_labels,
        }
    )

    return {
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "target_encoder": target_encoder,
        "metrics": metrics,
        "predictions": prediction_table,
        "classification_report": report,
        "confusion_matrix": matrix,
        "sample_actual": str(actual_labels[0]),
        "sample_prediction": str(predicted_labels[0]),
    }


def create_analysis_summary(
    target_column: str,
    problem_type: str,
    cleaned_data: pd.DataFrame,
    original_features: list[str],
    ignored_columns: list[str],
    cleaning_details: dict[str, Any],
    model_result: dict[str, Any],
    importance: pd.DataFrame,
) -> str:
    """Create a clear, template-based AI prediction analysis summary."""

    top_features = importance.head(5)["Feature"].tolist()
    readable_features = ", ".join(top_features) if top_features else "not available"
    best_metrics = model_result["metrics"].iloc[0]

    lines = [
        "AI PREDICTION ANALYSIS SUMMARY",
        "=" * 72,
        "",
        "1. Data analyzed",
        (
            f"The report contained {cleaning_details['original_rows']} rows and "
            f"{cleaned_data.shape[1]} columns before model preparation. "
            f"After cleaning, {cleaning_details['final_rows']} usable rows remained."
        ),
        (
            f"The system removed {cleaning_details['duplicates_removed']} duplicate "
            f"records and finished with "
            f"{cleaning_details['remaining_missing_values']} missing values."
        ),
        f"The prediction target was '{target_column}'.",
        f"The input columns were: {', '.join(original_features)}.",
    ]

    if ignored_columns:
        lines.append(
            "Identifier or high-cardinality columns ignored automatically: "
            + ", ".join(ignored_columns)
            + "."
        )

    lines.extend(
        [
            "",
            "2. Model and important patterns",
            (
                f"The target was detected as a {problem_type} problem. "
                f"The best model was {model_result['best_model_name']}."
            ),
            f"The most influential prepared features were: {readable_features}.",
        ]
    )

    if problem_type == "regression":
        lines.extend(
            [
                "",
                "3. Prediction and model quality",
                (
                    f"The model's Mean Absolute Error was {best_metrics['MAE']:.2f}. "
                    "This is the average size of a prediction error."
                ),
                (
                    f"The Root Mean Squared Error was {best_metrics['RMSE']:.2f}, "
                    f"and the R2 score was {best_metrics['R2']:.3f}."
                ),
                (
                    f"For one test record, the actual {target_column} was "
                    f"{model_result['sample_actual']:.2f} and the prediction was "
                    f"{model_result['sample_prediction']:.2f}."
                ),
                "",
                "4. Business decision",
                (
                    f"The prediction can be used for planning future {target_column}, "
                    "setting realistic targets, allocating budgets, and identifying "
                    "records that may need management attention. Decisions should "
                    "also consider current market conditions and business judgment."
                ),
            ]
        )
    else:
        lines.extend(
            [
                "",
                "3. Prediction and model quality",
                (
                    f"The model accuracy was {best_metrics['Accuracy']:.1%}. "
                    "This is the percentage of test records classified correctly."
                ),
                (
                    f"For one test record, the actual category was "
                    f"'{model_result['sample_actual']}' and the predicted category "
                    f"was '{model_result['sample_prediction']}'."
                ),
                "",
                "4. Business decision",
                (
                    f"The predicted {target_column} category can help teams prioritize "
                    "high-risk or low-performance records, focus resources where they "
                    "are most useful, and act before undesirable outcomes occur. "
                    "Important decisions should still be reviewed by a person."
                ),
            ]
        )

    lines.extend(
        [
            "",
            "5. Important note",
            (
                "The score measures performance on this report's test data. "
                "Future accuracy depends on data quality and whether new data follows "
                "similar patterns. Retrain the model when the business changes."
            ),
        ]
    )
    return "\n".join(lines)


def predict_new_record(
    model_bundle: dict[str, Any],
    new_record: dict[str, Any],
) -> Any:
    """Predict the target for one new report record."""

    raw_data = pd.DataFrame([new_record])
    prepared_data, _ = prepare_feature_data(
        raw_data,
        model_bundle["original_feature_columns"],
        model_bundle["date_columns"],
    )
    prepared_data = prepared_data.reindex(
        columns=model_bundle["prepared_feature_columns"]
    )

    raw_prediction = model_bundle["pipeline"].predict(prepared_data)[0]
    if model_bundle["problem_type"] == "classification":
        encoder: LabelEncoder = model_bundle["target_encoder"]
        return str(encoder.inverse_transform([int(raw_prediction)])[0])
    return float(raw_prediction)


def analyze_report(
    data: pd.DataFrame,
    target_column: str,
    output_directory: Path,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Run the complete machine learning and reporting workflow."""

    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found. "
            f"Available columns: {', '.join(data.columns)}"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    cleaned_data, cleaning_details = clean_dataset(data, target_column)
    if len(cleaned_data) < 20:
        raise ValueError("At least 20 usable rows are recommended for this project.")

    ignored_columns: list[str] = []
    if feature_columns is None:
        feature_columns, ignored_columns = find_default_features(
            cleaned_data,
            target_column,
        )
    else:
        missing_features = [
            column for column in feature_columns if column not in cleaned_data.columns
        ]
        if missing_features:
            raise ValueError(
                "These selected features were not found: "
                + ", ".join(missing_features)
            )
        feature_columns = [
            column for column in feature_columns if column != target_column
        ]

    if not feature_columns:
        raise ValueError("Select at least one input feature.")

    target = cleaned_data[target_column].copy()
    problem_type = detect_problem_type(target)
    features, date_columns = prepare_feature_data(cleaned_data, feature_columns)

    print("\n" + "=" * 72)
    print(f"ANALYSIS FOR TARGET: {target_column}")
    print("=" * 72)
    print(f"Detected problem type: {problem_type.title()}")
    print(f"Selected features: {feature_columns}")
    if ignored_columns:
        print(f"Automatically ignored columns: {ignored_columns}")
    print(f"Training rows: approximately {int(len(cleaned_data) * 0.8)}")
    print(f"Testing rows: approximately {len(cleaned_data) - int(len(cleaned_data) * 0.8)}")

    create_target_distribution_chart(
        target,
        target_column,
        problem_type,
        output_directory,
    )
    create_correlation_chart(
        features,
        target,
        target_column,
        output_directory,
    )

    if problem_type == "regression":
        model_result = run_regression_analysis(
            features,
            target,
            output_directory,
        )
    else:
        if target.nunique() < 2:
            raise ValueError("A classification target needs at least two categories.")
        model_result = run_classification_analysis(
            features,
            target,
            output_directory,
        )

    importance = get_feature_importance(model_result["best_pipeline"])
    create_feature_importance_chart(importance, output_directory)

    summary = create_analysis_summary(
        target_column,
        problem_type,
        cleaned_data,
        feature_columns,
        ignored_columns,
        cleaning_details,
        model_result,
        importance,
    )

    # Save all useful outputs for use in a report or presentation.
    cleaned_data.to_csv(output_directory / "cleaned_data.csv", index=False)
    model_result["metrics"].to_csv(
        output_directory / "model_metrics.csv",
        index=False,
    )
    model_result["predictions"].to_csv(
        output_directory / "test_predictions.csv",
        index=False,
    )
    importance.to_csv(
        output_directory / "feature_importance.csv",
        index=False,
    )
    (output_directory / "analysis_summary.txt").write_text(
        summary,
        encoding="utf-8",
    )

    if problem_type == "classification":
        (output_directory / "classification_report.txt").write_text(
            model_result["classification_report"],
            encoding="utf-8",
        )

    model_bundle = {
        "pipeline": model_result["best_pipeline"],
        "problem_type": problem_type,
        "target_column": target_column,
        "target_encoder": model_result.get("target_encoder"),
        "original_feature_columns": feature_columns,
        "prepared_feature_columns": features.columns.tolist(),
        "date_columns": date_columns,
    }
    with (output_directory / "trained_model.pkl").open("wb") as model_file:
        pickle.dump(model_bundle, model_file)

    print("\nModel comparison:")
    print(model_result["metrics"].round(4).to_string(index=False))
    print(f"\nBest model: {model_result['best_model_name']}")

    if problem_type == "classification":
        print("\nClassification report:")
        print(model_result["classification_report"])

    print("\nSample test predictions:")
    print(model_result["predictions"].head(10).to_string(index=False))
    print("\n" + summary)
    print(f"\nFiles saved in: {output_directory.resolve()}")

    return {
        "problem_type": problem_type,
        "model_bundle": model_bundle,
        "model_result": model_result,
        "summary": summary,
        "importance": importance,
        "cleaned_data": cleaned_data,
    }


def parse_feature_list(feature_text: str | None) -> list[str] | None:
    """Convert a comma-separated feature argument into a Python list."""

    if not feature_text:
        return None
    return [column.strip() for column in feature_text.split(",") if column.strip()]


def parse_prediction_values(value_text: str) -> dict[str, Any]:
    """Parse PowerShell-friendly key=value pairs for a new prediction."""

    record: dict[str, Any] = {}
    for item in value_text.split(","):
        if "=" not in item:
            raise ValueError(
                "Each prediction value must use Column=Value format."
            )

        column, raw_value = item.split("=", 1)
        column = column.strip()
        raw_value = raw_value.strip()
        if not column:
            raise ValueError("A prediction column name cannot be empty.")

        # Convert common numeric and logical values while keeping normal text.
        lowered_value = raw_value.lower()
        if lowered_value in {"true", "false"}:
            value: Any = lowered_value == "true"
        elif lowered_value in {"none", "null", "nan", ""}:
            value = None
        else:
            try:
                value = float(raw_value)
                if value.is_integer():
                    value = int(value)
            except ValueError:
                value = raw_value

        record[column] = value

    return record


def parse_arguments() -> argparse.Namespace:
    """Read command-line options."""

    parser = argparse.ArgumentParser(
        description="Analyze CSV/Excel reports and create AI predictions."
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Path to a CSV, XLSX, or XLSM report file.",
    )
    parser.add_argument(
        "--target",
        help="Column to predict. If omitted, the last column is used.",
    )
    parser.add_argument(
        "--features",
        help="Optional comma-separated input columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Directory for charts, reports, predictions, and the saved model.",
    )
    prediction_group = parser.add_mutually_exclusive_group()
    prediction_group.add_argument(
        "--predict-json",
        help='Optional new record, for example: \'{"Sales": 90000}\'.',
    )
    prediction_group.add_argument(
        "--predict-values",
        help=(
            "PowerShell-friendly new record, for example: "
            '"Sales=90000,Department=Sales".'
        ),
    )
    return parser.parse_args()


def run_sample_demonstration(output_directory: Path) -> None:
    """Generate sample data and demonstrate regression and classification."""

    create_sample_business_dataset(SAMPLE_DATA_FILE)
    sample_data = load_report_data(SAMPLE_DATA_FILE)
    display_dataset_summary(sample_data)

    regression_result = analyze_report(
        data=sample_data,
        target_column="Profit",
        output_directory=output_directory / "regression_profit",
        feature_columns=[
            "Date",
            "Department",
            "Sales",
            "Expenses",
            "Customer_Count",
            "Performance_Score",
        ],
    )

    classification_result = analyze_report(
        data=sample_data,
        target_column="Status",
        output_directory=output_directory / "classification_status",
        feature_columns=[
            "Date",
            "Department",
            "Sales",
            "Expenses",
            "Profit",
            "Customer_Count",
            "Performance_Score",
            "Risk_Level",
        ],
    )

    new_business_record = {
        "Date": "2026-07-01",
        "Department": "Sales",
        "Sales": 112000,
        "Expenses": 72000,
        "Profit": 40000,
        "Customer_Count": 420,
        "Performance_Score": 82,
        "Risk_Level": "Low",
    }

    predicted_profit = predict_new_record(
        regression_result["model_bundle"],
        new_business_record,
    )
    predicted_status = predict_new_record(
        classification_result["model_bundle"],
        new_business_record,
    )

    sample_result_text = (
        "SAMPLE NEW-RECORD PREDICTION\n"
        + "=" * 72
        + "\n"
        + f"Input record: {json.dumps(new_business_record, indent=2)}\n"
        + f"Predicted Profit: {predicted_profit:.2f}\n"
        + f"Predicted Status: {predicted_status}\n"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "sample_new_prediction.txt").write_text(
        sample_result_text,
        encoding="utf-8",
    )
    print("\n" + sample_result_text)


def main() -> None:
    """Run the sample project or analyze a user-provided report."""

    arguments = parse_arguments()

    if arguments.file is None:
        run_sample_demonstration(arguments.output)
        return

    report_data = load_report_data(arguments.file)
    display_dataset_summary(report_data)
    target_column = arguments.target or str(report_data.columns[-1])

    if arguments.target is None:
        print(
            f"\nNo --target was supplied, so the last column "
            f"'{target_column}' will be predicted."
        )

    result = analyze_report(
        data=report_data,
        target_column=target_column,
        output_directory=arguments.output,
        feature_columns=parse_feature_list(arguments.features),
    )

    if arguments.predict_json or arguments.predict_values:
        if arguments.predict_json:
            try:
                new_record = json.loads(arguments.predict_json)
            except json.JSONDecodeError as error:
                raise ValueError(
                    "The --predict-json value is not valid JSON. "
                    "On PowerShell, use --predict-values instead."
                ) from error
        else:
            new_record = parse_prediction_values(arguments.predict_values)

        prediction = predict_new_record(result["model_bundle"], new_record)
        print(f"\nPrediction for the new record: {prediction}")


if __name__ == "__main__":
    main()
