
# ============================================================
# BANKING CAMPAIGN RESPONSE PREDICTION
# COMPLETE MACHINE LEARNING PROJECT
# ============================================================

# ============================================================
# 1. DATA ANALYSIS
# ============================================================

# 1.1 Import Libraries

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42

# Support both VS Code terminal and notebook display
try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value)

print("Libraries imported successfully!")


# 1.2 Load Dataset

# Automatically find the folder containing bank.py
BASE_DIR = Path(__file__).resolve().parent

# Dataset is in the same ML folder
DATA_PATH = BASE_DIR / "bank-full.csv"

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place bank-full.csv in the same folder as bank.py."
    )

df = pd.read_csv(DATA_PATH, sep=";")

print("\nDataset loaded successfully!")
print("Dataset Shape:", df.shape)

display(df.head())


# 1.3 Dataset Information

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
display(df.dtypes.to_frame("Data Type"))

print("\nMissing Values:")
display(df.isnull().sum().to_frame("Missing Values"))

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nNumerical Summary:")
display(df.describe())

print("\nTarget Distribution:")
display(df["y"].value_counts().to_frame("Count"))

print("\nTarget Percentage:")
display(
    (df["y"].value_counts(normalize=True) * 100)
    .round(2)
    .to_frame("Percentage")
)


# 1.4 Identify Data Types

categorical_columns_eda = df.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns_eda = df.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns_eda)

print("\nNumerical Columns:")
print(numerical_columns_eda)



# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

# 2.1 Remove Unnecessary Columns

data = df.copy()

# Duration is removed because it is not known before a call
if "duration" in data.columns:
    data = data.drop(columns=["duration"])

print("\nDuration column removed.")

print("Remaining Columns:")
print(data.columns.tolist())


# 2.2 Separate Input and Target

X = data.drop(columns=["y"])

y = data["y"].map({
    "no": 0,
    "yes": 1
})

if y.isna().any():
    raise ValueError("Unexpected values found in target column.")

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

display(
    y.value_counts()
    .rename(index={0: "No", 1: "Yes"})
    .to_frame("Count")
)


# 2.3 Identify Numerical and Categorical Columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    exclude=["object"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)


# 2.4 Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# 2.5 Numerical Preprocessing

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 2.6 Categorical Preprocessing

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# 2.7 Combine Preprocessing Pipelines

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numerical_columns),
        ("categorical", categorical_transformer, categorical_columns)
    ]
)

print("\nPreprocessing Pipeline Created Successfully!")


# ============================================================
# 3. MODEL TRAINING
# ============================================================

# 3.1 Define Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        min_samples_leaf=10,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        n_jobs=1,
        random_state=RANDOM_STATE
    )
}


# 3.2 Cross-Validation Setup

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

trained_models = {}
results = []


# 3.3 Train Baseline Models

for model_name, estimator in models.items():

    print("\nTraining:", model_name)

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", estimator)
    ])

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)

    trained_models[model_name] = pipeline

    results.append({
        "Model": model_name,
        "CV_PR_AUC": cv_scores.mean(),
        "CV_STD": cv_scores.std()
    })

    print(
        "Cross Validation PR-AUC:",
        round(cv_scores.mean(), 4)
    )

print("\nBaseline Model Training Completed!")


# 3.4 Create Random Forest Pipeline

rf_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])


# 3.5 Hyperparameter Search Space

param_grid = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"],
    "model__class_weight": [
        "balanced",
        "balanced_subsample"
    ]
}


# 3.6 Randomized Search

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_grid,
    n_iter=15,
    scoring="average_precision",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("\nStarting Random Forest Hyperparameter Tuning...")

random_search.fit(X_train, y_train)

tuned_rf_model = random_search.best_estimator_

print("\nTuning Completed!")

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross Validation PR-AUC:")
print(round(random_search.best_score_, 4))


# 3.7 Add Tuned Random Forest

trained_models["Random Forest (Tuned)"] = tuned_rf_model

results.append({
    "Model": "Random Forest (Tuned)",
    "CV_PR_AUC": random_search.best_score_,
    "CV_STD": random_search.cv_results_[
        "std_test_score"
    ][random_search.best_index_]
})


# 3.8 Compare All Models

model_comparison = pd.DataFrame(results)

model_comparison = model_comparison.sort_values(
    "CV_PR_AUC",
    ascending=False
).reset_index(drop=True)

print("\nFinal Model Comparison:")

display(model_comparison.round(4))


# 3.9 Select Best Model

best_model_name = model_comparison.loc[0, "Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

print(
    "Best Cross Validation PR-AUC:",
    round(model_comparison.loc[0, "CV_PR_AUC"], 4)
)


# ============================================================
# 4. MODEL EVALUATION
# ============================================================

# 4.1 Predict Test Data & Optimize Classification Threshold

y_probability = best_model.predict_proba(X_test)[:, 1]

prec_curve, rec_curve, thresh_curve = precision_recall_curve(y_test, y_probability)
f1_curve = (2 * prec_curve[:-1] * rec_curve[:-1]) / np.maximum(
    prec_curve[:-1] + rec_curve[:-1], 1e-12
)
best_thresh_idx = int(np.argmax(f1_curve))
optimal_threshold = round(float(thresh_curve[best_thresh_idx]), 2)

threshold_rows = []
for t in sorted(set([0.30, 0.40, optimal_threshold, 0.50, 0.60, 0.70, 0.80])):
    t_pred = (y_probability >= t).astype(int)
    threshold_rows.append({
        "Threshold": round(float(t), 2),
        "Accuracy": accuracy_score(y_test, t_pred),
        "Precision": precision_score(y_test, t_pred, zero_division=0),
        "Recall": recall_score(y_test, t_pred, zero_division=0),
        "F1_Score": f1_score(y_test, t_pred, zero_division=0),
        "Selected": "Optimal (Max F1)" if round(float(t), 2) == optimal_threshold else "",
    })

threshold_comparison = pd.DataFrame(threshold_rows)
threshold_comparison.to_csv(BASE_DIR / "threshold_comparison.csv", index=False)

print(f"\nOptimal F1 Threshold: {optimal_threshold:.2f}")
display(threshold_comparison.round(4))

y_pred = (y_probability >= optimal_threshold).astype(int)

print("\nTest Predictions Completed!")


# 4.2 Evaluation Metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

evaluation_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "PR-AUC",
        "ROC-AUC",
        "Optimal Threshold"
    ],

    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        pr_auc,
        roc_auc,
        optimal_threshold
    ]
})

evaluation_metrics.to_csv(BASE_DIR / "evaluation_metrics.csv", index=False)

print("\nFinal Evaluation Metrics:")

display(evaluation_metrics.round(4))


# 4.3 Classification Report

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Subscription",
            "Subscription"
        ],
        zero_division=0
    )
)


# 4.4 Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Subscription",
        "Subscription"
    ]
)

cm_display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()


# 4.5 ROC Curve

RocCurveDisplay.from_predictions(
    y_test,
    y_probability,
    name=best_model_name
)

plt.title("ROC Curve")
plt.tight_layout()
plt.show()


# 4.6 Precision-Recall Curve

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_probability,
    name=best_model_name
)

plt.title("Precision-Recall Curve")
plt.tight_layout()
plt.show()


# 4.7 Customer Prioritization

evaluation_results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "probability": y_probability
})

evaluation_results = evaluation_results.sort_values(
    "probability",
    ascending=False
).reset_index(drop=True)

print("\nTop 10 Customers:")

display(evaluation_results.head(10))


# 4.8 Top 10% Subscription Rate

total_customers = len(evaluation_results)

top_n = max(
    1,
    int(np.ceil(total_customers * 0.10))
)

top_customers = evaluation_results.head(top_n)

overall_subscription_rate = (
    evaluation_results["actual"].mean()
)

top_10_percent_rate = (
    top_customers["actual"].mean()
)

print("\nTotal Test Customers:", total_customers)

print("Top 10% Customers:", top_n)

print(
    "Overall Subscription Rate:",
    round(overall_subscription_rate * 100, 2),
    "%"
)

print(
    "Top 10% Subscription Rate:",
    round(top_10_percent_rate * 100, 2),
    "%"
)


# 4.9 Calculate Lift

if overall_subscription_rate > 0:

    lift = (
        top_10_percent_rate /
        overall_subscription_rate
    )

else:
    lift = np.nan

print("\nTop 10% Lift:", round(lift, 2))


# # 4.10 Visualize Customer Prioritization

# lift_data = pd.DataFrame({
#     "Customer Group": [
#         "Overall Customers",
#         "Top 10% Customers"
#     ],

#     "Subscription Rate": [
#         overall_subscription_rate * 100,
#         top_10_percent_rate * 100
#     ]
# })

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     data=lift_data,
#     x="Customer Group",
#     y="Subscription Rate"
# )

# plt.title("Overall vs Top 10% Subscription Rate")
# plt.ylabel("Subscription Rate (%)")
# plt.xlabel("Customer Group")

# plt.tight_layout()
# plt.show()


# ============================================================
# 4.11 Save Best Model (Automatically saves to Backend too!)
# ============================================================

from pathlib import Path
import joblib

# 1. Save inside ML folder
ML_MODEL_DIR = Path(__file__).resolve().parent / "models"
ML_MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_artifact = {
    "model": best_model,
    "model_name": best_model_name,
    "feature_columns": X.columns.tolist(),
    "optimal_threshold": optimal_threshold,
    "target_mapping": {"no": 0, "yes": 1}
}

# Save in ML/models
joblib.dump(model_artifact, ML_MODEL_DIR / "best_model.pkl")
print("Saved model in ML folder: models/best_model.pkl")

# 2. ALSO save directly into MySQL_Backend/models!
BACKEND_MODEL_DIR = Path(__file__).resolve().parent.parent / "MySQL_Backend" / "models"
BACKEND_MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model_artifact, BACKEND_MODEL_DIR / "best_model.pkl")
print("Successfully synced model directly to MySQL_Backend: MySQL_Backend/models/best_model.pkl")


# ============================================================
# 5. CUSTOMER PREDICTION
# ============================================================

# 5.1 Load Saved Model

artifact = joblib.load(
    ML_MODEL_DIR / "best_model.pkl"
)

loaded_model = artifact["model"]

feature_columns = artifact["feature_columns"]
loaded_threshold = float(artifact.get("optimal_threshold", 0.48))

print("\nSaved Model Loaded Successfully!")

print("Selected Model:", artifact["model_name"])
print("Optimal Threshold:", loaded_threshold)


# 5.2 Customer Prediction Function

def predict_customers(new_customers, threshold=loaded_threshold):

    if not isinstance(new_customers, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    missing_columns = [
        col for col in feature_columns
        if col not in new_customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if new_customers.empty:
        raise ValueError("No customer records provided.")

    customer_data = new_customers[
        feature_columns
    ].copy()

    probabilities = loaded_model.predict_proba(
        customer_data
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results_df = new_customers.copy()

    results_df["Subscription_Probability"] = (
        probabilities * 100
    ).round(2)

    results_df["Predicted_Subscription"] = np.where(
        predictions == 1,
        "Yes",
        "No"
    )

    results_df = results_df.sort_values(
        "Subscription_Probability",
        ascending=False
    ).reset_index(drop=True)

    total = len(results_df)

    high_count = max(
        1,
        int(np.ceil(total * 0.10))
    )

    medium_count = int(
        np.ceil(total * 0.30)
    )

    results_df["Customer_Rank"] = np.arange(
        1,
        total + 1
    )

    def assign_priority(rank):

        if rank <= high_count:
            return "High"

        elif rank <= medium_count:
            return "Medium"

        else:
            return "Low"

    results_df["Priority"] = (
        results_df["Customer_Rank"].apply(
            assign_priority
        )
    )

    return results_df


# 5.3 Create Customer Input Template

template = pd.DataFrame(
    columns=feature_columns
)

template.to_csv(
    BASE_DIR / "new_customers_template.csv",
    index=False
)

print("\nCustomer Input Template Created!")

print("File: new_customers_template.csv")


# 5.4 Predict New Customers

NEW_CUSTOMER_PATH = BASE_DIR / "new_customers.csv"

if NEW_CUSTOMER_PATH.exists():

    new_customers = pd.read_csv(
        NEW_CUSTOMER_PATH,
        sep=None,
        engine="python"
    )

    prediction_results = predict_customers(
        new_customers
    )

    print("\nCustomer Predictions Completed!")

    display(prediction_results)

    prediction_results.to_csv(
        BASE_DIR / "customer_predictions.csv",
        index=False
    )

    print("\nPredictions Saved: customer_predictions.csv")

else:

    print("\nnew_customers.csv not found.")

    print(
        "Fill new_customers_template.csv, "
        "save it as new_customers.csv, "
        "and execute the program again."
    )


# 5.5 Test Using Existing Customer

sample_customer = X_test.iloc[[0]].copy()

sample_prediction = predict_customers(
    sample_customer
)

print("\nSample Customer Prediction:")

display(
    sample_prediction[
        [
            "Subscription_Probability",
            "Predicted_Subscription",
            "Customer_Rank",
            "Priority"
        ]
    ]
)


# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\n" + "=" * 60)

print("BANKING CAMPAIGN RESPONSE PREDICTION")

print("MACHINE LEARNING PROJECT COMPLETED!")

print("=" * 60)

print("\nSelected Best Model:", best_model_name)

print("Test PR-AUC:", round(pr_auc, 4))

print("Test ROC-AUC:", round(roc_auc, 4))

print("Top 10% Lift:", round(lift, 2))

print("\nGenerated Files:")

print("1. models/best_model.pkl")
print("2. model_comparison.csv")
print("3. evaluation_metrics.csv")
print("4. new_customers_template.csv")
print("5. customer_predictions.csv (if input exists)")
from pathlib import Path
import shutil

source = Path("ML/models/best_model.pkl")
destination = Path("MySQL_Backend/models/best_model.pkl")

destination.parent.mkdir(parents=True, exist_ok=True)

shutil.copy2(source, destination)

print("Model copied successfully!")
print("Destination:", destination.resolve())