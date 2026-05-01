"""
End-to-End ML Pipeline
Full pipeline: data generation → EDA → feature engineering → model training → evaluation → prediction.
This is the standalone script version. See notebooks/ml_pipeline.ipynb for the annotated version.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
import os

sns.set_theme(style="whitegrid")
OUT = os.path.dirname(os.path.abspath(__file__))

# ── STEP 1: DATA GENERATION ────────────────────────────────────────────────────

def generate_data(n_per_genre: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profiles = {
        "Action":       {"na": 0.70, "eu": 0.50, "jp": 0.20},
        "Sports":       {"na": 0.60, "eu": 0.60, "jp": 0.30},
        "Shooter":      {"na": 0.80, "eu": 0.50, "jp": 0.10},
        "Role-Playing": {"na": 0.30, "eu": 0.30, "jp": 0.80},
        "Platform":     {"na": 0.55, "eu": 0.40, "jp": 0.50},
        "Racing":       {"na": 0.50, "eu": 0.60, "jp": 0.20},
        "Fighting":     {"na": 0.50, "eu": 0.30, "jp": 0.60},
        "Simulation":   {"na": 0.40, "eu": 0.55, "jp": 0.25},
        "Strategy":     {"na": 0.40, "eu": 0.55, "jp": 0.15},
        "Adventure":    {"na": 0.40, "eu": 0.40, "jp": 0.40},
    }
    rows = []
    for genre, p in profiles.items():
        na = np.abs(rng.normal(p["na"], 0.18, n_per_genre))
        eu = np.abs(rng.normal(p["eu"], 0.18, n_per_genre))
        jp = np.abs(rng.normal(p["jp"], 0.18, n_per_genre))
        other = np.abs(rng.normal(0.10, 0.05, n_per_genre))
        for i in range(n_per_genre):
            rows.append({
                "Genre": genre,
                "NA_Sales": round(na[i], 3),
                "EU_Sales": round(eu[i], 3),
                "JP_Sales": round(jp[i], 3),
                "Other_Sales": round(other[i], 3),
                "Global_Sales": round(na[i] + eu[i] + jp[i] + other[i], 3),
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


# ── STEP 2: EDA ────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame):
    print("\n── STEP 2: EDA ──────────────────────────────")
    print(f"Shape       : {df.shape}")
    print(f"Nulls       :\n{df.isnull().sum()}")
    print(f"\nNumeric stats:\n{df.describe().round(3)}")
    print(f"\nClass balance:\n{df['Genre'].value_counts()}")

    # Sales distribution by genre
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col in zip(axes, ["NA_Sales", "EU_Sales", "JP_Sales"]):
        genre_means = df.groupby("Genre")[col].mean().sort_values(ascending=False)
        sns.barplot(x=genre_means.values, y=genre_means.index,
                    hue=genre_means.index, palette="Set2", legend=False, ax=ax)
        ax.set_title(f"Mean {col} by Genre")
        ax.set_xlabel("Avg Sales (M)")
    plt.suptitle("Regional Sales Averages by Genre", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eda_regional_means.png"), dpi=150)
    plt.close()
    print("Saved: eda_regional_means.png")

    # Correlation heatmap
    corr = df[["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eda_correlation.png"), dpi=150)
    plt.close()
    print("Saved: eda_correlation.png")


# ── STEP 3: FEATURE ENGINEERING ───────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── STEP 3: FEATURE ENGINEERING ─────────────")
    df = df.copy()
    # Ratio features capture regional preference signal
    df["JP_NA_Ratio"] = df["JP_Sales"] / (df["NA_Sales"] + 0.01)
    df["EU_NA_Ratio"] = df["EU_Sales"] / (df["NA_Sales"] + 0.01)
    df["JP_Global_Pct"] = df["JP_Sales"] / (df["Global_Sales"] + 0.01)
    df["NA_Global_Pct"] = df["NA_Sales"] / (df["Global_Sales"] + 0.01)
    print(f"Features after engineering: {df.shape[1]} columns")
    print("New features: JP_NA_Ratio, EU_NA_Ratio, JP_Global_Pct, NA_Global_Pct")
    return df


# ── STEP 4: TRAIN / TEST SPLIT ─────────────────────────────────────────────────

def split_data(df: pd.DataFrame):
    print("\n── STEP 4: TRAIN/TEST SPLIT ─────────────────")
    feature_cols = [
        "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales",
        "JP_NA_Ratio", "EU_NA_Ratio", "JP_Global_Pct", "NA_Global_Pct",
    ]
    le = LabelEncoder()
    X = df[feature_cols].values
    y = le.fit_transform(df["Genre"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Classes: {len(le.classes_)}")
    return X_train, X_test, y_train, y_test, le, feature_cols


# ── STEP 5: MODEL TRAINING + HYPERPARAMETER TUNING ────────────────────────────

def train_model(X_train, y_train):
    print("\n── STEP 5: TRAINING + TUNING ────────────────")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=42)),
    ])
    param_grid = {
        "clf__n_estimators": [50, 100],
        "clf__max_depth": [None, 10, 20],
    }
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    print(f"Best params : {grid.best_params_}")
    print(f"Best CV acc : {grid.best_score_:.4f}")
    return grid.best_estimator_


# ── STEP 6: EVALUATION ────────────────────────────────────────────────────────

def evaluate(model, X_train, X_test, y_train, y_test, le, feature_cols):
    print("\n── STEP 6: EVALUATION ───────────────────────")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

    print(f"Test Accuracy : {acc:.4f}")
    print(f"CV Accuracy   : {cv.mean():.4f} ± {cv.std():.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
    ax.set_title(f"Confusion Matrix (Test Acc: {acc:.3f})", fontsize=13)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eval_confusion_matrix.png"), dpi=150)
    plt.close()
    print("Saved: eval_confusion_matrix.png")

    # Feature importance
    rf = model.named_steps["clf"]
    fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=fi.values, y=fi.index, hue=fi.index, palette="viridis", legend=False, ax=ax)
    ax.set_title("Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eval_feature_importance.png"), dpi=150)
    plt.close()
    print("Saved: eval_feature_importance.png")

    return acc


# ── STEP 7: PREDICTION DEMO ───────────────────────────────────────────────────

def predict_demo(model, le):
    print("\n── STEP 7: PREDICTION DEMO ──────────────────")
    # Known profile examples
    examples = pd.DataFrame([
        {"NA_Sales": 0.8, "EU_Sales": 0.5, "JP_Sales": 0.1, "Other_Sales": 0.1, "Global_Sales": 1.5,
         "JP_NA_Ratio": 0.125, "EU_NA_Ratio": 0.625, "JP_Global_Pct": 0.067, "NA_Global_Pct": 0.533, "expected": "Shooter"},
        {"NA_Sales": 0.3, "EU_Sales": 0.3, "JP_Sales": 0.8, "Other_Sales": 0.1, "Global_Sales": 1.5,
         "JP_NA_Ratio": 2.667, "EU_NA_Ratio": 1.0,   "JP_Global_Pct": 0.533, "NA_Global_Pct": 0.2,   "expected": "Role-Playing"},
        {"NA_Sales": 0.6, "EU_Sales": 0.6, "JP_Sales": 0.3, "Other_Sales": 0.1, "Global_Sales": 1.6,
         "JP_NA_Ratio": 0.5,  "EU_NA_Ratio": 1.0,   "JP_Global_Pct": 0.1875,"NA_Global_Pct": 0.375, "expected": "Sports"},
    ])
    feature_cols = [
        "NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales",
        "JP_NA_Ratio", "EU_NA_Ratio", "JP_Global_Pct", "NA_Global_Pct",
    ]
    X_demo = examples[feature_cols].values
    preds = le.inverse_transform(model.predict(X_demo))
    for i, (pred, expected) in enumerate(zip(preds, examples["expected"])):
        status = "✓" if pred == expected else "✗"
        print(f"  Example {i+1}: predicted={pred:15s} expected={expected:15s} {status}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("END-TO-END ML PIPELINE")
    print("=" * 50)

    print("\n── STEP 1: DATA GENERATION ──────────────────")
    df = generate_data(n_per_genre=300)
    print(f"Generated {len(df)} samples across {df['Genre'].nunique()} genres")

    run_eda(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, le, feature_cols = split_data(df)
    model = train_model(X_train, y_train)
    acc = evaluate(model, X_train, X_test, y_train, y_test, le, feature_cols)
    predict_demo(model, le)

    print(f"\n{'='*50}")
    print(f"Pipeline complete. Final test accuracy: {acc:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
