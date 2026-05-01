# End-to-End ML Pipeline

Complete machine learning pipeline from raw data to predictions, demonstrating every stage of a real ML workflow.

## Pipeline Stages

```
Step 1: Data Generation   → synthetic dataset with realistic distributions
Step 2: EDA               → visual exploration, correlation analysis
Step 3: Feature Engineering → derived ratio features that improve accuracy
Step 4: Train/Test Split  → stratified 80/20 split
Step 5: Model Training    → GridSearchCV hyperparameter tuning
Step 6: Evaluation        → accuracy, CV score, confusion matrix, feature importance
Step 7: Prediction Demo   → live inference on new examples
```

## What This Shows

- Full ML workflow in one place — what TCS calls "design, train, optimize, deploy"
- `GridSearchCV` for hyperparameter tuning
- `Pipeline` for reproducible preprocessing + model chaining
- Feature engineering that actually improves model performance
- Proper evaluation: test accuracy + cross-validation (not just training accuracy)
- Readable, documented, production-style Python

## Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python pipeline.py
```

## Charts Generated

| File | What It Shows |
|------|--------------|
| `eda_regional_means.png` | Regional sales averages per genre |
| `eda_correlation.png` | Feature correlation matrix |
| `eval_confusion_matrix.png` | Final model prediction breakdown |
| `eval_feature_importance.png` | Top predictive features |

## Key Result

Engineered ratio features (JP/NA ratio, EU/NA ratio) are the strongest predictors — more informative than raw sales numbers. This mirrors real ML work where domain-driven feature engineering outperforms raw data.
