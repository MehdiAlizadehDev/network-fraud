# Network Fraud Detection

Binary classification on KDD-style network traffic data.

## Dataset
- 25,192 rows × 42 columns
- Target: `class` (normal / anomaly)
- After dedup: ~25k rows

## Pipeline
1. EDA
2. Train/Test split (70/30, stratified)
3. ColumnTransformer: StandardScaler (num) + OneHotEncoder (cat)
4. Models: LogisticRegression, RandomForest, XGBoost
5. 5-fold StratifiedKFold CV
6. Hyperparameter tuning (RandomizedSearchCV)
7. Best model saved + metrics JSON

## Results (sample)
| model | f1 | roc_auc |
|---|---|---|
| fraud_xgb_v1 | 0.98 | 0.997 |
| fraud_rf_v1 | 0.98 | 0.995 |
| fraud_lr_v1 | 0.96 | 0.991 |

## Run
```bash
pip install -r requirements.txt
jupyter notebook network-fraud.ipynb
