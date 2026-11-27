# Ames Housing: House Sale Price Prediction

Machine Learning course assignment (Mansoura University, Faculty of Computer Science & Engineering).
Predicts `SalePrice` on the Ames Housing dataset and compares SVR with Ridge, Lasso and Elastic Net.

## What the notebook does
- Data cleaning: structural vs true missing values, duplicates, outliers, feature classification
- EDA: target skew, correlations, neighborhoods, time trends, key features
- Leakage-free scikit-learn pipelines (split first, all fitting inside `Pipeline` / `ColumnTransformer`)
- Log-transformed target, metrics reported in USD (MAE, MSE, RMSE, R2)
- GridSearchCV tuning with a documented search space
- Overfitting analysis, permutation importance, summary table

## Results (test set, USD)
| Model | MAE | RMSE | R2 |
|---|---|---|---|
| SVR (tuned) | 12,454 | 17,871 | 0.942 |
| Lasso | 13,281 | 18,611 | 0.937 |
| Elastic Net | 13,307 | 18,664 | 0.937 |
| Ridge | 13,514 | 19,097 | 0.934 |

## How to run
Open `Abdelsalam_Ahmed_Ames_Housing_ML.ipynb` in Jupyter or Google Colab and choose Run All.
The data is downloaded from OpenML automatically (`fetch_openml(name="house_prices")`), so no files are needed.
Requires: pandas, numpy, matplotlib, seaborn, scipy, scikit-learn.
