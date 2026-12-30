# Customer Churn Prediction

A reproducible exploratory and predictive analysis of the IBM Telco Customer Churn sample. The project examines which customer attributes are associated with churn and compares three standard classifiers on a held-out test set.

## Dataset

The source CSV contains 7,043 customer records and 21 columns. The target is `Churn`, and 26.5% of records are marked as churned.

Source: [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

## Reproducible workflow

The [analysis notebook](churn_analysis.ipynb) performs the following steps:

1. Removes `customerID`, converts `TotalCharges` to numeric form, and assigns zero to the 11 blank values.
2. Encodes the target as a binary integer and summarizes churn by contract, internet service, payment method, and tenure band.
3. Applies preprocessing inside model pipelines: standardization for numeric features and one-hot encoding for categorical features.
4. Uses an 80/20 stratified split and 5-fold stratified cross-validation to compare candidate models.
5. Evaluates the selected gradient boosting model once on held-out test data.
6. Estimates feature influence with permutation importance.

Fixed random seeds are used for the split, cross-validation folds, and random forest model. Preprocessing is fit only within cross-validation folds or training data.

## Model comparison

| Model | 5-fold cross-validation ROC-AUC |
|---|---:|
| Logistic regression | 0.846 +/- 0.013 |
| Random forest | 0.845 +/- 0.009 |
| Gradient boosting | 0.848 +/- 0.013 |

Gradient boosting had the highest mean cross-validation score. Its held-out test ROC-AUC was 0.843. The difference between candidates is small, so logistic regression remains a reasonable alternative when simplicity and interpretability are priorities.

| Decision threshold | Recall | Precision |
|---|---:|---:|
| 0.5 | 52% | 67% |
| 0.3 | 75% | 53% |

Threshold selection is a business decision. Lowering the threshold identifies more likely churners, but also produces more false alerts. The 0.3 threshold is shown only to illustrate this tradeoff.

## Observed patterns

![Churn rates by category](images/churn_by_category.png)

- Month-to-month customers had a 42.7% churn rate, compared with 2.8% for two-year contracts.
- Churn was 47.4% among customers with 0-12 months of tenure and 9.5% among customers with 49-72 months of tenure.
- Fiber optic customers had a 41.9% churn rate, and electronic-check customers had a 45.3% churn rate.

![Permutation feature importance](images/feature_importance.png)

Contract and tenure had the largest measured effects on held-out ROC-AUC. These results describe model reliance and associations, not causal effects.

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name customer-churn-prediction
jupyter notebook churn_analysis.ipynb
```

Select **Python (Customer Churn)** as the notebook kernel when prompted.

## Project files

- `churn_analysis.ipynb`: analysis, model training, evaluation, and plots
- `data/Telco-Customer-Churn.csv`: input dataset
- `images/`: generated analysis charts
- `requirements.txt`: project dependencies

## Limitations

- This is a cross-sectional sample without dates, so the analysis does not measure performance on future customer behavior.
- The observed threshold metrics do not account for the real cost of a lost customer or a retention offer.
- Feature relationships may reflect correlations in the sample and should not be interpreted as causal.
- The held-out test set was not used for threshold tuning.
