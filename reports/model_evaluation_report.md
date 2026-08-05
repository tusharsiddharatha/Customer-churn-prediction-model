# Model Evaluation Report — Customer Churn Prediction

Dataset: Telco Customer Churn (7,043 customers, 20 features)
Source: https://github.com/IBM/telco-customer-churn-on-icp4d

Train/Test split: 80% / 20% (stratified on churn label)

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.739 | 0.505 | 0.797 | 0.618 | 0.840 |
| Random Forest | 0.762 | 0.536 | 0.762 | 0.629 | 0.839 |

**Selected model: Logistic Regression** (highest ROC-AUC on the test set)


## Logistic Regression — Confusion Matrix

```
                Predicted No   Predicted Yes
Actual No       743            292
Actual Yes      76             298
```

### Logistic Regression — Classification Report

```
              precision    recall  f1-score   support

           0       0.91      0.72      0.80      1035
           1       0.51      0.80      0.62       374

    accuracy                           0.74      1409
   macro avg       0.71      0.76      0.71      1409
weighted avg       0.80      0.74      0.75      1409

```

## Random Forest — Confusion Matrix

```
                Predicted No   Predicted Yes
Actual No       788            247
Actual Yes      89             285
```

### Random Forest — Classification Report

```
              precision    recall  f1-score   support

           0       0.90      0.76      0.82      1035
           1       0.54      0.76      0.63       374

    accuracy                           0.76      1409
   macro avg       0.72      0.76      0.73      1409
weighted avg       0.80      0.76      0.77      1409

```

## Notes
- 'Churn' is imbalanced in the raw data (~26.5% churn, ~73.5% no-churn), so `class_weight='balanced'` was used for both models instead of naive resampling.
- Recall on the churn (Yes) class matters most in this business problem — missing a customer who is about to leave is more costly than a false alarm.
