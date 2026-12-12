# Predicting Missed Hospital Appointments

**A scikit-learn project: pipelines, cross-validation and a prioritised patient call list**

## The problem
Missed appointments waste clinic time and delay care. A clinic can only phone a limited number of patients each day, so the question is: **who should be called first?**

This project builds a model that predicts each patient's risk of missing their appointment and ranks patients from highest to lowest risk.

> **Note:** The dataset is synthetic. I created it for this project, so it is not real patient data. The results demonstrate the method, not real-world performance.

## Approach
1. **Hold out a test set.** An 80/20 stratified split keeps the final evaluation honest.
2. **Set a baseline.** A model that predicts "everyone will attend" scores well on accuracy but catches no missed appointments.
3. **Test reliability.** The same model is scored on five different splits to show how much one split can mislead.
4. **Cross-validate.** 5-fold stratified cross-validation gives a mean score and a standard deviation.
5. **Build a pipeline.** Imputation (median for numbers, most frequent for categories), scaling and one-hot encoding all happen inside the pipeline, which prevents data leakage.
6. **Compare models.** KNN, logistic regression and a depth-limited decision tree are compared on accuracy, recall and ROC-AUC.
7. **Final test.** The best model is fitted on the full training set and scored once on the held-out test set.
8. **Call list.** The model ranks new patients by risk of missing, including a patient with missing data.


These are good results. On the test set of 144 patients, logistic regression catches about 56% of the patients who miss (roughly 25 of 45), against 0% for the baseline. About 69% of the patients it flags really do miss, and its ROC-AUC of 0.87 is strong ranking ability.

## Results

**Cross-validation comparison (5-fold, training set):**

| Model | Accuracy | Recall | ROC-AUC | ROC-AUC std |
|---|---|---|---|---|
| **Logistic regression** | **0.788** | **0.567** | **0.858** | 0.017 |
| KNN | 0.764 | 0.488 | 0.761 | 0.043 |
| Decision tree (depth 5) | 0.745 | 0.506 | 0.718 | 0.027 |

Logistic regression scored highest on every metric and was the most stable across folds (lowest standard deviation), so it was selected.

**Final test set (144 patients, never seen during training):**

| Metric | Baseline (always "attend") | Logistic regression |
|---|---|---|
| Accuracy | 0.688 | 0.785 |
| Recall (missed appointments caught) | 0.000 | 0.556 |
| Precision | 0.000 | 0.694 |
| ROC-AUC | 0.500 | 0.872 |

The model catches about 56% of missed appointments, and about 69% of the patients it flags do miss. The baseline catches none. The test score (ROC-AUC 0.872) is close to the cross-validation score (0.858), which suggests the model is not overfitting.
```

## Key takeaways
- When most patients attend, accuracy is misleading. Recall and ROC-AUC show whether the model finds the patients who miss.
- Keeping preprocessing inside the pipeline stops information leaking between cross-validation folds.
- Scaling numeric features matters for distance-based models like KNN.

## Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

## Repository structure
```
├── missed_appointments.ipynb   # full analysis with outputs
├── visits.csv                  # synthetic dataset
├── requirements.txt
└── README.md
```

## Run it yourself
```bash
git clone https://github.com/Ogujor1/missed-appointments-ml
cd missed-appointments-ml
pip install -r requirements.txt
jupyter notebook missed_appointments.ipynb
```

## Limitations and ethics
- The data is synthetic, so the model has not been validated on real clinic records.
- Features such as age, ward and income should be checked for unfair outcomes before real use.
- Predictions should help staff decide who to contact first. They should never be used to deny care.

## Next steps
- Hyperparameter tuning with `GridSearchCV`
- Tuning the decision threshold to match daily call capacity
- Explaining predictions with feature importance

## Author
**Michael Ogujor** · https://www.linkedin.com/in/michael-ogujor/
