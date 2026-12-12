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

## Results
| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Baseline (always "attend") | [xx] | 0.00 | 0.50 |
| KNN | [xx] | [xx] | [xx] |
| Logistic regression | [xx] | [xx] | [xx] |
| Decision tree (depth 5) | [xx] | [xx] | [xx] |

**Selected model:** [model name], with a test-set ROC-AUC of [xx] and recall of [xx].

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