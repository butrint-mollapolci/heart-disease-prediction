# Predicting Cardiovascular Disease Risk

Six machine learning models compared on about 70,000 patient records to predict cardiovascular disease from routine measurements like blood pressure, cholesterol, age and BMI.

Team project for DATA 221 (Introduction to Data Science) at the University of Calgary, Winter 2026.

## Results

All six models used the same 80/20 stratified train-test split.

| Model | Accuracy | ROC-AUC |
|---|---|---|
| SVM (RBF kernel) | **73.39%** | 0.7873 |
| Random Forest | 73.36% | **0.7967** |
| Neural Network | 73.18% | 0.7959 |
| Logistic Regression | 72.69% | 0.7888 |
| Decision Tree | 72.64% | 0.7893 |
| K-Nearest Neighbors | 71.18% | 0.7700 |

**What we found:** every model landed between 71% and 74%, so the features seem to limit accuracy more than the choice of model does. Systolic blood pressure was the strongest predictor in the logistic regression.

At the default threshold, the SVM and neural network each caught 67% of the people who had cardiovascular disease, so these models are not suitable for real medical decisions.

## Data

[Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) from Kaggle, with 70,000 records. After removing impossible blood pressure values, 68,702 remained. Age was converted to years and BMI was calculated from height and weight.

## Files

| File | What it does |
|---|---|
| `DataCleanerProgram.py` | Cleans the raw data and saves `cardio_clean.csv` |
| `KnnModel.py` | K-Nearest Neighbors |
| `LogisticRegressionModel.py` | Logistic Regression |
| `DecisionTreeModel.py` | Decision Tree |
| `RandomForestModel.py` | Random Forest |
| `SVMModel.py` | Support Vector Machine |
| `NeuralNetwork.py` | Neural network in TensorFlow/Keras |

## Running it

```
pip install pandas numpy scikit-learn tensorflow matplotlib joblib
python DataCleanerProgram.py
python SVMModel.py
```

Swap `SVMModel.py` for any other model file. The SVM is slow because it tests nine settings with 5-fold cross-validation.

## Limitations

- One train-test split, with no testing on a separate dataset
- Lifestyle data such as smoking and alcohol use is self-reported
- No family history, medications or detailed medical history

## Team

- **Butrint Mollapolci:** data cleaning, SVM, neural network, report writing, project coordination
- **Omer Omer:** decision tree, random forest, presentation
- **Muhammad Ibrahim:** logistic regression, confusion matrix analysis
- **Adonees Kawash:** K-Nearest Neighbors
