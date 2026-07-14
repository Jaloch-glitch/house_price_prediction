# House Price Prediction — Regression

A regression pipeline built on the California Housing dataset. The step from classification to regression — different loss functions, different evaluation metrics, and a different intuition for what "good" means when the output is continuous.

---

## Architecture

```
load_data() --> explore_data() --> prepare_data() --> train_model()
                                                           |
                                                   evaluate_model()
                                                           |
                                                     save_model() [.joblib]
                                                           |
                                              load_model() --> predict()
```

RandomForestRegressor — 100 trees, `max_depth=20`, trained on 16,512 samples (80/20 split).

---

## Results

| Metric | Training | Test |
|--------|----------|------|
| R² Score | 0.9535 (95.3%) | **0.8058 (80.6%)** |
| RMSE | ±$25k | **±$50k** |
| MAE | ±$16k | **±$33k** |

80.6% of variance in median house value explained by the model on unseen data.

---

## Feature Importance

| Feature | Importance |
|---------|-----------|
| MedInc (Median Income) | 0.538 |
| AveOccup (Average Occupancy) | 0.138 |
| Latitude | 0.088 |
| Longitude | 0.088 |
| HouseAge | 0.053 |
| AveRooms | 0.042 |
| Population | 0.027 |
| AveBedrms | 0.026 |

Income alone carries 54% of the signal. Geography accounts for another 18%. Physical housing characteristics (rooms, bedrooms) are nearly irrelevant once you know what people earn and where the house sits.

---

## Design Decisions

**Random Forest over linear regression.** Housing price is not linear in any feature individually. A tree ensemble handles non-linearity, interaction effects (income × location), and outliers without requiring feature engineering or transformations. The R² gap between train (0.95) and test (0.81) shows mild overfitting — expected and acceptable at `max_depth=20`.

**Why R² is the primary metric here.** For regression you need metrics that scale with the problem. RMSE says ±$50k — meaningful only if you know house prices range from $15k to $500k. R² gives a proportion (0–1) that's interpretable without knowing the scale. MAE complements it: ±$33k is the typical prediction error on a dataset with a mean of $207k — a 16% relative error.

**No feature scaling for Random Forest.** Trees split on thresholds, not distances. Unlike linear models or neural networks, they are invariant to monotonic transformations of features. Scaling would not change the result here.

**Joblib over pickle for large models.** The 100-tree ensemble serialises to 47.58 MB. Joblib uses memory-mapped I/O and handles large numpy arrays more efficiently than standard pickle — faster save/load, especially on repeated loads.

---

## Project Structure

```
house_price_prediction_regression/
    house_price_prediction.ipynb   # Full pipeline
    models/
        house_price_model.joblib   # Trained RandomForest (47.58 MB)
    README.md
```

---

## Usage

**Train:**

```python
housing = fetch_california_housing(as_frame=True)
X_train, X_test, y_train, y_test = prepare_data(housing)
model = train_model(X_train, y_train)
evaluate_model(model, X_test, y_test)
save_model(model)
```

**Predict:**

```python
model = load_model()
sample = pd.DataFrame([[3.5, 20.0, 5.2, 1.1, 1200.0, 2.8, 37.5, -122.0]],
                       columns=feature_names)
prediction = model.predict(sample)
# Output: $2.1k (× $100,000 = $210,000)
```

---

## Dependencies

- Python 3.x
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- joblib

---

## What This Demonstrates

- Regression pipeline with proper metric selection (R², RMSE, MAE)
- Feature importance from ensemble models — understanding what the model actually learned
- Train/test gap analysis (overfitting detection without a validation set)
- Model serialisation with joblib for large tree ensembles

---

*Part of a series building ML models from the ground up. Each project adds complexity while keeping the engineering fundamentals tight.*
