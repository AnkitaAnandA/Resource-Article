
# Beyond model.fit(): Understanding Linear Regression from Scratch

## Introduction

Machine learning libraries such as scikit-learn allow us to train a model using just a few lines of code. But what actually happens behind the scenes when we call `model.fit()`?

While implementing Linear Regression from scratch using NumPy, I explored how a machine learning model learns from data, minimizes errors and improves its predictions through mathematical optimization.

This article explains these concepts through a practical implementation using the California Housing dataset.

---

## 1. What is Linear Regression?

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values.

Some common applications include:

- House price prediction
- Sales forecasting
- Temperature prediction
- Energy consumption estimation
- Financial trend analysis

The simplest linear regression equation is:

`y = wx + b`

Where:

- **x** represents the input feature.
- **w** represents the weight or slope.
- **b** represents the bias or intercept.
- **y** represents the predicted output.

When multiple input features are involved, the technique is called *Multiple Linear Regression*.

---

## 2. Understanding the Dataset

For my implementation, I used the California Housing dataset available through scikit-learn.

The dataset contains **20,640 samples and eight input features**, including median income, house age, population, average rooms and geographical location.

The objective is to predict the median house value.

The dataset can be loaded using:

```python
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()

X = housing.data
y = housing.target
```

The dataset was divided into 80% training data and 20% testing data.

> A machine learning model should be evaluated on data it has never encountered during training.

---

## 3. Why is Feature Scaling Important?

Real-world datasets contain features with different numerical scales.

For example, population may be represented by thousands, whereas average household occupancy may be represented by single-digit values.

These differences can make Gradient Descent unstable.

Standardization transforms each feature using:

`z = (x - mean) / standard_deviation`

The implementation is:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

An important precaution is to calculate scaling parameters using only the training data to prevent **data leakage**.

### Experimental Observation

When I trained the model with standardized features, the loss converged successfully.

However, training with unscaled features at the same learning rate resulted in divergence and numerical overflow.

This demonstrated the practical importance of feature scaling.
![Comparison of Scaled and Unscaled Features](https://github.com/AnkitaAnandA/Build-Your-Own-Brain/blob/main/feature_scaling_comparison.png?raw=true)

---

## 4. How Does a Machine Learning Model Learn?

Initially, the model parameters are set to zero.

```python
weights = np.zeros(n_features)
bias = 0.0
```

The model then calculates predictions:

```python
predictions = np.dot(X_train_scaled, weights) + bias
```

Since the initial weights and bias are zero, the initial predictions are also zero.

The model must gradually adjust these parameters to improve its predictions.

### Loss Function

A loss function measures the difference between actual and predicted values.

For this implementation, I used Mean Squared Error (MSE).

```python
error = predictions - y_train
loss = np.mean(error ** 2)
```

Squaring the errors prevents positive and negative errors from cancelling each other and penalizes larger prediction errors.

---

## 5. Gradient Descent

Gradient Descent is an iterative optimization algorithm that adjusts model parameters to minimize the loss function.

Imagine standing on a hill and attempting to reach its lowest point. By repeatedly moving in the direction of the steepest descent, you gradually approach the minimum.

Gradient Descent follows a similar principle.

### Implementation from Scratch

```python
for i in range(iterations):

    predictions = np.dot(X_train_scaled, weights) + bias

    error = predictions - y_train

    loss = np.mean(error ** 2)

    dw = (2 / n_samples) * np.dot(
        X_train_scaled.T, error
    )

    db = (2 / n_samples) * np.sum(error)

    weights = weights - learning_rate * dw

    bias = bias - learning_rate * db
```

Each iteration consists of:

1. Making predictions.
2. Calculating prediction errors.
3. Measuring the loss.
4. Calculating gradients.
5. Updating weights and bias.

### Importance of Learning Rate

The learning rate determines the size of each parameter update.

- A very small learning rate results in slow convergence.
- A suitable learning rate enables stable optimization.
- An excessively large learning rate may cause divergence.

Selecting an appropriate learning rate is therefore essential for successful training.
![Effect of Different Learning Rates](https://github.com/AnkitaAnandA/Build-Your-Own-Brain/blob/main/learning_rate_comparison.png?raw=true)

---

## 6. Experimental Results

The custom model was trained for 1,000 iterations using a learning rate of 0.01.

| Parameter | Result |
|---|---:|
| Initial Training MSE | 5.629742 |
| Final Training MSE | 0.524598 |
| Loss Reduction | 90.68% |
| Training Iterations | 1000 |

The reduction in loss demonstrates that the model successfully learned from the training data.
![Gradient Descent Learning Curve](https://github.com/AnkitaAnandA/Build-Your-Own-Brain/blob/main/learning_curve.png?raw=true)

---

## 7. Comparison with Scikit-learn

To validate my implementation, I compared the custom model with scikit-learn's LinearRegression using the same held-out testing dataset.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)
```

### Performance Comparison

| Metric | Custom Model | Scikit-learn |
|---|---:|---:|
| MSE | 0.554580 | 0.555892 |
| MAE | 0.535207 | 0.533200 |
| R² Score | 0.576789 | 0.575788 |

Both models achieved comparable performance.

The small differences in testing performance do not necessarily indicate that one optimization method is superior.

The experiment demonstrates that a machine learning algorithm implemented using fundamental mathematical operations can achieve results comparable to an established library.
![Actual vs Predicted House Values](https://github.com/AnkitaAnandA/Build-Your-Own-Brain/blob/main/actual_vs_predicted.png?raw=true)

---

## 8. Key Takeaways

Through this implementation, I understood that:

- Machine learning involves mathematical optimization rather than magic.
- Gradient Descent improves predictions through iterative parameter updates.
- Feature scaling significantly affects training stability.
- Learning rate influences convergence.
- Training loss alone is insufficient to evaluate a model.
- Libraries simplify implementation but understanding their mathematical foundations is equally important.

---

## Conclusion

Implementing Linear Regression from scratch provided a deeper understanding of the mathematical principles underlying machine learning.

Although libraries such as scikit-learn make model development easier, building an algorithm from scratch helps us understand its behaviour, identify numerical problems and make informed decisions while developing more complex machine learning systems.

---
## Project Source Code

The complete implementation, experimental results and
visualizations are available in my GitHub repository.

[View the complete project on GitHub](https://github.com/AnkitaAnandA/Build-Your-Own-Brain)
---
## References

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [California Housing Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)