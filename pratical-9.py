from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Sample medical dataset
# Features: [Age, Cholesterol, BP]
X = np.array([
    [45, 200, 130],
    [50, 250, 140],
    [30, 180, 120],
    [60, 260, 150],
    [25, 170, 110]
])

# Labels: 1 = Heart Disease, 0 = No Disease
y = np.array([1, 1, 0, 1, 0])

# Split dataset (fixed for same result)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Output
print("Predictions:", y_pred)
print("Actual:", y_test)
print("Accuracy:", accuracy_score(y_test, y_pred))