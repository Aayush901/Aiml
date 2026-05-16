# Naive Bayes Classifier using CSV File

import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Read CSV file
data = pd.read_csv("pra4.csv")

# Features and Target
X = data[['Age', 'Cholesterol', 'BP']]
y = data['Disease']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=1
)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Output
print("Accuracy:", accuracy)