# Document Classification using Multinomial Naive Bayes

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Sample text dataset
documents = [
    "I love machine learning",
    "Python is very powerful",
    "I hate debugging errors",
    "Errors are frustrating",
    "Machine learning is interesting",
    "I dislike slow programs"
]

# Labels: 1 = Positive, 0 = Negative
labels = [1, 1, 0, 0, 1, 0]

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3, random_state=42)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluation metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))