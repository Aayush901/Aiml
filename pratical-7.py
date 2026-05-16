# Basic Text Preprocessing Pipeline

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required packages (run once)
# nltk.download('punkt')
# nltk.download('stopwords')

text = "Machine learning is amazing and very powerful technology."

# Step 1: Convert to lowercase
text = text.lower()

# Step 2: Tokenization
words = word_tokenize(text)

# Step 3: Remove stopwords
stop_words = set(stopwords.words('english'))
filtered_words = [word for word in words if word not in stop_words]

# Step 4: Stemming
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in filtered_words]

print("Original Words:", words)
print("After Removing Stopwords:", filtered_words)
print("After Stemming:", stemmed_words)