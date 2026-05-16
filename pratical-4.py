import pandas as pd
import math

# Dataset (Play Tennis)
data = pd.DataFrame({
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain','Rain','Overcast','Sunny'],
    'Humidity': ['High','High','High','High','Normal','Normal','Normal','High'],
    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong','Strong','Weak'],
    'Play': ['No','No','Yes','Yes','Yes','No','Yes','No']
})

# Entropy
def entropy(col):
    counts = col.value_counts()
    total = len(col)
    ent = 0
    for c in counts:
        p = c / total
        ent -= p * math.log2(p)
    return ent

# Information Gain
def info_gain(data, attr, target):
    total_entropy = entropy(data[target])
    values = data[attr].unique()
    weighted_entropy = 0
    
    for v in values:
        subset = data[data[attr] == v]
        weighted_entropy += (len(subset) / len(data)) * entropy(subset[target])
    
    return total_entropy - weighted_entropy

# ID3 Algorithm
def id3(data, attrs, target):
    # If all same class
    if len(data[target].unique()) == 1:
        return data[target].iloc[0]
    
    if len(attrs) == 0:
        return data[target].mode()[0]
    
    gains = [info_gain(data, a, target) for a in attrs]
    best = attrs[gains.index(max(gains))]
    
    tree = {best: {}}
    
    for v in data[best].unique():
        subset = data[data[best] == v]
        new_attrs = [a for a in attrs if a != best]
        tree[best][v] = id3(subset, new_attrs, target)
    
    return tree

# Build tree
attributes = ['Outlook','Humidity','Wind']
tree = id3(data, attributes, 'Play')

print("Decision Tree:")
print(tree)

# Prediction
def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree
    
    root = list(tree.keys())[0]
    value = sample[root]
    
    return predict(tree[root][value], sample)

sample = {'Outlook':'Sunny', 'Humidity':'High', 'Wind':'Weak'}

print("Prediction:", predict(tree, sample))