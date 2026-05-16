# Candidate Elimination Algorithm using CSV File

import csv

# Read training data from CSV file
training_data = []

with open("pra3.csv", "r") as file:

    csv_reader = csv.reader(file)

    # Skip header row
    next(csv_reader)

    for row in csv_reader:
        training_data.append(row)

# Number of attributes
num_attributes = len(training_data[0]) - 1

# Initialize Specific Hypothesis (S)
S = ['0'] * num_attributes

# Initialize General Hypothesis (G)
G = [['?'] * num_attributes]

# Candidate Elimination Algorithm
for example in training_data:

    attributes = example[:-1]
    label = example[-1]

    # Positive Example
    if label == "Yes":

        # Initialize S
        if S == ['0'] * num_attributes:
            S = attributes.copy()

        else:
            for i in range(num_attributes):

                if S[i] != attributes[i]:
                    S[i] = '?'

        # Remove inconsistent hypotheses from G
        G = [g for g in G if all(
            g[i] == '?' or g[i] == S[i]
            for i in range(num_attributes)
        )]

    # Negative Example
    else:

        new_G = []

        for g in G:

            for i in range(num_attributes):

                if g[i] == '?':

                    if S[i] != attributes[i]:

                        new_hypothesis = g.copy()
                        new_hypothesis[i] = S[i]

                        new_G.append(new_hypothesis)

        G = new_G

# Display Training Data
print("Training Data:\n")

for row in training_data:
    print(row)

# Display Final Hypotheses
print("\nFinal Specific Hypothesis (S):")
print(S)

print("\nFinal General Hypotheses (G):")

for g in G:
    print(g)