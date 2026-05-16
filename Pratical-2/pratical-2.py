# FIND-S Algorithm using CSV File

import csv

# Function to implement FIND-S Algorithm
def find_s(training_data):

    hypothesis = None

    # Traverse training examples
    for example in training_data:

        # Check if example is positive
        if example[-1] == "Yes":

            # Initialize hypothesis with first positive example
            if hypothesis is None:
                hypothesis = example[:-1]

            else:
                # Compare attributes
                for i in range(len(hypothesis)):

                    # If different, generalize with '?'
                    if hypothesis[i] != example[i]:
                        hypothesis[i] = '?'

    return hypothesis


# Read data from CSV file
training_data = []

with open("pra2.csv", "r") as file:

    csv_reader = csv.reader(file)

    # Skip header row
    next(csv_reader)

    # Store rows in training_data
    for row in csv_reader:
        training_data.append(row)


# Run FIND-S Algorithm
final_hypothesis = find_s(training_data)

# Display Training Data
print("Training Data:\n")

for row in training_data:
    print(row)

# Display Final Hypothesis
print("\nMost Specific Hypothesis:")
print(final_hypothesis)