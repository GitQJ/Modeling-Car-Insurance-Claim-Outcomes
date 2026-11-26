# Modeling-Car-Insurance-Claim-Outcomes
Cleaned customer data and used logistic regression to predict whether people will make a claim on their car insurance

## Car Insurance Claim Prediction: Finding the Single Best Predictor with Logistic Regression | Python, statsmodels

Compared 16 single-feature logistic regression models to find which customer attribute best predicts whether a car insurance policyholder makes a claim. Driving experience won, reaching 77.7% accuracy on its own.

# CONTEXT
A car insurer with little machine learning infrastructure wanted a simple model to start with, so I was asked for the single most predictive feature, measured by accuracy.

# MY ROLE
I handled the exploration, missing value treatment, modelling and model comparison.

# WHAT I DID
• Explored the dataset (about 10,000 customers, 16 candidate features) and found missing values in credit score and annual mileage
• Checked both distributions with histograms and compared mean and median, then filled the gaps with the column mean
• Built one logistic regression per feature in statsmodels with a loop, excluding the ID column
• Computed accuracy for each model from its confusion matrix (true positives plus true negatives over all predictions)
• Ranked the models and stored the best feature and its accuracy in a DataFrame

# RESULTS
• Driving experience gave the highest accuracy: 77.7%
• Second best accuracy relates to age at 77.4%, weakest accuracies 68.7%
• Share of customers with no claim: 68.7% of the data

# TECH STACK
Python, pandas, NumPy, statsmodels (logit), seaborn, Matplotlib
