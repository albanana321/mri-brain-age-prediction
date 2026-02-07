# Final Model Script: K-Fold Bayesian Ridge with PowerTransformer
# 1st Place Solution - KCL Machine Learning Brain Age Prediction Competition
import os
import numpy as np
import pandas as pd
from math import sqrt
from tabulate import tabulate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Set Directories - Configure these paths for your environment
input_folder = os.environ.get('BRAIN_AGE_DATA', './data')
output_folder = os.environ.get('BRAIN_AGE_OUTPUT', './output')

# Set location and file name of output file
output_file_path = os.path.join(output_folder, 'predictions.csv')

# Set Directory
os.chdir(input_folder)
print("Current working directory:", os.getcwd())

# Load data
data = pd.read_csv(os.path.join(input_folder, 'training_validation.csv'), sep=',') # Training Set
test = pd.read_csv(os.path.join(input_folder, 'test.csv'), sep=',') # Test Features

##################################################
############## Process Train Data ################
##################################################
feature_names = list(data.columns[4:]) # Extract names of features

# Discretize 'Age, Diagnosis and FieldStrength bins' for stratification
data['Age_bins'] = pd.qcut(data['Age'], q=13, duplicates='drop') #Create age bin
data.loc[:, 'Stratify_key'] = data['Diagnosis'].astype(str) + '_' + data['FieldStrength'].astype(str) + '_' + data['Age_bins'].astype(str) #Combine Age, FS and diagnosis into one main bin


############## Split data ################
train_data, lockbox_data = train_test_split(data, test_size=0.2, random_state=4294967295, stratify=data['Stratify_key'])

# Extract features and Age
X_train = train_data[feature_names]
y_train = train_data['Age']
X_lockbox = lockbox_data[feature_names]
y_lockbox = lockbox_data['Age']

##################################################
################# Model Setup ###################
##################################################
pipeline = Pipeline([
    ('scaler', PowerTransformer()),
    ('model', BayesianRidge())
])

# Define scoring metrics for CV
scoring = {'MAE': 'neg_mean_absolute_error',
           'MSE': 'neg_mean_squared_error',
           'R2': 'r2'}

# Cross-validation configuration
kf = KFold(n_splits=5, shuffle=True, random_state=42)

##################################################
############## Cross Validation ##################
##################################################
cv_scores = cross_validate(pipeline, X_train, y_train, scoring=scoring, cv=kf)

cv_results = {
    'CV MAE': -np.mean(cv_scores['test_MAE']),
    'CV MSE': -np.mean(cv_scores['test_MSE']),
    'CV R2': np.mean(cv_scores['test_R2'])
}

# Display cross-validation results
cv_results_table = [[key, val] for key, val in cv_results.items()]
print("Cross-Validation Results:")
print(tabulate(cv_results_table, headers=["Metric", "Value"], tablefmt="pretty"))

##################################################
############## LockBox Evaluation ################
##################################################
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_lockbox)

lockbox_results = {
    'Lockbox MAE': mean_absolute_error(y_lockbox, y_pred),
    'Lockbox MSE': mean_squared_error(y_lockbox, y_pred),
    'Lockbox R2': r2_score(y_lockbox, y_pred)
}

# Display lockbox evaluation results using tabulate
lockbox_results_table = [[key, val] for key, val in lockbox_results.items()]
print("\nLockbox Evaluation:")
print(tabulate(lockbox_results_table, headers=["Metric", "Value"], tablefmt="pretty"))

##################################################
############### Predict New data  ################
##################################################
predictions = pipeline.predict(test)
predictions_df = pd.DataFrame(predictions, columns=["Age"]) # Make predictions df

# Save to CSV
os.makedirs(output_folder, exist_ok=True)
predictions_df.to_csv(output_file_path, index=False)
print(f"The predictions file has been saved to: {output_file_path}")


# Expected Results:
# Cross-Validation Results:
# +--------+---------------------+
# | Metric |        Value        |
# +--------+---------------------+
# | CV MAE |  4.471095222375604  |
# | CV MSE | 31.670914147573388  |
# | CV R2  | 0.37935694884395665 |
# +--------+---------------------+

# Lockbox Evaluation:
# +-------------+---------------------+
# |   Metric    |        Value        |
# +-------------+---------------------+
# | Lockbox MAE |  4.523917261297423  |
# | Lockbox MSE |  30.87672275408517  |
# | Lockbox R2  | 0.43387478428341386 |
# +-------------+---------------------+
