# K-Fold Robust Lasso with Optuna Hyperparameter Optimization
# Alternative model for Brain Age Prediction
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
import optuna


##==================================================================##
#-------------- 1. Set Directory and Variable locations -------------#
##==================================================================##
# Configure these paths for your environment
data_folder = os.environ.get('BRAIN_AGE_DATA', './data')
os.chdir(data_folder)
print("Current working directory:", os.getcwd())

data_file_path = 'training_validation.csv'
unseen_features_path = 'test.csv'


##==================================================================##
#----------------------- 2. Define Functions  -----------------------#
##==================================================================##
# Load and process data
def load_and_prepare_data(filepath):
    data = pd.read_csv(filepath, sep=',') #Load csv
    data = data[data['Age'] >= 50] #Remove one outlier
    feature_names = data.columns[4:] #Extract feature names
    data['Age_bins'] = pd.qcut(data['Age'], q=13, duplicates='drop') #Create Age Bins
    data['Stratify_key'] = data['Diagnosis'].astype(str) + '_' + data['FieldStrength'].astype(str) + '_' + data['Age_bins'].astype(str) #Combine with categorical bins
    return data, feature_names

# Set optimization parameters
def optimize_lasso(x_train, y_train, n_trials=1000):
    def objective(trial):
        alpha = trial.suggest_float('alpha', 1e-5, 500, log=True)
        selection = trial.suggest_categorical('selection', ['random'])
        lasso = Lasso(alpha=alpha, selection=selection, random_state=42, max_iter=1000)
        pipeline = Pipeline([('scaler', RobustScaler()), ('model', lasso)])
        scores = cross_validate(pipeline, x_train, y_train,
                                scoring='neg_mean_absolute_error',
                                cv=KFold(n_splits=5, shuffle=True, random_state=42),
                                n_jobs=1, return_train_score=True)
        return np.mean(scores['test_score'])

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    # Retrieve the best score and parameters
    best_score = study.best_value
    best_params = study.best_params

    # Print the best score and parameters
    print(f"Best Score: {best_score}")
    print("Best Parameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")

    return study.best_params

# Print results
def print_evaluation_results(name, scores):
    print(f"{name} Evaluation:")
    print("-" * 30)
    for metric, score in scores.items():
        print(f"{metric}: {score:.4f}")
    print("-" * 30 + "\n")


##==================================================================##
#---------------------------- 3. Run Model --------------------------#
##==================================================================##
data, feature_names = load_and_prepare_data(data_file_path) #Load training data
train_data, lockbox_data = train_test_split(data, test_size=0.1, stratify=data['Stratify_key'], random_state=4294967295) #Split

x_train, y_train = train_data[feature_names], train_data['Age'] #Assign features and ages
x_lockbox, y_lockbox = lockbox_data[feature_names], lockbox_data['Age']

# Optimize Model
best_params = optimize_lasso(x_train, y_train)
best_lasso = Lasso(**best_params)
optimized_pipeline = Pipeline([('scaler', RobustScaler()), ('model', best_lasso)])
optimized_pipeline.fit(x_train, y_train)


##==================================================================##
#----------------------- 4. Performance metrics ---------------------#
##==================================================================##
cross_val_scores = cross_validate(optimized_pipeline, x_train, y_train, scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'], cv=KFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1)
cross_val_results = {
    "MAE (Mean Absolute Error)": -np.mean(cross_val_scores['test_neg_mean_absolute_error']),
    "MSE (Mean Squared Error)": -np.mean(cross_val_scores['test_neg_mean_squared_error']),
    "R2 (Coefficient of Determination)": np.mean(cross_val_scores['test_r2'])
}

y_pred_lockbox = optimized_pipeline.predict(x_lockbox)
lockbox_results = {
    "MAE (Mean Absolute Error)": mean_absolute_error(y_lockbox, y_pred_lockbox),
    "MSE (Mean Squared Error)": mean_squared_error(y_lockbox, y_pred_lockbox),
    "R2 (Coefficient of Determination)": r2_score(y_lockbox, y_pred_lockbox)
}

print_evaluation_results("Cross-Validation Performance", cross_val_results)
print_evaluation_results("Lockbox", lockbox_results)


##==================================================================##
#--------------------- 5. Generate Age Predictions ------------------#
##==================================================================##
unseen_features = pd.read_csv(unseen_features_path)
predicted_ages = optimized_pipeline.predict(unseen_features)

predicted_ages_df = pd.DataFrame(predicted_ages, columns=['Age'])
# predicted_ages_df.to_csv('predicted_ages.csv', index=False)

print("Predictions on unseen data generated.")


##==================================================================##
#-------------------------- 6. Evaluate Model -----------------------#
##==================================================================##

# Get Final Model Parameters
final_parameters = optimized_pipeline.get_params()['model'].get_params()
print("Final Parameters of the Optimized Lasso Model:")
for param, value in final_parameters.items():
    print(f"{param}: {value}")

# Residual Plots
sns.residplot(x=y_pred_lockbox, y=y_lockbox - y_pred_lockbox, lowess=True, line_kws={'color': 'red', 'lw': 1})
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals Plot')
plt.show()

# Predictive error plot
plt.scatter(y_lockbox, y_pred_lockbox, alpha=0.3)
plt.plot([y_lockbox.min(), y_lockbox.max()], [y_lockbox.min(), y_lockbox.max()], '--r', linewidth=2)
plt.xlabel('Actual Age')
plt.ylabel('Predicted Age')
plt.title('Prediction Error Plot')
plt.show()

# Feature importance
feature_importance = optimized_pipeline.named_steps['model'].coef_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importance}).sort_values(by='Importance', ascending=False)
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importance')
plt.show()

# SHAP values explains each feature's contribution
import shap
explainer = shap.Explainer(optimized_pipeline.named_steps['model'], x_train)
shap_values = explainer(x_lockbox)
shap.summary_plot(shap_values, x_lockbox)


# Expected Results (with 1000 optimization trials):
# Cross-Validation Performance:
# ------------------------------
# MAE (Mean Absolute Error): 4.5728
# MSE (Mean Squared Error): 32.2969
# R2 (Coefficient of Determination): 0.3681
# ------------------------------

# Lockbox Evaluation:
# ------------------------------
# MAE (Mean Absolute Error): 4.6459
# MSE (Mean Squared Error): 32.2030
# R2 (Coefficient of Determination): 0.4053
# ------------------------------
