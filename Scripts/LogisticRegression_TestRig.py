print("\n\n\n"
      "Starting Script!"
        "\n\n\n")

#Imports
import os
import sys
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
#Functions
def check_for_folder(folder_name):
    if not os.path.exists(folder_name):
        print("Missing ",folder_name,"folder, Please run Train and Test Split.py")
        sys.exit() #Exits if folder not found

        
#Global Variables
PREPROCESSED_FOLDER = Path("Datasets/Preprocessed Data")
TRAINING_FOLDER = Path("Datasets/Training Data")
TESTING_FOLDER = Path("Datasets/Testing Data")

check_for_folder(TRAINING_FOLDER)
check_for_folder(TESTING_FOLDER)
df = pd.read_csv(PREPROCESSED_FOLDER / "fixed_data.csv")


#      _______        _       _             
#     |__   __|      (_)     (_)            
#        | |_ __ __ _ _ _ __  _ _ __   __ _ 
#        | | '__/ _` | | '_ \| | '_ \ / _` |
#        | | | | (_| | | | | | | | | | (_| |
#        |_|_|  \__,_|_|_| |_|_|_| |_|\__, |
#                                      __/ |
#                                     |___/ 

#Deliminator is now "," after preprocessing, used to be ";"
train_df = pd.read_csv(TRAINING_FOLDER / "training data.csv", sep=",")
test_df = pd.read_csv(TESTING_FOLDER / "testing data.csv", sep=",")

#Sanity Check
print("Training data:", train_df.shape)
print("Testing data:", test_df.shape)
print("\n")

#Training data
x_train = train_df.drop("Target", axis=1) #Axis 1 to operate on columns, not rows
y_train = train_df["Target"]

#Testing data
x_test = test_df.drop("Target", axis=1) #Axis 1 to operate on columns, not rows
y_test = test_df["Target"]


#An array of arrays of parameters to be tested/experimented with
#Different structure from RandomForest_TestRig because of the requirements from different solvers
param_grid = [
    {
        "solver": ["lbfgs", "newton-cg", "newton-cholesky", "sag"],
        "penalty": ["l2", None],
        "C": [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
        "max_iter": [50, 100, 200, 500, 1000, 2000, 5000],
        "class_weight": [None, "balanced"],
        "fit_intercept": [True, False],
        "tol": [0.001, 0.0001, 0.00001, 0.000001]
    },
    {
        "solver": ["liblinear"],
        "penalty": ["l1", "l2"],
        "C": [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
        "max_iter": [50, 100, 200, 500, 1000, 2000, 5000],
        "class_weight": [None, "balanced"],
        "fit_intercept": [True, False],
        "tol": [0.001, 0.0001, 0.00001, 0.000001]
    },
    {
        "solver": ["saga"],
        "penalty": ["l1", "l2", "elasticnet", None],
        "C": [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
        "l1_ratio": [0.1, 0.25, 0.5, 0.75, 0.9],
        "max_iter": [50, 100, 200, 500, 1000, 2000, 5000],
        "class_weight": [None, "balanced"],
        "fit_intercept": [True, False],
        "tol": [0.001, 0.0001, 0.00001, 0.000001]
    }
]

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=23457974
)

random_search = RandomizedSearchCV(
    estimator=LogisticRegression(
        random_state=23457974
    ),
    param_distributions=param_grid,
    n_iter=1,
    cv=cv_strategy,
    scoring="f1_macro",
    random_state=23457974,
    n_jobs=-1,
    verbose=1
)

random_search.fit(x_train, y_train)

#BEST PARAMETERS
print("BEST PARAMETERS")
print(random_search.best_params_)
LogisticRegression_model = random_search.best_estimator_