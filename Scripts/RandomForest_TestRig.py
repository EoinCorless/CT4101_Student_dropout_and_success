print("\n\n\n"
      "Starting Script!"
        "\n\n\n")

#Imports
import os
import sys
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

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
param_grid = {
    "n_estimators": [20, 40, 60, 80, 100, 125, 150, 175, 200, 250, 350, 500, 750, 1000],
    "criterion": ["gini","entropy","log_loss"],
    "max_depth": [5, 10, 15, 20, 25, 30, None],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [1, 2, 4, 6, 8, 10],
    "max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.7],
    "max_leaf_nodes": [None, 10, 20, 50, 100, 200],
    "min_impurity_decrease": [0.0, 0.0001, 0.001, 0.01, 0.05],
    "bootstrap": [True, False],
    "class_weight": [None, "balanced", "balanced_subsample"],
    "ccp_alpha": [0.0, 0.0001, 0.001, 0.01, 0.05],
    "max_samples": [None, 0.5, 0.7, 0.8, 0.9]
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        random_state=23457974, #RNG Seed
        n_jobs=-1 #Use as many CPUs as possible (Possible speed increase if ran on correct hardware, very little change for my laptop)
    ),
    param_distributions=param_grid,
    n_iter=200, #Number of iterations 
    cv=5,
    scoring="f1_macro",
    random_state=23457974,
    refit=True
)

random_search.fit(x_train, y_train)
print("BEST PARAMETERS")
print(random_search.best_params_)