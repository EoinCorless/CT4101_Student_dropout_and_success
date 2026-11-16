print("\n\n\n"
      "STARTING!"
        "\n\n\n")

#Imports
import os
import pandas as pd
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

#Functions
def create_folder(folder_name):
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)
    else:
        print("Folder ", folder_name," already exists.")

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
x_train = train_df.drop("Target", axis=1)
y_train = train_df["Target"]

#Testing data
x_test = test_df.drop("Target", axis=1)
y_test = test_df["Target"]

LogisticRegression_model = LogisticRegression(
        C=0.05, #Inverse regulation strength (Default = 1.0)
        l1_ratio=0.0, #l1/l2 mixture (Default = 0.0)
        dual=False, #Whether or not to use dual formulation (Default = False)
        tol=0.00001, #Tolerance for stopping criteria (Default = 0.0001)
        fit_intercept=True, #Whether to calculate an intercept (Default = True)
        intercept_scaling=1, #Scaling for intercept feature, only relevant for liblinear solver 
        class_weight=None, #Weights assigned to different target classes (Default = None)
        solver='newton-cg', #Optimisation Algorithm used (Default = "lbfgs")
        max_iter=750, #Maximum number of iterations allowed (Default = 100)
        random_state=23457974 #Essentially a seed, doesn't matter what this value is as long as its consistent between models/runs (Default is None)
    )

LogisticRegression_model.fit(x_train, y_train)#Train baseline model
y_pred = LogisticRegression_model.predict(x_test)#Generate predictions made


accuracy = round(accuracy_score(y_test, y_pred) * 100, 3)
print("Accuracy:", accuracy, "%")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))