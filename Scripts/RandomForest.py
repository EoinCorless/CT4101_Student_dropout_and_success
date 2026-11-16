print("\n\n\n"
      "Starting Script!"
        "\n\n\n")

#Imports
import os
import sys
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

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

RandomForest_model = RandomForestClassifier(
    n_estimators=150, #Number of Decision trees (Default is 100)
    criterion="gini", #Method used to measure split quality (Default is gini)
    max_depth=None, #Depth of EACH decision trees (Default is none)
    min_samples_split=4, #Minimum number of samples required to split a node (Default is 2)
    min_samples_leaf=1, #Minimum number of samples required to be at a leaf node (Default is 1).
    max_features="sqrt", #Number of features to considered at each split (e.g. 0.5 = 50%) (Default is sqrt)
    max_leaf_nodes=None, #max number of leafs per tree (Default is None)
    min_impurity_decrease=0.0, #Mininmum impurity decrease for split (Default is 0.0)
    bootstrap=True, #Whether bootstrap samples are used (Default is True)
    oob_score=False, #Whether to calculate out-of-bag score (Default is False)
    class_weight=None, #Balances the importance of each target category, should just be left on None (Default is none)
    ccp_alpha=0.0, #Controls pruning of decision trees (Default is 0.0)
    max_samples=None , #Number of samples drawn for each tree (Default is None)
    random_state=23457974, #Essentially a seed, doesn't matter what this value is as long as its consistent between models/runs (Default is None)
)


RandomForest_model.fit(x_train, y_train)#Train baseline model
y_pred = RandomForest_model.predict(x_test)#Generate predictions made


accuracy = round(accuracy_score(y_test, y_pred) * 100, 3)
print("Accuracy:", accuracy, "%")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))