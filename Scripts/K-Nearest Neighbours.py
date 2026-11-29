print("\n\n\n"
      "Starting Script!"
        "\n\n\n")

#Imports
import os
import sys
import pandas as pd
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, roc_auc_score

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

KN_model = KNeighborsClassifier(
        n_neighbors=11, #Number of nearest neighbours used (Default = 5)
        weights='uniform', #How influence from neighbours is calculated (Default = uniform)
        algorithm='auto', #How nearest neighbour is found (Default = auto)
        p=5, #Power parameter (for Minkowski) (Default = 2)
        metric='manhattan', #Distance Caculation method (Default = minkowski)
    )

KN_model.fit(x_train, y_train)#Train baseline model
y_pred_test = KN_model.predict(x_test)#Generate predictions made (on testing data)
y_pred_train = KN_model.predict(x_train)#Generate predictions made (on training data)

accuracy_test = round(accuracy_score(y_test, y_pred_test) * 100, 3)
accuracy_train = round(accuracy_score(y_train, y_pred_train) * 100, 3)
accuracy_dif = round(accuracy_train-accuracy_test,3)

#Final Results
print("ACCURACY:\nTraining data Accuracy:", accuracy_train, "%\nTest data Accuracy:", accuracy_test,"%\nDifference:",accuracy_dif,"%\n")
print("Classification Report (Training)\n",classification_report(y_train, y_pred_train))
print("Classification Report (Testing)\n",classification_report(y_test, y_pred_test))
print("Confusion Matrix (Training)\n",confusion_matrix(y_train, y_pred_train))
print("Confusion Matrix (Testing)\n",confusion_matrix(y_test, y_pred_test))