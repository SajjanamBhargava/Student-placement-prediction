import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

#-------------------------------------------Load Dataset
df = pd.read_csv("students_placement.csv")
df.head()

#Train-Test Split
X = df.drop("placed", axis=1)
y = df["placed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=51)

X_train.shape
X_test.shape

#Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
X_train_sc[:5]

#Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)
accuracy_score(y_test, y_pred)

#Save Model Using Pickle
import pickle
pickle.dump(lr, open("Students_Placed_Logistic_SC_new.pkl", "wb"))

#Load Model	
model = pickle.load(open("Students_Placed_Logistic_SC_new.pkl", "rb"))
model.predict(X_test)


#Manual Prediction
model.predict(pd.DataFrame([[5.13, 114, 54]], columns=['cgpa','iq','profile_score']))

#Visualization – CGPA vs Placement
cgpa_0 = df[df['placed'] == 0].cgpa
cgpa_1 = df[df['placed'] == 1].cgpa

plt.xlabel("cgpa")
plt.ylabel("Number of Placed")
plt.title("Placed Prediction Visualisation")
plt.hist([cgpa_1, cgpa_0], rwidth=0.95, color=['green', 'red'], 
         label=['Placed=Yes', 'Placed=No'])
plt.legend()

#Visualization – IQ vs Placement
iq_0 = df[df['placed'] == 0].iq
iq_1 = df[df['placed'] == 1].iq

plt.xlabel("iq level")
plt.ylabel("Number of Placed")
plt.title("Placed Prediction Visualisation")
plt.hist([iq_1, iq_0], rwidth=0.95, color=['green', 'red'], 
         label=['Placed=Yes', 'Placed=No'])
plt.legend()
