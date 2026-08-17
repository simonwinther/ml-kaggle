# %%
import pandas as pd

# %%

data = pd.read_csv("/home/simon/dev/ml_kaggle/competitions/titanic/data/train.csv")
data = data.drop(columns=["PassengerId", "Name", "Ticket"])

X = data.drop(columns="Survived")
y = data["Survived"]

print("Columns in the dataset:")
print(data.columns)

print("First row of the dataset:")
print(data.iloc[0])

# %%

print(X.head())
print()
print(y.head())

# %%

# Preprocessing
_gender_encoding = {
    "male": -1,
    "female": 1,
}

X["Sex"] = X["Sex"].map(_gender_encoding)

X["Age"] = X["Age"].fillna(X["Age"].median())

# %%

print(X.head())
print()
print(y.head())


import xgboost as xgb
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X.drop(columns=["Cabin", "Embarked"]), y, random_state=42
)


clf = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)

clf.fit(X_train, y_train)

# Predict and score
score = clf.score(X_test, y_test)

print("\nAccuracy on test set:", score)
