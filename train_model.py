import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Sample dataset (you can later replace with real dataset)
data = {
    "age": [45,50,30,60,35,55,40,65],
    "chol": [230,250,180,300,190,270,210,310],
    "bp": [130,140,120,160,125,150,135,170],
    "hr": [150,120,170,100,160,110,155,95],
    "cp": [2,3,1,0,1,2,2,3],
    "target": [1,1,0,1,0,1,0,1]
}

df = pd.DataFrame(data)

X = df.drop("target", axis=1)
y = df["target"]

model = LogisticRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved!")