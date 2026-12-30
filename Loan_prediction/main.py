import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import numpy as np

df = pd.read_csv('loan_dataset.csv')
print(df)

print(df.head)
print(df.tail)
print(df.shape)
print(df.info())
print(df.describe())

print(df.isnull().sum())
df["age"]=df["age"].fillna(df["age"].mean())
df["income"]=df["income"].fillna(df["income"].mean())
df["loan_amount"]=df["loan_amount"].fillna(df["income"].mean())
df["credit_score"]=df["credit_score"].fillna(df["credit_score"].mean())
df["employment_years"]=df["employment_years"].fillna(df["employment_years"].mean())
df["existing_loans"]=df["existing_loans"].fillna(df["existing_loans"].mean())
df["debt_to_income"]=df["debt_to_income"].fillna(df["debt_to_income"].mean())
df["loan_status"]=df["loan_status"].fillna(df["loan_status"].mean())



print(df.duplicated().sum())

print(df.drop_duplicates())
df = df.drop_duplicates()
print(df)

#eda
plt.figure(figsize=(8,5))
plt.scatter(df["credit_score"], df["loan_status"])
plt.xlabel("Credit_score")
plt.ylabel("Loan_status")
plt.title("Credit_score vs Loan_status")
plt.show()

x=df[["age","income","loan_amount","credit_score","employment_years","existing_loans","debt_to_income"]]
y=df["loan_status"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=0)

print("x_train", x_train.shape)
print("x_test", x_test.shape)

print("y_train", y_train.shape)
print("y_test", y_test.shape)

model = LinearRegression()

model.fit(x_train,y_train)

y_predict = model.predict(x_test)
print(y_predict)

df=pd.DataFrame({"credit_score":y_predict,"loan_status":y_test})
print(df)

age=input("Enter your age:")
income=input("Enter your income:")
loan_amount=input("Enter your loan amount:")
credit_score=input("Enter your credit score:")
employment_years=input("Enter your employment years:")
existing_loans=input("Enter your existing loans:")
debt_to_income=input("Enter your debt to in income:")

user_input=pd.DataFrame({
    "age":[age],
    "income":[income],
    "loan_amount":[loan_amount],
    "credit_score":[credit_score],
    "employment_years":[employment_years],
    "existing_loans":[existing_loans],
    "debt_to_income":[debt_to_income],


})

user_prediction=model.predict(user_input)
print(int(user_prediction[0]))

with open("loan_model.pkl", "wb") as file:
    pickle.dump(model, file)



