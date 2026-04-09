import pandas as pd

def load_data():
    return pd.read_csv("data/train.csv")

def clean_data(df):
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    df.drop(columns=["Cabin"], inplace=True)
    df.drop_duplicates(inplace=True)
    return df

def analyze(df):
    print("\nSurvival by Gender:\n", df.groupby("Sex")["Survived"].mean())
    print("\nSurvival by Class:\n", df.groupby("Pclass")["Survived"].mean())
    print("\nAverage Age per Class:\n", df.groupby("Pclass")["Age"].mean())

    df["AgeGroup"] = pd.cut(df["Age"],
                           bins=[0, 12, 18, 35, 60, 100],
                           labels=["Child", "Teen", "Young Adult", "Adult", "Senior"])

    print("\nSurvival by Age Group:\n", df.groupby("AgeGroup")["Survived"].mean())

def filter_data(df):
    print("\nFemale Survivors:\n", df[(df["Sex"] == "female") & (df["Survived"] == 1)].head())
    print("\nChild Survivors:\n", df[(df["Age"] < 18) & (df["Survived"] == 1)].head())
    print("\n1st Class Survivors:\n", df[(df["Pclass"] == 1) & (df["Survived"] == 1)].head())

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    analyze(df)
    filter_data(df)