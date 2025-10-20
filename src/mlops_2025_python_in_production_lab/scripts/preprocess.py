"""
Preprocess Titanic CSV (standalone, no utils).

Steps (mirroring the notebook):
1) Drop 'Cabin' if present
2) Fill Embarked with 'S'
3) Fill Fare with column mean
4) Extract Title from Name
5) Create Family_size = SibSp + Parch + 1
6) Impute Age with median and cast to int
7) Drop ['Ticket','Name','Parch','SibSp'] if present
Works for both train (with Survived) and test (without).
"""

import argparse
import os
import sys
import pandas as pd
from utils.file_utils import load_csv, save_csv


def family_size(number):
    if number==1:
        return "Alone"
    elif number>1 and number <5:
        return "Small"
    else:
        return "Large"

def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if 'Cabin' in df.columns:
        df = df.drop(columns=['Cabin'])
        print(df.head())

    print(df.head())
    df.isnull().sum()

    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna('S')

    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].mean())

    df.corr(numeric_only=True)['Age'].abs()
    df_Age_mean=df.groupby(['Sex', 'Pclass']).median(numeric_only=True)['Age']
    df['Age']=df.groupby(['Sex','Pclass'])['Age'].transform(lambda x: x.fillna(x.median()))
    if 'Name' in df.columns:
        try:
            df['Title'] = (
                df['Name']
                  .str.split(", ", expand=True)[1]
                  .str.split(".",  expand=True)[0]
            )
        except Exception:
            # If parsing fails for some rows, fill gracefully
            df['Title'] = df.get('Title', 'Unknown')
            mask = df['Name'].astype(str).str.contains(",", na=False) & df['Name'].astype(str).str.contains(r"\.", na=False)
            good = df.loc[mask, 'Name'].str.split(", ", expand=True)[1].str.split(".", expand=True)[0]
            df.loc[mask, 'Title'] = good
            df['Title'] = df['Title'].fillna('Unknown')
            
    df['Title'].value_counts()
    
    df['Title'] = df['Title'].replace(['Lady', 'the Countess','Capt', 'Col','Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    df['Title'].value_counts()
    
    df['Family_size']=df['SibSp'] + df['Parch'] + 1

    df.drop(columns=['Name','Parch','SibSp','Ticket'], inplace=True)
    
    df['Family_size']=df['Family_size'].apply(family_size)
    
    df['Age'] = df['Age'].astype('int64')

    col=['Embarked','Pclass','Sex','Title','Family_size']
    for i in col:
        print('Survival Correlation by:', i)
        if 'Survived' in df.columns:
            df2=df.groupby(i)['Survived'].mean().reset_index()
            print(df2)
            print('-'*10, '\n')

    return df


def build_parser():
    p = argparse.ArgumentParser(description="Preprocess Titanic CSV (standalone)")
    p.add_argument("--input", required=True, help="Path to raw CSV")
    p.add_argument("--output", required=True, help="Path to write cleaned CSV")
    return p


def main():
    args = build_parser().parse_args()
    df = load_csv(args.input)
    df_clean = preprocess_df(df)
    save_csv(df_clean, args.output)


if __name__ == "__main__":
    main()
