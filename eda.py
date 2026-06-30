"""
eda.py
-------
Exploratory Data Analysis for the Customer Churn dataset.
Run this to print summary statistics and save plots to model/eda_plots/.

Author: Kartikay Verma
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "customer_churn.csv")
PLOT_DIR = os.path.join(BASE_DIR, "model", "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)

    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nChurn distribution:\n", df["Churn"].value_counts(normalize=True))
    print("\nNumeric summary:\n", df.describe())

    # Churn rate by contract type
    plt.figure(figsize=(6, 4))
    pd.crosstab(df["Contract"], df["Churn"], normalize="index").plot(kind="bar", stacked=True)
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "churn_by_contract.png"))
    plt.close()

    # Tenure distribution by churn
    plt.figure(figsize=(6, 4))
    df[df["Churn"] == "Yes"]["tenure"].hist(alpha=0.6, label="Churned", bins=20)
    df[df["Churn"] == "No"]["tenure"].hist(alpha=0.6, label="Retained", bins=20)
    plt.legend()
    plt.title("Tenure Distribution by Churn Status")
    plt.xlabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "tenure_by_churn.png"))
    plt.close()

    # Monthly charges by churn
    plt.figure(figsize=(6, 4))
    df.boxplot(column="MonthlyCharges", by="Churn")
    plt.title("Monthly Charges by Churn Status")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "monthly_charges_by_churn.png"))
    plt.close()

    print(f"\nPlots saved to {PLOT_DIR}")


if __name__ == "__main__":
    main()
