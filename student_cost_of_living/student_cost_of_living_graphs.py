"""
Student Cost of Living - Detailed Data Visualization
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def load_data(file_path):
    df = pd.read_csv(file_path)

    required = [
        "Monthly_Allowance_INR",
        "Monthly_Expenditure_INR",
        "Locality",
        "Accommodation",
        "Course",
        "Year",
    ]
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    for col in ["Monthly_Allowance_INR", "Monthly_Expenditure_INR", "Year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def save_allowance_distribution(df, folder):
    values = df["Monthly_Allowance_INR"].dropna()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=10, edgecolor="black", alpha=0.8)
    ax.axvline(values.mean(), linestyle="--", linewidth=2,
               label=f"Mean: ₹{values.mean():,.0f}")
    ax.axvline(values.median(), linestyle=":", linewidth=2,
               label=f"Median: ₹{values.median():,.0f}")
    ax.set_title("Distribution of Students' Monthly Allowance", fontsize=15, pad=14)
    ax.set_xlabel("Monthly allowance (INR)")
    ax.set_ylabel("Number of students")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "01_allowance_distribution.png", dpi=300)
    plt.close(fig)


def save_expenditure_distribution(df, folder):
    values = df["Monthly_Expenditure_INR"].dropna()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=10, edgecolor="black", alpha=0.8)
    ax.axvline(values.mean(), linestyle="--", linewidth=2,
               label=f"Mean: ₹{values.mean():,.0f}")
    ax.axvline(values.median(), linestyle=":", linewidth=2,
               label=f"Median: ₹{values.median():,.0f}")
    ax.set_title("Distribution of Students' Monthly Expenditure", fontsize=15, pad=14)
    ax.set_xlabel("Monthly expenditure (INR)")
    ax.set_ylabel("Number of students")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "02_expenditure_distribution.png", dpi=300)
    plt.close(fig)


def save_locality_expenditure(df, folder):
    data = df.dropna(subset=["Locality", "Monthly_Expenditure_INR"]).copy()
    order = sorted(data["Locality"].astype(str).unique())
    groups = [
        data.loc[data["Locality"].astype(str) == locality, "Monthly_Expenditure_INR"]
        for locality in order
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(groups, labels=order, patch_artist=True, showmeans=True)
    ax.set_title("Monthly Expenditure: In-campus vs Out-campus", fontsize=15, pad=14)
    ax.set_xlabel("Student locality")
    ax.set_ylabel("Monthly expenditure (INR)")
    ax.grid(axis="y", alpha=0.25)

    summary = data.groupby("Locality")["Monthly_Expenditure_INR"].agg(
        ["count", "mean", "median"]
    )
    note = "\n".join(
        f"{idx}: n={int(row['count'])}, mean=₹{row['mean']:,.0f}"
        for idx, row in summary.iterrows()
    )
    ax.text(1.02, 0.98, note, transform=ax.transAxes, va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "03_locality_expenditure_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_accommodation_expenditure(df, folder):
    data = df.dropna(subset=["Accommodation", "Monthly_Expenditure_INR"]).copy()
    summary = data.groupby("Accommodation")["Monthly_Expenditure_INR"].agg(
        ["mean", "median", "count"]
    ).sort_values("mean", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(summary.index.astype(str), summary["mean"], edgecolor="black")
    ax.set_title("Average Monthly Expenditure by Accommodation Type",
                 fontsize=15, pad=14)
    ax.set_xlabel("Accommodation type")
    ax.set_ylabel("Average monthly expenditure (INR)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"₹{row['mean']:,.0f}\n(n={int(row['count'])})",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "04_accommodation_vs_expenditure.png", dpi=300)
    plt.close(fig)


def save_allowance_expenditure_scatter(df, folder):
    data = df.dropna(subset=[
        "Monthly_Allowance_INR", "Monthly_Expenditure_INR"
    ])
    x = data["Monthly_Allowance_INR"]
    y = data["Monthly_Expenditure_INR"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, alpha=0.75, edgecolors="black")
    if len(data) >= 2 and x.nunique() > 1:
        slope, intercept = __import__("numpy").polyfit(x, y, 1)
        line_x = __import__("numpy").linspace(x.min(), x.max(), 100)
        ax.plot(line_x, slope * line_x + intercept, linestyle="--",
                label="Linear trend line")
        correlation = x.corr(y)
        ax.legend(title=f"Pearson correlation: {correlation:.2f}")

    ax.set_title("Monthly Allowance vs Monthly Expenditure", fontsize=15, pad=14)
    ax.set_xlabel("Monthly allowance (INR)")
    ax.set_ylabel("Monthly expenditure (INR)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "05_allowance_vs_expenditure_scatter.png", dpi=300)
    plt.close(fig)


def save_course_year_comparison(df, folder):
    data = df.dropna(subset=[
        "Course", "Year", "Monthly_Expenditure_INR"
    ]).copy()
    data["Year"] = data["Year"].astype(int)

    course_summary = data.groupby("Course")["Monthly_Expenditure_INR"].agg(
        ["mean", "count"]
    ).sort_values("mean", ascending=False)

    year_summary = data.groupby("Year")["Monthly_Expenditure_INR"].agg(
        ["mean", "count"]
    ).sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    course_bars = axes[0].barh(
        course_summary.index.astype(str),
        course_summary["mean"],
        edgecolor="black"
    )
    axes[0].invert_yaxis()
    axes[0].set_title("Average Expenditure by Course")
    axes[0].set_xlabel("Average monthly expenditure (INR)")
    axes[0].set_ylabel("Course")
    axes[0].grid(axis="x", alpha=0.25)
    for bar, (_, row) in zip(course_bars, course_summary.iterrows()):
        axes[0].text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                     f" ₹{row['mean']:,.0f} (n={int(row['count'])})",
                     va="center", fontsize=8)

    year_bars = axes[1].bar(
        year_summary.index.astype(str),
        year_summary["mean"],
        edgecolor="black"
    )
    axes[1].set_title("Average Expenditure by Academic Year")
    axes[1].set_xlabel("Academic year")
    axes[1].set_ylabel("Average monthly expenditure (INR)")
    axes[1].grid(axis="y", alpha=0.25)
    for bar, (_, row) in zip(year_bars, year_summary.iterrows()):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"₹{row['mean']:,.0f}\n(n={int(row['count'])})",
                     ha="center", va="bottom", fontsize=9)

    fig.suptitle("Course and Academic Year Expenditure Comparison",
                 fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(folder / "06_course_year_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_summary(df, folder):
    lines = [
        "STUDENT COST OF LIVING - GRAPH ANALYSIS SUMMARY",
        "=" * 55,
        f"Number of student records: {len(df)}",
        "",
        "Allowance (INR):",
        df["Monthly_Allowance_INR"].describe().round(2).to_string(),
        "",
        "Expenditure (INR):",
        df["Monthly_Expenditure_INR"].describe().round(2).to_string(),
        "",
        "Average expenditure by locality:",
        df.groupby("Locality")["Monthly_Expenditure_INR"].mean()
          .round(2).to_string(),
        "",
        "Average expenditure by accommodation:",
        df.groupby("Accommodation")["Monthly_Expenditure_INR"].mean()
          .round(2).to_string(),
        "",
        "Average expenditure by course:",
        df.groupby("Course")["Monthly_Expenditure_INR"].mean()
          .round(2).to_string(),
        "",
        "Average expenditure by year:",
        df.groupby("Year")["Monthly_Expenditure_INR"].mean()
          .round(2).to_string(),
        "",
        "Allowance-expenditure correlation:",
        str(round(df["Monthly_Allowance_INR"].corr(
            df["Monthly_Expenditure_INR"]), 3)),
        "",
        "Note: These are descriptive comparisons. Group averages do not prove",
        "that course, year, locality or accommodation causes higher expenditure."
    ]
    (folder / "graph_analysis_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    input_file = Path(
        sys.argv[1] if len(sys.argv) > 1
        else "student_cost_of_living_cleaned.csv"
    )
    if not input_file.exists():
        raise FileNotFoundError(
            f"Cannot find {input_file}. Place the cleaned CSV beside this script "
            "or pass its full path as an argument."
        )

    output_folder = Path("student_cost_of_living_graphs")
    output_folder.mkdir(exist_ok=True)

    df = load_data(input_file)

    save_allowance_distribution(df, output_folder)
    save_expenditure_distribution(df, output_folder)
    save_locality_expenditure(df, output_folder)
    save_accommodation_expenditure(df, output_folder)
    save_allowance_expenditure_scatter(df, output_folder)
    save_course_year_comparison(df, output_folder)
    create_summary(df, output_folder)

    print("All six graph files have been created.")
    print(f"Output folder: {output_folder.resolve()}")
    print("Files:")
    for file in sorted(output_folder.iterdir()):
        print(" -", file.name)


if __name__ == "__main__":
    main()
