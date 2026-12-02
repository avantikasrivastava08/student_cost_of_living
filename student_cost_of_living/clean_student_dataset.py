"""
Student Cost of Living Dataset Cleaner
"""

import sys
from pathlib import Path
import pandas as pd


def clean_text(value):
    """Remove extra spaces and make text consistently formatted."""
    if pd.isna(value):
        return value
    return " ".join(str(value).strip().split())


def standardize_categories(df):
    """Fix common spelling, spacing and capitalization variations."""
    # Normalize text columns first
    text_columns = df.select_dtypes(include=["object"]).columns
    for column in text_columns:
        df[column] = df[column].apply(clean_text)

    # Standardize known category variations
    replacements = {
        "Accommodation": {
            "hostel": "Hostel",
            "In Campus Hostel": "In-campus Hostel",
            "In-campus hostel": "In-campus Hostel",
            "PG": "PG",
            "Flat": "Flat",
            "Home": "Home",
        },
        "Gender": {
            "female": "Female",
            "MALE": "Male",
            "male": "Male",
        },
        "Locality": {
            "Out Campus": "Out-campus",
            "In Campus": "In-campus",
        },
        "Campus": {
            "Bidholli": "Bidholi",
            "bidholi": "Bidholi",
        },
        "Course": {
            "BTech CSE DataScience": "BTech CSE Data Science",
            "Btech CSE": "BTech CSE",
            "B.Tech CSE": "BTech CSE",
        },
    }

    for column, mapping in replacements.items():
        if column in df.columns:
            df[column] = df[column].replace(mapping)

    return df


def clean_dataset(input_file, output_file):
    df = pd.read_csv(input_file)

    original_rows = len(df)
    original_missing = int(df.isna().sum().sum())
    original_duplicates = int(df.duplicated().sum())

    # 1. Remove fully duplicated records
    df = df.drop_duplicates().copy()
    duplicates_removed = original_rows - len(df)

    # 2. Convert numeric fields to numeric values
    numeric_columns = [
        "Monthly_Allowance_INR",
        "Monthly_Expenditure_INR",
        "Age",
        "Year",
        "Student_ID",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # 3. Treat impossible negative financial values and unrealistic ages as missing
    for column in ["Monthly_Allowance_INR", "Monthly_Expenditure_INR"]:
        if column in df.columns:
            df.loc[df[column] < 0, column] = pd.NA

    if "Age" in df.columns:
        df.loc[(df["Age"] < 16) | (df["Age"] > 100), "Age"] = pd.NA

    # 4. Standardize text categories and spelling variations
    df = standardize_categories(df)

    # 5. Fill missing numeric values using the median
    numeric_fill_columns = [
        "Monthly_Allowance_INR",
        "Monthly_Expenditure_INR",
        "Age",
    ]
    numeric_fill_counts = {}
    for column in numeric_fill_columns:
        if column in df.columns:
            missing_count = int(df[column].isna().sum())
            if missing_count:
                median_value = df[column].median()
                df[column] = df[column].fillna(median_value)
            numeric_fill_counts[column] = missing_count

    # 6. Fill missing categorical values using the most frequent value (mode)
    categorical_columns = [
        "Name", "Accommodation", "Gender", "Locality",
        "Campus", "Course"
    ]
    categorical_fill_counts = {}
    for column in categorical_columns:
        if column in df.columns:
            missing_count = int(df[column].isna().sum())
            if missing_count:
                modes = df[column].mode(dropna=True)
                if not modes.empty:
                    df[column] = df[column].fillna(modes.iloc[0])
            categorical_fill_counts[column] = missing_count

    # 7. Save cleaned data
    df.to_csv(output_file, index=False)

    # 8. Create a simple cleaning report
    remaining_missing = int(df.isna().sum().sum())
    report_file = Path(output_file).with_name("cleaning_report.txt")

    report_lines = [
        "STUDENT COST OF LIVING DATASET - CLEANING REPORT",
        "=" * 52,
        f"Input file: {input_file}",
        f"Output file: {output_file}",
        f"Original rows: {original_rows}",
        f"Rows after removing duplicates: {len(df)}",
        f"Duplicate rows removed: {duplicates_removed}",
        f"Exact duplicate count detected: {original_duplicates}",
        f"Missing cells before cleaning: {original_missing}",
        f"Missing cells after cleaning: {remaining_missing}",
        "",
        "Missing numeric values filled with median:",
    ]
    report_lines.extend(
        f"  {column}: {count}" for column, count in numeric_fill_counts.items()
    )
    report_lines.append("")
    report_lines.append("Missing categorical values filled with mode:")
    report_lines.extend(
        f"  {column}: {count}" for column, count in categorical_fill_counts.items()
    )
    report_lines.extend([
        "",
        "Final data types:",
        df.dtypes.to_string(),
        "",
        "Final missing-value count by column:",
        df.isna().sum().to_string(),
    ])
    report_file.write_text("\n".join(report_lines), encoding="utf-8")

    print("Dataset cleaning completed successfully!")
    print(f"Cleaned dataset saved to: {output_file}")
    print(f"Cleaning report saved to: {report_file}")
    print(f"Rows before cleaning: {original_rows}")
    print(f"Rows after cleaning: {len(df)}")
    print(f"Duplicate rows removed: {duplicates_removed}")
    print(f"Missing cells remaining: {remaining_missing}")


if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "student_cost_of_living_raw_60.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "student_cost_of_living_cleaned.csv"

    if not Path(input_path).exists():
        raise FileNotFoundError(
            f"Could not find '{input_path}'. Put the CSV in the same folder "
            "as this Python program or provide its full path."
        )

    clean_dataset(input_path, output_path)
