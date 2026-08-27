"""Week 2 - Data Collection, Cleaning, and Preprocessing for Logistics Analysis."""

from pathlib import Path
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

RAW_FILE = Path("raw_logistics_data.csv")
CLEAN_FILE = Path("cleaned_logistics_data.csv")


def load_data(path=RAW_FILE):
    return pd.read_csv(path)


def standardize_text(df):
    df = df.copy()

    for column in ["country", "shipment_mode", "warehouse"]:
        df[column] = df[column].astype("string").str.strip()

    df["shipment_mode"] = df["shipment_mode"].str.title()
    return df


def convert_dates(df):
    df = df.copy()

    for column in [
        "order_date",
        "scheduled_delivery_date",
        "delivered_date",
    ]:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    return df


def remove_duplicates(df):
    return df.drop_duplicates(
        subset="shipment_id",
        keep="first"
    ).copy()


def impute_missing_values(df):
    df = df.copy()

    numeric_columns = [
        "weight_kg",
        "freight_cost_usd",
        "distance_hundred_km",
        "line_item_quantity",
    ]

    for column in numeric_columns:
        mode_median = (
            df.groupby("shipment_mode")[column]
            .transform("median")
        )

        df[column] = (
            df[column]
            .fillna(mode_median)
            .fillna(df[column].median())
        )

    df["line_item_quantity"] = (
        df["line_item_quantity"]
        .round()
        .astype(int)
    )

    return df


def iqr_cap(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return series.clip(
        lower=lower,
        upper=upper
    )


def handle_outliers(df):
    df = df.copy()

    df["freight_cost_usd"] = iqr_cap(
        df["freight_cost_usd"]
    )

    df["weight_kg"] = iqr_cap(
        df["weight_kg"]
    )

    return df


def create_features(df):
    df = df.copy()

    df["delivery_delay_days"] = (
        df["delivered_date"]
        - df["scheduled_delivery_date"]
    ).dt.days

    df["on_time_flag"] = (
        df["delivery_delay_days"] <= 0
    ).astype(int)

    df["freight_cost_per_kg"] = (
        df["freight_cost_usd"]
        / df["weight_kg"]
    ).round(2)

    return df


def normalize_numeric_features(df):
    df = df.copy()

    columns = [
        "weight_kg",
        "freight_cost_usd",
        "distance_hundred_km",
        "line_item_quantity",
    ]

    scaler = MinMaxScaler()

    normalized = scaler.fit_transform(
        df[columns]
    )

    for index, column in enumerate(columns):
        df[f"{column}_norm"] = (
            normalized[:, index]
        ).round(4)

    return df


def preprocess(df):
    df = standardize_text(df)
    df = convert_dates(df)
    df = remove_duplicates(df)
    df = impute_missing_values(df)
    df = handle_outliers(df)
    df = create_features(df)
    df = normalize_numeric_features(df)

    return df


def quality_summary(raw, clean):
    print("Raw rows:", len(raw))
    print("Clean rows:", len(clean))

    print(
        "Raw missing cells:",
        int(raw.isna().sum().sum())
    )

    print(
        "Clean missing cells:",
        int(clean.isna().sum().sum())
    )

    print(
        "Duplicate shipment IDs removed:",
        int(
            raw.duplicated(
                subset="shipment_id"
            ).sum()
        )
    )

    print(
        "On-time delivery rate:",
        f"{clean['on_time_flag'].mean() * 100:.1f}%"
    )


if __name__ == "__main__":

    raw_data = load_data()

    clean_data = preprocess(
        raw_data
    )

    clean_data.to_csv(
        CLEAN_FILE,
        index=False,
        date_format="%Y-%m-%d"
    )

    quality_summary(
        raw_data,
        clean_data
    )

    print(
        f"\nSaved cleaned data to: {CLEAN_FILE}"
    )
