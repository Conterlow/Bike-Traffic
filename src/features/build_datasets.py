from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import pandas as pd
from pandas.errors import ParserError


def _ensure_sorted(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Возвращает датафрейм, отсортированный по временной колонке по возрастанию."""
    if not df[time_col].is_monotonic_increasing:
        return df.sort_values(time_col).reset_index(drop=True)
    return df.reset_index(drop=True)


def _add_daily_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Календарные признаки для суточных данных."""
    df["dayofweek"] = df[date_col].dt.weekday
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = df[date_col].dt.month
    df["dayofyear"] = df[date_col].dt.dayofyear
    return df


def _add_daily_lags_and_rollings(df: pd.DataFrame) -> pd.DataFrame:
    """Лаги и скользящие средние по суточному трафику без утечки (shift перед rolling)."""
    df["lag_1"] = df["total"].shift(1)
    df["lag_7"] = df["total"].shift(7)
    df["lag_14"] = df["total"].shift(14)
    # rolling считаем только по прошлым значениям (shift) чтобы избежать утечки
    df["rolling_7_mean"] = df["total"].shift(1).rolling(window=7, min_periods=7).mean()
    df["rolling_14_mean"] = df["total"].shift(1).rolling(window=14, min_periods=14).mean()
    return df


def _add_hourly_time_features(df: pd.DataFrame, datetime_col: str = "datetime") -> pd.DataFrame:
    """Календарные признаки для почасовых данных."""
    df["hour"] = df[datetime_col].dt.hour
    df["dayofweek"] = df[datetime_col].dt.weekday
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = df[datetime_col].dt.month
    df["dayofyear"] = df[datetime_col].dt.dayofyear
    return df


def _add_hourly_lags_and_rollings(df: pd.DataFrame) -> pd.DataFrame:
    """Лаги и скользящие средние по часовому трафику без утечки (shift перед rolling)."""
    df["lag_1h"] = df["total"].shift(1)
    df["lag_2h"] = df["total"].shift(2)
    df["lag_24h"] = df["total"].shift(24)
    # rolling считаем только по прошлым часам (shift), чтобы не заглядывать в будущее
    df["rolling_3h_mean"] = df["total"].shift(1).rolling(window=3, min_periods=3).mean()
    df["rolling_24h_mean"] = df["total"].shift(1).rolling(window=24, min_periods=24).mean()
    return df


def create_daily_base_dataset(bike_daily_path: str | Path) -> pd.DataFrame:
    """
    Строит суточный датасет без погоды с лагами/rolling и календарными признаками.
    """
    df = pd.read_csv(bike_daily_path, parse_dates=["date"])
    df = _ensure_sorted(df, "date")

    if "total" not in df.columns:
        raise ValueError("В bike_daily.csv отсутствует колонка 'total'.")

    # Календарные признаки по дате
    df = _add_daily_time_features(df, "date")
    # Лаги и скользящие средние по прошлым значениям трафика
    df = _add_daily_lags_and_rollings(df)
    df["target"] = df["total"]

    columns = [
        "date",
        "target",
        "dayofweek",
        "is_weekend",
        "month",
        "dayofyear",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_7_mean",
        "rolling_14_mean",
    ]

    df = df[columns].dropna().reset_index(drop=True)
    return df


def create_daily_weather_dataset(bike_daily_path: str | Path, weather_daily_path: str | Path) -> pd.DataFrame:
    """
    Строит суточный датасет с погодой, лагами/rolling и календарными признаками.
    """
    bike_daily = pd.read_csv(bike_daily_path, parse_dates=["date"])
    weather_daily = pd.read_csv(weather_daily_path, parse_dates=["date"])

    bike_daily = _ensure_sorted(bike_daily, "date")
    weather_daily = _ensure_sorted(weather_daily, "date")

    required_weather_cols = {"temp_max", "temp_min", "temp_mean", "precip"}
    if not required_weather_cols.issubset(weather_daily.columns):
        missing = required_weather_cols - set(weather_daily.columns)
        raise ValueError(f"В weather_daily.csv отсутствуют колонки: {', '.join(sorted(missing))}")

    merged = bike_daily.merge(weather_daily, on="date", how="inner")

    if "total" not in merged.columns:
        raise ValueError("В bike_daily.csv отсутствует колонка 'total'.")

    # Календарные признаки и временные лаги
    merged = _add_daily_time_features(merged, "date")
    merged = _add_daily_lags_and_rollings(merged)
    merged["target"] = merged["total"]

    columns = [
        "date",
        "target",
        "dayofweek",
        "is_weekend",
        "month",
        "dayofyear",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_7_mean",
        "rolling_14_mean",
        "temp_max",
        "temp_min",
        "temp_mean",
        "precip",
    ]

    merged = merged[columns].dropna().reset_index(drop=True)
    return merged


def create_hourly_dataset(bike_hourly_path: str | Path) -> pd.DataFrame:
    """
    Строит почасовой датасет с лагами/rolling и календарными признаками.
    """
    df = pd.read_csv(bike_hourly_path, parse_dates=["datetime"])
    df = _ensure_sorted(df, "datetime")

    if "total" not in df.columns:
        raise ValueError("В bike_hourly.csv отсутствует колонка 'total'.")

    # Календарные признаки по datetime
    df = _add_hourly_time_features(df, "datetime")
    # Лаги и rolling по прошлым значениям трафика
    df = _add_hourly_lags_and_rollings(df)
    df["target"] = df["total"]

    columns = [
        "datetime",
        "target",
        "hour",
        "dayofweek",
        "is_weekend",
        "month",
        "dayofyear",
        "lag_1h",
        "lag_2h",
        "lag_24h",
        "rolling_3h_mean",
        "rolling_24h_mean",
    ]

    df = df[columns].dropna().reset_index(drop=True)
    return df


def split_time_series(
    df: pd.DataFrame,
    time_col: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Делит отсортированный по времени датафрейм на train/val/test без перемешивания.
    """
    # Гарантируем порядок по времени перед разбиением
    df = _ensure_sorted(df, time_col)
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def save_splits(df: pd.DataFrame, time_col: str, output_dir: Path, base_name: str) -> None:
    """
    Сохраняет train/val/test разбиения во временном порядке в CSV.
    """
    # Разбиваем и сохраняем каждые части в отдельные файлы
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df, val_df, test_df = split_time_series(df, time_col)

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for split_name, split_df in splits.items():
        file_path = output_dir / f"{base_name}_{split_name}.csv"
        split_df.to_csv(file_path, index=False, encoding="utf-8")


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[2]

    bike_daily_path = root_dir / "data" / "processed" / "bike_daily.csv"
    bike_hourly_path = root_dir / "data" / "processed" / "bike_hourly.csv"
    weather_daily_path = root_dir / "data" / "processed" / "weather_daily.csv"
    features_dir = root_dir / "data" / "processed" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    try:
        daily_base_df = create_daily_base_dataset(bike_daily_path)
        daily_base_full_path = features_dir / "daily_base_full.csv"
        daily_base_df.to_csv(daily_base_full_path, index=False, encoding="utf-8")
        save_splits(daily_base_df, "date", features_dir, "daily_base")

        daily_weather_df = create_daily_weather_dataset(bike_daily_path, weather_daily_path)
        daily_weather_full_path = features_dir / "daily_weather_full.csv"
        daily_weather_df.to_csv(daily_weather_full_path, index=False, encoding="utf-8")
        save_splits(daily_weather_df, "date", features_dir, "daily_weather")

        hourly_df = create_hourly_dataset(bike_hourly_path)
        hourly_full_path = features_dir / "hourly_full.csv"
        hourly_df.to_csv(hourly_full_path, index=False, encoding="utf-8")
        save_splits(hourly_df, "datetime", features_dir, "hourly")
    except (FileNotFoundError, ParserError) as error:
        print(f"[Ошибка чтения данных] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:  # pragma: no cover - общая защита от неожиданных ошибок
        print(f"[Неожиданная ошибка] {error}", file=sys.stderr)
        sys.exit(1)
