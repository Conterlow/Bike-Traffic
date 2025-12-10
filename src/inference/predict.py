from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

ModelType = object
DateLike = Union[str, dt.date, pd.Timestamp]
DateTimeLike = Union[str, dt.datetime, pd.Timestamp]

# Корень проекта и пути к оффлайн-прогнозам
ROOT_DIR = Path(__file__).resolve().parents[2]
DAILY_FORECAST_PATH = ROOT_DIR / "data" / "processed" / "forecast_daily_full.csv"
HOURLY_FORECAST_PATH = ROOT_DIR / "data" / "processed" / "forecast_hourly_today.csv"


def load_model_and_meta(model_name: str, models_dir: Union[str, Path]) -> Tuple[ModelType, dict]:
    """Загружает обученную модель и метаданные по имени модели из директории models_dir."""
    models_dir = Path(models_dir)
    model_path = models_dir / f"{model_name}_model.pkl"
    meta_path = models_dir / f"{model_name}_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Файл метаданных не найден: {meta_path}")

    try:
        model = joblib.load(model_path)
    except Exception as err:  # pragma: no cover - защита от неожиданных форматов
        raise ValueError(f"Не удалось загрузить модель {model_path}: {err}") from err

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as err:
        raise ValueError(f"Не удалось прочитать метаданные {meta_path}: {err}") from err

    return model, meta


def load_features_full(dataset_name: str, features_dir: Union[str, Path], time_col: str) -> pd.DataFrame:
    """Читает полный подготовленный датасет признаков и таргета, сортирует и убирает дубли."""
    features_dir = Path(features_dir)
    path = features_dir / f"{dataset_name}_full.csv"
    if not path.exists():
        raise FileNotFoundError(f"Файл фич не найден: {path}")

    df = pd.read_csv(path, parse_dates=[time_col])
    # Упорядочиваем по времени и сбрасываем индекс
    df = df.sort_values(time_col).reset_index(drop=True)
    # Убираем полные дубликаты, если вдруг остались
    df = df.drop_duplicates()
    # Убираем дубликаты по времени, оставляя первую строку
    df = df.drop_duplicates(subset=[time_col], keep="first").reset_index(drop=True)
    return df


def _get_feature_names(meta: dict) -> list[str]:
    """Достаёт список признаков из метаданных (feature_columns/feature_names)."""
    feature_cols = meta.get("feature_columns") or meta.get("feature_names")
    if not feature_cols:
        raise ValueError("В метаданных отсутствует список признаков.")
    return feature_cols


def predict_daily_base_for_date(
    date_value: DateLike, features_dir: Union[str, Path], models_dir: Union[str, Path]
) -> float:
    """Делает прогноз дневного трафика без погоды для заданной даты."""
    date_ts = pd.to_datetime(date_value).normalize()

    # Сначала пытаемся вернуть оффлайн-прогноз, если он уже посчитан
    if DAILY_FORECAST_PATH.exists():
        try:
            df_forecast = pd.read_csv(DAILY_FORECAST_PATH, parse_dates=["date"])
            row_offline = df_forecast[df_forecast["date"].dt.date == date_ts.date()]
            if not row_offline.empty:
                return float(row_offline.iloc[0]["forecast_total"])
        except Exception:
            # В случае проблем с чтением файла оффлайн-прогнозов идём по старой ветке
            pass

    # Загружаем полный набор фич для daily_base
    df = load_features_full("daily_base", features_dir, time_col="date")
    # Ищем готовые фичи для указанной даты
    row = df[df["date"] == date_ts]
    if row.empty:
        raise ValueError(f"Нет данных фич для даты {date_ts.date()}.")

    model, meta = load_model_and_meta("daily_base", models_dir)
    feature_cols = _get_feature_names(meta)

    # Формируем вектор признаков в нужном порядке
    X = row[feature_cols].values.reshape(1, -1)
    # Прогноз модели
    pred = model.predict(X)
    return float(pred[0])


def predict_daily_weather_for_date(
    date_value: DateLike,
    features_dir: Union[str, Path],
    models_dir: Union[str, Path],
    external_weather: Optional[dict] = None,
) -> float:
    """Делает прогноз дневного трафика с погодой для заданной даты, при необходимости подменяя погодные признаки."""
    date_ts = pd.to_datetime(date_value).normalize()

    # Сначала пытаемся вернуть оффлайн-прогноз, если он уже посчитан
    if DAILY_FORECAST_PATH.exists():
        try:
            df_forecast = pd.read_csv(DAILY_FORECAST_PATH, parse_dates=["date"])
            row_offline = df_forecast[df_forecast["date"].dt.date == date_ts.date()]
            if not row_offline.empty:
                return float(row_offline.iloc[0]["forecast_total"])
        except Exception:
            pass

    # Загружаем полный набор фич для daily_weather
    df = load_features_full("daily_weather", features_dir, time_col="date")
    # Ищем готовые фичи для указанной даты
    row = df[df["date"] == date_ts]
    if row.empty:
        raise ValueError(f"Нет данных фич для даты {date_ts.date()}.")

    # При наличии актуальной погоды подменяем соответствующие колонки
    if external_weather is not None:
        weather_cols = ["temp_max", "temp_min", "temp_mean", "precip"]
        for col in weather_cols:
            if col in external_weather:
                row.loc[:, col] = float(external_weather[col])

    model, meta = load_model_and_meta("daily_weather", models_dir)
    feature_cols = _get_feature_names(meta)

    # Формируем вектор признаков в нужном порядке
    X = row[feature_cols].values.reshape(1, -1)
    pred = model.predict(X)
    return float(pred[0])


def predict_hourly_for_datetime(
    dt_value: DateTimeLike, features_dir: Union[str, Path], models_dir: Union[str, Path]
) -> float:
    """Делает прогноз почасового трафика для конкретного часа."""
    dt_ts = pd.to_datetime(dt_value)
    # Округляем до начала часа, убирая минуты/секунды
    dt_ts = dt_ts.replace(minute=0, second=0, microsecond=0, nanosecond=0)

    # Сначала пробуем воспользоваться оффлайн-прогнозом на сегодня
    if HOURLY_FORECAST_PATH.exists():
        try:
            df_forecast = pd.read_csv(HOURLY_FORECAST_PATH, parse_dates=["datetime"])
            row_offline = df_forecast[df_forecast["datetime"] == dt_ts]
            if not row_offline.empty:
                # В оффлайн-файле значение хранится в колонке forecast_total
                col_name = "forecast_total_hourly" if "forecast_total_hourly" in row_offline.columns else "forecast_total"
                return float(row_offline.iloc[0][col_name])
        except Exception:
            # Если не удалось прочитать оффлайн-файл или не нашли нужный час — используем старую логику
            pass

    df = load_features_full("hourly", features_dir, time_col="datetime")
    # Ищем готовые фичи для указанного часа
    row = df[df["datetime"] == dt_ts]
    if row.empty:
        raise ValueError(f"Нет данных фич для часа {dt_ts}.")

    model, meta = load_model_and_meta("hourly", models_dir)
    feature_cols = _get_feature_names(meta)

    X = row[feature_cols].values.reshape(1, -1)
    pred = model.predict(X)
    return float(pred[0])


def predict_daily_with_optional_weather(
    date_value: DateLike,
    features_dir: Union[str, Path],
    models_dir: Union[str, Path],
    external_weather: Optional[dict] = None,
) -> float:
    """Единая точка входа: если есть внешняя погода — используем модель с погодой, иначе базовую без погоды."""
    # Сначала пытаемся вернуть оффлайн-прогноз, если он уже посчитан
    date_ts = pd.to_datetime(date_value).normalize()
    if DAILY_FORECAST_PATH.exists():
        try:
            df_forecast = pd.read_csv(DAILY_FORECAST_PATH, parse_dates=["date"])
            row_offline = df_forecast[df_forecast["date"].dt.date == date_ts.date()]
            if not row_offline.empty:
                return float(row_offline.iloc[0]["forecast_total"])
        except Exception:
            pass

    # Если оффлайн-прогноза нет, используем «онлайн» путь
    if external_weather is not None:
        return predict_daily_weather_for_date(date_value, features_dir, models_dir, external_weather)
    return predict_daily_base_for_date(date_value, features_dir, models_dir)


if __name__ == "__main__":
    # Небольшая демонстрация работы инференса
    root_dir = Path(__file__).resolve().parents[2]
    features_dir = root_dir / "data" / "processed" / "features"
    models_dir = root_dir / "models"

    try:
        # Берём последнюю доступную дату из daily_base_full для проверки
        daily_df = load_features_full("daily_base", features_dir, time_col="date")
        last_date = daily_df["date"].max()
        daily_pred = predict_daily_base_for_date(last_date, features_dir, models_dir)
        print(f"Прогноз дневного трафика (без погоды) на дату {last_date.date()}: {daily_pred:.2f}")
    except Exception as err:
        print(f"Не удалось выполнить дневной прогноз: {err}")

    try:
        # Берём первый доступный час из hourly_full для проверки
        hourly_df = load_features_full("hourly", features_dir, time_col="datetime")
        sample_dt = hourly_df["datetime"].iloc[0]
        hourly_pred = predict_hourly_for_datetime(sample_dt, features_dir, models_dir)
        print(f"Прогноз почасового трафика на {sample_dt}: {hourly_pred:.2f}")
    except Exception as err:
        print(f"Не удалось выполнить почасовой прогноз: {err}")
