from __future__ import annotations

import json
from datetime import date, datetime, timedelta, time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from src.inference.predict import load_model_and_meta
from src.weather.api import fetch_seattle_daily_forecast

SEATTLE_TZ = ZoneInfo("America/Los_Angeles")


def _load_daily_features(features_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Загружает полные дневные фичи для base и weather моделей."""
    base_path = features_dir / "daily_base_full.csv"
    weather_path = features_dir / "daily_weather_full.csv"
    daily_base = pd.read_csv(base_path, parse_dates=["date"])
    daily_weather = pd.read_csv(weather_path, parse_dates=["date"])
    return daily_base.sort_values("date"), daily_weather.sort_values("date")


def _build_history_total(daily_base: pd.DataFrame) -> dict:
    """Строит историю трафика (дата -> target) из исторического ряда."""
    history = {}
    for _, row in daily_base.iterrows():
        history[row["date"].date()] = float(row["target"])
    return history


def _compute_lags_and_rollings(history: dict, current_date: date) -> Optional[dict]:
    """Готовит лаги и rolling, если хватает данных; иначе возвращает None."""
    # Проверяем наличие всех нужных лагов в истории
    required_days = [current_date - timedelta(days=1), current_date - timedelta(days=7), current_date - timedelta(days=14)]
    if any(day not in history for day in required_days):
        return None

    # Собираем значения для окон
    last_7 = [history.get(current_date - timedelta(days=i)) for i in range(1, 8)]
    last_14 = [history.get(current_date - timedelta(days=i)) for i in range(1, 15)]
    if any(val is None for val in last_7) or any(val is None for val in last_14):
        return None

    lag_1 = history[current_date - timedelta(days=1)]
    lag_7 = history[current_date - timedelta(days=7)]
    lag_14 = history[current_date - timedelta(days=14)]
    rolling_7_mean = float(np.mean(last_7))
    rolling_14_mean = float(np.mean(last_14))

    return {
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "rolling_7_mean": rolling_7_mean,
        "rolling_14_mean": rolling_14_mean,
    }


def _get_weather_map(end_of_year: date) -> dict:
    """Получает прогноз погоды до конца года и возвращает словарь дата -> погода."""
    forecast_days = max(1, (end_of_year - datetime.now(SEATTLE_TZ).date()).days + 1)
    weather_df = fetch_seattle_daily_forecast(forecast_days=forecast_days)
    if weather_df is None or weather_df.empty:
        return {}
    weather_map = {}
    for _, row in weather_df.iterrows():
        weather_map[row["date"]] = {
            "temp_max": float(row["temp_max"]),
            "temp_min": float(row["temp_min"]),
            "temp_mean": float(row["temp_mean"]),
            "precip": float(row["precip"]),
        }
    return weather_map


def precompute_daily_forecast_to_year_end(today: date | None = None) -> None:
    """Достраивает дневной ряд до конца года, используя модель с погодой при наличии прогноза."""
    root_dir = Path(__file__).resolve().parents[2]
    features_dir = root_dir / "data" / "processed" / "features"
    models_dir = root_dir / "models"
    output_path = root_dir / "data" / "processed" / "forecast_daily_full.csv"

    # Определяем текущую дату в часовом поясе Сиэтла
    if today is None:
        today = datetime.now(SEATTLE_TZ).date()

    daily_base, daily_weather = _load_daily_features(features_dir)
    if daily_base.empty:
        print("Пустой набор daily_base_full.csv — нечего предсказывать.")
        return

    max_date_train = daily_base["date"].max().date()
    end_of_year = date(today.year, 12, 31)
    history_total = _build_history_total(daily_base)

    # Загружаем модели и метаданные один раз
    base_model, base_meta = load_model_and_meta("daily_base", models_dir)
    weather_model, weather_meta = load_model_and_meta("daily_weather", models_dir)
    base_features = base_meta.get("feature_columns") or base_meta.get("feature_names")
    weather_features = weather_meta.get("feature_columns") or weather_meta.get("feature_names")

    weather_map = _get_weather_map(end_of_year)

    records = []
    current_date = max_date_train + timedelta(days=1)
    while current_date <= end_of_year:
        lags = _compute_lags_and_rollings(history_total, current_date)
        if lags is None:
            # Недостаточно истории для лагов/окна — пробуем следующую дату
            current_date += timedelta(days=1)
            continue

        # Календарные признаки
        dayofweek = current_date.weekday()
        is_weekend = 1 if dayofweek >= 5 else 0
        month = current_date.month
        dayofyear = current_date.timetuple().tm_yday

        common = {
            "dayofweek": dayofweek,
            "is_weekend": is_weekend,
            "month": month,
            "dayofyear": dayofyear,
            **lags,
        }

        weather = weather_map.get(current_date)
        if weather:
            # Используем модель с погодой
            feature_row = {**common, **weather}
            feature_df = pd.DataFrame([feature_row])[weather_features]
            pred = weather_model.predict(feature_df.values)[0]
            model_used = "daily_weather"
            has_weather = True
        else:
            # Используем базовую модель без погоды
            feature_df = pd.DataFrame([common])[base_features]
            pred = base_model.predict(feature_df.values)[0]
            model_used = "daily_base"
            has_weather = False

        forecast_value = float(pred)
        history_total[current_date] = forecast_value
        records.append(
            {
                "date": current_date,
                "forecast_total": forecast_value,
                "model_used": model_used,
                "has_weather": has_weather,
            }
        )

        current_date += timedelta(days=1)

    if records:
        df_out = pd.DataFrame(records)
        df_out.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Сохранён дневной оффлайн-прогноз: {output_path} ({len(records)} строк)")
    else:
        print("Не удалось сформировать дневной оффлайн-прогноз (нет данных или лагов).")


def precompute_hourly_forecast_autoregressive(today: date | None = None) -> None:
    """Достраивает почасовой ряд от последнего реального часа до конца текущего дня и сохраняет прогноз."""
    seattle_tz = ZoneInfo("America/Los_Angeles")
    if today is None:
        today = datetime.now(seattle_tz).date()

    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "processed"
    models_dir = root_dir / "models"

    try:
        hourly_df = pd.read_csv(data_dir / "bike_hourly.csv", parse_dates=["datetime"])
    except Exception as err:
        print(f"Не удалось загрузить bike_hourly.csv: {err}")
        return

    if hourly_df.empty:
        print("Почасовой датасет пуст, нечего прогнозировать.")
        return

    # История трафика по часам
    history = hourly_df.set_index("datetime")["total"].sort_index()
    last_real_dt = history.index.max().to_pydatetime().replace(tzinfo=seattle_tz)
    last_real_date = last_real_dt.date()

    # Загружаем модель и метаданные для почасового прогноза
    try:
        hourly_model, hourly_meta = load_model_and_meta("hourly", models_dir)
    except Exception as err:
        print(f"Не удалось загрузить почасовую модель: {err}")
        return
    feature_names = hourly_meta.get("feature_names") or hourly_meta.get("feature_columns")
    if not feature_names:
        print("В метаданных hourly отсутствует список признаков.")
        return

    end_of_today = datetime.combine(today, time(23, 0), tzinfo=seattle_tz)

    # Авторегрессия от последнего реального часа до конца дня (если данные не покрывают сегодня)
    if last_real_date < today:
        cur_dt = last_real_dt + timedelta(hours=1)
        while cur_dt <= end_of_today:
            cur_naive = cur_dt.replace(tzinfo=None)
            lag_1h_dt = cur_naive - timedelta(hours=1)
            lag_2h_dt = cur_naive - timedelta(hours=2)
            lag_24h_dt = cur_naive - timedelta(hours=24)

            # Проверяем, что все необходимые лаги доступны
            if not all(ts in history.index for ts in [lag_1h_dt, lag_2h_dt, lag_24h_dt]):
                cur_dt += timedelta(hours=1)
                continue

            # Rolling окна по прошлым значениям
            window_3 = history.loc[(history.index < cur_naive) & (history.index >= cur_naive - timedelta(hours=3))]
            window_24 = history.loc[(history.index < cur_naive) & (history.index >= cur_naive - timedelta(hours=24))]
            if len(window_3) < 3 or len(window_24) < 24:
                cur_dt += timedelta(hours=1)
                continue

            features = {
                "hour": cur_dt.hour,
                "dayofweek": cur_dt.weekday(),
                "is_weekend": 1 if cur_dt.weekday() >= 5 else 0,
                "month": cur_dt.month,
                "dayofyear": cur_dt.timetuple().tm_yday,
                "lag_1h": float(history[lag_1h_dt]),
                "lag_2h": float(history[lag_2h_dt]),
                "lag_24h": float(history[lag_24h_dt]),
                "rolling_3h_mean": float(window_3.mean()),
                "rolling_24h_mean": float(window_24.mean()),
            }

            X = pd.DataFrame([features], columns=feature_names)
            try:
                y_pred = float(hourly_model.predict(X)[0])
            except Exception as err:
                print(f"Не удалось получить прогноз для {cur_dt}: {err}")
                cur_dt += timedelta(hours=1)
                continue

            # Добавляем прогноз в историю для следующих шагов
            history.loc[cur_naive] = y_pred
            history = history.sort_index()
            cur_dt += timedelta(hours=1)

    # Формируем прогноз на весь текущий день (используя историю, в том числе предсказанные значения)
    rows = []
    day_start = datetime.combine(today, time(0, 0), tzinfo=seattle_tz)
    day_end = datetime.combine(today, time(23, 0), tzinfo=seattle_tz)
    cur_dt = day_start
    while cur_dt <= day_end:
        val = history.get(cur_dt.replace(tzinfo=None))
        if val is not None:
            rows.append({"datetime": cur_dt.isoformat(), "forecast_total": float(val)})
        cur_dt += timedelta(hours=1)

    output_path = data_dir / "forecast_hourly_today.csv"
    if rows:
        df_forecast = pd.DataFrame(rows)
        df_forecast.to_csv(output_path, index=False, encoding="utf-8")
        print(f"Сохранён почасовой оффлайн-прогноз на сегодня: {output_path} ({len(df_forecast)} строк)")
    else:
        print("Не удалось сформировать почасовой оффлайн-прогноз на сегодня: нет доступных данных.")


if __name__ == "__main__":
    seattle_tz = ZoneInfo("America/Los_Angeles")
    today_date = datetime.now(seattle_tz).date()
    precompute_daily_forecast_to_year_end(today_date)
    precompute_hourly_forecast_autoregressive(today_date)
    print("Оффлайн-прогноз обновлён.")
