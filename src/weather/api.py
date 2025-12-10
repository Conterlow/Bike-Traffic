from __future__ import annotations

import datetime as dt
import json
import sys
from typing import Optional

try:
    import requests
except ImportError:  # pragma: no cover - мягкая деградация, если зависимость не установлена
    requests = None

try:
    import pandas as pd
except ImportError:  # pragma: no cover - мягкая деградация, если зависимость не установлена
    pd = None

from zoneinfo import ZoneInfo

# Константы для вызова Open-Meteo
BASE_URL = "https://api.open-meteo.com/v1/forecast"
SEATTLE_LAT = 47.6062
SEATTLE_LON = -122.3321
SEATTLE_TIMEZONE = "America/Los_Angeles"


def fetch_seattle_daily_forecast(forecast_days: int = 3) -> Optional[pd.DataFrame]:
    """
    Получает дневной прогноз для Сиэтла из Open-Meteo и возвращает датафрейм с колонками
    date, temp_max, temp_min, temp_mean, precip.
    """
    if requests is None or pd is None:
        print("Не удалось импортировать requests или pandas — получение прогноза недоступно.")
        return None

    # Формируем параметры запроса: координаты, нужные ежедневные показатели, часовой пояс
    params = {
        "latitude": SEATTLE_LAT,
        "longitude": SEATTLE_LON,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": forecast_days,
        "timezone": SEATTLE_TIMEZONE,
    }

    try:
        # Отправляем запрос к Open-Meteo
        response = requests.get(BASE_URL, params=params, timeout=10)
        # Проверяем HTTP-статус
        response.raise_for_status()
        # Разбираем JSON-ответ
        data = response.json()
        daily = data.get("daily")
        if not daily:
            raise ValueError("В ответе отсутствует блок 'daily'.")

        # Строим датафрейм из ежедневных массивов
        df = pd.DataFrame(daily)
        if df.empty:
            raise ValueError("Пустой ответ 'daily' от API.")

        # Приводим время к дате и переименовываем колонки под обучающий формат
        df["date"] = pd.to_datetime(df["time"]).dt.date
        rename_map = {
            "temperature_2m_max": "temp_max",
            "temperature_2m_min": "temp_min",
            "precipitation_sum": "precip",
        }
        df = df.rename(columns=rename_map)
        # Рассчитываем среднюю температуру
        df["temp_mean"] = (df["temp_max"] + df["temp_min"]) / 2
        df = df[["date", "temp_max", "temp_min", "temp_mean", "precip"]]
        df = df.sort_values("date").reset_index(drop=True)
        return df

    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError) as err:
        print(f"Не удалось получить прогноз погоды из Open-Meteo: {err}")
        return None


def _extract_day(df: pd.DataFrame, target_date: dt.date) -> Optional[dict]:
    """Ищет строку с нужной датой и возвращает словарь признаков."""
    if df is None or df.empty:
        return None
    # Ищем совпадение по дате
    day_row = df[df["date"] == target_date]
    if day_row.empty:
        return None
    row = day_row.iloc[0]
    return {
        "date": row["date"].isoformat() if isinstance(row["date"], dt.date) else str(row["date"]),
        "temp_max": float(row["temp_max"]),
        "temp_min": float(row["temp_min"]),
        "temp_mean": float(row["temp_mean"]),
        "precip": float(row["precip"]),
    }


def get_weather_today_seattle() -> Optional[dict]:
    """Возвращает прогноз на сегодня для Сиэтла в формате обучающего набора."""
    today = dt.datetime.now(ZoneInfo(SEATTLE_TIMEZONE)).date()
    # Запрашиваем несколько дней прогноза, чтобы точно получить сегодняшний
    df = fetch_seattle_daily_forecast(forecast_days=3)
    if df is None:
        return None
    result = _extract_day(df, today)
    if result is None:
        print("Прогноз на сегодня не найден в ответе API.")
    return result


def get_weather_tomorrow_seattle() -> Optional[dict]:
    """Возвращает прогноз на завтра для Сиэтла в формате обучающего набора."""
    today = dt.datetime.now(ZoneInfo(SEATTLE_TIMEZONE)).date()
    tomorrow = today + dt.timedelta(days=1)
    # Запрашиваем несколько дней прогноза, чтобы включить завтрашний день
    df = fetch_seattle_daily_forecast(forecast_days=3)
    if df is None:
        return None
    result = _extract_day(df, tomorrow)
    if result is None:
        print("Прогноз на завтра не найден в ответе API.")
    return result


if __name__ == "__main__":
    # Ручная проверка работы адаптера
    try:
        today_weather = get_weather_today_seattle()
        tomorrow_weather = get_weather_tomorrow_seattle()
    except Exception as error:  # pragma: no cover - защита от неожиданных сбоев
        print(f"Не удалось получить погодные данные: {error}")
        sys.exit(0)

    print("Погода на сегодня для Сиэтла:")
    if today_weather is None:
        print("  данные недоступны")
    else:
        print(json.dumps(today_weather, ensure_ascii=False, indent=2))

    print("\nПогода на завтра для Сиэтла:")
    if tomorrow_weather is None:
        print("  данные недоступны")
    else:
        print(json.dumps(tomorrow_weather, ensure_ascii=False, indent=2))
