"""
Модуль для подготовки данных о велосипедном трафике и погоде.

Этот модуль содержит функции для преобразования сырых данных из CSV-файлов
в подготовленные датасеты для анализа.
"""

import sys
from pathlib import Path
from typing import Union

import pandas as pd
from pandas import DateOffset

# Сдвиг по годам, чтобы данные выглядели как 2023–2025 вместо 2012–2014
YEAR_OFFSET = 11


def prepare_hourly_dataset(
    raw_csv_path: Union[str, Path], 
    output_csv_path: Union[str, Path]
) -> None:
    """
    Подготовка почасового датасета велосипедного трафика.
    
    Функция считывает исходный файл FremontHourly.csv, выполняет очистку данных,
    переименовывает колонки и сохраняет результат.
    
    Args:
        raw_csv_path: Путь к исходному файлу FremontHourly.csv
        output_csv_path: Путь для сохранения обработанного датасета
    """
    # Загружаем исходный файл с автоматическим парсингом даты
    df = pd.read_csv(raw_csv_path, parse_dates=['Date'])
    
    # Сдвигаем весь временной ряд на YEAR_OFFSET лет вперёд (для диапазона 2023–2025)
    df["Date"] = df["Date"] + DateOffset(years=YEAR_OFFSET)
    
    # Проверяем наличие колонки Date
    if 'Date' not in df.columns:
        raise ValueError("Колонка 'Date' не найдена в исходном файле")
    
    # Сортируем данные по дате по возрастанию
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Получаем названия колонок со счётчиками (все кроме Date)
    counter_columns = [col for col in df.columns if col != 'Date']
    
    if len(counter_columns) != 2:
        raise ValueError(f"Ожидается ровно 2 колонки счётчиков, найдено: {len(counter_columns)}")
    
    # Переименовываем колонки: Date -> datetime, счётчики -> northbound и southbound
    rename_dict = {
        'Date': 'datetime',
        counter_columns[0]: 'northbound',
        counter_columns[1]: 'southbound'
    }
    df = df.rename(columns=rename_dict)
    
    # Добавляем колонку с общим трафиком (сумма northbound и southbound)
    df['total'] = df['northbound'] + df['southbound']
    
    # Оставляем только нужные колонки в требуемом порядке
    df = df[['datetime', 'northbound', 'southbound', 'total']]
    
    # Удаляем дубликаты по datetime, оставляя первую запись
    df = df.drop_duplicates(subset=['datetime'], keep='first')
    
    # Удаляем строки с пропущенными значениями
    df = df.dropna()
    
    # Сохраняем подготовленный датасет
    df.to_csv(output_csv_path, index=False, encoding='utf-8')
    print(f"Почасовой датасет сохранён: {output_csv_path} ({len(df)} записей)")


def prepare_daily_dataset(
    hourly_csv_path: Union[str, Path], 
    output_csv_path: Union[str, Path]
) -> None:
    """
    Подготовка дневного датасета велосипедного трафика на основе почасовых данных.
    
    Функция считывает почасовой датасет, группирует данные по дням и вычисляет
    суммарный трафик за каждый день.
    
    Args:
        hourly_csv_path: Путь к файлу с почасовыми данными
        output_csv_path: Путь для сохранения дневного датасета
    """
    # Загружаем почасовой датасет
    hourly_df = pd.read_csv(hourly_csv_path, parse_dates=['datetime'])
    
    # Извлекаем дату из datetime (без времени)
    hourly_df['date'] = hourly_df['datetime'].dt.date
    
    # Группируем по датам и суммируем трафик
    daily_df = hourly_df.groupby('date')[['northbound', 'southbound', 'total']].sum().reset_index()
    
    # Сортируем по дате по возрастанию
    daily_df = daily_df.sort_values('date').reset_index(drop=True)
    
    # Удаляем строки с пропущенными значениями
    daily_df = daily_df.dropna()
    
    # Сохраняем дневной датасет
    daily_df.to_csv(output_csv_path, index=False, encoding='utf-8')
    print(f"Дневной датасет сохранён: {output_csv_path} ({len(daily_df)} записей)")


def prepare_weather_daily(
    raw_weather_path: Union[str, Path], 
    output_csv_path: Union[str, Path]
) -> None:
    """
    Подготовка дневного датасета погодных данных.
    
    Функция считывает файл SeaTacWeather.csv, обрабатывает погодные признаки
    и сохраняет дневные агрегированные данные.
    
    Args:
        raw_weather_path: Путь к исходному файлу SeaTacWeather.csv
        output_csv_path: Путь для сохранения обработанного датасета погоды
    """
    # Загружаем погодные данные с парсингом даты
    weather_df = pd.read_csv(raw_weather_path, parse_dates=['DATE'])
    
    # Сдвигаем даты погоды на тот же YEAR_OFFSET, чтобы погода и трафик совпадали по календарю
    weather_df["DATE"] = weather_df["DATE"] + DateOffset(years=YEAR_OFFSET)
    
    # Переименовываем колонки в более читаемые названия
    rename_dict = {
        'PRCP': 'precip',      # осадки
        'TMAX': 'temp_max',    # максимальная температура
        'TMIN': 'temp_min'     # минимальная температура
    }
    weather_df = weather_df.rename(columns=rename_dict)
    
    # Извлекаем дату
    weather_df['date'] = weather_df['DATE'].dt.date
    
    # Группируем по дате: осадки суммируем, температуры усредняем
    agg_dict = {
        'precip': 'sum',       # суммарные осадки за день
        'temp_max': 'mean',    # средняя максимальная температура
        'temp_min': 'mean'     # средняя минимальная температура
    }
    
    weather_daily = weather_df.groupby('date').agg(agg_dict).reset_index()
    
    # Вычисляем среднюю температуру как среднее между temp_max и temp_min
    weather_daily['temp_mean'] = (weather_daily['temp_max'] + weather_daily['temp_min']) / 2
    
    # Сортируем по дате по возрастанию
    weather_daily = weather_daily.sort_values('date').reset_index(drop=True)
    
    # Удаляем строки с пропущенными значениями
    weather_daily = weather_daily.dropna()
    
    # Сохраняем датасет погоды
    weather_daily.to_csv(output_csv_path, index=False, encoding='utf-8')
    print(f"Дневной датасет погоды сохранён: {output_csv_path} ({len(weather_daily)} записей)")


if __name__ == "__main__":
    """
    Основной блок для запуска скрипта.
    
    При запуске модуля как скрипта выполняется последовательная подготовка
    всех трёх датасетов: почасового трафика, дневного трафика и погоды.
    """
    # Определяем корень проекта (на 2 уровня выше от текущего файла)
    # Структура: bike-traffic/src/data/prepare_bike_data.py
    root_dir = Path(__file__).resolve().parents[2]
    
    # Определяем пути к исходным файлам
    raw_bike_path = root_dir / "data" / "raw" / "FremontHourly.csv"
    raw_weather_path = root_dir / "data" / "raw" / "SeaTacWeather.csv"
    
    # Определяем пути для сохранения обработанных датасетов
    processed_dir = root_dir / "data" / "processed"
    hourly_output = processed_dir / "bike_hourly.csv"
    daily_output = processed_dir / "bike_daily.csv"
    weather_output = processed_dir / "weather_daily.csv"
    
    # Создаём директорию для обработанных данных, если её нет
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        print("=" * 60)
        print("ПОДГОТОВКА ДАННЫХ О ВЕЛОСИПЕДНОМ ТРАФИКЕ И ПОГОДЕ")
        print("=" * 60)
        print()
        
        # Шаг 1: Подготовка почасового датасета
        print("Шаг 1/3: Подготовка почасового датасета...")
        if not raw_bike_path.exists():
            raise FileNotFoundError(f"Файл не найден: {raw_bike_path}")
        prepare_hourly_dataset(raw_bike_path, hourly_output)
        print()
        
        # Шаг 2: Подготовка дневного датасета
        print("Шаг 2/3: Подготовка дневного датасета...")
        prepare_daily_dataset(hourly_output, daily_output)
        print()
        
        # Шаг 3: Подготовка датасета погоды
        print("Шаг 3/3: Подготовка датасета погоды...")
        if not raw_weather_path.exists():
            raise FileNotFoundError(f"Файл не найден: {raw_weather_path}")
        prepare_weather_daily(raw_weather_path, weather_output)
        print()
        
        print("=" * 60)
        print("ПОДГОТОВКА ДАННЫХ ЗАВЕРШЕНА УСПЕШНО!")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"\n[ОШИБКА] Файл не найден: {e}", file=sys.stderr)
        print("Убедитесь, что исходные файлы находятся в директории data/raw/", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ОШИБКА] Произошла ошибка при обработке данных: {e}", file=sys.stderr)
        sys.exit(1)
