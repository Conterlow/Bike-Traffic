from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
import numpy as np
from pandas.errors import ParserError
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _load_split(features_dir: Path, name: str) -> pd.DataFrame:
    """Загружает один из файлов сплита по имени."""
    path = features_dir / name
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Файл {path} пуст — нечего обучать.")
    return df


def _prepare_features(
    df: pd.DataFrame, time_col: str
) -> Tuple[pd.DataFrame, pd.Series, list[str]]:
    """Отделяет таргет и формирует список признаков (кроме времени и таргета)."""
    if "target" not in df.columns:
        raise ValueError("В датасете отсутствует колонка 'target'.")
    if time_col not in df.columns:
        raise ValueError(f"В датасете отсутствует временная колонка '{time_col}'.")

    feature_cols = [col for col in df.columns if col not in {time_col, "target"}]
    if not feature_cols:
        raise ValueError("Список признаков пуст — добавьте признаки перед обучением.")

    X = df[feature_cols]
    y = df["target"]
    return X, y, feature_cols


def _evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Считает MAE, RMSE и R2 для заданной выборки."""
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    return {
        "mae": float(mean_absolute_error(y, preds)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y, preds)),
    }


def _save_json(data: dict, path: Path) -> None:
    """Сохраняет словарь в JSON с кодировкой UTF-8."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _train_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_col: str,
    model_params: dict,
) -> Tuple[RandomForestRegressor, list[str], dict]:
    """Общая логика обучения: подготовка признаков, обучение и метрики."""
    X_train, y_train, feature_cols = _prepare_features(train_df, time_col)
    X_val = val_df[feature_cols]
    y_val = val_df["target"]
    X_test = test_df[feature_cols]
    y_test = test_df["target"]

    # Обучаем модель случайного леса с фиксированным random_state для воспроизводимости
    model = RandomForestRegressor(**model_params)
    model.fit(X_train, y_train)

    # Оцениваем качество на валидации и тесте
    metrics = {
        "val": _evaluate(model, X_val, y_val),
        "test": _evaluate(model, X_test, y_test),
    }
    return model, feature_cols, metrics


def train_daily_base_models(features_dir: str | Path, models_dir: str | Path) -> None:
    """Обучает и сохраняет модель daily_base (без погоды)."""
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)

    # Загружаем сплиты
    train_df = _load_split(features_dir, "daily_base_train.csv")
    val_df = _load_split(features_dir, "daily_base_val.csv")
    test_df = _load_split(features_dir, "daily_base_test.csv")

    model_params = {
        "n_estimators": 200,
        "max_depth": None,
        "random_state": 42,
        "n_jobs": -1,
    }

    model, feature_cols, metrics = _train_and_evaluate(
        train_df, val_df, test_df, time_col="date", model_params=model_params
    )

    # Выводим метрики в консоль
    print("Метрики daily_base:")
    print(
        f"  Валидация - MAE: {metrics['val']['mae']:.3f}, "
        f"RMSE: {metrics['val']['rmse']:.3f}, R2: {metrics['val']['r2']:.3f}"
    )
    print(
        f"  Тест      - MAE: {metrics['test']['mae']:.3f}, "
        f"RMSE: {metrics['test']['rmse']:.3f}, R2: {metrics['test']['r2']:.3f}"
    )

    # Сохраняем артефакты
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "daily_base_model.pkl")
    _save_json(metrics, models_dir / "daily_base_metrics.json")
    meta = {
        "feature_columns": feature_cols,
        "target_column": "target",
        "time_column": "date",
        "model_type": "RandomForestRegressor",
    }
    _save_json(meta, models_dir / "daily_base_meta.json")


def train_daily_weather_models(features_dir: str | Path, models_dir: str | Path) -> None:
    """Обучает и сохраняет модель daily_weather (с погодой)."""
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)

    # Загружаем сплиты
    train_df = _load_split(features_dir, "daily_weather_train.csv")
    val_df = _load_split(features_dir, "daily_weather_val.csv")
    test_df = _load_split(features_dir, "daily_weather_test.csv")

    model_params = {
        "n_estimators": 250,
        "max_depth": None,
        "random_state": 42,
        "n_jobs": -1,
    }

    model, feature_cols, metrics = _train_and_evaluate(
        train_df, val_df, test_df, time_col="date", model_params=model_params
    )

    # Выводим метрики в консоль
    print("Метрики daily_weather:")
    print(
        f"  Валидация - MAE: {metrics['val']['mae']:.3f}, "
        f"RMSE: {metrics['val']['rmse']:.3f}, R2: {metrics['val']['r2']:.3f}"
    )
    print(
        f"  Тест      - MAE: {metrics['test']['mae']:.3f}, "
        f"RMSE: {metrics['test']['rmse']:.3f}, R2: {metrics['test']['r2']:.3f}"
    )

    # Сохраняем артефакты
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "daily_weather_model.pkl")
    _save_json(metrics, models_dir / "daily_weather_metrics.json")
    meta = {
        "feature_columns": feature_cols,
        "target_column": "target",
        "time_column": "date",
        "model_type": "RandomForestRegressor",
    }
    _save_json(meta, models_dir / "daily_weather_meta.json")


def train_hourly_models(features_dir: str | Path, models_dir: str | Path) -> None:
    """Обучает и сохраняет модель hourly (почасовой прогноз)."""
    features_dir = Path(features_dir)
    models_dir = Path(models_dir)

    # Загружаем сплиты
    train_df = _load_split(features_dir, "hourly_train.csv")
    val_df = _load_split(features_dir, "hourly_val.csv")
    test_df = _load_split(features_dir, "hourly_test.csv")

    model_params = {
        "n_estimators": 300,
        "max_depth": None,
        "random_state": 42,
        "n_jobs": -1,
    }

    model, feature_cols, metrics = _train_and_evaluate(
        train_df, val_df, test_df, time_col="datetime", model_params=model_params
    )

    # Выводим метрики в консоль
    print("Метрики hourly:")
    print(
        f"  Валидация - MAE: {metrics['val']['mae']:.3f}, "
        f"RMSE: {metrics['val']['rmse']:.3f}, R2: {metrics['val']['r2']:.3f}"
    )
    print(
        f"  Тест      - MAE: {metrics['test']['mae']:.3f}, "
        f"RMSE: {metrics['test']['rmse']:.3f}, R2: {metrics['test']['r2']:.3f}"
    )

    # Сохраняем артефакты
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "hourly_model.pkl")
    _save_json(metrics, models_dir / "hourly_metrics.json")
    meta = {
        "feature_columns": feature_cols,
        "target_column": "target",
        "time_column": "datetime",
        "model_type": "RandomForestRegressor",
    }
    _save_json(meta, models_dir / "hourly_meta.json")


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[2]
    features_dir = root_dir / "data" / "processed" / "features"
    models_dir = root_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    try:
        train_daily_base_models(features_dir, models_dir)
        train_daily_weather_models(features_dir, models_dir)
        train_hourly_models(features_dir, models_dir)
    except (FileNotFoundError, ParserError) as error:
        print(f"[Ошибка чтения данных] {error}", file=sys.stderr)
        sys.exit(1)
    except ValueError as error:
        print(f"[Ошибка обучения моделей] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:  # pragma: no cover - запасная защита от неожиданных сбоев
        print(f"[Неожиданная ошибка] {error}", file=sys.stderr)
        sys.exit(1)
