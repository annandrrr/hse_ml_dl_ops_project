import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]


def read_training_data():
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")

    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )

    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def build_pipeline():
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    model = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def save_pipeline(pipeline):
    model_dir = Path(os.getenv("MODEL_DIR", "artifacts"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"

    # Заменяем модель только после того, как новый файл полностью записан.
    with TemporaryDirectory(dir=model_dir) as temp_dir:
        temp_path = Path(temp_dir) / "model.pkl"
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file)
        temp_path.replace(model_path)

    return model_path


def main():
    df = read_training_data()
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns from S3.")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["price"]
    groups = df["listing_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    test_mae = mean_absolute_error(y_test, predictions)

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Test MAE: {test_mae:.2f}")

    model_path = save_pipeline(pipeline)
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()