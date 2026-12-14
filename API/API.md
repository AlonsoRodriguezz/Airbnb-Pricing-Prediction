# Airbnb Price Prediction API

REST API that serves price predictions (EUR) for Airbnb listings in 10 European cities.
It loads the trained pipeline produced by `main.py` and returns the predicted `realSum`
for a single listing.

## How to run

From the repository root:

```bash
uv sync                                   # install dependencies
uv run python main.py                     # train and save artifacts/pipeline.joblib
uv run uvicorn API.api:app --reload       # start the API at http://127.0.0.1:8000
```

Interactive documentation (Swagger UI): http://127.0.0.1:8000/docs

The model is loaded once at startup. If `artifacts/pipeline.joblib` does not exist,
the API still starts, but `/predict` returns HTTP 503 until the model is generated
and the server is restarted.

## Endpoints

| Method | Path       | Description                                        |
|--------|------------|----------------------------------------------------|
| GET    | `/health`  | API status and whether the model is loaded         |
| POST   | `/predict` | Predicted price for a single listing               |

## Input schema (`POST /predict`)

The request body is a JSON object with the 14 raw fields below, in the same format
as the dataset. Feature engineering, encoding and the log back-transform happen
inside the pipeline, so engineered features must **not** be sent.

| Field                        | Type  | Allowed values                                                                                  |
|------------------------------|-------|-------------------------------------------------------------------------------------------------|
| `city`                       | str   | `amsterdam`, `athens`, `barcelona`, `berlin`, `budapest`, `lisbon`, `london`, `paris`, `rome`, `vienna` |
| `room_type`                  | str   | `Entire home/apt`, `Private room`, `Shared room`                                                |
| `person_capacity`            | int   | 1 – 6                                                                                           |
| `host_is_superhost`          | bool  | `true` / `false`                                                                                |
| `multi`                      | int   | `0` / `1` (host with multiple listings)                                                         |
| `biz`                        | int   | `0` / `1` (commercial host)                                                                     |
| `cleanliness_rating`         | float | 0 – 10                                                                                          |
| `guest_satisfaction_overall` | float | 0 – 100                                                                                         |
| `bedrooms`                   | int   | 0 – 10 (0 = studio)                                                                             |
| `dist`                       | float | ≥ 0 (km to city center)                                                                         |
| `metro_dist`                 | float | ≥ 0 (km to nearest metro station)                                                               |
| `attr_index_norm`            | float | 0 – 100 (attraction proximity index)                                                            |
| `rest_index_norm`            | float | 0 – 100 (restaurant proximity index)                                                            |
| `is_weekend`                 | int   | `0` = weekday, `1` = weekend                                                                    |

## Example

Request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "city": "barcelona",
        "room_type": "Entire home/apt",
        "person_capacity": 4,
        "host_is_superhost": false,
        "multi": 0,
        "biz": 1,
        "cleanliness_rating": 9.0,
        "guest_satisfaction_overall": 92.0,
        "bedrooms": 2,
        "dist": 1.8,
        "metro_dist": 0.4,
        "attr_index_norm": 35.0,
        "rest_index_norm": 60.0,
        "is_weekend": 1
      }'
```

Response:

```json
{"predicted_price": 254.31}
```

## Error responses

| Code | When                                                                 |
|------|----------------------------------------------------------------------|
| 422  | Missing field, wrong type or value outside the allowed range        |
| 503  | Model not loaded (`artifacts/pipeline.joblib` missing at startup)    |

## Maintenance

The API only depends on the **raw input columns**. Adding or changing preprocessors,
features or models in `src/final_project/` does not require changes to `api.py`:
rerun `main.py` and restart the server. Update `AirbnbListing` in `api.py` (and the
table above) only if the raw input columns change.