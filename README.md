# Dynamic Pricing ML Service

A FastAPI microservice that serves an XGBoost price-prediction model. It turns a product's cost, price, stock and sales figures into a recommended price with an expected margin, and it powers the recommendations in the Dynamic Pricing Intelligence Platform.

This repository is the machine-learning half of the platform. The Laravel admin application that calls it lives in [Dynamic_Pricing](https://github.com/shalkamy1/Dynamic_Pricing).

---

## Overview

The service takes one product, or a batch of products, in the JSON format the Laravel app sends. It then:

1. Builds model features: price ratios, sales velocity, inventory turnover, current margin, calendar flags and encoded category and brand.
2. Scales the features and predicts a base price with a trained XGBoost regressor.
3. Applies business rules on top of the prediction: it enforces the target margin and the minimum margin, and caps the price at 5 times cost.
4. Returns the recommended price, the expected margin, a confidence score, a competitor snapshot and demand and seasonality signals.

The repository also contains the training scripts that produce the model, an experimental competitor-scraping pipeline, and evaluation helpers.

## Key features

- **REST API with FastAPI and Pydantic.** Typed request and response models that match the Laravel data contract, with interactive docs at `/docs`.
- **XGBoost regression model.** Saved with joblib together with its `StandardScaler`, `LabelEncoder`s and feature list.
- **Margin-aware recommendations.** The final price is the highest of three values: the model prediction, the price that reaches the target margin, and the price that keeps the minimum margin. It is then capped at 5 times cost and rounded.
- **Batch predictions.** `/predict-batch` returns a prediction for each product and a summary: average recommended price, average margin, average confidence, and the number of price increases and decreases.
- **Model introspection.** `/model-info` returns the model type, the feature list and the top 10 feature importances.
- **Competitor-scraping pipeline (experimental).** `intgeration.py` scrapes Amazon and eBay search results with crawl4ai, using CSS-selector extraction, and trains a market-aware model on the results.
- **Evaluation helpers.** `model_evaluation.py` defines regression metrics and pricing business metrics, plus diagnostic plots.

## How Laravel uses this service

The Laravel app calls the service through `App\Services\MLPricingService`. The base URL comes from `ML_PRICING_URL` and defaults to `http://127.0.0.1:8000`.

- `POST /predict` is called by `POST /predict-price/{product}` in Laravel. Laravel builds the payload from the product, its current price, inventory, sales statistics and category.
- `POST /predict-batch` and `GET /health` are wrapped by the same Laravel service class.

The product-price edit page displays `recommended_price`, `expected_margin_pct` and `confidence_score` from the response.

## Architecture

```mermaid
flowchart LR
    L[Laravel app<br/>MLPricingService] -->|POST /predict| A[FastAPI app<br/>api.py]
    A --> FE[Feature preparation<br/>and StandardScaler]
    FE --> M[XGBoost regressor<br/>loaded with joblib]
    M --> BR[Business rules<br/>margin floor, 5x cost cap]
    BR -->|JSON response| L
    A -.->|mock generator in current api.py| CS[Competitor snapshot]
    TR[ml.py / intgeration.py<br/>training scripts] -->|joblib.dump| PKL[(model .pkl)]
    PKL --> M
    SC[crawl4ai scraper<br/>Amazon and eBay] -.->|intgeration.py| TR
```

## The model

### Algorithm

The model is an `xgboost.XGBRegressor` with the `reg:squarederror` objective. scikit-learn supplies `StandardScaler`, `LabelEncoder`, `train_test_split` and the error metrics.

| Script | Estimators | Max depth | Learning rate | Split |
|---|---|---|---|---|
| `ml.py` | 200 | 6 | 0.1 | 80/20, `random_state=42` |
| `intgeration.py` | 100 | 6 | 0.1 | 80/20, `random_state=42` |

### Features

`ml.py` (`ScrapingIntegratedPricingModel`) builds these feature groups:

| Group | Features |
|---|---|
| Raw inputs | `cost_price`, `current_price`, `units_sold`, `inventory_level`, `min_margin_pct`, `days_since_launch` |
| Engineered | `cost_to_current_price_ratio`, `sales_velocity` (units sold per day since launch), `inventory_turnover`, `current_margin_pct` |
| Competitor | `competitor_count`, `avg_competitor_price`, `min_competitor_price`, `max_competitor_price`, `price_vs_competitor_avg`, `price_ratio_to_competitor`, `competitor_price_spread`, `avg_competitor_rating`, `market_position_premium`, `market_position_discount` |
| Calendar | `month`, `quarter`, `is_weekend`, `is_holiday_season` |
| Categorical | `category_encoded`, `brand_encoded` (label-encoded, with an `unknown` class for unseen values) |

Competitor features are matched to each product by title keywords, category or brand. When no competitor matches, they fall back to neutral values (for example, the average competitor price is set to the product's own price). The exact feature list of a trained model is stored in the pickle under `feature_names` and is returned by `GET /model-info`.

### Training data

The training data in this repository is synthetic:

- `ml.py` generates 100 sample products across five categories and five brands. The target `optimal_price` is computed as cost × 1.4, plus a seasonal sine term, a clearance discount for high stock, a premium for fast sellers, and random noise.
- The offline demo in `intgeration.py` simulates 200 competitor listings. Its target is derived from the listing price, a demand score and the market average.
- The live mode of `intgeration.py` trains on freshly scraped Amazon and eBay listings instead.

To train on real data, replace the sample-data functions with your own historical product and competitor data that uses the same columns.

### Bundled model file

`pricing_model.pkl` is a joblib file containing:

- `price_model`: an XGBoost regressor
- `scaler`: a `StandardScaler` (saved with scikit-learn 1.7.1)
- `label_encoders`: encoders for `category` and `brand`
- `feature_names`: 20 features, including several not produced by `ml.py`, such as `competitor_price_gap`, `revenue_per_unit`, `inventory_pressure`, `margin_above_min` and `is_summer`
- `seasonal_model`: a Prophet model (not used by `api.py`)

The script that produced this file is not part of the repository, so it cannot be retrained from source as-is. See [Getting started](#getting-started) for how to point the API at a model.

### Evaluation

- `ml.py` and `intgeration.py` print train RMSE, test RMSE and test MAE after training.
- `model_evaluation.py` provides:
  - `evaluate_pricing_model()`, which computes RMSE, MAE, MAPE, the margin protection rate (share of prices that keep the minimum margin), the price competitiveness rate (share within 10% of the average competitor price) and the estimated revenue impact
  - `plot_evaluation_results()`, which plots actual vs. predicted prices, residuals, the margin distribution and the confidence distribution
  - `print_evaluation_summary()`

No evaluation results are recorded in the repository, and `evaluate_pricing_model()` expects a model object with a `predict_price()` method that the current classes do not provide. For that reason this README reports no metric values.

### Post-prediction logic

`api.py` derives the following values after the model predicts:

- **Recommended price:** `max(prediction, cost / (1 - target_margin), cost / (1 - min_margin))`, capped at `5 × cost_price` and rounded to a whole number.
- **Confidence score:** a heuristic that starts at 0.75 and adds points for available competitor data, healthy stock and sales, and a 10 to 50% margin. The maximum is 0.95.
- **Demand score:** a heuristic between 0.1 and 2.0, based on sales velocity, the units-sold-to-inventory ratio and the number of competitors.
- **Seasonality:** a rule-based label from the current month and the product category, such as "Back-to-School", "Holiday Shopping" or "Summer Activities".

These three are rule-based, not model outputs.

## Competitor scraping

| File | Approach |
|---|---|
| `intgeration.py` | `EnhancedEcommerceScraper` uses `crawl4ai.AsyncWebCrawler` with a `JsonCssExtractionStrategy` to pull title, price, image, link, rating and review count from Amazon and eBay search pages. `DataProcessor` parses prices, ratings, review counts and brands, and adds market features such as market average, minimum and maximum, price position, demand score and popularity rank. |
| `ml.py` | Expects an `ecommerce_scraper` module, which is not included in this repository. Without it, the script falls back to generated mock competitor data. |
| `api.py` | Tries to import a module named `your_integrated_model`. Because that module does not exist, the API uses its built-in `SimplifiedPricingModel`, which generates **mock** competitor listings. The `competitor_snapshot` in API responses is therefore random sample data, and competitor features passed to the model use their neutral defaults. |

Scraping retail sites may be restricted by their terms of service. Review them before running live scraping.

## Tech stack

| Area | Technology |
|---|---|
| API | Python, FastAPI, Pydantic, Uvicorn |
| ML | XGBoost, scikit-learn, pandas, NumPy, joblib |
| Seasonal model in the bundled pickle | Prophet (cmdstanpy backend) |
| Scraping | crawl4ai |
| Evaluation | matplotlib, seaborn |

## Project structure

```text
api.py               FastAPI app: /predict, /predict-batch, /health, /model-info, /
ml.py                ScrapingIntegratedPricingModel: features, XGBoost training, strategies, demo
intgeration.py       crawl4ai scraper, market-data processing, MarketIntelligencePricingModel, demos
model_evaluation.py  Regression and business metrics, evaluation plots
pricing_model.pkl    Pre-trained model bundle (see "Bundled model file")
```

## Getting started

### Prerequisites

- Python 3.10 or newer. scikit-learn 1.7, which the bundled model was saved with, requires it.
- pip, ideally inside a virtual environment

### Install

The repository does not include a `requirements.txt`. Install the packages the code imports:

```bash
git clone https://github.com/shalkamy1/Dynamic_Pricing_machine_learning_model.git
cd Dynamic_Pricing_machine_learning_model

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# API and model
pip install fastapi uvicorn pydantic pandas numpy scikit-learn xgboost joblib

# Optional
pip install prophet              # required to unpickle the bundled pricing_model.pkl
pip install crawl4ai             # required by intgeration.py (imported at module level)
pip install matplotlib seaborn   # required by model_evaluation.py
```

### Environment variables

The service reads no environment variables. The host and port are set on the Uvicorn command line. On the Laravel side, `ML_PRICING_URL` must point at this service.

### Provide a model file

`api.py` loads `integrated_pricing_model.pkl` from the working directory and expects the keys `price_model`, `scaler`, `label_encoders` and `feature_names`. Use either option.

**Option A: train with `ml.py`.** Its demo trains on synthetic data and saves `integrated_pricing_model.pkl` with a matching feature set:

```bash
python ml.py
```

**Option B: use the bundled model.** Copy `pricing_model.pkl` to the expected name, and install `prophet` so the file can be unpickled:

```bash
cp pricing_model.pkl integrated_pricing_model.pkl
```

With option B, the API fills features it does not compute with 0. These are `revenue`, `target_margin_pct`, `competitor_price_gap`, `competitor_price_ratio`, `revenue_per_unit`, `inventory_pressure`, `margin_above_min` and `is_summer`.

`intgeration.py` saves `pricing_model_<timestamp>.pkl` under a `model` key, so its output cannot be loaded by `api.py` without changes.

### Run

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
# or: python api.py   (binds 0.0.0.0:8000)
```

Interactive API docs are at `http://127.0.0.1:8000/docs`.

### Run with the Laravel app

Both projects default to port 8000. Keep this service on 8000, which is what Laravel's `ML_PRICING_URL` expects by default, and start Laravel on another port:

```bash
# Terminal 1, in this repository
uvicorn api:app --host 127.0.0.1 --port 8000

# Terminal 2, in the Laravel repository
php artisan serve --port=8080
```

See the [Laravel README](https://github.com/shalkamy1/Dynamic_Pricing) for database setup.

### Training demos

```bash
python ml.py            # synthetic products, mock competitors, XGBoost training, strategy comparison
python intgeration.py   # prompts: 1 = live crawl4ai scraping, 2 = offline simulated market data
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/predict` | Price recommendation for one product |
| `POST` | `/predict-batch` | Recommendations for a list of products, plus summary statistics |
| `GET` | `/health` | Service status and whether the model is loaded |
| `GET` | `/model-info` | Model type, features, encoders and top 10 feature importances |
| `GET` | `/` | Service description with an example request |

### `POST /predict`

Request:

```json
{
  "sku": "PROD-123",
  "title": "Nike Running Shoes",
  "current_price": 1200,
  "cost_price": 800,
  "inventory_level": 50,
  "units_sold": 300,
  "days_since_launch": 90,
  "category": "Shoes",
  "brand": "Nike",
  "min_margin_pct": 15,
  "target_margin_pct": 25
}
```

All fields are required except `target_margin_pct`, which defaults to 25.

Response shape (values depend on the model):

```json
{
  "sku": "PROD-123",
  "base_prediction": 0.0,
  "recommended_price": 0,
  "expected_margin_pct": 0.0,
  "confidence_score": 0.0,
  "competitor_snapshot": {
    "total_products": 0,
    "min_price": 0.0,
    "avg_price": 0.0,
    "max_price": 0.0,
    "top_brands": {}
  },
  "demand_signals": {
    "demand_score": 0.0,
    "seasonality": "Regular Season"
  }
}
```

Errors return HTTP 500 with a `detail` message. Invalid input returns FastAPI's standard 422 validation error.

### `POST /predict-batch`

The request body is a JSON array of `/predict` request objects. The response is `{ "predictions": [...], "summary": { ... } }`. The summary contains `total_products`, `successful_predictions`, `failed_predictions`, `average_recommended_price`, `average_margin_pct`, `average_confidence`, `price_increases` and `price_decreases`. A product that fails is skipped, and the rest of the batch continues.

## Known limitations

- Competitor data in API responses is mock data (see [Competitor scraping](#competitor-scraping)).
- `calculate_confidence_score` and `calculate_demand_score` receive the product as a dict of single-item lists. Their numeric comparisons therefore raise an exception that is caught, and they currently return their fallback values of 0.75 and 1.0.
- Training uses synthetic data, and the script that produced `pricing_model.pkl` is not included.
- There is no `requirements.txt`, no test suite and no pinned package versions.

## Related repository

- **Laravel admin platform:** [shalkamy1/Dynamic_Pricing](https://github.com/shalkamy1/Dynamic_Pricing)

## Author

**Ahmed Shalkamy**

- GitHub: [github.com/shalkamy1](https://github.com/shalkamy1)
- LinkedIn: [linkedin.com/in/ahmed-shalkamy-a58885274](https://linkedin.com/in/ahmed-shalkamy-a58885274)
