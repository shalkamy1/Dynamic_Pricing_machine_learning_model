from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from typing import Optional, List, Dict
import logging
from datetime import datetime
import asyncio
from dataclasses import asdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Integrated Pricing Model API", version="1.0.0")

# Load the trained model data
try:
    model_data = joblib.load("integrated_pricing_model.pkl")
    trained_model = model_data['price_model']
    scaler = model_data['scaler']
    label_encoders = model_data['label_encoders']
    feature_names = model_data['feature_names']
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

# Initialize the feature engineering class
try:
    # Import your actual ScrapingIntegratedPricingModel
    from your_integrated_model import ScrapingIntegratedPricingModel, CompetitorProduct

    pricing_model = ScrapingIntegratedPricingModel()
    # Load the saved model components
    pricing_model.price_model = trained_model
    pricing_model.scaler = scaler
    pricing_model.label_encoders = label_encoders
    pricing_model.feature_names = feature_names
    logger.info("ScrapingIntegratedPricingModel loaded successfully")

except ImportError:
    logger.warning("ScrapingIntegratedPricingModel not found. Creating simplified version.")

    from dataclasses import dataclass
    from datetime import datetime


    @dataclass
    class CompetitorProduct:
        """Structure for competitor product data"""
        title: str
        price: float
        source: str
        url: str
        scraped_at: datetime
        category: str = ""
        brand: str = ""
        rating: float = 0.0
        reviews_count: int = 0


    class SimplifiedPricingModel:
        def __init__(self):
            self.price_model = trained_model
            self.scaler = scaler
            self.label_encoders = label_encoders
            self.feature_names = feature_names

        async def scrape_competitor_data(self, search_terms: List[str], max_products_per_search: int = 10) -> List[
            CompetitorProduct]:
            """Mock competitor data scraping for simplified version"""
            logger.info("Using mock competitor data (full scraping not available)")

            mock_data = []
            for term in search_terms:
                for i in range(min(max_products_per_search, 5)):  # Limit to 5 per term
                    mock_product = CompetitorProduct(
                        title=f"{term} - Competitor Product {i + 1}",
                        price=np.random.uniform(20, 200),
                        source=f"mock_site_{i % 3}",
                        url=f"https://example.com/product/{hash(term + str(i)) % 10000}",
                        scraped_at=datetime.now(),
                        category=term.split()[0] if term.split() else "Electronics",
                        brand=np.random.choice(["BrandA", "BrandB", "BrandC", "Generic"]),
                        rating=np.random.uniform(3.0, 5.0),
                        reviews_count=np.random.randint(10, 1000)
                    )
                    mock_data.append(mock_product)

            # Add small delay to simulate real scraping
            await asyncio.sleep(0.5)
            return mock_data

        def prepare_features(self, df, competitor_data=None, is_training=False):
            """Simplified feature preparation matching the training pipeline"""
            features_df = df.copy()
            epsilon = 1e-8

            # Basic feature engineering (matching your create_features method)
            features_df['cost_to_current_price_ratio'] = features_df['cost_price'] / (
                    features_df['current_price'] + epsilon)

            # Default sales velocity calculation (assuming 30 days if not provided)
            days_since_launch = features_df.get('days_since_launch', 30)
            features_df['sales_velocity'] = features_df['units_sold'] / (days_since_launch + epsilon)

            features_df['inventory_turnover'] = features_df['units_sold'] / (features_df['inventory_level'] + 1)
            features_df['current_margin_pct'] = ((features_df['current_price'] - features_df['cost_price']) /
                                                 (features_df['current_price'] + epsilon)) * 100

            # Default competitor features (when no competitor data available)
            features_df['competitor_count'] = 0
            features_df['avg_competitor_price'] = features_df['current_price']
            features_df['min_competitor_price'] = features_df['current_price']
            features_df['max_competitor_price'] = features_df['current_price']
            features_df['price_vs_competitor_avg'] = 0
            features_df['price_ratio_to_competitor'] = 1
            features_df['competitor_price_spread'] = 0
            features_df['avg_competitor_rating'] = 0
            features_df['market_position_premium'] = 0
            features_df['market_position_discount'] = 0

            # Time-based features (using current date)
            current_date = datetime.now()
            features_df['month'] = current_date.month
            features_df['quarter'] = (current_date.month - 1) // 3 + 1
            features_df['is_weekend'] = 1 if current_date.weekday() >= 5 else 0
            features_df['is_holiday_season'] = 1 if current_date.month in [12, 1] else 0

            # Categorical encoding
            categorical_features = ['category', 'brand']
            for feature in categorical_features:
                if feature in features_df.columns:
                    # Handle unseen categories
                    if feature in self.label_encoders:
                        seen_values = set(self.label_encoders[feature].classes_)
                        features_df[feature] = features_df[feature].astype(str).apply(
                            lambda x: x if x in seen_values else 'unknown')

                        # Add 'unknown' class if not present
                        if 'unknown' not in seen_values:
                            classes = list(self.label_encoders[feature].classes_)
                            classes.append('unknown')
                            self.label_encoders[feature].classes_ = np.array(classes)

                        features_df[f'{feature}_encoded'] = self.label_encoders[feature].transform(features_df[feature])
                    else:
                        # If encoder doesn't exist, create simple hash encoding
                        features_df[f'{feature}_encoded'] = features_df[feature].apply(lambda x: hash(str(x)) % 1000)

            # Select only the features used during training
            feature_cols = [col for col in self.feature_names if col in features_df.columns]

            # Add missing features with default values
            for col in self.feature_names:
                if col not in features_df.columns:
                    features_df[col] = 0

            X = features_df[self.feature_names].fillna(0)
            X_scaled = self.scaler.transform(X)

            return X_scaled, None


    pricing_model = SimplifiedPricingModel()


# Updated Pydantic models to match Laravel data contract
class Product(BaseModel):
    """Laravel request format - matches your data contract exactly"""
    sku: str
    title: str
    current_price: float
    cost_price: float
    inventory_level: int
    units_sold: int
    days_since_launch: int
    category: str
    brand: str
    min_margin_pct: float
    target_margin_pct: Optional[float] = 25.0


class CompetitorSnapshot(BaseModel):
    """Competitor analysis snapshot"""
    total_products: int
    min_price: float
    avg_price: float
    max_price: float
    top_brands: Dict[str, int]


class DemandSignals(BaseModel):
    """Demand and seasonality signals"""
    demand_score: float
    seasonality: str


class PredictionResponse(BaseModel):
    """Laravel response format - matches your data contract exactly"""
    sku: str
    base_prediction: float
    recommended_price: float
    expected_margin_pct: float
    confidence_score: float
    competitor_snapshot: CompetitorSnapshot
    demand_signals: DemandSignals


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    summary: dict


# Cache for competitor data (in production, use Redis or similar)
competitor_data_cache = {}


def calculate_confidence_score(model, X_scaled: np.ndarray, prediction: float,
                               product_data: dict, competitor_count: int = 0) -> float:
    """Calculate confidence score for the prediction"""
    try:
        base_confidence = 0.75

        # Boost confidence based on competitor data availability
        if competitor_count > 5:
            base_confidence += 0.10
        elif competitor_count > 0:
            base_confidence += 0.05

        # Boost confidence if we have good inventory and sales data
        if product_data.get('inventory_level', 0) > 10 and product_data.get('units_sold', 0) > 0:
            base_confidence += 0.05

        # Boost confidence if margin is reasonable
        margin = ((prediction - product_data['cost_price']) / prediction) * 100
        if 10 <= margin <= 50:  # Reasonable margin range
            base_confidence += 0.05

        return min(base_confidence, 0.95)

    except Exception as e:
        logger.warning(f"Could not calculate detailed confidence: {e}")
        return 0.75


def calculate_demand_score(product_data: dict, competitor_data: List = None) -> float:
    """Calculate demand score based on product metrics"""
    try:
        base_score = 1.0

        # Sales velocity factor
        if product_data.get('days_since_launch', 0) > 0:
            velocity = product_data.get('units_sold', 0) / product_data['days_since_launch']
            if velocity > 5:  # High velocity
                base_score += 0.3
            elif velocity > 2:  # Medium velocity
                base_score += 0.1
            elif velocity < 0.5:  # Low velocity
                base_score -= 0.2

        # Inventory level factor
        inventory = product_data.get('inventory_level', 0)
        units_sold = product_data.get('units_sold', 0)

        if inventory > 0 and units_sold > 0:
            inventory_ratio = units_sold / inventory
            if inventory_ratio > 2:  # High turnover
                base_score += 0.2
            elif inventory_ratio < 0.5:  # Low turnover
                base_score -= 0.1

        # Competitor factor
        if competitor_data and len(competitor_data) < 5:
            base_score += 0.1  # Less competition = higher demand potential

        return max(0.1, min(2.0, base_score))

    except Exception as e:
        logger.warning(f"Error calculating demand score: {e}")
        return 1.0


def determine_seasonality(category: str, current_date: datetime = None) -> str:
    """Determine seasonality based on category and current date"""
    if not current_date:
        current_date = datetime.now()

    month = current_date.month
    category_lower = category.lower()

    # Seasonal patterns
    if month in [8, 9]:  # August-September
        if any(keyword in category_lower for keyword in ['electronics', 'laptop', 'book', 'bag']):
            return "Back-to-School"
        elif 'clothing' in category_lower:
            return "Fall Fashion"
    elif month in [11, 12]:  # November-December
        return "Holiday Shopping"
    elif month in [1, 2]:  # January-February
        if any(keyword in category_lower for keyword in ['fitness', 'sports', 'health']):
            return "New Year Resolutions"
        else:
            return "Post-Holiday"
    elif month in [3, 4, 5]:  # March-May
        if 'clothing' in category_lower:
            return "Spring Fashion"
        else:
            return "Spring Season"
    elif month in [6, 7]:  # June-July
        if any(keyword in category_lower for keyword in ['sports', 'outdoor', 'travel']):
            return "Summer Activities"
        else:
            return "Summer Season"
    elif month == 10:  # October
        return "Pre-Holiday"

    return "Regular Season"


def analyze_competitor_data(competitor_products: List) -> CompetitorSnapshot:
    """Analyze competitor data and create snapshot"""
    if not competitor_products:
        return CompetitorSnapshot(
            total_products=0,
            min_price=0.0,
            avg_price=0.0,
            max_price=0.0,
            top_brands={}
        )

    prices = [p.price for p in competitor_products if p.price > 0]

    # Count brands
    brand_counts = {}
    for p in competitor_products:
        if p.brand and p.brand.lower() != 'generic':
            brand_counts[p.brand] = brand_counts.get(p.brand, 0) + 1

    # Sort brands by count and take top 5
    top_brands = dict(sorted(brand_counts.items(), key=lambda x: x[1], reverse=True)[:5])

    return CompetitorSnapshot(
        total_products=len(competitor_products),
        min_price=round(min(prices), 0) if prices else 0.0,
        avg_price=round(np.mean(prices), 0) if prices else 0.0,
        max_price=round(max(prices), 0) if prices else 0.0,
        top_brands=top_brands
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(product: Product):
    """Main prediction endpoint matching Laravel data contract"""
    try:
        # Convert input to pandas DataFrame
        product_data = {
            'sku': [product.sku],
            'current_price': [product.current_price],
            'cost_price': [product.cost_price],
            'inventory_level': [product.inventory_level],
            'units_sold': [product.units_sold],
            'category': [product.category],
            'brand': [product.brand],
            'days_since_launch': [product.days_since_launch],
            'min_margin_pct': [product.min_margin_pct],
            'title': [product.title]
        }
        df = pd.DataFrame(product_data)

        logger.info(f"Processing prediction for product: {product.sku}")

        # Scrape competitor data using product title and category
        search_terms = [product.title, product.category, product.brand]
        competitor_products = await pricing_model.scrape_competitor_data(
            search_terms,
            max_products_per_search=8
        )

        # Prepare features with competitor data
        X_scaled, _ = pricing_model.prepare_features(df, competitor_data=competitor_products, is_training=False)

        # Make base prediction
        base_prediction = pricing_model.price_model.predict(X_scaled)[0]

        # Apply business logic for recommended price
        # Consider target margin if provided, otherwise use min margin
        target_margin = product.target_margin_pct / 100 if product.target_margin_pct else product.min_margin_pct / 100

        # Calculate price based on target margin
        target_price_from_margin = product.cost_price / (
                    1 - target_margin) if target_margin < 1 else product.cost_price * 1.5

        # Ensure minimum margin
        min_margin = product.min_margin_pct / 100
        min_price_for_margin = product.cost_price / (1 - min_margin) if min_margin < 1 else product.cost_price * 1.2

        # Take the higher of base prediction and target price
        recommended_price = max(base_prediction, target_price_from_margin, min_price_for_margin)

        # Ensure price is not unreasonably high (max 5x cost price)
        max_reasonable_price = product.cost_price * 5
        recommended_price = min(recommended_price, max_reasonable_price)

        # Round to nearest integer (as per your example)
        recommended_price = round(recommended_price)
        base_prediction = round(base_prediction, 2)

        # Calculate expected margin percentage
        expected_margin_pct = ((recommended_price - product.cost_price) / recommended_price) * 100

        # Calculate confidence score
        confidence_score = calculate_confidence_score(
            pricing_model.price_model,
            X_scaled,
            base_prediction,
            product_data[0] if isinstance(product_data, list) else product_data,
            len(competitor_products)
        )

        # Create competitor snapshot
        competitor_snapshot = analyze_competitor_data(competitor_products)

        # Calculate demand signals
        demand_score = calculate_demand_score(product_data, competitor_products)
        seasonality = determine_seasonality(product.category)

        demand_signals = DemandSignals(
            demand_score=round(demand_score, 1),
            seasonality=seasonality
        )

        logger.info(f"Prediction completed for {product.sku}: ${recommended_price}")

        return PredictionResponse(
            sku=product.sku,
            base_prediction=base_prediction,
            recommended_price=recommended_price,
            expected_margin_pct=round(max(expected_margin_pct, 0.0), 1),
            confidence_score=round(confidence_score, 2),
            competitor_snapshot=competitor_snapshot,
            demand_signals=demand_signals
        )

    except Exception as e:
        logger.error(f"Prediction error for {product.sku}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(products: List[Product]):
    """Batch prediction endpoint for multiple products"""
    try:
        predictions = []

        for product in products:
            try:
                # Reuse single prediction logic
                pred_response = await predict_price(product)
                predictions.append(pred_response)
            except Exception as e:
                logger.error(f"Failed to predict for {product.sku}: {e}")
                # Continue with other products
                continue

        # Calculate summary statistics
        if predictions:
            avg_recommended = np.mean([p.recommended_price for p in predictions])
            avg_margin = np.mean([p.expected_margin_pct for p in predictions])
            avg_confidence = np.mean([p.confidence_score for p in predictions])

            price_increases = sum(1 for i, p in enumerate(predictions)
                                  if p.recommended_price > products[i].current_price)

            summary = {
                "total_products": len(products),
                "successful_predictions": len(predictions),
                "failed_predictions": len(products) - len(predictions),
                "average_recommended_price": round(avg_recommended, 2),
                "average_margin_pct": round(avg_margin, 2),
                "average_confidence": round(avg_confidence, 2),
                "price_increases": price_increases,
                "price_decreases": len(predictions) - price_increases
            }
        else:
            summary = {"error": "No successful predictions generated"}

        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": pricing_model.price_model is not None,
        "cache_entries": len(competitor_data_cache),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model"""
    try:
        info = {
            "model_type": str(type(pricing_model.price_model).__name__),
            "feature_count": len(pricing_model.feature_names),
            "features": pricing_model.feature_names,
            "label_encoders": list(pricing_model.label_encoders.keys()),
            "model_loaded": pricing_model.price_model is not None,
            "scraping_available": hasattr(pricing_model, 'scraper'),
            "data_contract_version": "1.0 - Laravel Compatible"
        }

        # Add model-specific info
        if hasattr(pricing_model.price_model, 'feature_importances_'):
            # For tree-based models
            feature_importance = dict(zip(
                pricing_model.feature_names,
                pricing_model.price_model.feature_importances_
            ))
            # Sort by importance
            sorted_importance = sorted(feature_importance.items(),
                                       key=lambda x: x[1], reverse=True)
            info["top_features"] = sorted_importance[:10]  # Top 10 features

        return info

    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Integrated Pricing Model API - Laravel Compatible",
        "version": "1.0.0",
        "data_contract": "Laravel ↔ ML Service",
        "endpoints": {
            "predict": "/predict - Single product prediction (Laravel compatible)",
            "predict_batch": "/predict-batch - Batch product prediction",
            "model_info": "/model-info - Model details and feature importance",
            "health": "/health - Health check"
        },
        "example_request": {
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
        },
        "response_format": {
            "sku": "Product SKU",
            "base_prediction": "ML model raw prediction",
            "recommended_price": "Final recommended price",
            "expected_margin_pct": "Expected profit margin percentage",
            "confidence_score": "Prediction confidence (0-1)",
            "competitor_snapshot": "Competitor analysis data",
            "demand_signals": "Market demand and seasonality info"
        }
    }


# Example usage for testing
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)