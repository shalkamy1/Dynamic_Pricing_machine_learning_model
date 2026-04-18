import asyncio
import json
import logging
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from enum import Enum
import warnings

warnings.filterwarnings('ignore')

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import joblib

# Import your scraping module (assuming it's saved as ecommerce_scraper.py)
try:
    from ecommerce_scraper import EcommerceScraper, FileManager

    SCRAPING_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("Successfully imported scraping module")
except ImportError:
    print("Warning: ecommerce_scraper module not found. Creating mock scraper...")
    SCRAPING_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PricingStrategy(Enum):
    """Enumeration of pricing strategies"""
    PROFIT_MAXIMIZATION = "profit_maximization"
    COMPETITIVE = "competitive"
    STOCK_CLEARANCE = "stock_clearance"
    PENETRATION = "penetration"
    PREMIUM = "premium"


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


@dataclass
class PricingPrediction:
    """Enhanced prediction result with competitor insights"""
    sku: str
    current_price: float
    recommended_price: float
    competitor_avg_price: float
    competitor_min_price: float
    competitor_max_price: float
    price_advantage: float  # How much below/above competitor average
    confidence_score: float
    expected_margin_pct: float
    strategy_applied: str
    competitor_count: int
    market_position: str  # "premium", "competitive", "discount"


class CompetitorDataProcessor:
    """Process and analyze scraped competitor data"""

    def __init__(self):
        self.price_patterns = [
            r'\$?(\d+\.?\d*)',  # $99.99 or 99.99
            r'(\d+,?\d*\.?\d*)',  # 1,999.99
            r'USD?\s*(\d+\.?\d*)',  # USD 99.99
            r'€\s*(\d+\.?\d*)',  # € 99.99
            r'£\s*(\d+\.?\d*)',  # £ 99.99
        ]

        # Common brand keywords for extraction
        self.known_brands = [
            'Apple', 'Samsung', 'Sony', 'Nike', 'Adidas', 'HP', 'Dell', 'Lenovo',
            'Canon', 'Nikon', 'LG', 'Panasonic', 'Microsoft', 'Google', 'Amazon',
            'Asus', 'Acer', 'MSI', 'Razer', 'Corsair', 'Logitech', 'JBL', 'Bose'
        ]

    def extract_price(self, price_text: str) -> float:
        """Extract numerical price from text"""
        if not price_text:
            return 0.0

        # Remove common non-numeric characters except price-related ones
        cleaned = re.sub(r'[^\d.,\s$€£¥₹]', '', str(price_text))

        for pattern in self.price_patterns:
            match = re.search(pattern, cleaned)
            if match:
                try:
                    price_str = match.group(1).replace(',', '')
                    price = float(price_str)
                    # Reasonable price range check (adjust as needed)
                    if 0.01 <= price <= 50000:
                        return price
                except (ValueError, AttributeError):
                    continue

        return 0.0

    def extract_brand(self, title: str) -> str:
        """Extract brand from product title"""
        if not title:
            return "Unknown"

        title_upper = title.upper()

        # Check for known brands
        for brand in self.known_brands:
            if brand.upper() in title_upper:
                return brand

        # Try to extract first capitalized word as brand
        words = title.split()
        for word in words[:3]:  # Check first 3 words
            if word and word[0].isupper() and len(word) > 2:
                return word

        return "Generic"

    def process_scraped_data(self, scraped_data: Dict) -> List[CompetitorProduct]:
        """Convert scraped data to CompetitorProduct objects"""
        competitor_products = []

        if not scraped_data.get('products'):
            return competitor_products

        for product in scraped_data['products']:
            try:
                price = self.extract_price(product.get('price', ''))
                if price <= 0:
                    continue  # Skip products without valid prices

                title = product.get('title', '').strip()
                if not title:
                    continue  # Skip products without titles

                competitor_product = CompetitorProduct(
                    title=title,
                    price=price,
                    source=scraped_data.get('source_url', ''),
                    url=product.get('link', ''),
                    scraped_at=datetime.fromisoformat(product.get('scraped_at', datetime.now().isoformat())),
                    category=product.get('category', ''),
                    brand=self.extract_brand(title),
                    rating=self.extract_rating(product.get('rating', '')),
                    reviews_count=self.extract_reviews_count(product.get('reviews_count', ''))
                )

                competitor_products.append(competitor_product)

            except Exception as e:
                logger.warning(f"Error processing product: {e}")
                continue

        return competitor_products

    def extract_rating(self, rating_text: str) -> float:
        """Extract rating from text"""
        if not rating_text:
            return 0.0

        # Look for patterns like "4.5 out of 5 stars" or "4.5/5" or just "4.5"
        patterns = [
            r'(\d+\.?\d*)\s*out\s*of\s*\d+',
            r'(\d+\.?\d*)/\d+',
            r'(\d+\.?\d*)\s*stars?',
            r'(\d+\.?\d*)'
        ]

        for pattern in patterns:
            match = re.search(pattern, str(rating_text))
            if match:
                try:
                    rating = float(match.group(1))
                    if 0 <= rating <= 5:
                        return rating
                except ValueError:
                    continue

        return 0.0

    def extract_reviews_count(self, reviews_text: str) -> int:
        """Extract number of reviews from text"""
        if not reviews_text:
            return 0

        # Look for numbers in reviews text
        numbers = re.findall(r'(\d+(?:,\d+)*)', str(reviews_text))

        for num_str in numbers:
            try:
                # Remove commas and convert to int
                num = int(num_str.replace(',', ''))
                if 0 <= num <= 1000000:  # Reasonable range
                    return num
            except ValueError:
                continue

        return 0


class ScrapingIntegratedPricingModel:
    """Enhanced ML pricing model with integrated web scraping capabilities"""

    def __init__(self):
        # Core ML components
        self.price_model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []

        # Scraping components
        self.scraper = None
        self.data_processor = CompetitorDataProcessor()
        self.competitor_cache = {}  # Cache for competitor data

        # Initialize scraper if available
        if SCRAPING_AVAILABLE:
            self.scraper = EcommerceScraper()
            logger.info("Scraper initialized successfully")
        else:
            logger.warning("Scraper not available - using mock data")

    def create_features(self, df, competitor_data: Optional[List[CompetitorProduct]] = None):
        """Create features for ML model including competitor data"""
        features_df = df.copy()
        epsilon = 1e-8

        # Original pricing features
        features_df['cost_to_current_price_ratio'] = features_df['cost_price'] / (
                    features_df['current_price'] + epsilon)
        features_df['sales_velocity'] = features_df['units_sold'] / (features_df['days_since_launch'] + epsilon)
        features_df['inventory_turnover'] = features_df['units_sold'] / (features_df['inventory_level'] + 1)
        features_df['current_margin_pct'] = ((features_df['current_price'] - features_df['cost_price']) / (
                    features_df['current_price'] + epsilon)) * 100

        # Enhanced competitor features from scraped data
        if competitor_data:
            competitor_df = self.create_competitor_features(competitor_data)

            # Merge competitor features
            for idx, row in features_df.iterrows():
                sku = row['sku']
                matching_competitors = self.find_matching_competitors(row, competitor_data)

                if matching_competitors:
                    competitor_prices = [c.price for c in matching_competitors]
                    features_df.at[idx, 'competitor_count'] = len(competitor_prices)
                    features_df.at[idx, 'avg_competitor_price'] = np.mean(competitor_prices)
                    features_df.at[idx, 'min_competitor_price'] = np.min(competitor_prices)
                    features_df.at[idx, 'max_competitor_price'] = np.max(competitor_prices)
                    features_df.at[idx, 'price_vs_competitor_avg'] = row['current_price'] - np.mean(competitor_prices)
                    features_df.at[idx, 'price_ratio_to_competitor'] = row['current_price'] / (
                                np.mean(competitor_prices) + epsilon)
                    features_df.at[idx, 'competitor_price_spread'] = np.max(competitor_prices) - np.min(
                        competitor_prices)

                    # Average competitor rating
                    ratings = [c.rating for c in matching_competitors if c.rating > 0]
                    features_df.at[idx, 'avg_competitor_rating'] = np.mean(ratings) if ratings else 0

                    # Market position
                    avg_comp_price = np.mean(competitor_prices)
                    if row['current_price'] > avg_comp_price * 1.1:
                        features_df.at[idx, 'market_position_premium'] = 1
                        features_df.at[idx, 'market_position_discount'] = 0
                    elif row['current_price'] < avg_comp_price * 0.9:
                        features_df.at[idx, 'market_position_premium'] = 0
                        features_df.at[idx, 'market_position_discount'] = 1
                    else:
                        features_df.at[idx, 'market_position_premium'] = 0
                        features_df.at[idx, 'market_position_discount'] = 0
                else:
                    # No competitors found - set default values
                    features_df.at[idx, 'competitor_count'] = 0
                    features_df.at[idx, 'avg_competitor_price'] = row['current_price']
                    features_df.at[idx, 'min_competitor_price'] = row['current_price']
                    features_df.at[idx, 'max_competitor_price'] = row['current_price']
                    features_df.at[idx, 'price_vs_competitor_avg'] = 0
                    features_df.at[idx, 'price_ratio_to_competitor'] = 1
                    features_df.at[idx, 'competitor_price_spread'] = 0
                    features_df.at[idx, 'avg_competitor_rating'] = 0
                    features_df.at[idx, 'market_position_premium'] = 0
                    features_df.at[idx, 'market_position_discount'] = 0

        # Time-based features
        if 'date' in features_df.columns:
            features_df['date'] = pd.to_datetime(features_df['date'])
            features_df['month'] = features_df['date'].dt.month
            features_df['quarter'] = features_df['date'].dt.quarter
            features_df['is_weekend'] = (features_df['date'].dt.weekday >= 5).astype(int)
            features_df['is_holiday_season'] = ((features_df['month'] == 12) | (features_df['month'] == 1)).astype(int)

        # Categorical encoding
        categorical_features = ['category', 'brand']
        for feature in categorical_features:
            if feature in features_df.columns:
                if feature not in self.label_encoders:
                    self.label_encoders[feature] = LabelEncoder()
                    features_df[f'{feature}_encoded'] = self.label_encoders[feature].fit_transform(
                        features_df[feature].astype(str))
                else:
                    # Handle unseen categories
                    seen_values = set(self.label_encoders[feature].classes_)
                    features_df[feature] = features_df[feature].astype(str).apply(
                        lambda x: x if x in seen_values else 'unknown')
                    if 'unknown' not in seen_values:
                        self.label_encoders[feature].classes_ = np.append(
                            self.label_encoders[feature].classes_, 'unknown')
                    features_df[f'{feature}_encoded'] = self.label_encoders[feature].transform(features_df[feature])

        return features_df

    def find_matching_competitors(self, product_row, competitor_data: List[CompetitorProduct]) -> List[
        CompetitorProduct]:
        """Find competitors that match the given product"""
        if not competitor_data:
            return []

        matching_competitors = []
        product_title = str(product_row.get('title', '')).lower()
        product_category = str(product_row.get('category', '')).lower()
        product_brand = str(product_row.get('brand', '')).lower()

        for competitor in competitor_data:
            comp_title = competitor.title.lower()
            comp_category = competitor.category.lower()
            comp_brand = competitor.brand.lower()

            # Matching criteria (can be enhanced)
            title_match = any(word in comp_title for word in product_title.split()[:3] if len(word) > 2)
            category_match = product_category in comp_category or comp_category in product_category
            brand_match = product_brand == comp_brand and product_brand != 'generic'

            if title_match or category_match or brand_match:
                matching_competitors.append(competitor)

        return matching_competitors

    def create_competitor_features(self, competitor_data: List[CompetitorProduct]) -> pd.DataFrame:
        """Create features from competitor data"""
        if not competitor_data:
            return pd.DataFrame()

        data_list = []
        for comp in competitor_data:
            data_list.append({
                'title': comp.title,
                'price': comp.price,
                'brand': comp.brand,
                'category': comp.category,
                'rating': comp.rating,
                'reviews_count': comp.reviews_count,
                'source': comp.source
            })

        return pd.DataFrame(data_list)

    async def scrape_competitor_data(self, search_terms: List[str], max_products_per_search: int = 10) -> List[
        CompetitorProduct]:
        """Scrape competitor data for given search terms"""
        if not self.scraper:
            logger.warning("Scraper not available - returning mock data")
            return self.generate_mock_competitor_data(search_terms)

        all_competitor_data = []

        # Define search URLs for different platforms
        search_configs = [
            {
                "base_url": "https://www.amazon.com/s?k={}",
                "site_type": "amazon"
            },
            {
                "base_url": "https://www.ebay.com/sch/i.html?_nkw={}",
                "site_type": "ebay"
            }
        ]

        for term in search_terms:
            logger.info(f"Scraping data for search term: {term}")

            for config in search_configs:
                try:
                    # Create search URL
                    search_url = config["base_url"].format(term.replace(' ', '+'))

                    # Scrape data
                    scraped_data = await self.scraper.scrape_products(
                        url=search_url,
                        site_type=config["site_type"],
                        max_products=max_products_per_search,
                        wait_time=2
                    )

                    # Process scraped data
                    competitor_products = self.data_processor.process_scraped_data(scraped_data)
                    all_competitor_data.extend(competitor_products)

                    logger.info(
                        f"Found {len(competitor_products)} products from {config['site_type']} for term '{term}'")

                    # Add delay between requests
                    await asyncio.sleep(1)

                except Exception as e:
                    logger.error(f"Error scraping {config['site_type']} for term '{term}': {e}")
                    continue

        # Remove duplicates based on title similarity
        unique_competitors = self.remove_duplicate_competitors(all_competitor_data)
        logger.info(f"Total unique competitor products found: {len(unique_competitors)}")

        return unique_competitors

    def remove_duplicate_competitors(self, competitors: List[CompetitorProduct]) -> List[CompetitorProduct]:
        """Remove duplicate competitors based on title similarity"""
        if not competitors:
            return []

        unique_competitors = []
        seen_titles = set()

        for comp in competitors:
            # Create a simplified version of the title for comparison
            simplified_title = re.sub(r'[^a-zA-Z0-9\s]', '', comp.title.lower()).strip()
            title_words = set(simplified_title.split())

            # Check if this is too similar to existing titles
            is_duplicate = False
            for seen_title in seen_titles:
                seen_words = set(seen_title.split())
                # If more than 70% of words overlap, consider it a duplicate
                overlap = len(title_words.intersection(seen_words))
                total_words = len(title_words.union(seen_words))
                if total_words > 0 and overlap / total_words > 0.7:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_competitors.append(comp)
                seen_titles.add(simplified_title)

        return unique_competitors

    def generate_mock_competitor_data(self, search_terms: List[str]) -> List[CompetitorProduct]:
        """Generate mock competitor data when scraping is not available"""
        mock_data = []

        for term in search_terms:
            for i in range(5):  # 5 mock products per search term
                mock_product = CompetitorProduct(
                    title=f"{term} - Competitor Product {i + 1}",
                    price=np.random.uniform(20, 200),
                    source=f"mock_site_{i % 2}",
                    url=f"https://example.com/product/{i}",
                    scraped_at=datetime.now(),
                    category=term.split()[0] if term.split() else "Electronics",
                    brand=np.random.choice(["BrandA", "BrandB", "BrandC"]),
                    rating=np.random.uniform(3.0, 5.0),
                    reviews_count=np.random.randint(10, 1000)
                )
                mock_data.append(mock_product)

        return mock_data

    def prepare_features(self, df, competitor_data: Optional[List[CompetitorProduct]] = None,
                         target_col='optimal_price', is_training=True):
        """Prepare features for model training/prediction"""
        features_df = self.create_features(df, competitor_data)

        # Define feature columns
        exclude_cols = ['date', 'sku', 'title', 'category', 'brand'] + (
            [target_col] if target_col in features_df.columns else [])

        feature_cols = [col for col in features_df.columns
                        if col not in exclude_cols and features_df[col].dtype in ['int64', 'float64']]

        X = features_df[feature_cols].fillna(0)

        if is_training:
            self.feature_names = feature_cols
            X_scaled = self.scaler.fit_transform(X)
        else:
            # Ensure all required features are present
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_names]
            X_scaled = self.scaler.transform(X)

        y = features_df[target_col] if target_col in features_df.columns else None
        return X_scaled, y

    async def train_model_with_scraping(self, df, search_terms: List[str], target_col='optimal_price'):
        """Train model with fresh competitor data from scraping"""
        logger.info("Training model with scraped competitor data...")

        # Scrape competitor data
        competitor_data = await self.scrape_competitor_data(search_terms)

        # Prepare features with competitor data
        X, y = self.prepare_features(df, competitor_data, target_col, is_training=True)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train XGBoost model
        self.price_model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            objective='reg:squarederror'
        )

        try:
            self.price_model.fit(X_train, y_train,
                                 eval_set=[(X_test, y_test)],
                                 early_stopping_rounds=20,
                                 verbose=False)
        except:
            self.price_model.fit(X_train, y_train)

        # Evaluate model
        train_pred = self.price_model.predict(X_train)
        test_pred = self.price_model.predict(X_test)

        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)

        logger.info(f"Model Training Results:")
        logger.info(f"  Training RMSE: {train_rmse:.4f}")
        logger.info(f"  Test RMSE: {test_rmse:.4f}")
        logger.info(f"  Test MAE: {test_mae:.4f}")
        logger.info(f"  Competitor products used: {len(competitor_data)}")

        return {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'competitor_count': len(competitor_data)
        }

    async def predict_with_live_data(self, df, search_terms: List[str],
                                     strategy: PricingStrategy = PricingStrategy.COMPETITIVE) -> List[
        PricingPrediction]:
        """Make predictions using live scraped competitor data"""
        if self.price_model is None:
            raise ValueError("Model not trained. Call train_model_with_scraping first.")

        logger.info("Making predictions with live competitor data...")

        # Get fresh competitor data
        competitor_data = await self.scrape_competitor_data(search_terms, max_products_per_search=15)

        # Prepare features
        X, _ = self.prepare_features(df, competitor_data, is_training=False)

        # Make predictions
        base_predictions = self.price_model.predict(X)

        results = []
        for i, (idx, row) in enumerate(df.iterrows()):
            # Find matching competitors for this product
            matching_competitors = self.find_matching_competitors(row, competitor_data)

            if matching_competitors:
                competitor_prices = [c.price for c in matching_competitors]
                avg_comp_price = np.mean(competitor_prices)
                min_comp_price = np.min(competitor_prices)
                max_comp_price = np.max(competitor_prices)
            else:
                avg_comp_price = row.get('current_price', base_predictions[i])
                min_comp_price = avg_comp_price
                max_comp_price = avg_comp_price

            # Apply strategy-based adjustments
            recommended_price = self.apply_pricing_strategy(
                base_predictions[i], avg_comp_price, row, strategy)

            # Calculate metrics
            price_advantage = recommended_price - avg_comp_price
            margin_pct = ((recommended_price - row['cost_price']) / recommended_price) * 100

            # Determine market position
            if recommended_price > avg_comp_price * 1.1:
                market_position = "premium"
            elif recommended_price < avg_comp_price * 0.9:
                market_position = "discount"
            else:
                market_position = "competitive"

            # Calculate confidence (simplified)
            confidence = min(0.95, 0.7 + (len(matching_competitors) * 0.05))

            result = PricingPrediction(
                sku=row['sku'],
                current_price=row['current_price'],
                recommended_price=round(recommended_price, 2),
                competitor_avg_price=round(avg_comp_price, 2),
                competitor_min_price=round(min_comp_price, 2),
                competitor_max_price=round(max_comp_price, 2),
                price_advantage=round(price_advantage, 2),
                confidence_score=round(confidence, 3),
                expected_margin_pct=round(margin_pct, 2),
                strategy_applied=strategy.value,
                competitor_count=len(matching_competitors),
                market_position=market_position
            )

            results.append(result)

        return results

    def apply_pricing_strategy(self, base_price: float, competitor_avg: float,
                               product_row, strategy: PricingStrategy) -> float:
        """Apply pricing strategy adjustments"""

        if strategy == PricingStrategy.COMPETITIVE:
            # Price slightly below competitor average
            adjusted_price = competitor_avg * 0.98
        elif strategy == PricingStrategy.PENETRATION:
            # Price significantly below competitors
            adjusted_price = competitor_avg * 0.90
        elif strategy == PricingStrategy.PREMIUM:
            # Price above competitors with quality premium
            adjusted_price = competitor_avg * 1.10
        elif strategy == PricingStrategy.STOCK_CLEARANCE:
            # Aggressive pricing for clearance
            inventory_level = product_row.get('inventory_level', 100)
            if inventory_level > 200:
                adjusted_price = min(base_price * 0.85, competitor_avg * 0.90)
            else:
                adjusted_price = base_price
        else:  # PROFIT_MAXIMIZATION
            adjusted_price = base_price

        # Ensure minimum margin
        min_margin = product_row.get('min_margin_pct', 15) / 100
        cost_price = product_row.get('cost_price', 0)
        min_price = cost_price / (1 - min_margin) if min_margin < 1 else cost_price * 1.2

        return max(adjusted_price, min_price)

    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'price_model': self.price_model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.price_model = model_data['price_model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        logger.info(f"Model loaded from {filepath}")


# Example usage and demo functions
def create_sample_product_data():
    """Create sample product data for testing"""
    np.random.seed(42)
    n_products = 100

    categories = ['Electronics', 'Clothing', 'Home', 'Sports', 'Books']
    brands = ['BrandA', 'BrandB', 'BrandC', 'BrandD', 'BrandE']

    data = {
        'sku': [f'SKU_{i:04d}' for i in range(n_products)],
        'title': [f'Product {i} - {np.random.choice(categories)}' for i in range(n_products)],
        'category': np.random.choice(categories, n_products),
        'brand': np.random.choice(brands, n_products),
        'cost_price': np.random.uniform(10, 100, n_products),
        'current_price': np.random.uniform(15, 150, n_products),
        'units_sold': np.random.poisson(50, n_products),
        'inventory_level': np.random.poisson(100, n_products),
        'min_margin_pct': np.random.uniform(15, 25, n_products),
        'days_since_launch': np.random.randint(1, 365, n_products),
        'date': pd.date_range(start='2023-01-01', periods=n_products, freq='D')[:n_products]
    }

    df = pd.DataFrame(data)

    # Create realistic optimal pricing
    seasonal_factor = np.sin(2 * np.pi * df['date'].dt.dayofyear / 365) * 3
    df['optimal_price'] = (
            df['cost_price'] * 1.4 +  # Base markup
            seasonal_factor +  # Seasonal variation
            np.where(df['inventory_level'] > 150, -5, 0) +  # Clearance discount
            np.where(df['units_sold'] > 70, 3, 0) +  # Popular product premium
            np.random.normal(0, 2, len(df))  # Random variation
    )

    # Ensure positive prices
    df['optimal_price'] = np.maximum(df['optimal_price'], df['cost_price'] * 1.1)

    return df


async def demonstrate_integrated_system():
    """Comprehensive demonstration of the integrated ML + Scraping system"""
    print("=" * 60)
    print("INTEGRATED ML PRICING MODEL WITH WEB SCRAPING DEMO")
    print("=" * 60)

    # 1. Create sample data
    print("\n1. Creating sample product data...")
    df = create_sample_product_data()
    print(f"Created {len(df)} sample products")
    print("\nSample products:")
    print(df[['sku', 'title', 'category', 'current_price', 'cost_price']].head())

    # 2. Initialize the integrated model
    print("\n2. Initializing integrated pricing model...")
    model = ScrapingIntegratedPricingModel()

    # 3. Define search terms based on product categories
    search_terms = df['category'].unique().tolist()
    search_terms.extend(['laptop', 'headphones', 'smartphone'])  # Add specific terms
    print(f"\nSearch terms for competitor data: {search_terms}")

    # 4. Train model with scraped data
    print("\n3. Training model with scraped competitor data...")
    try:
        training_results = await model.train_model_with_scraping(df, search_terms[:3])  # Use first 3 terms
        print(f"Training completed successfully!")
        print(f"Results: {training_results}")
    except Exception as e:
        print(f"Training error: {e}")
        print("Continuing with mock data...")

    # 5. Make predictions with different strategies
    print("\n4. Making predictions with live competitor data...")

    # Test with a subset of products
    test_products = df.head(5).copy()

    strategies_to_test = [
        PricingStrategy.COMPETITIVE,
        PricingStrategy.PROFIT_MAXIMIZATION,
        PricingStrategy.PENETRATION
    ]

    for strategy in strategies_to_test:
        print(f"\n--- Testing Strategy: {strategy.value.upper().replace('_', ' ')} ---")

        try:
            predictions = await model.predict_with_live_data(
                test_products,
                search_terms[:2],  # Use fewer search terms for demo
                strategy=strategy
            )

            print(f"Generated {len(predictions)} predictions")

            # Display results
            for i, pred in enumerate(predictions):
                product = test_products.iloc[i]
                print(f"\nProduct {i + 1}: {pred.sku}")
                print(f"  Current Price: ${pred.current_price:.2f}")
                print(f"  Recommended: ${pred.recommended_price:.2f}")
                print(f"  Competitor Avg: ${pred.competitor_avg_price:.2f}")
                print(f"  Price Range: ${pred.competitor_min_price:.2f} - ${pred.competitor_max_price:.2f}")
                print(f"  Price Advantage: ${pred.price_advantage:+.2f}")
                print(f"  Market Position: {pred.market_position}")
                print(f"  Expected Margin: {pred.expected_margin_pct:.1f}%")
                print(f"  Confidence: {pred.confidence_score:.1%}")
                print(f"  Competitors Found: {pred.competitor_count}")

        except Exception as e:
            print(f"Prediction error for strategy {strategy.value}: {e}")

    # 6. Save model
    print("\n5. Saving trained model...")
    try:
        model.save_model('integrated_pricing_model.pkl')
        print("Model saved successfully!")
    except Exception as e:
        print(f"Error saving model: {e}")

    # 7. Demonstrate batch predictions
    print("\n6. Batch prediction analysis...")
    try:
        batch_predictions = await model.predict_with_live_data(
            df.head(10),
            search_terms[:2],
            strategy=PricingStrategy.COMPETITIVE
        )

        if batch_predictions:
            # Analysis
            current_prices = [p.current_price for p in batch_predictions]
            recommended_prices = [p.recommended_price for p in batch_predictions]
            price_changes = [r - c for r, c in zip(recommended_prices, current_prices)]
            margins = [p.expected_margin_pct for p in batch_predictions]

            print(f"\nBatch Analysis (n={len(batch_predictions)}):")
            print(f"  Average current price: ${np.mean(current_prices):.2f}")
            print(f"  Average recommended price: ${np.mean(recommended_prices):.2f}")
            print(f"  Average price change: ${np.mean(price_changes):+.2f}")
            print(f"  Price increases: {sum(1 for p in price_changes if p > 0)}")
            print(f"  Price decreases: {sum(1 for p in price_changes if p < 0)}")
            print(f"  Average margin: {np.mean(margins):.1f}%")
            print(f"  Average confidence: {np.mean([p.confidence_score for p in batch_predictions]):.1%}")

            # Market position distribution
            positions = [p.market_position for p in batch_predictions]
            position_counts = {pos: positions.count(pos) for pos in set(positions)}
            print(f"  Market positions: {position_counts}")

    except Exception as e:
        print(f"Batch analysis error: {e}")


async def main():
    """Main function to run the integrated system demo"""
    try:
        await demonstrate_integrated_system()

        print("\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nKey Features Demonstrated:")
        print("✓ Integrated web scraping with ML pricing model")
        print("✓ Real-time competitor price analysis")
        print("✓ Multiple pricing strategies")
        print("✓ Confidence scoring with competitor data")
        print("✓ Market position analysis")
        print("✓ Batch processing capabilities")
        print("✓ Model persistence and loading")

        print("\nNext Steps:")
        print("• Scale up search terms and competitor sources")
        print("• Implement data caching for efficiency")
        print("• Add more sophisticated product matching algorithms")
        print("• Integrate with real business systems")
        print("• Add monitoring and alerting for price changes")

    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()


# Utility functions for production use
class ProductionHelpers:
    """Helper functions for production deployment"""

    @staticmethod
    def create_search_terms_from_products(df: pd.DataFrame) -> List[str]:
        """Generate search terms from product data"""
        search_terms = []

        # Add categories
        if 'category' in df.columns:
            search_terms.extend(df['category'].unique().tolist())

        # Add brands
        if 'brand' in df.columns:
            search_terms.extend(df['brand'].unique().tolist())

        # Extract keywords from product titles
        if 'title' in df.columns:
            for title in df['title'].head(20):  # Sample first 20 titles
                words = str(title).split()
                # Add words longer than 3 characters
                keywords = [word for word in words if len(word) > 3 and word.isalpha()]
                search_terms.extend(keywords[:2])  # First 2 keywords per title

        # Remove duplicates and clean
        unique_terms = list(set([term.lower().strip() for term in search_terms if term]))
        return unique_terms[:10]  # Limit to 10 terms to avoid too many requests

    @staticmethod
    def schedule_daily_scraping(model: ScrapingIntegratedPricingModel,
                                df: pd.DataFrame,
                                output_file: str = None):
        """Schedule daily competitor data scraping (pseudo-code for production)"""
        # This would integrate with a task scheduler like Celery, APScheduler, etc.
        print("Setting up daily scraping schedule...")
        print("Note: In production, integrate with your preferred task scheduler")

        search_terms = ProductionHelpers.create_search_terms_from_products(df)

        async def daily_scrape_job():
            try:
                predictions = await model.predict_with_live_data(
                    df, search_terms, PricingStrategy.COMPETITIVE
                )

                if output_file:
                    # Save predictions to file
                    results_data = [asdict(pred) for pred in predictions]
                    with open(output_file, 'w') as f:
                        json.dump(results_data, f, indent=2, default=str)

                print(f"Daily scraping completed: {len(predictions)} predictions generated")

            except Exception as e:
                print(f"Daily scraping failed: {e}")

        return daily_scrape_job

    @staticmethod
    def export_predictions_to_csv(predictions: List[PricingPrediction],
                                  filename: str = None) -> str:
        """Export predictions to CSV format"""
        if not filename:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"pricing_predictions_{timestamp}.csv"

        # Convert predictions to DataFrame
        data = [asdict(pred) for pred in predictions]
        df = pd.DataFrame(data)

        # Save to CSV
        df.to_csv(filename, index=False)
        print(f"Predictions exported to {filename}")

        return filename


# Mock scraper for testing when crawl4ai is not available
class MockScraper:
    """Mock scraper for testing purposes"""

    async def scrape_products(self, url: str, site_type: str = "amazon",
                              max_products: int = 10, wait_time: int = 3) -> Dict:
        """Generate mock scraped data"""
        await asyncio.sleep(0.5)  # Simulate scraping delay

        products = []
        for i in range(max_products):
            products.append({
                'title': f'Mock Product {i + 1} from {site_type}',
                'price': f'${np.random.uniform(20, 200):.2f}',
                'image': f'https://example.com/image{i}.jpg',
                'link': f'https://example.com/product{i}',
                'rating': f'{np.random.uniform(3.0, 5.0):.1f} out of 5 stars',
                'reviews_count': f'{np.random.randint(10, 1000)} reviews',
                'category': 'Electronics',
                'scraped_at': datetime.now().isoformat()
            })

        return {
            'products': products,
            'total_found': len(products),
            'scraped_at': datetime.now().isoformat(),
            'source_url': url
        }


# Replace scraper with mock if needed
if not SCRAPING_AVAILABLE:
    class EcommerceScraper:
        def __init__(self):
            self.mock_scraper = MockScraper()

        async def scrape_products(self, *args, **kwargs):
            return await self.mock_scraper.scrape_products(*args, **kwargs)

if __name__ == "__main__":
    # Run the integrated system demo
    asyncio.run(main())