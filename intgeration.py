import asyncio
import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import re
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')

# Import the scraping components
from crawl4ai import AsyncWebCrawler
from crawl4ai.extraction_strategy import JsonCssExtractionStrategy

# Import ML components
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ScrapedProduct:
    """Data structure for scraped product information"""
    title: str
    price: float
    competitor_price: Optional[float]
    rating: Optional[float]
    reviews_count: Optional[int]
    category: str
    brand: Optional[str]
    image_url: str
    product_url: str
    scraped_at: datetime
    source_site: str


@dataclass
class PricingInsight:
    """Enhanced pricing insight with market data"""
    sku: str
    current_price: float
    recommended_price: float
    market_avg_price: float
    competitor_min_price: float
    competitor_max_price: float
    price_position: str  # 'premium', 'competitive', 'discount'
    demand_signal: float  # Based on reviews/ratings
    confidence_score: float
    reasoning: List[str]


class DataProcessor:
    """Process and transform scraped data for ML model"""

    def __init__(self):
        self.price_patterns = [
            r'\$?(\d+(?:,\d{3})*(?:\.\d{2})?)',  # $123.45 or 1,234.56
            r'₹\s?(\d+(?:,\d{3})*(?:\.\d{2})?)',  # ₹123.45
            r'£\s?(\d+(?:,\d{3})*(?:\.\d{2})?)',  # £123.45
            r'€\s?(\d+(?:,\d{3})*(?:\.\d{2})?)',  # €123.45
        ]

        self.brand_keywords = [
            'apple', 'samsung', 'sony', 'lg', 'hp', 'dell', 'lenovo',
            'asus', 'acer', 'microsoft', 'google', 'amazon', 'nike',
            'adidas', 'canon', 'nikon', 'bose', 'beats'
        ]

    def extract_price(self, price_text: str) -> Optional[float]:
        """Extract numeric price from text"""
        if not price_text:
            return None

        # Remove common non-price text
        price_text = re.sub(r'(free shipping|prime|delivery|used|new)', '', price_text.lower())

        for pattern in self.price_patterns:
            match = re.search(pattern, price_text)
            if match:
                price_str = match.group(1).replace(',', '')
                try:
                    return float(price_str)
                except ValueError:
                    continue
        return None

    def extract_rating(self, rating_text: str) -> Optional[float]:
        """Extract numeric rating from text"""
        if not rating_text:
            return None

        # Look for rating patterns like "4.5 out of 5" or "4.5 stars"
        patterns = [
            r'(\d+\.?\d*)\s*(?:out of \d+|stars?|/5)',
            r'(\d+\.?\d*)\s*★',
            r'(\d+\.?\d*)\s*⭐'
        ]

        for pattern in patterns:
            match = re.search(pattern, rating_text.lower())
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue
        return None

    def extract_reviews_count(self, reviews_text: str) -> Optional[int]:
        """Extract number of reviews from text"""
        if not reviews_text:
            return None

        # Look for patterns like "1,234 reviews" or "(123)"
        patterns = [
            r'(\d+(?:,\d{3})*)\s*reviews?',
            r'\((\d+(?:,\d{3})*)\)',
            r'(\d+(?:,\d{3})*)\s*ratings?'
        ]

        for pattern in patterns:
            match = re.search(pattern, reviews_text.lower())
            if match:
                try:
                    return int(match.group(1).replace(',', ''))
                except ValueError:
                    continue
        return None

    def extract_brand(self, title: str) -> Optional[str]:
        """Extract brand from product title"""
        if not title:
            return None

        title_lower = title.lower()
        for brand in self.brand_keywords:
            if brand in title_lower:
                return brand.title()

        # Try to extract first word as potential brand
        words = title.split()
        if words and len(words[0]) > 2:
            return words[0]

        return "Unknown"

    def categorize_product_type(self, title: str, category: str = "") -> str:
        """Categorize product based on title and category"""
        text = f"{title} {category}".lower()

        categories = {
            'electronics': ['laptop', 'phone', 'tablet', 'computer', 'tv', 'camera', 'headphone', 'speaker'],
            'clothing': ['shirt', 'pants', 'dress', 'shoes', 'jacket', 'coat', 'jeans'],
            'home': ['furniture', 'chair', 'table', 'bed', 'lamp', 'kitchen', 'bathroom'],
            'books': ['book', 'novel', 'textbook', 'kindle', 'paperback'],
            'sports': ['fitness', 'sport', 'exercise', 'gym', 'outdoor', 'athletic'],
        }

        for cat, keywords in categories.items():
            if any(keyword in text for keyword in keywords):
                return cat

        return 'other'

    def process_scraped_data(self, scraped_results: List[Dict]) -> pd.DataFrame:
        """Convert scraped data to structured DataFrame for ML"""
        processed_products = []

        for result in scraped_results:
            if not result.get('products'):
                continue

            source_site = self._extract_domain(result.get('source_url', ''))

            for product in result['products']:
                try:
                    # Extract and clean data
                    price = self.extract_price(product.get('price', ''))
                    rating = self.extract_rating(product.get('rating', ''))
                    reviews_count = self.extract_reviews_count(product.get('reviews_count', ''))
                    brand = self.extract_brand(product.get('title', ''))
                    category = self.categorize_product_type(
                        product.get('title', ''),
                        product.get('category', '')
                    )

                    if price and price > 0:  # Only include products with valid prices
                        processed_products.append({
                            'title': product.get('title', ''),
                            'price': price,
                            'rating': rating or 0,
                            'reviews_count': reviews_count or 0,
                            'category': category,
                            'brand': brand,
                            'source_site': source_site,
                            'scraped_at': datetime.now(),
                            'product_url': product.get('link', ''),
                            'image_url': product.get('image', '')
                        })

                except Exception as e:
                    logger.warning(f"Error processing product: {e}")
                    continue

        df = pd.DataFrame(processed_products)

        if df.empty:
            logger.warning("No valid products processed")
            return df

        # Add derived features for ML
        df = self._add_market_features(df)
        return df

    def _extract_domain(self, url: str) -> str:
        """Extract domain name from URL"""
        if not url:
            return 'unknown'
        try:
            from urllib.parse import urlparse
            domain = urlparse(url).netloc
            if domain.startswith('www.'):
                domain = domain[4:]
            return domain
        except:
            return 'unknown'

    def _add_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market-based features for ML model"""
        if df.empty:
            return df

        # Calculate market statistics by category and brand
        df['market_avg_price'] = df.groupby(['category', 'brand'])['price'].transform('mean')
        df['market_min_price'] = df.groupby(['category', 'brand'])['price'].transform('min')
        df['market_max_price'] = df.groupby(['category', 'brand'])['price'].transform('max')
        df['price_position'] = (df['price'] - df['market_min_price']) / (
                    df['market_max_price'] - df['market_min_price'] + 1e-6)

        # Demand signals
        df['demand_score'] = (df['rating'] * np.log1p(df['reviews_count'])) / 5.0
        df['popularity_rank'] = df.groupby('category')['reviews_count'].rank(ascending=False)

        # Competition features
        df['price_vs_market'] = df['price'] / (df['market_avg_price'] + 1e-6)
        df['is_premium'] = (df['price_position'] > 0.75).astype(int)
        df['is_discount'] = (df['price_position'] < 0.25).astype(int)

        return df


class EnhancedEcommerceScraper:
    """Enhanced scraper with ML integration"""

    def __init__(self):
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ]

    def get_css_selectors(self, site_type: str = "amazon") -> Dict:
        """Get CSS selectors for different e-commerce sites"""
        selectors = {
            "amazon": {
                "title": "h2.a-size-mini span, [data-cy='title-recipe-title'], .s-title-instructions-style h2 span",
                "price": ".a-price-whole, .a-price .a-offscreen, .a-price-current, [data-a-color='price'] .a-offscreen",
                "image": ".s-image, [data-component-type='s-search-result'] img",
                "link": "h2 a, [data-component-type='s-search-result'] h2 a",
                "rating": ".a-icon-alt, [aria-label*='stars']",
                "reviews_count": ".a-size-base, [aria-label*='reviews']",
                "category": "[data-cy='secondary-breadcrumb-0'] span"
            },
            "ebay": {
                "title": ".s-item__title",
                "price": ".s-item__price",
                "image": ".s-item__image img",
                "link": ".s-item__link",
                "rating": ".ebay-star-rating",
                "reviews_count": ".s-item__reviews"
            }
        }
        return selectors.get(site_type, selectors["amazon"])

    async def scrape_competitive_data(self, search_terms: List[str],
                                      max_products: int = 50) -> List[Dict]:
        """Scrape competitive pricing data for multiple search terms"""
        all_results = []

        sites_config = [
            {
                "name": "amazon",
                "base_url": "https://www.amazon.com/s?k={}&ref=sr_pg_1",
                "selectors": self.get_css_selectors("amazon")
            },
            {
                "name": "ebay",
                "base_url": "https://www.ebay.com/sch/i.html?_nkw={}",
                "selectors": self.get_css_selectors("ebay")
            }
        ]

        async with AsyncWebCrawler(headless=True, verbose=False) as crawler:
            for search_term in search_terms:
                logger.info(f"Scraping data for: {search_term}")

                for site in sites_config:
                    try:
                        url = site["base_url"].format(search_term.replace(' ', '+'))

                        # Create extraction strategy
                        extraction_strategy = JsonCssExtractionStrategy(
                            schema={
                                "type": "object",
                                "properties": {
                                    "products": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "title": {"type": "string"},
                                                "price": {"type": "string"},
                                                "image": {"type": "string"},
                                                "link": {"type": "string"},
                                                "rating": {"type": "string"},
                                                "reviews_count": {"type": "string"}
                                            }
                                        }
                                    }
                                }
                            },
                            css_map=site["selectors"]
                        )

                        result = await crawler.arun(
                            url=url,
                            extraction_strategy=extraction_strategy,
                            headers={"User-Agent": self.user_agents[0]},
                            wait_for="networkidle",
                            delay_before_return=2,
                            js_code=["window.scrollTo(0, document.body.scrollHeight/3);"],
                            remove_overlay_elements=True
                        )

                        if result.success and result.extracted_content:
                            try:
                                data = json.loads(result.extracted_content)
                                data['source_url'] = url
                                data['search_term'] = search_term
                                data['site'] = site["name"]
                                all_results.append(data)
                                logger.info(
                                    f"Successfully scraped {len(data.get('products', []))} products from {site['name']}")
                            except json.JSONDecodeError:
                                logger.warning(f"Failed to parse JSON from {site['name']}")

                        # Be respectful with requests
                        await asyncio.sleep(1)

                    except Exception as e:
                        logger.error(f"Error scraping {site['name']} for {search_term}: {e}")
                        continue

        return all_results


class MarketIntelligencePricingModel:
    """ML Pricing model enhanced with market intelligence"""

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.market_data = None

    def prepare_training_data(self, market_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare market data for training"""
        if market_df.empty:
            raise ValueError("No market data available for training")

        # Create synthetic target variable (optimal price) based on market dynamics
        market_df = market_df.copy()

        # Generate realistic pricing targets based on market position and demand
        base_price = market_df['price'].values
        demand_factor = market_df['demand_score'].values / market_df['demand_score'].max()
        market_factor = market_df['market_avg_price'].values / market_df['price'].values

        # Optimal price should balance market position and demand
        market_df['optimal_price'] = base_price * (
                1.0 +
                0.1 * demand_factor +  # Higher demand = higher optimal price
                0.05 * (market_factor - 1.0) +  # Adjust toward market average
                np.random.normal(0, 0.02, len(market_df))  # Add some noise
        )

        # Ensure reasonable bounds
        market_df['optimal_price'] = np.clip(
            market_df['optimal_price'],
            market_df['price'] * 0.8,  # Don't go below 80% of current price
            market_df['price'] * 1.3  # Don't go above 130% of current price
        )

        # Prepare features
        feature_columns = [
            'price', 'rating', 'reviews_count', 'market_avg_price',
            'market_min_price', 'market_max_price', 'price_position',
            'demand_score', 'popularity_rank', 'price_vs_market',
            'is_premium', 'is_discount'
        ]

        # Encode categorical variables
        categorical_columns = ['category', 'brand', 'source_site']
        for col in categorical_columns:
            if col in market_df.columns:
                le = LabelEncoder()
                market_df[f'{col}_encoded'] = le.fit_transform(market_df[col].astype(str))
                feature_columns.append(f'{col}_encoded')
                self.label_encoders[col] = le

        # Select and clean features
        available_features = [col for col in feature_columns if col in market_df.columns]
        X = market_df[available_features].fillna(0)
        y = market_df['optimal_price']

        self.feature_names = available_features
        self.market_data = market_df

        return X.values, y.values

    def train(self, market_df: pd.DataFrame):
        """Train the pricing model with market data"""
        logger.info("Training market intelligence pricing model...")

        X, y = self.prepare_training_data(market_df)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Train XGBoost model
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='rmse'
        )

        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            early_stopping_rounds=10,
            verbose=False
        )

        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)

        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)

        logger.info(f"Model trained - Train RMSE: {train_rmse:.3f}, Test RMSE: {test_rmse:.3f}, MAE: {test_mae:.3f}")

        return {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'feature_importance': dict(zip(self.feature_names, self.model.feature_importances_))
        }

    def predict_optimal_pricing(self, product_data: Dict) -> PricingInsight:
        """Predict optimal pricing for a product"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        # Prepare product features
        features = self._prepare_product_features(product_data)
        features_scaled = self.scaler.transform([features])

        # Get prediction
        predicted_price = self.model.predict(features_scaled)[0]

        # Calculate market intelligence
        market_stats = self._calculate_market_stats(product_data)

        # Determine price position
        if predicted_price > market_stats['avg_price'] * 1.1:
            price_position = 'premium'
        elif predicted_price < market_stats['avg_price'] * 0.9:
            price_position = 'discount'
        else:
            price_position = 'competitive'

        # Calculate confidence based on market data availability
        confidence = self._calculate_confidence(product_data, market_stats)

        # Generate reasoning
        reasoning = self._generate_pricing_reasoning(product_data, predicted_price, market_stats)

        return PricingInsight(
            sku=product_data.get('sku', 'UNKNOWN'),
            current_price=product_data.get('current_price', 0),
            recommended_price=round(predicted_price, 2),
            market_avg_price=market_stats['avg_price'],
            competitor_min_price=market_stats['min_price'],
            competitor_max_price=market_stats['max_price'],
            price_position=price_position,
            demand_signal=product_data.get('demand_score', 0),
            confidence_score=confidence,
            reasoning=reasoning
        )

    def _prepare_product_features(self, product_data: Dict) -> List[float]:
        """Prepare features for a single product"""
        features = []

        for feature_name in self.feature_names:
            if feature_name.endswith('_encoded'):
                # Handle categorical features
                base_name = feature_name.replace('_encoded', '')
                if base_name in product_data and base_name in self.label_encoders:
                    value = product_data[base_name]
                    encoder = self.label_encoders[base_name]
                    if value in encoder.classes_:
                        features.append(encoder.transform([value])[0])
                    else:
                        features.append(0)  # Unknown category
                else:
                    features.append(0)
            else:
                # Handle numerical features
                features.append(product_data.get(feature_name, 0))

        return features

    def _calculate_market_stats(self, product_data: Dict) -> Dict:
        """Calculate market statistics for similar products"""
        if self.market_data is None or self.market_data.empty:
            return {
                'avg_price': product_data.get('current_price', 100),
                'min_price': product_data.get('current_price', 100) * 0.8,
                'max_price': product_data.get('current_price', 100) * 1.2
            }

        # Filter similar products
        similar_products = self.market_data[
            (self.market_data['category'] == product_data.get('category', '')) |
            (self.market_data['brand'] == product_data.get('brand', ''))
            ]

        if similar_products.empty:
            similar_products = self.market_data

        return {
            'avg_price': similar_products['price'].mean(),
            'min_price': similar_products['price'].min(),
            'max_price': similar_products['price'].max(),
            'count': len(similar_products)
        }

    def _calculate_confidence(self, product_data: Dict, market_stats: Dict) -> float:
        """Calculate prediction confidence"""
        confidence = 0.5  # Base confidence

        # Higher confidence with more market data
        if market_stats.get('count', 0) > 10:
            confidence += 0.2
        elif market_stats.get('count', 0) > 5:
            confidence += 0.1

        # Higher confidence with good product data
        if product_data.get('reviews_count', 0) > 100:
            confidence += 0.1
        if product_data.get('rating', 0) > 4.0:
            confidence += 0.1

        # Lower confidence for outlier prices
        current_price = product_data.get('current_price', 0)
        if current_price > 0:
            price_ratio = current_price / market_stats['avg_price']
            if price_ratio > 2.0 or price_ratio < 0.5:
                confidence -= 0.1

        return min(0.95, max(0.3, confidence))

    def _generate_pricing_reasoning(self, product_data: Dict, predicted_price: float,
                                    market_stats: Dict) -> List[str]:
        """Generate human-readable reasoning for pricing decision"""
        reasoning = []
        current_price = product_data.get('current_price', 0)

        if predicted_price > current_price:
            reasoning.append(f"Price increase of ${predicted_price - current_price:.2f} recommended")
        elif predicted_price < current_price:
            reasoning.append(f"Price reduction of ${current_price - predicted_price:.2f} recommended")
        else:
            reasoning.append("Current price is optimal")

        # Market position reasoning
        if predicted_price > market_stats['avg_price'] * 1.1:
            reasoning.append("Premium positioning vs market average")
        elif predicted_price < market_stats['avg_price'] * 0.9:
            reasoning.append("Aggressive pricing vs market average")
        else:
            reasoning.append("Competitive positioning vs market average")

        # Demand reasoning
        demand = product_data.get('demand_score', 0)
        if demand > 10:
            reasoning.append("High demand supports premium pricing")
        elif demand < 2:
            reasoning.append("Low demand suggests competitive pricing")

        return reasoning

    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        logger.info(f"Model loaded from {filepath}")


class EcommercePricingSystem:
    """Complete e-commerce pricing system"""

    def __init__(self):
        self.scraper = EnhancedEcommerceScraper()
        self.processor = DataProcessor()
        self.model = MarketIntelligencePricingModel()

    async def analyze_market_and_price(self, search_terms: List[str],
                                       your_products: List[Dict],
                                       max_products_per_term: int = 20) -> Dict:
        """Complete market analysis and pricing recommendation"""

        logger.info("Starting market analysis and pricing...")

        # Step 1: Scrape competitive data
        logger.info("Scraping competitive market data...")
        scraped_results = await self.scraper.scrape_competitive_data(
            search_terms, max_products_per_term
        )

        if not scraped_results:
            raise ValueError("No market data could be scraped")

        # Step 2: Process scraped data
        logger.info("Processing market data...")
        market_df = self.processor.process_scraped_data(scraped_results)

        if market_df.empty:
            raise ValueError("No valid market data after processing")

        logger.info(f"Processed {len(market_df)} competitive products")

        # Step 3: Train pricing model
        logger.info("Training pricing model...")
        training_results = self.model.train(market_df)

        # Step 4: Generate pricing recommendations
        logger.info("Generating pricing recommendations...")
        recommendations = []

        for product in your_products:
            try:
                # Enrich product data with market context
                enriched_product = self._enrich_product_data(product, market_df)

                # Get pricing recommendation
                insight = self.model.predict_optimal_pricing(enriched_product)
                recommendations.append(insight)

            except Exception as e:
                logger.error(f"Error processing product {product.get('sku', 'UNKNOWN')}: {e}")
                continue

        # Step 5: Generate market summary
        market_summary = self._generate_market_summary(market_df, recommendations)

        return {
            'market_data': market_df.to_dict('records'),
            'training_results': training_results,
            'pricing_recommendations': [
                {
                    'sku': r.sku,
                    'current_price': r.current_price,
                    'recommended_price': r.recommended_price,
                    'price_change': r.recommended_price - r.current_price,
                    'price_change_pct': ((
                                                     r.recommended_price - r.current_price) / r.current_price * 100) if r.current_price > 0 else 0,
                    'market_position': r.price_position,
                    'confidence': r.confidence_score,
                    'reasoning': r.reasoning
                } for r in recommendations
            ],
            'market_summary': market_summary,
            'scraped_at': datetime.now().isoformat()
        }

    def _enrich_product_data(self, product: Dict, market_df: pd.DataFrame) -> Dict:
        """Enrich product data with market context"""
        enriched = product.copy()

        # Find similar products in market data
        category = enriched.get('category', 'other')
        brand = enriched.get('brand', 'unknown')

        similar_products = market_df[
            (market_df['category'] == category) |
            (market_df['brand'].str.lower() == brand.lower())
            ]

        if not similar_products.empty:
            # Add market context
            enriched['market_avg_price'] = similar_products['price'].mean()
            enriched['market_min_price'] = similar_products['price'].min()
            enriched['market_max_price'] = similar_products['price'].max()
            enriched['demand_score'] = similar_products['demand_score'].mean()
            enriched['popularity_rank'] = len(similar_products)
        else:
            # Use overall market stats as fallback
            enriched['market_avg_price'] = market_df['price'].mean()
            enriched['market_min_price'] = market_df['price'].min()
            enriched['market_max_price'] = market_df['price'].max()
            enriched['demand_score'] = market_df['demand_score'].mean()
            enriched['popularity_rank'] = len(market_df)

        # Calculate additional features
        current_price = enriched.get('current_price', enriched.get('price', 0))
        if current_price > 0:
            enriched['price_vs_market'] = current_price / enriched['market_avg_price']
            enriched['price_position'] = (current_price - enriched['market_min_price']) / (
                        enriched['market_max_price'] - enriched['market_min_price'] + 1e-6)
            enriched['is_premium'] = int(enriched['price_position'] > 0.75)
            enriched['is_discount'] = int(enriched['price_position'] < 0.25)

        return enriched

    def _generate_market_summary(self, market_df: pd.DataFrame,
                                 recommendations: List[PricingInsight]) -> Dict:
        """Generate comprehensive market summary"""
        summary = {
            'total_products_analyzed': len(market_df),
            'categories_found': market_df['category'].nunique(),
            'brands_found': market_df['brand'].nunique(),
            'price_range': {
                'min': float(market_df['price'].min()),
                'max': float(market_df['price'].max()),
                'avg': float(market_df['price'].mean()),
                'median': float(market_df['price'].median())
            },
            'top_categories': market_df['category'].value_counts().head().to_dict(),
            'top_brands': market_df['brand'].value_counts().head().to_dict(),
            'recommendations_summary': {
                'total_products': len(recommendations),
                'price_increases': len([r for r in recommendations if r.recommended_price > r.current_price]),
                'price_decreases': len([r for r in recommendations if r.recommended_price < r.current_price]),
                'no_change': len([r for r in recommendations if abs(r.recommended_price - r.current_price) < 0.01]),
                'avg_confidence': np.mean([r.confidence_score for r in recommendations]) if recommendations else 0,
                'potential_revenue_impact': sum([
                    (r.recommended_price - r.current_price) * 100  # Assuming 100 units sold per product
                    for r in recommendations
                ])
            }
        }

        return summary


# Demo and example usage
async def demo_integrated_system():
    """Demonstrate the integrated scraping + ML pricing system"""

    print("🚀 E-commerce Scraping + ML Pricing System Demo")
    print("=" * 60)

    # Initialize the system
    pricing_system = EcommercePricingSystem()

    # Define search terms for competitive analysis
    search_terms = [
        "wireless bluetooth headphones",
        "laptop computer",
        "smartphone"
    ]

    # Define your products that need pricing
    your_products = [
        {
            'sku': 'HEADPHONE-001',
            'title': 'Premium Wireless Bluetooth Headphones',
            'current_price': 89.99,
            'category': 'electronics',
            'brand': 'TechBrand',
            'cost_price': 45.00,
            'inventory_level': 150
        },
        {
            'sku': 'LAPTOP-002',
            'title': 'Gaming Laptop 16GB RAM',
            'current_price': 899.99,
            'category': 'electronics',
            'brand': 'CompuTech',
            'cost_price': 650.00,
            'inventory_level': 25
        },
        {
            'sku': 'PHONE-003',
            'title': 'Smartphone 128GB Storage',
            'current_price': 599.99,
            'category': 'electronics',
            'brand': 'MobileTech',
            'cost_price': 380.00,
            'inventory_level': 75
        }
    ]

    try:
        print("🔍 Starting market analysis...")
        print(f"Search terms: {', '.join(search_terms)}")
        print(f"Your products to analyze: {len(your_products)}")

        # Run the complete analysis
        results = await pricing_system.analyze_market_and_price(
            search_terms=search_terms,
            your_products=your_products,
            max_products_per_term=15  # Reduced for demo
        )

        # Display results
        print("\n📊 MARKET SUMMARY")
        print("-" * 40)
        market_summary = results['market_summary']
        print(f"Total competitive products analyzed: {market_summary['total_products_analyzed']}")
        print(f"Categories found: {market_summary['categories_found']}")
        print(f"Brands found: {market_summary['brands_found']}")
        print(f"Price range: ${market_summary['price_range']['min']:.2f} - ${market_summary['price_range']['max']:.2f}")
        print(f"Average market price: ${market_summary['price_range']['avg']:.2f}")

        print(f"\nTop categories:")
        for cat, count in market_summary['top_categories'].items():
            print(f"  • {cat}: {count} products")

        print(f"\nTop brands:")
        for brand, count in market_summary['top_brands'].items():
            print(f"  • {brand}: {count} products")

        print("\n💰 PRICING RECOMMENDATIONS")
        print("-" * 40)

        recommendations = results['pricing_recommendations']
        total_impact = 0

        for i, rec in enumerate(recommendations, 1):
            print(f"\n🏷️  Product {i}: {rec['sku']}")
            print(f"   Current Price: ${rec['current_price']:.2f}")
            print(f"   Recommended:   ${rec['recommended_price']:.2f}")

            change = rec['price_change']
            change_pct = rec['price_change_pct']

            if abs(change) > 0.01:
                direction = "↗️" if change > 0 else "↘️"
                print(f"   Change:        {direction} ${abs(change):.2f} ({change_pct:+.1f}%)")
            else:
                print(f"   Change:        ✅ No change needed")

            print(f"   Market Position: {rec['market_position'].title()}")
            print(f"   Confidence:     {rec['confidence']:.1%}")

            print(f"   💡 Reasoning:")
            for reason in rec['reasoning']:
                print(f"      • {reason}")

            # Calculate potential impact (assuming 100 units/month)
            monthly_impact = change * 100
            total_impact += monthly_impact
            if abs(monthly_impact) > 1:
                print(f"   📈 Monthly Revenue Impact: ${monthly_impact:+,.2f}")

        print(f"\n💼 BUSINESS IMPACT SUMMARY")
        print("-" * 40)
        rec_summary = market_summary['recommendations_summary']
        print(f"Products analyzed: {rec_summary['total_products']}")
        print(f"Price increases recommended: {rec_summary['price_increases']}")
        print(f"Price decreases recommended: {rec_summary['price_decreases']}")
        print(f"No changes needed: {rec_summary['no_change']}")
        print(f"Average confidence: {rec_summary['avg_confidence']:.1%}")
        print(f"Total monthly revenue impact: ${total_impact:+,.2f}")

        # Display model performance
        print(f"\n🤖 MODEL PERFORMANCE")
        print("-" * 40)
        training_results = results['training_results']
        print(f"Training RMSE: {training_results['train_rmse']:.3f}")
        print(f"Test RMSE: {training_results['test_rmse']:.3f}")
        print(f"Mean Absolute Error: {training_results['test_mae']:.3f}")

        print(f"\nTop feature importance:")
        feature_importance = training_results['feature_importance']
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_features[:5]:
            print(f"  • {feature}: {importance:.3f}")

        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save full results to JSON
        with open(f'pricing_analysis_{timestamp}.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n💾 Full results saved to: pricing_analysis_{timestamp}.json")

        # Save recommendations to CSV
        recommendations_df = pd.DataFrame(recommendations)
        recommendations_df.to_csv(f'pricing_recommendations_{timestamp}.csv', index=False)
        print(f"📝 Recommendations saved to: pricing_recommendations_{timestamp}.csv")

        # Save model
        pricing_system.model.save_model(f'pricing_model_{timestamp}.pkl')
        print(f"🤖 Model saved to: pricing_model_{timestamp}.pkl")

        print(f"\n✅ Analysis complete! Check the saved files for detailed results.")

    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        logger.error(f"Demo failed: {e}")


def create_sample_products_for_testing():
    """Create sample product data for testing when no real products available"""
    return [
        {
            'sku': 'ELECTRONICS-001',
            'title': 'Wireless Bluetooth Headphones with Noise Cancellation',
            'current_price': 79.99,
            'category': 'electronics',
            'brand': 'AudioTech',
            'cost_price': 35.00,
            'inventory_level': 120,
            'rating': 4.2,
            'reviews_count': 1580
        },
        {
            'sku': 'ELECTRONICS-002',
            'title': 'Gaming Mechanical Keyboard RGB Backlit',
            'current_price': 129.99,
            'category': 'electronics',
            'brand': 'GameGear',
            'cost_price': 68.00,
            'inventory_level': 85,
            'rating': 4.6,
            'reviews_count': 892
        },
        {
            'sku': 'ELECTRONICS-003',
            'title': '4K Webcam with Auto Focus for Streaming',
            'current_price': 149.99,
            'category': 'electronics',
            'brand': 'StreamPro',
            'cost_price': 78.00,
            'inventory_level': 45,
            'rating': 4.1,
            'reviews_count': 234
        },
        {
            'sku': 'CLOTHING-001',
            'title': 'Premium Cotton T-Shirt Unisex',
            'current_price': 24.99,
            'category': 'clothing',
            'brand': 'ComfortWear',
            'cost_price': 8.50,
            'inventory_level': 300,
            'rating': 4.3,
            'reviews_count': 2100
        },
        {
            'sku': 'HOME-001',
            'title': 'Smart LED Desk Lamp with USB Charging',
            'current_price': 45.99,
            'category': 'home',
            'brand': 'SmartHome',
            'cost_price': 22.00,
            'inventory_level': 160,
            'rating': 4.4,
            'reviews_count': 567
        }
    ]


# Alternative demo for offline testing
def demo_with_sample_data():
    """Demo version that works without internet scraping"""
    print("🧪 OFFLINE DEMO - Using Simulated Market Data")
    print("=" * 60)

    # Create sample market data (simulating scraped results)
    np.random.seed(42)

    sample_market_data = []
    categories = ['electronics', 'clothing', 'home', 'books', 'sports']
    brands = ['BrandA', 'BrandB', 'BrandC', 'TechCorp', 'StyleCo', 'HomePlus']

    for i in range(200):  # Simulate 200 competitive products
        category = np.random.choice(categories)
        brand = np.random.choice(brands)

        base_price = np.random.uniform(10, 500)
        rating = np.random.uniform(3.0, 5.0)
        reviews = np.random.randint(10, 5000)

        sample_market_data.append({
            'title': f'{brand} {category.title()} Product {i}',
            'price': base_price,
            'rating': rating,
            'reviews_count': reviews,
            'category': category,
            'brand': brand,
            'source_site': np.random.choice(['amazon.com', 'ebay.com']),
            'scraped_at': datetime.now(),
            'product_url': f'https://example.com/product/{i}',
            'image_url': f'https://example.com/image/{i}.jpg'
        })

    # Process the sample data
    processor = DataProcessor()
    market_df = pd.DataFrame(sample_market_data)
    market_df = processor._add_market_features(market_df)

    print(f"📊 Sample market data: {len(market_df)} products")
    print(f"Categories: {market_df['category'].nunique()}")
    print(f"Brands: {market_df['brand'].nunique()}")
    print(f"Price range: ${market_df['price'].min():.2f} - ${market_df['price'].max():.2f}")

    # Train model
    model = MarketIntelligencePricingModel()
    training_results = model.train(market_df)

    print(f"\n🤖 Model Training Results:")
    print(f"Test RMSE: {training_results['test_rmse']:.3f}")
    print(f"Test MAE: {training_results['test_mae']:.3f}")

    # Test with sample products
    test_products = create_sample_products_for_testing()

    print(f"\n💰 PRICING RECOMMENDATIONS")
    print("-" * 50)

    for product in test_products:
        # Enrich with market data
        enriched = {
            **product,
            'market_avg_price': market_df[market_df['category'] == product['category']]['price'].mean(),
            'market_min_price': market_df[market_df['category'] == product['category']]['price'].min(),
            'market_max_price': market_df[market_df['category'] == product['category']]['price'].max(),
            'demand_score': product.get('rating', 4.0) * np.log1p(product.get('reviews_count', 100)) / 5.0,
            'popularity_rank': 50,
            'price_vs_market': 1.0,
            'is_premium': 0,
            'is_discount': 0
        }

        if enriched['market_avg_price'] > 0:
            enriched['price_vs_market'] = enriched['current_price'] / enriched['market_avg_price']

        # Get pricing recommendation
        insight = model.predict_optimal_pricing(enriched)

        print(f"\n🏷️  {insight.sku}")
        print(f"   Current Price: ${insight.current_price:.2f}")
        print(f"   Recommended:   ${insight.recommended_price:.2f}")

        change = insight.recommended_price - insight.current_price
        if abs(change) > 0.01:
            direction = "↗️" if change > 0 else "↘️"
            change_pct = (change / insight.current_price) * 100
            print(f"   Change:        {direction} ${abs(change):.2f} ({change_pct:+.1f}%)")
        else:
            print(f"   Change:        ✅ No change needed")

        print(f"   Market Pos:    {insight.price_position.title()}")
        print(f"   Confidence:    {insight.confidence_score:.1%}")
        print(f"   Market Avg:    ${insight.market_avg_price:.2f}")

        for reason in insight.reasoning[:2]:  # Show top 2 reasons
            print(f"   💡 {reason}")


if __name__ == "__main__":
    print("E-commerce ML Pricing System")
    print("Choose demo mode:")
    print("1. Full demo with real web scraping (requires internet)")
    print("2. Offline demo with simulated data")

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        print("\n🌐 Running full demo with web scraping...")
        print("Note: This will take a few minutes to scrape competitive data")
        asyncio.run(demo_integrated_system())
    else:
        print("\n🧪 Running offline demo with simulated data...")
        demo_with_sample_data()

    print(f"\n🎉 Demo completed successfully!")
    print(f"💡 Next steps:")
    print(f"   • Install required packages: pip install crawl4ai[all] xgboost scikit-learn pandas")
    print(f"   • Customize search terms for your products")
    print(f"   • Add your real product data")
    print(f"   • Schedule regular price updates")
    print(f"   • Integrate with your e-commerce platform API")