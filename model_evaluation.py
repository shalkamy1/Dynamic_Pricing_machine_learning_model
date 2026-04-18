import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def evaluate_pricing_model(model, test_data, y_true):
    """
    Comprehensive evaluation of pricing model
    """
    # Get predictions
    predictions = model.predict_price(test_data)
    y_pred = [p['recommended_price'] for p in predictions]
    margins = [p['expected_margin_pct'] for p in predictions]
    
    # Basic ML metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = calculate_mape(y_true, y_pred)
    
    # Business metrics
    margin_violations = sum(1 for i, margin in enumerate(margins) 
                          if margin < test_data.iloc[i]['min_margin_pct'])
    margin_protection_rate = (len(margins) - margin_violations) / len(margins) * 100
    
    # Price competitiveness (within 10% of competitor prices)
    competitive_prices = sum(1 for i, pred in enumerate(y_pred)
                           if abs(pred - test_data.iloc[i]['avg_competitor_price']) / 
                              test_data.iloc[i]['avg_competitor_price'] <= 0.1)
    competitiveness_rate = competitive_prices / len(y_pred) * 100
    
    # Revenue impact estimation
    current_revenue = (test_data['current_price'] * test_data['units_sold']).sum()
    predicted_revenue = sum(pred * test_data.iloc[i]['units_sold'] 
                          for i, pred in enumerate(y_pred))
    revenue_impact = ((predicted_revenue - current_revenue) / current_revenue) * 100
    
    results = {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'margin_protection_rate': margin_protection_rate,
        'competitiveness_rate': competitiveness_rate,
        'estimated_revenue_impact': revenue_impact,
        'predictions': predictions
    }
    
    return results

def plot_evaluation_results(evaluation_results, y_true, test_data):
    """
    Create visualization of model performance
    """
    y_pred = [p['recommended_price'] for p in evaluation_results['predictions']]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Actual vs Predicted prices
    axes[0, 0].scatter(y_true, y_pred, alpha=0.6)
    axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Price')
    axes[0, 0].set_ylabel('Predicted Price')
    axes[0, 0].set_title('Actual vs Predicted Prices')
    
    # 2. Residuals plot
    residuals = np.array(y_pred) - y_true
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Predicted Price')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residuals Plot')
    
    # 3. Margin distribution
    margins = [p['expected_margin_pct'] for p in evaluation_results['predictions']]
    min_margins = test_data['min_margin_pct'].values
    
    axes[1, 0].hist(margins, bins=30, alpha=0.7, label='Predicted Margins')
    axes[1, 0].axvline(np.mean(min_margins), color='r', linestyle='--', label='Avg Min Margin')
    axes[1, 0].set_xlabel('Margin %')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Predicted Margin Distribution')
    axes[1, 0].legend()
    
    # 4. Confidence scores
    confidence_scores = [p['confidence_score'] for p in evaluation_results['predictions']]
    axes[1, 1].hist(confidence_scores, bins=20, alpha=0.7)
    axes[1, 1].set_xlabel('Confidence Score')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Model Confidence Distribution')
    
    plt.tight_layout()
    plt.show()
    
    return fig

def print_evaluation_summary(evaluation_results):
    """
    Print formatted evaluation summary
    """
    print("PRICING MODEL EVALUATION SUMMARY")
    print("=" * 50)
    print(f"RMSE (Price Accuracy):           ${evaluation_results['rmse']:.2f}")
    print(f"MAE (Average Error):             ${evaluation_results['mae']:.2f}")
    print(f"MAPE (Percentage Error):         {evaluation_results['mape']:.2f}%")
    print()
    print("BUSINESS METRICS:")
    print(f"Margin Protection Rate:          {evaluation_results['margin_protection_rate']:.1f}%")
    print(f"Price Competitiveness Rate:      {evaluation_results['competitiveness_rate']:.1f}%")
    print(f"Estimated Revenue Impact:        {evaluation_results['estimated_revenue_impact']:.2f}%")
    print("=" * 50)
