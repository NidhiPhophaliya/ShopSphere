# ShopSphere AI Marketing System

Runnable MVP for the six-stage AI-powered marketing and forecasting plan.

## What it does

1. Builds a Customer 360 feature table from the provided CSV dataset.
2. Trains a campaign response classifier.
3. Trains a customer value regressor.
4. Scores customers by expected value:

   `EV = response_probability * predicted_value`

5. Selects the best customers within a campaign budget.
6. Produces a simple monthly sales forecast adjusted by expected campaign revenue.

## Run

From `C:\Users\nidhi\Downloads\Dataset`:

```powershell
python -m shopsphere_ai.pipeline --data-dir .\Dataset --output-dir .\outputs --campaign-budget 84000 --cost-per-message 2
```

## Outputs

- `outputs/customer_360.csv`
- `outputs/model_metrics.json`
- `outputs/targeting_recommendations.csv`
- `outputs/campaign_summary.json`
- `outputs/sales_forecast_adjusted.csv`
- `outputs/models/response_model.joblib`
- `outputs/models/value_model.joblib`

## Notes

This is designed as a local analytics MVP. It uses scikit-learn models that are available in the current Python environment. The architecture keeps the stages separate so XGBoost, MLflow, Airflow, Feast, or a FastAPI scoring service can be added later without rewriting the data logic.
