from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


@dataclass(frozen=True)
class CampaignConfig:
    campaign_budget: float = 84_000.0
    cost_per_message: float = 2.0
    forecast_months: int = 6


def read_csv(data_dir: Path, name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, low_memory=False, **kwargs)


def safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.replace(0, np.nan)).fillna(0)


def build_customer_360(data_dir: Path, as_of_date: pd.Timestamp | None = None) -> pd.DataFrame:
    customers = read_csv(data_dir, "Customers.csv", parse_dates=["Signup_Date"])
    orders = read_csv(data_dir, "Orders.csv", parse_dates=["Order_Date"])
    campaigns = read_csv(data_dir, "Marketing_Campaigns.csv", parse_dates=["Send_Date"])
    web = read_csv(data_dir, "Website_Activity.csv", parse_dates=["Visit_Date"])
    service = read_csv(data_dir, "Customer_Service.csv", parse_dates=["Ticket_Date"])
    returns = read_csv(data_dir, "Returns.csv", parse_dates=["Return_Date"])
    products = read_csv(data_dir, "Products.csv")

    if as_of_date is None:
        max_dates = [
            orders["Order_Date"].max(),
            campaigns["Send_Date"].max(),
            web["Visit_Date"].max(),
            service["Ticket_Date"].max(),
            returns["Return_Date"].max(),
        ]
        as_of_date = max(d for d in max_dates if pd.notna(d))

    orders_products = orders.merge(
        products[["Product_ID", "Category"]],
        on="Product_ID",
        how="left",
    )

    order_features = orders.groupby("Customer_ID").agg(
        total_orders=("Order_ID", "count"),
        total_revenue=("Final_Amount", "sum"),
        avg_order_value=("Final_Amount", "mean"),
        total_quantity=("Quantity", "sum"),
        last_order_date=("Order_Date", "max"),
    )
    order_features["recency_days"] = (as_of_date - order_features["last_order_date"]).dt.days
    recent_90 = orders[orders["Order_Date"] >= as_of_date - pd.Timedelta(days=90)]
    recent_order_features = recent_90.groupby("Customer_ID").agg(
        frequency_90d=("Order_ID", "count"),
        monetary_90d=("Final_Amount", "sum"),
    )

    category_affinity = (
        orders_products.groupby(["Customer_ID", "Category"])["Final_Amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .drop_duplicates("Customer_ID")
        .rename(columns={"Category": "top_category", "Final_Amount": "top_category_revenue"})
        .set_index("Customer_ID")
    )

    campaign_features = campaigns.groupby("Customer_ID").agg(
        campaigns_received=("Campaign_ID", "count"),
        campaign_open_rate=("Opened", "mean"),
        campaign_click_rate=("Clicked", "mean"),
        campaign_response_rate=("Purchased", "mean"),
        last_campaign_date=("Send_Date", "max"),
        avg_campaign_cost=("Campaign_Cost", "mean"),
    )
    recent_campaigns = campaigns[campaigns["Send_Date"] >= as_of_date - pd.Timedelta(days=90)]
    campaign_90d = recent_campaigns.groupby("Customer_ID").agg(
        campaigns_received_90d=("Campaign_ID", "count"),
        open_rate_90d=("Opened", "mean"),
        click_rate_90d=("Clicked", "mean"),
    )

    web_features = web.groupby("Customer_ID").agg(
        total_sessions=("Session_ID", "count"),
        avg_pages_viewed=("Pages_Viewed", "mean"),
        avg_session_duration=("Session_Duration", "mean"),
        cart_rate=("Added_To_Cart", "mean"),
        web_purchase_rate=("Purchased", "mean"),
        purchase_after_cart_rate=("Purchase_After_Cart", "mean"),
        last_visit_date=("Visit_Date", "max"),
    )
    recent_web_30 = web[web["Visit_Date"] >= as_of_date - pd.Timedelta(days=30)]
    web_30d = recent_web_30.groupby("Customer_ID").agg(
        sessions_30d=("Session_ID", "count"),
        cart_events_30d=("Added_To_Cart", "sum"),
        product_views_30d=("Pages_Viewed", "sum"),
    )
    recent_web_7 = web[web["Visit_Date"] >= as_of_date - pd.Timedelta(days=7)]
    web_7d = recent_web_7.groupby("Customer_ID").agg(sessions_7d=("Session_ID", "count"))

    service_features = service.groupby("Customer_ID").agg(
        total_tickets=("Ticket_ID", "count"),
        avg_resolution_hours=("Resolution_Time_Hours", "mean"),
        escalation_rate=("Escalated", "mean"),
        csat_avg=("Satisfaction_Score", "mean"),
    )
    service_features["complaint_flag"] = (service_features["csat_avg"] <= 2).astype(int)

    returned_orders = returns.merge(orders[["Order_ID", "Customer_ID", "Final_Amount"]], on="Order_ID", how="left")
    return_features = returned_orders.groupby("Customer_ID").agg(
        total_returns=("Return_ID", "count"),
        refund_amount=("Refund_Amount", "sum"),
        last_return_date=("Return_Date", "max"),
    )

    features = customers.set_index("Customer_ID")
    for frame in [
        order_features.drop(columns=["last_order_date"]),
        recent_order_features,
        category_affinity,
        campaign_features.drop(columns=["last_campaign_date"]),
        campaign_90d,
        web_features.drop(columns=["last_visit_date"]),
        web_30d,
        web_7d,
        service_features,
        return_features.drop(columns=["last_return_date"]),
    ]:
        features = features.join(frame, how="left")

    numeric_fill_zero = [
        "total_orders",
        "total_revenue",
        "total_quantity",
        "frequency_90d",
        "monetary_90d",
        "campaigns_received",
        "campaigns_received_90d",
        "total_sessions",
        "sessions_30d",
        "cart_events_30d",
        "product_views_30d",
        "sessions_7d",
        "total_tickets",
        "total_returns",
        "refund_amount",
    ]
    for col in numeric_fill_zero:
        if col in features:
            features[col] = features[col].fillna(0)

    rate_cols = [
        "campaign_open_rate",
        "campaign_click_rate",
        "campaign_response_rate",
        "open_rate_90d",
        "click_rate_90d",
        "cart_rate",
        "web_purchase_rate",
        "purchase_after_cart_rate",
        "escalation_rate",
    ]
    for col in rate_cols:
        if col in features:
            features[col] = features[col].fillna(0)

    features["return_rate"] = safe_div(features["total_returns"], features["total_orders"])
    features["return_value_ratio"] = safe_div(features["refund_amount"], features["total_revenue"])
    features["tenure_days"] = features["Tenure_Months"].fillna(0) * 30
    features["days_since_signup"] = (as_of_date - features["Signup_Date"]).dt.days
    features["clv_historical"] = features["total_revenue"].fillna(0)
    features["city_cluster"] = features["State"].fillna("Unknown")
    features["top_category"] = features["top_category"].fillna("Unknown")

    return features.reset_index()


def load_training_table(data_dir: Path, customer_360: pd.DataFrame) -> pd.DataFrame:
    targets = read_csv(data_dir, "Customer_Department_Targets.csv")
    model_data = customer_360.merge(
        targets[["Customer_ID", "Campaign_Response_Rate", "Churn_Flag", "Future_VIP_Flag", "Customer_Lifetime_Value"]],
        on="Customer_ID",
        how="inner",
        suffixes=("", "_target"),
    )
    model_data["responded"] = (model_data["Campaign_Response_Rate"].fillna(0) > 0).astype(int)
    model_data["value_target"] = model_data["Customer_Lifetime_Value"].fillna(model_data["clv_historical"])
    return model_data


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {
        "Customer_ID",
        "Signup_Date",
        "responded",
        "value_target",
        "Customer_Lifetime_Value",
        "Campaign_Response_Rate",
        "campaign_response_rate",
        "Churn_Flag",
        "Future_VIP_Flag",
    }
    numeric = [
        c
        for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical = [
        c
        for c in df.columns
        if c not in excluded and not pd.api.types.is_numeric_dtype(df[c]) and c != "Signup_Date"
    ]
    return numeric, categorical


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ]
    )


def train_models(model_data: pd.DataFrame) -> tuple[Pipeline, Pipeline, dict]:
    numeric, categorical = feature_columns(model_data)
    x = model_data[numeric + categorical]
    y_response = model_data["responded"]
    y_value = model_data["value_target"].clip(lower=0)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_response,
        test_size=0.20,
        stratify=y_response,
        random_state=RANDOM_STATE,
    )
    response_model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric, categorical)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=120,
                    learning_rate=0.08,
                    l2_regularization=0.1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    baseline_response = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric, categorical)),
            ("model", LogisticRegression(max_iter=500)),
        ]
    )
    response_model.fit(x_train, y_train)
    baseline_response.fit(x_train, y_train)

    response_proba = response_model.predict_proba(x_test)[:, 1]
    baseline_proba = baseline_response.predict_proba(x_test)[:, 1]
    response_pred = (response_proba >= 0.5).astype(int)

    responder_data = model_data[model_data["responded"] == 1].copy()
    x_value = responder_data[numeric + categorical]
    y_value_responder = responder_data["value_target"].clip(lower=0)
    x_value_train, x_value_test, y_value_train, y_value_test = train_test_split(
        x_value,
        y_value_responder,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    value_model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric, categorical)),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE, n_estimators=160, learning_rate=0.06)),
        ]
    )
    baseline_value = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric, categorical)),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    value_model.fit(x_value_train, y_value_train)
    baseline_value.fit(x_value_train, y_value_train)

    value_pred = np.clip(value_model.predict(x_value_test), 0, None)
    baseline_value_pred = np.clip(baseline_value.predict(x_value_test), 0, None)
    value_rmse = float(mean_squared_error(y_value_test, value_pred) ** 0.5)
    baseline_value_rmse = float(mean_squared_error(y_value_test, baseline_value_pred) ** 0.5)
    selected_value_model_name = "gradient_boosting"
    selected_value_model = value_model
    if baseline_value_rmse < value_rmse:
        selected_value_model_name = "ridge_baseline"
        selected_value_model = baseline_value

    metrics = {
        "rows": int(len(model_data)),
        "response_positive_rate": float(y_response.mean()),
        "response_model": {
            "auc_roc": float(roc_auc_score(y_test, response_proba)),
            "auc_pr": float(average_precision_score(y_test, response_proba)),
            "precision_at_0_5": float(precision_score(y_test, response_pred, zero_division=0)),
            "baseline_auc_roc": float(roc_auc_score(y_test, baseline_proba)),
            "baseline_auc_pr": float(average_precision_score(y_test, baseline_proba)),
        },
        "value_model": {
            "selected_model": selected_value_model_name,
            "selected_rmse": baseline_value_rmse if selected_value_model_name == "ridge_baseline" else value_rmse,
            "selected_mae": float(
                mean_absolute_error(
                    y_value_test,
                    baseline_value_pred if selected_value_model_name == "ridge_baseline" else value_pred,
                )
            ),
            "gradient_boosting_rmse": value_rmse,
            "gradient_boosting_mae": float(mean_absolute_error(y_value_test, value_pred)),
            "gradient_boosting_r2": float(r2_score(y_value_test, value_pred)),
            "baseline_rmse": baseline_value_rmse,
            "baseline_mae": float(mean_absolute_error(y_value_test, baseline_value_pred)),
            "training_rows": int(len(responder_data)),
        },
        "feature_counts": {
            "numeric": len(numeric),
            "categorical": len(categorical),
        },
    }
    return response_model, selected_value_model, metrics


def score_customers(
    customer_360: pd.DataFrame,
    response_model: Pipeline,
    value_model: Pipeline,
    config: CampaignConfig,
) -> tuple[pd.DataFrame, dict]:
    numeric, categorical = feature_columns(
        customer_360.assign(responded=0, value_target=0, Customer_Lifetime_Value=0, Churn_Flag=0, Future_VIP_Flag=0)
    )
    x_score = customer_360[numeric + categorical]
    scores = customer_360[["Customer_ID", "Age", "City", "State", "Loyalty_Tier", "Preferred_Channel", "top_category"]].copy()
    scores["response_probability"] = response_model.predict_proba(x_score)[:, 1]
    scores["predicted_value"] = np.clip(value_model.predict(x_score), 0, None)
    scores["expected_value"] = scores["response_probability"] * scores["predicted_value"]
    scores["campaign_cost"] = config.cost_per_message
    scores["expected_roi"] = safe_div(scores["expected_value"] - scores["campaign_cost"], scores["campaign_cost"])
    scores = scores.sort_values("expected_value", ascending=False).reset_index(drop=True)
    scores["rank"] = np.arange(1, len(scores) + 1)
    max_customers = int(config.campaign_budget // config.cost_per_message)
    scores["targeted"] = scores["rank"] <= max_customers

    selected = scores[scores["targeted"]]
    total_expected_revenue = float(selected["expected_value"].sum())
    total_campaign_cost = float(selected["campaign_cost"].sum())
    projected_roi_multiple = (
        (total_expected_revenue - total_campaign_cost) / total_campaign_cost
        if total_campaign_cost
        else 0.0
    )
    summary = {
        "campaign_budget": config.campaign_budget,
        "cost_per_message": config.cost_per_message,
        "max_customers_by_budget": max_customers,
        "customers_targeted": int(len(selected)),
        "expected_campaign_revenue": total_expected_revenue,
        "campaign_cost": total_campaign_cost,
        "projected_roi_multiple": float(projected_roi_multiple),
        "avg_expected_value": float(selected["expected_value"].mean()),
        "avg_response_probability": float(selected["response_probability"].mean()),
        "expected_conversion_count": float(selected["response_probability"].sum()),
    }
    return scores, summary


def build_sales_forecast(data_dir: Path, expected_campaign_revenue: float, output_months: int = 6) -> pd.DataFrame:
    monthly = read_csv(data_dir, "Sales_Monthly_Targets.csv")
    sales = monthly.groupby("Year_Month", as_index=False).agg(
        monthly_sales=("Monthly_Sales", "sum"),
        monthly_orders=("Monthly_Orders", "sum"),
        monthly_units=("Monthly_Units", "sum"),
    )
    sales["month"] = pd.to_datetime(sales["Year_Month"] + "-01")
    sales = sales.sort_values("month")
    sales["baseline_forecast"] = sales["monthly_sales"].rolling(3, min_periods=1).mean().shift(1)
    recent_avg_growth = sales["monthly_sales"].pct_change().tail(6).replace([np.inf, -np.inf], np.nan).mean()
    if pd.isna(recent_avg_growth):
        recent_avg_growth = 0.0

    last_month = sales["month"].max()
    last_forecast = sales["baseline_forecast"].dropna().iloc[-1]
    future_rows = []
    for i in range(1, output_months + 1):
        baseline = last_forecast * ((1 + recent_avg_growth) ** i)
        campaign_revenue = expected_campaign_revenue if i == 1 else 0.0
        future_rows.append(
            {
                "Year_Month": (last_month + pd.DateOffset(months=i)).strftime("%Y-%m"),
                "baseline_forecast": baseline,
                "expected_campaign_revenue": campaign_revenue,
                "ai_adjusted_forecast": baseline + campaign_revenue,
            }
        )
    return pd.DataFrame(future_rows)


def run_pipeline(data_dir: Path, output_dir: Path, config: CampaignConfig) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)

    customer_360 = build_customer_360(data_dir)
    customer_360.to_csv(output_dir / "customer_360.csv", index=False)

    model_data = load_training_table(data_dir, customer_360)
    response_model, value_model, metrics = train_models(model_data)
    joblib.dump(response_model, output_dir / "models" / "response_model.joblib")
    joblib.dump(value_model, output_dir / "models" / "value_model.joblib")

    scores, campaign_summary = score_customers(customer_360, response_model, value_model, config)
    scores.to_csv(output_dir / "targeting_recommendations.csv", index=False)

    forecast = build_sales_forecast(
        data_dir,
        campaign_summary["expected_campaign_revenue"],
        output_months=config.forecast_months,
    )
    forecast.to_csv(output_dir / "sales_forecast_adjusted.csv", index=False)

    with (output_dir / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (output_dir / "campaign_summary.json").open("w", encoding="utf-8") as f:
        json.dump(campaign_summary, f, indent=2)

    return {
        "metrics": metrics,
        "campaign_summary": campaign_summary,
        "output_dir": str(output_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ShopSphere AI marketing MVP pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("Dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--campaign-budget", type=float, default=84_000.0)
    parser.add_argument("--cost-per-message", type=float, default=2.0)
    parser.add_argument("--forecast-months", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CampaignConfig(
        campaign_budget=args.campaign_budget,
        cost_per_message=args.cost_per_message,
        forecast_months=args.forecast_months,
    )
    result = run_pipeline(args.data_dir, args.output_dir, config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
