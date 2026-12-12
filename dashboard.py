from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MIN_SELLER_ORDERS_FOR_RISK = 20

DATA_SPECS: dict[str, tuple[str, list[str]]] = {
    "orders": (
        "olist_orders_dataset",
        [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    ),
    "order_items": ("olist_order_items_dataset", ["shipping_limit_date"]),
    "payments": ("olist_order_payments_dataset", []),
    "reviews": ("olist_order_reviews_dataset", ["review_creation_date", "review_answer_timestamp"]),
    "customers": ("olist_customers_dataset", []),
    "products": ("olist_products_dataset", []),
    "sellers": ("olist_sellers_dataset", []),
    "category_translation": ("product_category_name_translation", []),
}

DISPLAY_COLUMNS = {
    "risk_area": "Risk Alanı",
    "signal": "Sinyal",
    "severity": "Öncelik Skoru",
    "action": "Önerilen Aksiyon",
    "customer_unique_id": "Müşteri ID",
    "segment": "Segment",
    "recency_days": "Son Sipariş (Gün)",
    "order_count": "Sipariş Adedi",
    "monetary": "Toplam Harcama (R$)",
    "avg_review": "Ortalama Puan",
    "churn_risk": "Kayıp Riski",
    "state": "İl",
    "city": "Şehir",
    "seller_id": "Satıcı ID",
    "seller_city": "Şehir",
    "seller_state": "İl",
    "seller_orders": "Sipariş Sayısı",
    "seller_items": "Kalem Sayısı",
    "seller_revenue": "Ciro (R$)",
    "seller_freight": "Kargo Tutarı (R$)",
    "seller_late_rate": "Gecikme Oranı",
    "seller_delivery_days": "Ort. Teslim Süresi (Gün)",
    "seller_review": "Satıcı Puanı",
    "seller_freight_ratio": "Kargo / Ciro",
    "opportunity_score": "Fırsat Skoru",
    "product_category_name_english": "Kategori",
    "category_orders": "Sipariş Sayısı",
    "category_items": "Kalem Sayısı",
    "category_revenue": "Ciro (R$)",
    "category_freight": "Kargo Tutarı (R$)",
    "category_sellers": "Satıcı Sayısı",
    "category_products": "Ürün Sayısı",
    "metric": "Metrik",
    "baseline": "Mevcut Ortalama",
    "variant": "Hedef Ortalama",
    "delta": "Fark",
    "required_sample": "Grup Başına Gerekli Örneklem",
    "power_estimate": "Tahmini İstatistiksel Güç",
}

SEGMENT_ORDER = ["Champions", "Loyal", "New", "At Risk", "Hibernating"]

SECTION_LABELS = {
    "Kısa Özet": "Yönetim için genel görünüm",
    "Müşteri Kaybı": "Kimler geri dönmeyebilir?",
    "Operasyon": "Teslimat ve satıcı performansı",
    "Senaryo": "Minimum sepet tutarı değişirse ne olur?",
    "Deneme Planı": "A/B testi örneklem ve güç planlaması",
    "Erken Uyarılar": "Hızlı müdahale gereken sinyaller",
    "İyileştirme Fırsatları": "Öncelikli gelişim alanları",
}

SECTION_HELP = {
    "Kısa Özet": "Aylık ciro trendi, güçlü kategoriler ve öncelikli riskleri tek ekranda görün.",
    "Müşteri Kaybı": "Tekil müşteri bazında kohort tutundurma, RFM segmentleri ve kayıp riskini inceleyin.",
    "Operasyon": "Teslimat süresi dağılımlarını, gecikmenin puana etkisini ve satıcı SLA darboğazlarını görün.",
    "Senaryo": "Minimum sepet tutarı (MOV) ve sepet tamamlama (upsell) değişikliklerinin net finansal etkisini ölçün.",
    "Deneme Planı": "İki gruplu A/B testi için grup başına gerekli örneklem ve istatistiksel gücü hesaplayın.",
    "Erken Uyarılar": "Belirlenen öncelik eşiğini aşan kritik operasyon ve kategori sinyallerini ayıklayın.",
    "İyileştirme Fırsatları": "Yüksek potansiyelli satıcı, kategori ve geri kazanılabilir müşteri gruplarını listeleyin.",
}

CHART_COLORS = ["#2563eb", "#0ea5e9", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6"]


def translate_columns(frame: pd.DataFrame, extra_map: dict[str, str] | None = None) -> pd.DataFrame:
    if frame.empty:
        return frame
    mapping = dict(DISPLAY_COLUMNS)
    if extra_map:
        mapping.update(extra_map)
    return frame.rename(columns={col: mapping.get(col, col) for col in frame.columns})


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(59, 130, 246, 0.12), transparent 28%),
                    radial-gradient(circle at 85% 12%, rgba(20, 184, 166, 0.10), transparent 24%),
                    linear-gradient(180deg, #f5f7fb 0%, #e9eef7 100%);
                font-family: "Manrope", "Segoe UI", sans-serif;
            }
            .block-container {
                padding-top: 1.1rem;
                padding-bottom: 2rem;
                max-width: 1480px;
            }
            .hero {
                background: linear-gradient(135deg, #0f172a, #1e293b);
                border: 1px solid rgba(148, 163, 184, 0.22);
                border-radius: 22px;
                padding: 22px 26px;
                margin-bottom: 0.9rem;
                box-shadow: 0 20px 50px rgba(15, 23, 42, 0.14);
                color: #f8fafc;
            }
            .hero h1 {
                margin: 0;
                color: #f8fafc;
                letter-spacing: -0.03em;
                font-size: 2rem;
                line-height: 1.15;
            }
            .hero p {
                margin: 0.45rem 0 0 0;
                color: #cbd5e1;
                font-size: 0.96rem;
                max-width: 72ch;
            }
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 12px;
                margin-bottom: 0.4rem;
            }
            .metric-box {
                background: linear-gradient(180deg, #0f172a, #162236);
                border: 1px solid rgba(96, 165, 250, 0.22);
                border-left: 4px solid #2dd4bf;
                border-radius: 16px;
                padding: 15px 18px 13px 18px;
                box-shadow: 0 12px 28px rgba(15, 23, 42, 0.12);
                color: #f8fafc;
            }
            .metric-title {
                font-size: 0.76rem;
                color: #93c5fd;
                letter-spacing: 0.05em;
                text-transform: uppercase;
                font-weight: 700;
            }
            .metric-value {
                font-size: 1.55rem;
                font-weight: 800;
                color: #f8fafc;
                line-height: 1.15;
                margin-top: 6px;
                white-space: nowrap;
            }
            .metric-sub {
                font-size: 0.80rem;
                color: #cbd5e1;
                margin-top: 4px;
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0f172a, #1e293b);
                border-right: 1px solid rgba(148, 163, 184, 0.16);
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] .stCaption,
            [data-testid="stSidebar"] [data-testid="stTickBarMin"],
            [data-testid="stSidebar"] [data-testid="stTickBarMax"] {
                color: #e2e8f0;
            }
            [data-testid="stSidebar"] input {
                color: #0f172a !important;
            }
            [data-testid="stDataFrame"] {
                background-color: #ffffff;
                border-radius: 14px;
                padding: 8px;
                border: 1px solid rgba(148, 163, 184, 0.28);
                box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int | None = None, showlegend: bool | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=CHART_COLORS,
        font=dict(family="Manrope, Segoe UI, sans-serif", color="#0f172a"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255, 255, 255, 0.65)",
        margin=dict(l=12, r=12, t=48, b=12),
        height=height,
        showlegend=showlegend,
    )
    fig.update_xaxes(gridcolor="rgba(15, 23, 42, 0.08)", zerolinecolor="rgba(15, 23, 42, 0.12)", color="#0f172a")
    fig.update_yaxes(gridcolor="rgba(15, 23, 42, 0.08)", zerolinecolor="rgba(15, 23, 42, 0.12)", color="#0f172a")
    return fig


def _read_table(key: str) -> pd.DataFrame:
    stem, date_cols = DATA_SPECS[key]
    parquet_path = DATA_DIR / f"{stem}.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        csv_path = BASE_DIR / f"{stem}.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        df = pd.read_csv(csv_path, parse_dates=date_cols if date_cols else False)
    df.columns = [col.strip().lower() for col in df.columns]
    for col in date_cols:
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_raw_data() -> dict[str, pd.DataFrame]:
    return {key: _read_table(key) for key in DATA_SPECS}


@st.cache_data(show_spinner=False)
def build_model(start_date: date | None = None, end_date: date | None = None) -> dict[str, pd.DataFrame]:
    raw = load_raw_data()
    orders = raw["orders"].copy()
    if orders.empty:
        empty = pd.DataFrame()
        return {
            "order_level": empty,
            "customer_level": empty,
            "seller_level": empty,
            "category_level": empty,
            "monthly_trend": empty,
        }

    if start_date is not None and end_date is not None:
        purchase_dates = orders["order_purchase_timestamp"].dt.date
        orders = orders[(purchase_dates >= start_date) & (purchase_dates <= end_date)].copy()

    if orders.empty:
        empty = pd.DataFrame()
        return {
            "order_level": empty,
            "customer_level": empty,
            "seller_level": empty,
            "category_level": empty,
            "monthly_trend": empty,
        }

    valid_order_ids = set(orders["order_id"])
    order_items = raw["order_items"][raw["order_items"]["order_id"].isin(valid_order_ids)].copy()
    payments = raw["payments"][raw["payments"]["order_id"].isin(valid_order_ids)].copy()
    reviews = raw["reviews"][raw["reviews"]["order_id"].isin(valid_order_ids)].copy()
    customers = raw["customers"]
    products = raw["products"].copy()
    sellers = raw["sellers"]
    translation = raw["category_translation"]

    if not products.empty:
        products = products.merge(translation, on="product_category_name", how="left")
        products["product_category_name_english"] = (
            products["product_category_name_english"]
            .fillna(products["product_category_name"])
            .fillna("Unknown")
        )
    else:
        products = pd.DataFrame(columns=["product_id", "product_category_name", "product_category_name_english"])

    order_items = order_items.merge(
        products[["product_id", "product_category_name_english"]], on="product_id", how="left"
    ).merge(sellers, on="seller_id", how="left")
    order_items["product_category_name_english"] = order_items["product_category_name_english"].fillna("Unknown")

    order_item_agg = (
        order_items.groupby("order_id", as_index=False)
        .agg(
            items_count=("order_item_id", "count"),
            gmv=("price", "sum"),
            freight_total=("freight_value", "sum"),
            unique_products=("product_id", "nunique"),
            unique_sellers=("seller_id", "nunique"),
            top_category=("product_category_name_english", "first"),
            top_seller_state=("seller_state", "first"),
        )
    )
    order_item_agg["top_category"] = order_item_agg["top_category"].fillna("Unknown")
    order_item_agg["top_seller_state"] = order_item_agg["top_seller_state"].fillna("Unknown").astype(str).str.upper()

    payment_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_methods=("payment_type", "nunique"),
        )
    )

    review_agg = (
        reviews.groupby("order_id", as_index=False)
        .agg(
            review_score=("review_score", "mean"),
            review_count=("review_id", "count"),
        )
    )

    order_level = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(order_item_agg, on="order_id", how="left")
        .merge(payment_agg, on="order_id", how="left")
        .merge(review_agg, on="order_id", how="left")
    )

    order_level["order_purchase_month"] = order_level["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    order_level["is_delivered"] = (
        (order_level["order_status"] == "delivered") & order_level["order_delivered_customer_date"].notna()
    )
    order_level["delivery_days"] = np.where(
        order_level["is_delivered"],
        (order_level["order_delivered_customer_date"] - order_level["order_purchase_timestamp"]).dt.total_seconds() / 86400.0,
        np.nan,
    )
    order_level["approval_hours"] = (
        order_level["order_approved_at"] - order_level["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0
    order_level["carrier_hours"] = (
        order_level["order_delivered_carrier_date"] - order_level["order_approved_at"]
    ).dt.total_seconds() / 3600.0
    order_level["slack_days"] = np.where(
        order_level["is_delivered"],
        (order_level["order_estimated_delivery_date"] - order_level["order_delivered_customer_date"]).dt.total_seconds() / 86400.0,
        np.nan,
    )
    order_level["late_days"] = np.where(order_level["is_delivered"], np.maximum(-order_level["slack_days"], 0.0), np.nan)
    order_level["late_flag"] = np.where(order_level["is_delivered"], (order_level["late_days"] > 0).astype(float), np.nan)

    status = order_level["order_status"].fillna("")
    order_level["cancel_flag"] = status.isin(["canceled", "unavailable", "invoiced", "created"])
    order_level["gross_value"] = order_level[["gmv", "freight_total"]].sum(axis=1, min_count=1)
    order_level["freight_ratio"] = np.where(order_level["gmv"] > 0, order_level["freight_total"] / order_level["gmv"], np.nan)
    order_level["payment_value"] = order_level["payment_value"].fillna(order_level["gross_value"])
    order_level["customer_unique_id"] = order_level["customer_unique_id"].fillna(order_level["customer_id"])

    # Referans tarihini teslim edilen son siparişten al (iptal/hayalet son ay kayıtları kaymayı önler)
    delivered_orders = order_level[order_level["is_delivered"]]
    ref_timestamp = (
        delivered_orders["order_purchase_timestamp"].max()
        if not delivered_orders.empty
        else order_level["order_purchase_timestamp"].max()
    )
    analysis_date = ref_timestamp + timedelta(days=1)

    customer_level = (
        order_level.groupby("customer_unique_id", as_index=False)
        .agg(
            first_order=("order_purchase_timestamp", "min"),
            last_order=("order_purchase_timestamp", "max"),
            order_count=("order_id", "nunique"),
            monetary=("payment_value", "sum"),
            avg_review=("review_score", "mean"),
            late_rate=("late_flag", "mean"),
            cancel_rate=("cancel_flag", "mean"),
            avg_delivery_days=("delivery_days", "mean"),
            state=("customer_state", "first"),
            city=("customer_city", "first"),
        )
    )
    customer_level["state"] = customer_level["state"].fillna("Bilinmiyor").astype(str).str.upper()
    customer_level["city"] = customer_level["city"].fillna("Bilinmiyor").astype(str).str.title()
    customer_level["recency_days"] = (analysis_date - customer_level["last_order"]).dt.days.clip(lower=0)
    customer_level["frequency"] = customer_level["order_count"]
    customer_level["monetary"] = customer_level["monetary"].fillna(0.0)

    # Olist'in ~%3.1 tekrar satın alma yapısına uygun RFM segment eşikleri
    customer_level["segment"] = np.select(
        [
            (customer_level["frequency"] >= 2) & (customer_level["recency_days"] <= 90),
            (customer_level["frequency"] >= 2) & (customer_level["recency_days"] <= 180),
            (customer_level["frequency"] == 1) & (customer_level["recency_days"] <= 45),
            (customer_level["frequency"] == 1) & (customer_level["recency_days"] > 180),
        ],
        ["Champions", "Loyal", "New", "Hibernating"],
        default="At Risk",
    )

    review_median = customer_level["avg_review"].median()
    review_fill = review_median if pd.notna(review_median) else 4.0
    customer_level["churn_risk"] = (
        0.45 * customer_level["recency_days"].rank(pct=True)
        + 0.25 * (1.0 - customer_level["frequency"].rank(pct=True))
        + 0.15 * (1.0 - customer_level["avg_review"].fillna(review_fill).rank(pct=True))
        + 0.15 * customer_level["late_rate"].fillna(0.0).rank(pct=True)
    ).clip(0.0, 1.0)

    # Satıcı metrikleri: gelir/kalem kalem bazlı, SLA ve puan tekil (satıcı, sipariş) bazlı hesaplanır
    seller_items_agg = (
        order_items.groupby(["seller_id", "seller_city", "seller_state"], as_index=False)
        .agg(
            seller_orders=("order_id", "nunique"),
            seller_items=("order_item_id", "count"),
            seller_revenue=("price", "sum"),
            seller_freight=("freight_value", "sum"),
        )
    )
    seller_order_pairs = order_items[["seller_id", "order_id"]].drop_duplicates().merge(
        order_level[["order_id", "late_flag", "delivery_days", "review_score"]],
        on="order_id",
        how="left",
    )
    seller_sla_agg = (
        seller_order_pairs.groupby("seller_id", as_index=False)
        .agg(
            seller_late_rate=("late_flag", "mean"),
            seller_delivery_days=("delivery_days", "mean"),
            seller_review=("review_score", "mean"),
        )
    )
    seller_level = seller_items_agg.merge(seller_sla_agg, on="seller_id", how="left")
    seller_level["seller_city"] = seller_level["seller_city"].fillna("Bilinmiyor").astype(str).str.title()
    seller_level["seller_state"] = seller_level["seller_state"].fillna("Bilinmiyor").astype(str).str.upper()
    seller_level["seller_freight_ratio"] = np.where(
        seller_level["seller_revenue"] > 0,
        seller_level["seller_freight"] / seller_level["seller_revenue"],
        np.nan,
    )

    category_level = (
        order_items.groupby("product_category_name_english", as_index=False)
        .agg(
            category_orders=("order_id", "nunique"),
            category_items=("order_item_id", "count"),
            category_revenue=("price", "sum"),
            category_freight=("freight_value", "sum"),
            category_sellers=("seller_id", "nunique"),
            category_products=("product_id", "nunique"),
        )
        .sort_values("category_revenue", ascending=False)
    )

    monthly_trend = (
        order_level.groupby("order_purchase_month", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            revenue=("payment_value", "sum"),
            late_rate=("late_flag", "mean"),
            avg_review=("review_score", "mean"),
        )
        .sort_values("order_purchase_month")
    )

    return {
        "order_level": order_level,
        "customer_level": customer_level,
        "seller_level": seller_level,
        "category_level": category_level,
        "monthly_trend": monthly_trend,
    }


def calculate_kpis(model: dict[str, pd.DataFrame]) -> dict[str, float]:
    orders = model["order_level"]
    customers = model["customer_level"]
    revenue = float(orders["payment_value"].sum()) if not orders.empty else 0.0
    order_count = int(orders["order_id"].nunique()) if not orders.empty else 0
    customer_count = int(orders["customer_unique_id"].nunique()) if not orders.empty else 0
    late_rate = float(orders["late_flag"].mean()) if orders["late_flag"].notna().any() else 0.0
    cancel_rate = float(orders["cancel_flag"].mean()) if not orders.empty else 0.0
    review_score = float(orders["review_score"].mean()) if orders["review_score"].notna().any() else 0.0
    aov = revenue / max(order_count, 1)
    repeat_rate = float((customers["order_count"] > 1).mean()) if not customers.empty else 0.0
    return {
        "revenue": revenue,
        "order_count": order_count,
        "customer_count": customer_count,
        "late_rate": late_rate,
        "cancel_rate": cancel_rate,
        "review_score": review_score,
        "aov": aov,
        "repeat_rate": repeat_rate,
    }


def build_monthly_trend_chart(monthly_trend: pd.DataFrame) -> go.Figure:
    # Eksik başlangıç/bitiş kuyruk aylarını (<50 sipariş) grafikte görsel bozulmayı önlemek için ayır
    plot_df = monthly_trend[monthly_trend["orders"] >= 50].copy()
    if plot_df.empty:
        plot_df = monthly_trend.copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=plot_df["order_purchase_month"],
            y=plot_df["revenue"],
            name="Aylık Ciro (R$)",
            marker_color="rgba(37, 99, 235, 0.78)",
            hovertemplate="%{x|%Y-%m}<br>Ciro: R$ %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["order_purchase_month"],
            y=plot_df["orders"],
            name="Sipariş Adedi",
            mode="lines+markers",
            line=dict(color="#10b981", width=2.8),
            marker=dict(size=6),
            hovertemplate="%{x|%Y-%m}<br>Sipariş: %{y:,}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Aylık Ciro ve Sipariş Trendi",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Ciro (R$)", secondary_y=False)
    fig.update_yaxes(title_text="Sipariş Adedi", secondary_y=True, showgrid=False)
    return style_figure(fig, height=360)


def build_retention_matrix(order_level: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if order_level.empty:
        return pd.DataFrame(), pd.Series(dtype=int)

    cohort = order_level.dropna(subset=["customer_unique_id", "order_purchase_timestamp"]).copy()
    if cohort.empty:
        return pd.DataFrame(), pd.Series(dtype=int)

    cohort["cohort_month"] = (
        cohort.groupby("customer_unique_id")["order_purchase_timestamp"]
        .transform("min")
        .dt.to_period("M")
    )
    cohort["order_month"] = cohort["order_purchase_timestamp"].dt.to_period("M")
    cohort["period_number"] = (
        (cohort["order_month"].dt.year - cohort["cohort_month"].dt.year) * 12
        + (cohort["order_month"].dt.month - cohort["cohort_month"].dt.month)
    )

    cohort_size = cohort.groupby("cohort_month")["customer_unique_id"].nunique()
    valid_cohorts = cohort_size[cohort_size >= 50].index
    if len(valid_cohorts) == 0:
        valid_cohorts = cohort_size.index

    max_month = valid_cohorts.max()
    cohort = cohort[cohort["cohort_month"].isin(valid_cohorts)]
    cohort_size = cohort_size.loc[valid_cohorts]

    counts = (
        cohort.groupby(["cohort_month", "period_number"])["customer_unique_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    # 0. ay her zaman %100 olduğu için tekrar satın alma farklarını görmek adına 1..12. ayları göster
    followup_cols = [col for col in range(1, 13) if col in counts.columns]
    if not followup_cols:
        return pd.DataFrame(), cohort_size

    matrix = counts[followup_cols].divide(cohort_size, axis=0).sort_index()
    # Veri penceresi dışına taşan gelecek dönemleri NaN yap (yanıltıcı %0 görünmesin)
    for cm in matrix.index:
        max_valid_period = (max_month.year - cm.year) * 12 + (max_month.month - cm.month)
        for p in matrix.columns:
            if p > max_valid_period:
                matrix.loc[cm, p] = np.nan

    matrix.index = [f"{cm} (n={cohort_size.loc[cm]:,})" for cm in matrix.index]
    return matrix, cohort_size


def cohort_retention_heatmap(retention_matrix: pd.DataFrame) -> go.Figure:
    if retention_matrix.empty:
        return go.Figure()
    zmax = float(np.nanpercentile(retention_matrix.values, 95)) if np.isfinite(retention_matrix.values).any() else 0.01
    fig = px.imshow(
        retention_matrix,
        labels={"x": "İlk Siparişten Sonraki Ay", "y": "", "color": "Tutundurma"},
        aspect="auto",
        color_continuous_scale="Blues",
        zmin=0.0,
        zmax=max(zmax, 0.005),
        text_auto=".2%",
        title="Aylık Kohort Tutundurma Matrisi (1–12. Aylar)",
    )
    fig.update_coloraxes(colorbar_tickformat=".1%")
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(automargin=True)
    return style_figure(fig, height=500, showlegend=False)


def build_risk_index(model: dict[str, pd.DataFrame], kpis: dict[str, float]) -> pd.DataFrame:
    seller_level = model["seller_level"].copy()
    category_level = model["category_level"].copy()
    customer_level = model["customer_level"]

    seller_revenue = seller_level["seller_revenue"] if not seller_level.empty else pd.Series(dtype=float)
    top_seller_share = float(seller_revenue.max() / max(seller_revenue.sum(), 1.0)) if not seller_revenue.empty else 0.0
    churn_mean = float(customer_level["churn_risk"].mean()) if not customer_level.empty else 0.0

    risk_rows = [
        {
            "risk_area": "Teslimat SLA Riski",
            "signal": kpis["late_rate"],
            "severity": min(100, round(kpis["late_rate"] * 250)),
            "action": "Geciken satıcı ve kargo süreçlerini önceliklendir",
        },
        {
            "risk_area": "Müşteri Kaybı Riski",
            "signal": churn_mean,
            "severity": min(100, round(churn_mean * 100)),
            "action": "At Risk segmenti için yeniden kazanım kampanyası kurgula",
        },
        {
            "risk_area": "Memnuniyet Baskısı",
            "signal": max(0.0, 5.0 - kpis["review_score"]) / 5.0,
            "severity": min(100, round(max(0.0, 5.0 - kpis["review_score"]) * 25)),
            "action": "Geciken siparişlerde proaktif müşteri bilgilendirmesi ekle",
        },
        {
            "risk_area": "Satıcı Yoğunlaşma Riski",
            "signal": top_seller_share,
            "severity": min(100, round(top_seller_share * 100)),
            "action": "Tek satıcı bağımlılığını izle",
        },
    ]

    # Küçük örneklem yanlılığını önlemek için en az 20 siparişli satıcıları değerlendir
    meaningful_sellers = seller_level[
        (seller_level["seller_orders"] >= MIN_SELLER_ORDERS_FOR_RISK) & seller_level["seller_late_rate"].notna()
    ]
    if meaningful_sellers.empty:
        meaningful_sellers = seller_level[seller_level["seller_late_rate"].notna()]

    for _, row in meaningful_sellers.sort_values("seller_late_rate", ascending=False).head(5).iterrows():
        short_id = str(row["seller_id"])[:8]
        risk_rows.append(
            {
                "risk_area": f"Satıcı {short_id} ({row['seller_state']} / {row['seller_city']}, {int(row['seller_orders'])} sip.)",
                "signal": float(row["seller_late_rate"]),
                "severity": min(100, round(float(row["seller_late_rate"]) * 100)),
                "action": "Satıcı kargo teslim (SLA) denetimi başlat",
            }
        )

    if not category_level.empty:
        total_category_revenue = max(float(category_level["category_revenue"].sum()), 1.0)
        for _, row in category_level.head(5).iterrows():
            share = float(row["category_revenue"] / total_category_revenue)
            risk_rows.append(
                {
                    "risk_area": f"Kategori: {row['product_category_name_english']}",
                    "signal": share,
                    "severity": min(100, round(100 * share)),
                    "action": "Yüksek paylı kategoride stok ve teslimat kapasitesini koru",
                }
            )

    return pd.DataFrame(risk_rows).sort_values("severity", ascending=False)


def top_risk_customers(customer_level: pd.DataFrame, limit: int = 12) -> pd.DataFrame:
    if customer_level.empty:
        return customer_level
    frame = customer_level.copy()
    review_med = frame["avg_review"].median()
    review_fill = review_med if pd.notna(review_med) else 4.0
    # Yüksek harcama yapan ve kayıp riski yüksek müşterilere öncelik ver
    frame["priority_score"] = (
        0.45 * frame["churn_risk"]
        + 0.20 * frame["late_rate"].fillna(0.0)
        + 0.20 * (1.0 - frame["avg_review"].fillna(review_fill).rank(pct=True))
        + 0.15 * frame["monetary"].rank(pct=True)
    )
    return frame.sort_values("priority_score", ascending=False).head(limit)


def ab_test_model(
    model: dict[str, pd.DataFrame],
    metric_name: str,
    lift_pct: float,
    sample_size_per_group: int,
) -> pd.DataFrame:
    orders = model["order_level"]
    if orders.empty or abs(lift_pct) < 1e-9:
        return pd.DataFrame()

    series_map = {
        "Revenue": orders["payment_value"].dropna(),
        "Review score": orders["review_score"].dropna(),
        "Delivery days": orders["delivery_days"].dropna(),
        "Late flag": orders["late_flag"].dropna(),
    }
    series = series_map.get(metric_name, orders["payment_value"].dropna())
    if len(series) < 2:
        return pd.DataFrame()

    baseline_mean = float(series.mean())
    baseline_std = float(series.std(ddof=1))
    target_mean = baseline_mean * (1.0 + lift_pct)
    effect = abs(target_mean - baseline_mean)
    sigma = baseline_std if baseline_std > 0 else max(abs(baseline_mean) * 0.1, 1.0)
    if effect <= 1e-9:
        return pd.DataFrame()

    dist = NormalDist()
    z_alpha = dist.inv_cdf(1.0 - 0.05 / 2.0)
    z_power = dist.inv_cdf(0.80)

    # İki gruplu (kontrol + test) iki yönlü z-testi: grup başına gerekli örneklem ve erişilen güç
    required_n_per_group = math.ceil(2.0 * ((z_alpha + z_power) ** 2) * (sigma**2) / (effect**2))
    ncp = (effect / sigma) * math.sqrt(sample_size_per_group / 2.0)
    achieved_power = (1.0 - dist.cdf(z_alpha - ncp)) + dist.cdf(-z_alpha - ncp)

    return pd.DataFrame(
        [
            {
                "metric": metric_name,
                "baseline": baseline_mean,
                "variant": target_mean,
                "delta": target_mean - baseline_mean,
                "required_sample": required_n_per_group,
                "power_estimate": min(max(achieved_power, 0.0), 1.0),
            }
        ]
    )


def seller_opportunity_table(model: dict[str, pd.DataFrame], min_orders: int = MIN_SELLER_ORDERS_FOR_RISK) -> pd.DataFrame:
    seller_level = model["seller_level"].copy()
    if seller_level.empty:
        return seller_level
    eligible = seller_level[seller_level["seller_orders"] >= min_orders].copy()
    if eligible.empty:
        eligible = seller_level.copy()

    rev_med = eligible["seller_review"].median()
    fr_med = eligible["seller_freight_ratio"].median()
    eligible["opportunity_score"] = (
        0.30 * eligible["seller_review"].fillna(rev_med if pd.notna(rev_med) else 4.0).rank(pct=True)
        + 0.25 * (1.0 - eligible["seller_late_rate"].fillna(0.0).rank(pct=True))
        + 0.25 * eligible["seller_revenue"].rank(pct=True)
        + 0.20 * (1.0 - eligible["seller_freight_ratio"].fillna(fr_med if pd.notna(fr_med) else 0.2).rank(pct=True))
    )
    return eligible.sort_values("opportunity_score", ascending=False)


def category_opportunity_table(model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    category_level = model["category_level"].copy()
    if category_level.empty:
        return category_level
    category_level["opportunity_score"] = (
        category_level["category_revenue"].rank(pct=True)
        + category_level["category_orders"].rank(pct=True)
    ) / 2.0
    return category_level.sort_values("opportunity_score", ascending=False)


def summary_narrative(kpis: dict[str, float], risk_table: pd.DataFrame, model: dict[str, pd.DataFrame]) -> list[str]:
    lines = []
    orders = model["order_level"]
    delivered_reviewed = orders[orders["is_delivered"] & orders["review_score"].notna()]
    on_time_score = delivered_reviewed.loc[delivered_reviewed["late_flag"] == 0, "review_score"].mean()
    late_score = delivered_reviewed.loc[delivered_reviewed["late_flag"] == 1, "review_score"].mean()

    if pd.notna(on_time_score) and pd.notna(late_score):
        lines.append(
            f"Teslim edilen siparişlerde gecikme oranı **%{kpis['late_rate'] * 100:.2f}**; "
            f"zamanında teslimatlar **{on_time_score:.2f}**, geciken teslimatlar ise **{late_score:.2f}** ortalama puan alıyor."
        )
    else:
        lines.append(f"Teslim edilen siparişlerde gecikme oranı **%{kpis['late_rate'] * 100:.2f}** seviyesinde.")

    lines.append(
        f"Tekrar satın alma oranı **%{kpis['repeat_rate'] * 100:.2f}**; "
        f"toplam **{kpis['customer_count']:,}** tekil müşterinin büyük bölümü tek siparişli."
    )

    if not model["customer_level"].empty:
        at_risk_share = float((model["customer_level"]["segment"] == "At Risk").mean())
        lines.append(f"`At Risk` segmentindeki müşteri payı **%{at_risk_share * 100:.1f}**; hedefli geri kazanım potansiyeli sunuyor.")

    if not risk_table.empty:
        top_risk = risk_table.iloc[0]
        lines.append(f"Öncelikli sinyal: **{top_risk['risk_area']}** → {top_risk['action']}.")

    return lines


def render_kpi_grid(cards: list[tuple[str, str, str]]) -> None:
    items_html = "".join(
        f'<div class="metric-box">'
        f'<div class="metric-title">{title}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f"</div>"
        for title, value, sub in cards
    )
    st.markdown(f'<div class="kpi-grid">{items_html}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Olist E-Ticaret Karar Destek Paneli", layout="wide")
    inject_styles()

    raw = load_raw_data()
    if raw["orders"].empty:
        st.error("Veri dosyaları yüklenemedi. `data/*.parquet` veya ham `*.csv` dosyalarının mevcut olduğunu doğrulayın.")
        return

    min_date = raw["orders"]["order_purchase_timestamp"].min().date()
    max_date = raw["orders"]["order_purchase_timestamp"].max().date()

    st.markdown(
        """
        <div class="hero">
            <h1>Olist E-Ticaret Karar Destek Paneli</h1>
            <p>99 binden fazla e-ticaret siparişini satış trendi, RFM & kohort tutundurma, teslimat SLA performansı, finansal senaryo ve A/B test planlaması boyutlarıyla analiz eder.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Analiz Filtreleri")
        section = st.radio("Bölüm Seçimi", list(SECTION_LABELS.keys()))
        st.caption(SECTION_HELP[section])
        st.divider()

        date_selection = st.date_input(
            "Tarih Aralığı",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            start_date, end_date = date_selection
        else:
            start_date, end_date = min_date, max_date

        min_seller_orders = st.slider(
            "Satıcı minimum sipariş eşiği",
            min_value=1,
            max_value=100,
            value=MIN_SELLER_ORDERS_FOR_RISK,
            step=5,
        )
        st.caption("Küçük örneklem yanlılığını önlemek için satıcı tablolarında ve grafikte uygulanır.")

        min_revenue = st.slider("Satıcı minimum ciro (R$)", 0, 50000, 0, step=1000)
        risk_cutoff = st.slider("Kritik uyarı eşiği", 0.0, 1.0, 0.50, step=0.05)

    with st.spinner("Veri modeli hazırlanıyor..."):
        model = build_model(start_date, end_date)
        kpis = calculate_kpis(model)

    if model["order_level"].empty:
        st.warning("Seçilen tarih aralığında sipariş bulunamadı. Lütfen daha geniş bir tarih aralığı seçin.")
        return

    filtered_sellers = model["seller_level"]
    if not filtered_sellers.empty:
        filtered_sellers = filtered_sellers[
            (filtered_sellers["seller_orders"] >= min_seller_orders)
            & (filtered_sellers["seller_revenue"] >= min_revenue)
        ]

    render_kpi_grid(
        [
            ("Toplam Ciro", f"R$ {kpis['revenue']:,.0f}", f"{kpis['customer_count']:,} tekil müşteri"),
            ("Sipariş", f"{kpis['order_count']:,}", f"İptal/eksik: %{kpis['cancel_rate'] * 100:.1f}"),
            ("Ortalama Sepet", f"R$ {kpis['aov']:,.2f}", "Sipariş başı ödeme"),
            ("Gecikme Oranı", f"%{kpis['late_rate'] * 100:.2f}", "Teslim edilen siparişlerde"),
            ("Ortalama Puan", f"{kpis['review_score']:.2f} / 5", "Yorumlanan siparişler"),
            ("Tekrar Satın Alma", f"%{kpis['repeat_rate'] * 100:.2f}", "2+ sipariş verenler"),
        ]
    )

    st.markdown(
        f"<h2 style='margin:0.9rem 0 0.35rem 0;color:#0f172a;font-size:1.45rem;letter-spacing:-0.02em;'>{SECTION_LABELS[section]}</h2>",
        unsafe_allow_html=True,
    )

    if section == "Kısa Özet":
        risk_table = build_risk_index(model, kpis)
        for line in summary_narrative(kpis, risk_table, model):
            st.markdown(f"- {line}")

        st.plotly_chart(build_monthly_trend_chart(model["monthly_trend"]), use_container_width=True, theme=None)
        st.caption("Not: 50'den az sipariş içeren eksik başlangıç/bitiş ayları trend grafiğinde hariç tutulmuştur.")

        left, right = st.columns([1.1, 1])
        with left:
            if not model["category_level"].empty:
                top_categories = model["category_level"].head(10).rename(
                    columns={
                        "category_revenue": "Ciro (R$)",
                        "product_category_name_english": "Kategori",
                        "category_orders": "Sipariş Sayısı",
                    }
                )
                fig = px.bar(
                    top_categories,
                    x="Ciro (R$)",
                    y="Kategori",
                    orientation="h",
                    color="Sipariş Sayısı",
                    color_continuous_scale="Tealgrn",
                    title="Ciroya Göre En Güçlü 10 Kategori",
                )
                fig.update_yaxes(categoryorder="total ascending", title_text="", automargin=True)
                st.plotly_chart(style_figure(fig, height=410), use_container_width=True, theme=None)
        with right:
            st.markdown("**Öncelikli Risk ve Dikkat Alanları**")
            risk_view = translate_columns(risk_table.head(8))
            st.dataframe(
                risk_view,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Sinyal": st.column_config.NumberColumn(format="%.2f"),
                    "Öncelik Skoru": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                },
            )

    elif section == "Müşteri Kaybı":
        retention_matrix, _ = build_retention_matrix(model["order_level"])
        if not retention_matrix.empty:
            st.plotly_chart(cohort_retention_heatmap(retention_matrix), use_container_width=True, theme=None)
        else:
            st.info("Seçilen tarih aralığı kohort tutundurma matrisi için yeterli aylık dağılım içermiyor.")

        left, right = st.columns([0.95, 1.05])
        with left:
            seg_counts = (
                model["customer_level"]["segment"]
                .value_counts()
                .reindex(SEGMENT_ORDER, fill_value=0)
                .reset_index()
            )
            seg_counts.columns = ["Segment", "Müşteri Sayısı"]
            seg_fig = px.bar(
                seg_counts,
                x="Segment",
                y="Müşteri Sayısı",
                color="Segment",
                text_auto=True,
                title="RFM Müşteri Segment Dağılımı",
                color_discrete_sequence=CHART_COLORS,
            )
            st.plotly_chart(style_figure(seg_fig, height=360, showlegend=False), use_container_width=True, theme=None)

        with right:
            st.markdown("**Önce İlgilenilmesi Gereken Yüksek Değerli Riskli Müşteriler**")
            risk_customers = top_risk_customers(model["customer_level"], 15)
            cols = ["customer_unique_id", "segment", "recency_days", "order_count", "monetary", "avg_review", "churn_risk", "state"]
            st.dataframe(
                translate_columns(risk_customers[cols]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Toplam Harcama (R$)": st.column_config.NumberColumn(format="R$ %.2f"),
                    "Ortalama Puan": st.column_config.NumberColumn(format="%.2f"),
                    "Kayıp Riski": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                },
            )

    elif section == "Operasyon":
        # Gecikmenin müşteri puanına doğrudan etkisi
        deliv_rev = model["order_level"][model["order_level"]["is_delivered"] & model["order_level"]["review_score"].notna()].copy()
        if not deliv_rev.empty:
            deliv_rev["Teslimat Durumu"] = np.where(deliv_rev["late_flag"] == 1, "Geciken Teslimat", "Zamanında Teslimat")
            impact = deliv_rev.groupby("Teslimat Durumu", as_index=False).agg(
                Sipariş=("order_id", "nunique"),
                Ortalama_Puan=("review_score", "mean"),
                Ort_Teslim_Gün=("delivery_days", "mean"),
            )
            m1, m2 = st.columns(2)
            for col_box, status_label in [(m1, "Zamanında Teslimat"), (m2, "Geciken Teslimat")]:
                row = impact[impact["Teslimat Durumu"] == status_label]
                if not row.empty:
                    r = row.iloc[0]
                    col_box.info(
                        f"**{status_label}:** {int(r['Sipariş']):,} sipariş | "
                        f"Ortalama puan **{r['Ortalama_Puan']:.2f} / 5** | "
                        f"Ortalama süre **{r['Ort_Teslim_Gün']:.1f} gün**"
                    )

        op_left, op_right = st.columns([1.08, 0.92])
        with op_left:
            if not filtered_sellers.empty:
                seller_chart = filtered_sellers.dropna(subset=["seller_delivery_days", "seller_late_rate"]).rename(
                    columns={
                        "seller_delivery_days": "Ort. Teslim Süresi (Gün)",
                        "seller_late_rate": "Gecikme Oranı",
                        "seller_revenue": "Ciro (R$)",
                        "seller_review": "Satıcı Puanı",
                        "seller_orders": "Sipariş Sayısı",
                    }
                )
                seller_fig = px.scatter(
                    seller_chart,
                    x="Ort. Teslim Süresi (Gün)",
                    y="Gecikme Oranı",
                    size="Ciro (R$)",
                    color="Satıcı Puanı",
                    hover_name="seller_id",
                    hover_data=["seller_state", "seller_city", "Sipariş Sayısı"],
                    title=f"Satıcı Teslim Süresi vs. Gecikme (≥{min_seller_orders} Sipariş)",
                    color_continuous_scale="RdYlGn",
                    range_color=[1, 5],
                )
                seller_fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(style_figure(seller_fig, height=450), use_container_width=True, theme=None)
            else:
                st.info("Seçilen satıcı eşiğine uyan kayıt bulunamadı.")

        with op_right:
            st.markdown(f"**En Yüksek Gecikme Oranına Sahip Satıcılar (≥{min_seller_orders} Sipariş)**")
            top_late = filtered_sellers.dropna(subset=["seller_late_rate"]).sort_values(
                ["seller_late_rate", "seller_orders"], ascending=[False, False]
            ).head(10)
            seller_cols = ["seller_id", "seller_state", "seller_city", "seller_orders", "seller_late_rate", "seller_delivery_days", "seller_review", "seller_revenue"]
            st.dataframe(
                translate_columns(top_late[seller_cols]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Gecikme Oranı": st.column_config.NumberColumn(format="percent"),
                    "Ort. Teslim Süresi (Gün)": st.column_config.NumberColumn(format="%.1f"),
                    "Satıcı Puanı": st.column_config.NumberColumn(format="%.2f"),
                    "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                },
            )

            st.markdown("**Teslimat ve Operasyon SLA Dağılımı**")
            sla_cols = {
                "delivery_days": "Teslimat Süresi (Gün)",
                "approval_hours": "Ödeme Onay Süresi (Saat)",
                "carrier_hours": "Kargoya Teslim Süresi (Saat)",
                "freight_ratio": "Kargo / Ürün Tutarı Oranı",
            }
            sla_df = model["order_level"][list(sla_cols.keys())].rename(columns=sla_cols)
            sla_stats = sla_df.describe(percentiles=[0.5, 0.75, 0.9]).T[["count", "mean", "50%", "75%", "90%", "max"]]
            sla_stats.columns = ["Kayıt", "Ortalama", "Medyan (p50)", "p75", "p90", "Maksimum"]
            st.dataframe(sla_stats.round(2), use_container_width=True)

    elif section == "Senaryo":
        st.caption("Düşük tutarlı siparişlerin operasyon maliyetini karşılamadığı durumda Minimum Sepet Tutarı (MOV) ve Sepet Tamamlama (Upsell) simülasyonu.")
        orders_df = model["order_level"].dropna(subset=["gmv"])

        c1, c2, c3, c4 = st.columns(4)
        mov_threshold = c1.slider("Minimum Sepet (MOV - R$)", 20, 150, 50, 5)
        upsell_conversion = c2.slider("Sepet Tamamlama Oranı (%)", 5, 50, 20, 5) / 100.0
        take_rate = c3.slider("Platform Komisyonu (%)", 5, 25, 12, 1) / 100.0
        ops_cost = c4.slider("Sipariş Başı Ops. Maliyeti (R$)", 1.0, 15.0, 5.0, 0.5)

        sub_mov_orders = orders_df[orders_df["gmv"] < mov_threshold]
        if sub_mov_orders.empty:
            st.info("Belirttiğiniz eşiğin altında sipariş bulunmamaktadır.")
        else:
            total_sub_mov_count = len(sub_mov_orders)
            total_sub_mov_gmv = float(sub_mov_orders["gmv"].sum())
            avg_sub_mov_gmv = float(sub_mov_orders["gmv"].mean())

            upsell_count = int(total_sub_mov_count * upsell_conversion)
            lost_count = total_sub_mov_count - upsell_count
            lost_gmv = lost_count * avg_sub_mov_gmv

            extra_upsell_revenue = upsell_count * (mov_threshold - avg_sub_mov_gmv) * take_rate
            lost_revenue = lost_gmv * take_rate
            saved_ops_cost = lost_count * ops_cost
            net_impact = extra_upsell_revenue + saved_ops_cost - lost_revenue

            current_margin = (total_sub_mov_gmv * take_rate) - (total_sub_mov_count * ops_cost)
            st.divider()
            st.markdown(
                f"**Mevcut Durum:** Eşik altında kalan **{total_sub_mov_count:,}** siparişin (ort. R\\$ {avg_sub_mov_gmv:,.2f}) "
                f"operasyonel katkı marjı: **R\\$ {current_margin:,.0f}**"
            )

            res1, res2, res3 = st.columns(3)
            res1.metric("Kazanılan Ekstra Komisyon", f"+R$ {extra_upsell_revenue:,.0f}")
            res2.metric("Kurtarılan Ops. Maliyeti", f"+R$ {saved_ops_cost:,.0f}")
            res3.metric("Kaybedilen Komisyon", f"-R$ {lost_revenue:,.0f}")

            final_col, chart_col = st.columns([1, 2])
            with final_col:
                if net_impact > 0:
                    st.metric("NET FİNANSAL ETKİ", f"+R$ {net_impact:,.0f}", "Pozitif Etki", delta_color="normal")
                    st.success("Operasyon maliyeti tasarrufu ve sepet büyütme geliri, kaybedilen komisyonu aştı.")
                else:
                    st.metric("NET FİNANSAL ETKİ", f"R$ {net_impact:,.0f}", "Negatif Etki", delta_color="inverse")
                    st.error("Sipariş kaybından doğan komisyon kaybı, sağlanan tasarruftan daha büyük.")

            with chart_col:
                fig_waterfall = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["relative", "relative", "relative", "total"],
                        x=["Kaybedilen Komisyon", "Kurtarılan Maliyet", "Ekstra Upsell", "NET ETKİ"],
                        y=[-lost_revenue, saved_ops_cost, extra_upsell_revenue, net_impact],
                        text=[f"-R$ {lost_revenue:,.0f}", f"+R$ {saved_ops_cost:,.0f}", f"+R$ {extra_upsell_revenue:,.0f}", f"R$ {net_impact:,.0f}"],
                        textposition="outside",
                        connector={"line": {"color": "rgb(148, 163, 184)"}},
                        increasing={"marker": {"color": "#10b981"}},
                        decreasing={"marker": {"color": "#ef4444"}},
                        totals={"marker": {"color": "#2563eb"}},
                    )
                )
                fig_waterfall.update_layout(title="MOV Senaryosu Net Finansal Etki Kırılımı")
                st.plotly_chart(style_figure(fig_waterfall, height=360), use_container_width=True, theme=None)

    elif section == "Deneme Planı":
        st.caption("İki gruplu (Kontrol vs. Test) A/B testi için %95 güven düzeyi (α = 0.05) ve %80 hedef güç (1 - β) varsayımıyla örneklem planlaması.")
        ab_col1, ab_col2, ab_col3 = st.columns(3)
        with ab_col1:
            metric_name = st.selectbox("Ölçülecek Metrik", ["Ciro", "Ortalama Puan", "Teslimat Süresi", "Gecikme Oranı"], index=0)
        with ab_col2:
            lift_pct_int = st.slider("Beklenen Göreli Değişim (%)", -30, 50, 7, step=1)
        with ab_col3:
            sample_size = st.number_input("Grup Başına Planlanan Örneklem (n)", min_value=50, max_value=200000, value=2000, step=100)

        metric_map = {
            "Ciro": "Revenue",
            "Ortalama Puan": "Review score",
            "Teslimat Süresi": "Delivery days",
            "Gecikme Oranı": "Late flag",
        }
        if lift_pct_int == 0:
            st.warning("Beklenen değişim %0 olduğunda anlamlı bir etki büyüklüğü hesaplanamaz; lütfen 0'dan farklı bir değer seçin.")
        else:
            ab_table = ab_test_model(model, metric_map[metric_name], lift_pct_int / 100.0, int(sample_size))
            if not ab_table.empty:
                row = ab_table.iloc[0]
                req_n = int(row["required_sample"])
                power_val = float(row["power_estimate"])
                st.dataframe(
                    translate_columns(ab_table),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Mevcut Ortalama": st.column_config.NumberColumn(format="%.4f"),
                        "Hedef Ortalama": st.column_config.NumberColumn(format="%.4f"),
                        "Fark": st.column_config.NumberColumn(format="%+.4f"),
                        "Grup Başına Gerekli Örneklem": st.column_config.NumberColumn(format="%d"),
                        "Tahmini İstatistiksel Güç": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
                    },
                )
                if sample_size >= req_n:
                    st.success(
                        f"Planlanan grup başına **{sample_size:,}** örneklem yeterli (toplam {sample_size * 2:,} gözlem). "
                        f"Tahmini istatistiksel güç: **%{power_val * 100:.1f}**."
                    )
                else:
                    st.warning(
                        f"%80 istatistiksel güç için grup başına en az **{req_n:,}** (toplam {req_n * 2:,}) gözlem gerekiyor. "
                        f"Mevcut {sample_size:,} örneklemle erişilen güç: **%{power_val * 100:.1f}**."
                    )

    elif section == "Erken Uyarılar":
        risk_table = build_risk_index(model, kpis)
        crisis = risk_table[risk_table["severity"] >= round(risk_cutoff * 100)].copy()
        if crisis.empty:
            st.info("Belirlenen eşik üzerinde kritik sinyal yok. Sol menüdeki eşiği düşürerek daha erken uyarıları görebilirsiniz.")
        else:
            st.dataframe(
                translate_columns(crisis),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Sinyal": st.column_config.NumberColumn(format="%.2f"),
                    "Öncelik Skoru": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                },
            )
            worst = crisis.iloc[0]
            st.error(f"En kritik sinyal: **{worst['risk_area']}** (Skor: {int(worst['severity'])}) — Önerilen aksiyon: {worst['action']}")

    elif section == "İyileştirme Fırsatları":
        opp_left, opp_right = st.columns(2)
        with opp_left:
            st.markdown(f"**Yüksek Potansiyelli Satıcılar (≥{min_seller_orders} Sipariş)**")
            s_opp = seller_opportunity_table(model, min_orders=min_seller_orders).head(12)
            st.dataframe(
                translate_columns(s_opp[["seller_id", "seller_state", "seller_orders", "seller_revenue", "seller_review", "seller_late_rate", "opportunity_score"]]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                    "Satıcı Puanı": st.column_config.NumberColumn(format="%.2f"),
                    "Gecikme Oranı": st.column_config.NumberColumn(format="percent"),
                    "Fırsat Skoru": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                },
            )
        with opp_right:
            st.markdown("**Öne Çıkan Kategoriler**")
            c_opp = category_opportunity_table(model).head(12)
            st.dataframe(
                translate_columns(c_opp[["product_category_name_english", "category_orders", "category_revenue", "category_sellers", "opportunity_score"]]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                    "Fırsat Skoru": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                },
            )

        if not model["customer_level"].empty:
            recovered = (
                model["customer_level"]
                .query("segment == 'At Risk' and churn_risk >= @risk_cutoff")
                .sort_values("monetary", ascending=False)
                .head(12)
            )
            st.markdown("**Geri Kazanım Önceliği Yüksek `At Risk` Müşterileri**")
            if recovered.empty:
                st.info("Seçilen kritik uyarı eşiğinde `At Risk` müşterisi bulunamadı.")
            else:
                st.dataframe(
                    translate_columns(recovered[["customer_unique_id", "state", "city", "monetary", "recency_days", "churn_risk", "avg_review"]]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Toplam Harcama (R$)": st.column_config.NumberColumn(format="R$ %.2f"),
                        "Kayıp Riski": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                        "Ortalama Puan": st.column_config.NumberColumn(format="%.2f"),
                    },
                )


if __name__ == "__main__":
    main()
