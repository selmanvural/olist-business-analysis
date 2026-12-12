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
MIN_SELLER_ORDERS_DEFAULT = 20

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
    "seller_delivery_days": "Ort. Teslim (Gün)",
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
    "category_late_rate": "Gecikme Oranı",
    "category_review": "Ortalama Puan",
    "customer_state": "Eyalet",
    "state_orders": "Teslim Edilen Sipariş",
    "state_revenue": "Ciro (R$)",
    "state_late_rate": "Gecikme Oranı",
    "state_delivery_days": "Ort. Teslim (Gün)",
    "state_review": "Ortalama Puan",
    "payment_label": "Ödeme Yöntemi",
    "payment_orders": "Sipariş",
    "payment_total": "Toplam Tutar (R$)",
    "payment_share": "Ciro Payı",
    "avg_installments": "Ort. Taksit",
}

PAYMENT_LABELS = {
    "credit_card": "Kredi Kartı",
    "boleto": "Boleto (Nakit/Havale)",
    "voucher": "Hediye Çeki / Kupon",
    "debit_card": "Banka Kartı",
}

SEGMENT_ORDER = ["Champions", "Loyal", "New", "At Risk", "Hibernating"]

SECTION_LABELS = {
    "Kısa Özet": "Genel görünüm ve satış dağılımı",
    "Müşteri Kaybı": "Kohort tutundurma ve RFM segmentleri",
    "Operasyon": "Teslimat süresi ve satıcı performansı",
    "Senaryo": "Minimum sepet tutarı (MOV) simülasyonu",
    "Deneme Planı": "A/B testi örneklem ve süre planlayıcı",
    "Erken Uyarılar": "Operasyonel anomali ve SLA alarmları",
    "İyileştirme Fırsatları": "Yüksek potansiyelli satıcı, kategori ve müşteriler",
}

SECTION_HELP = {
    "Kısa Özet": "Aylık ciro trendi, en yüksek hacimli kategoriler ve ödeme yöntemi kırılımı.",
    "Müşteri Kaybı": "Tekil müşteri bazında 12 aylık kohort tutundurma ve RFM segment dağılımı.",
    "Operasyon": "Gecikmenin puana etkisi, satıcı teslimat süresi dağılımı ve SLA yüzdelikleri.",
    "Senaryo": "Minimum sepet eşiği ve sepet tamamlama varsayımlarıyla net katkı marjı hesabı.",
    "Deneme Planı": "Hazır iş senaryoları, tahmini test süresi (gün) ve istatistiksel güç eğrisi.",
    "Erken Uyarılar": "Gecikme kriz ayları, yüksek gecikmeli eyaletler ve alarm veren satıcı/kategoriler.",
    "İyileştirme Fırsatları": "Öncelikli satıcılar, kategoriler ve geri kazanım hedefindeki At Risk müşterileri.",
}

# Editorial Swiss BI Paleti (ui-ux-pro-max)
PALETTE = {
    "bg": "#F7F5F0",
    "surface": "#FFFFFF",
    "surface_soft": "#EFECE4",
    "ink": "#1C1917",
    "muted": "#57534E",
    "border": "#DDD6CA",
    "terracotta": "#C2410C",
    "terracotta_dark": "#9A3412",
    "forest": "#0F766E",
    "crimson": "#B91C1C",
    "ochre": "#B45309",
    "stone": "#78716C",
}

CHART_COLORS = ["#1C1917", "#C2410C", "#0F766E", "#B45309", "#6D28D9", "#78716C"]

AB_PRESETS: dict[str, dict[str, object]] = {
    "Kargo firması değişikliği (Teslimat süresi -%10)": {
        "metric": "Teslimat Süresi",
        "lift": -10,
        "desc": "Daha hızlı taşıyıcıya geçişin ortalama teslimat süresini %10 kısaltıp kısaltmadığını test eder.",
    },
    "Sepet kampanyası / ücretsiz kargo (Ciro +%5)": {
        "metric": "Ciro",
        "lift": 5,
        "desc": "Sepet büyütme kampanyasının sipariş başı ortalama ödemeyi %5 artırıp artırmadığını ölçer.",
    },
    "Proaktif gecikme bilgilendirmesi (Puan +%3)": {
        "metric": "Ortalama Puan",
        "lift": 3,
        "desc": "Kargo geciktiğinde otomatik SMS/e-posta göndermenin değerlendirme puanını %3 iyileştirmesini test eder.",
    },
    "Satıcı SLA sıkılaştırması (Gecikme oranı -%15)": {
        "metric": "Gecikme Oranı",
        "lift": -15,
        "desc": "Kargoya teslim süresini kısaltan yeni satıcı SLA kuralının gecikme oranını %15 düşürmesini ölçer.",
    },
    "Özel senaryo (elle ayarla)": {
        "metric": "Ciro",
        "lift": 7,
        "desc": "Ölçmek istediğiniz metriği ve beklenen değişimi aşağıdan serbestçe seçebilirsiniz.",
    },
}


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
            @import url('https://fonts.googleapis.com/css2?family=Fira+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&display=swap');

            :root {
                --bg: #F7F5F0;
                --surface: #FFFFFF;
                --surface-soft: #EFECE4;
                --ink: #1C1917;
                --muted: #57534E;
                --border: #DDD6CA;
                --accent: #C2410C;
                --forest: #0F766E;
                --crimson: #B91C1C;
                --sidebar-bg: #161412;
            }

            .stApp {
                background-color: var(--bg);
                color: var(--ink);
                font-family: "Fira Sans", -apple-system, BlinkMacSystemFont, sans-serif;
            }
            .block-container {
                padding-top: 2.85rem;
                padding-bottom: 2.5rem;
                max-width: 1460px;
            }
            .stApp h1, .stApp h2, .stApp h3 {
                font-family: "Newsreader", Georgia, serif !important;
                color: var(--ink);
            }

            /* Editorial Swiss Masthead */
            .masthead {
                display: flex;
                flex-wrap: wrap;
                align-items: flex-end;
                justify-content: space-between;
                gap: 12px 24px;
                padding-bottom: 14px;
                margin-bottom: 18px;
                border-bottom: 2px solid var(--ink);
            }
            .masthead-kicker {
                font-family: "JetBrains Mono", monospace;
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.11em;
                text-transform: uppercase;
                color: var(--accent);
                margin-bottom: 5px;
            }
            .stApp h1.masthead-title {
                font-family: "Newsreader", Georgia, serif !important;
                font-size: 2.15rem !important;
                font-weight: 700 !important;
                line-height: 1.08 !important;
                letter-spacing: -0.02em;
                color: var(--ink) !important;
                margin: 0 !important;
                padding: 0 !important;
            }
            .masthead-meta {
                font-family: "JetBrains Mono", monospace;
                font-size: 0.78rem;
                color: var(--muted);
                background: var(--surface);
                border: 1px solid var(--border);
                padding: 7px 12px;
                border-radius: 6px;
                white-space: nowrap;
            }

            /* Editorial KPI Grid */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
                gap: 12px;
                margin-bottom: 1.2rem;
            }
            .kpi-card {
                background: var(--surface);
                border: 1px solid var(--border);
                border-top: 3px solid var(--ink);
                border-radius: 6px;
                padding: 13px 14px 11px 14px;
                overflow: hidden;
            }
            .kpi-card.accent { border-top-color: var(--accent); }
            .kpi-card.forest { border-top-color: var(--forest); }
            .kpi-card.crimson { border-top-color: var(--crimson); }
            .kpi-label {
                font-family: "JetBrains Mono", monospace;
                font-size: 0.69rem;
                font-weight: 600;
                letter-spacing: 0.07em;
                text-transform: uppercase;
                color: var(--muted);
            }
            .kpi-val {
                font-family: "JetBrains Mono", monospace;
                font-size: clamp(1.12rem, 1.3vw, 1.32rem);
                font-weight: 700;
                font-variant-numeric: tabular-nums;
                color: var(--ink);
                line-height: 1.2;
                margin-top: 6px;
                white-space: nowrap;
            }
            .kpi-sub {
                font-size: 0.80rem;
                color: var(--muted);
                margin-top: 4px;
            }

            /* Fact Strip (Zero-AI Desk Notes) */
            .fact-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
                gap: 12px;
                margin: 0.35rem 0 1.15rem 0;
            }
            .fact-card {
                background: var(--surface);
                border: 1px solid var(--border);
                border-left: 3px solid var(--accent);
                border-radius: 6px;
                padding: 13px 16px;
            }
            .fact-card.forest { border-left-color: var(--forest); }
            .fact-card.crimson { border-left-color: var(--crimson); }
            .fact-head {
                font-family: "JetBrains Mono", monospace;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: var(--ink);
                margin-bottom: 5px;
            }
            .fact-body {
                font-size: 0.90rem;
                line-height: 1.45;
                color: #292524;
            }

            /* Section Header */
            .section-head {
                display: flex;
                align-items: baseline;
                justify-content: space-between;
                gap: 12px;
                margin: 0.3rem 0 0.75rem 0;
                padding-bottom: 6px;
                border-bottom: 1px solid var(--border);
            }
            .section-head h2 {
                margin: 0;
                font-family: "Newsreader", Georgia, serif;
                font-size: 1.52rem;
                font-weight: 600;
                letter-spacing: -0.015em;
                color: var(--ink);
            }
            .section-tag {
                font-family: "JetBrains Mono", monospace;
                font-size: 0.72rem;
                color: var(--muted);
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }

            /* Warm Obsidian Sidebar */
            [data-testid="stSidebar"] {
                background-color: var(--sidebar-bg);
                border-right: 1px solid #292524;
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                font-family: "Newsreader", Georgia, serif;
                color: #F5F2EB;
            }
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] .stCaption,
            [data-testid="stSidebar"] [data-testid="stTickBarMin"],
            [data-testid="stSidebar"] [data-testid="stTickBarMax"] {
                color: #D6CFC4;
            }
            [data-testid="stSidebar"] input {
                color: #1C1917 !important;
            }

            /* Clean Tables & Tabs */
            [data-testid="stDataFrame"] {
                background-color: var(--surface);
                border-radius: 6px;
                padding: 6px;
                border: 1px solid var(--border);
            }
            button[data-baseweb="tab"] {
                font-family: "Fira Sans", sans-serif;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int | None = None, showlegend: bool | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=CHART_COLORS,
        font=dict(family="Fira Sans, sans-serif", color=PALETTE["ink"], size=13),
        title_font=dict(family="Newsreader, Georgia, serif", size=18, color=PALETTE["ink"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255, 255, 255, 0.82)",
        margin=dict(l=12, r=14, t=50, b=14),
        height=height,
        showlegend=showlegend,
    )
    fig.update_xaxes(
        gridcolor="rgba(28, 25, 23, 0.07)",
        zerolinecolor="rgba(28, 25, 23, 0.14)",
        color=PALETTE["ink"],
        tickfont=dict(family="JetBrains Mono, monospace", size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(28, 25, 23, 0.07)",
        zerolinecolor="rgba(28, 25, 23, 0.14)",
        color=PALETTE["ink"],
        tickfont=dict(family="JetBrains Mono, monospace", size=11),
    )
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
def build_model(start_date: date | None = None, end_date: date | None = None) -> dict[str, object]:
    raw = load_raw_data()
    orders = raw["orders"].copy()
    empty = pd.DataFrame()
    empty_result: dict[str, object] = {
        "order_level": empty,
        "customer_level": empty,
        "seller_level": empty,
        "category_level": empty,
        "monthly_trend": empty,
        "payment_summary": empty,
        "state_sla": empty,
        "daily_order_rate": 0.0,
    }
    if orders.empty:
        return empty_result

    if start_date is not None and end_date is not None:
        purchase_dates = orders["order_purchase_timestamp"].dt.date
        orders = orders[(purchase_dates >= start_date) & (purchase_dates <= end_date)].copy()

    if orders.empty:
        return empty_result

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
    order_level["customer_state"] = order_level["customer_state"].fillna("Bilinmiyor").astype(str).str.upper()

    delivered_orders = order_level[order_level["is_delivered"]]
    ref_timestamp = (
        delivered_orders["order_purchase_timestamp"].max()
        if not delivered_orders.empty
        else order_level["order_purchase_timestamp"].max()
    )
    analysis_date = ref_timestamp + timedelta(days=1)

    # Son aktif 180 günün ortalama günlük sipariş hızı (A/B test süresi hesabı için)
    active_window_start = ref_timestamp - timedelta(days=180)
    recent_orders = order_level[
        (order_level["order_purchase_timestamp"] >= active_window_start)
        & (order_level["order_purchase_timestamp"] <= ref_timestamp)
    ]
    if len(recent_orders) >= 30:
        span_days = max((recent_orders["order_purchase_timestamp"].max() - recent_orders["order_purchase_timestamp"].min()).days + 1, 1)
        daily_order_rate = float(recent_orders["order_id"].nunique() / span_days)
    else:
        span_days = max((order_level["order_purchase_timestamp"].max() - order_level["order_purchase_timestamp"].min()).days + 1, 1)
        daily_order_rate = float(order_level["order_id"].nunique() / span_days)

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

    # Satıcı metrikleri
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

    # Kategori metrikleri (gelir + sipariş bazlı gecikme ve puan)
    category_items_agg = (
        order_items.groupby("product_category_name_english", as_index=False)
        .agg(
            category_orders=("order_id", "nunique"),
            category_items=("order_item_id", "count"),
            category_revenue=("price", "sum"),
            category_freight=("freight_value", "sum"),
            category_sellers=("seller_id", "nunique"),
            category_products=("product_id", "nunique"),
        )
    )
    cat_order_pairs = order_items[["product_category_name_english", "order_id"]].drop_duplicates().merge(
        order_level[["order_id", "late_flag", "review_score"]],
        on="order_id",
        how="left",
    )
    cat_sla_agg = (
        cat_order_pairs.groupby("product_category_name_english", as_index=False)
        .agg(
            category_late_rate=("late_flag", "mean"),
            category_review=("review_score", "mean"),
        )
    )
    category_level = category_items_agg.merge(cat_sla_agg, on="product_category_name_english", how="left").sort_values(
        "category_revenue", ascending=False
    )

    monthly_trend = (
        order_level.groupby("order_purchase_month", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            delivered_orders=("is_delivered", "sum"),
            revenue=("payment_value", "sum"),
            late_rate=("late_flag", "mean"),
            avg_review=("review_score", "mean"),
        )
        .sort_values("order_purchase_month")
    )

    # Ödeme yöntemi kırılımı
    valid_pay = payments[payments["payment_type"].isin(PAYMENT_LABELS.keys())].copy()
    if not valid_pay.empty:
        payment_summary = (
            valid_pay.groupby("payment_type", as_index=False)
            .agg(
                payment_orders=("order_id", "nunique"),
                payment_total=("payment_value", "sum"),
                avg_installments=("payment_installments", "mean"),
            )
            .sort_values("payment_total", ascending=False)
        )
        total_pay_val = max(float(payment_summary["payment_total"].sum()), 1.0)
        payment_summary["payment_share"] = payment_summary["payment_total"] / total_pay_val
        payment_summary["payment_label"] = payment_summary["payment_type"].map(PAYMENT_LABELS)
    else:
        payment_summary = pd.DataFrame()

    # Eyalet bazlı teslimat SLA performansı
    state_sla = (
        delivered_orders.groupby("customer_state", as_index=False)
        .agg(
            state_orders=("order_id", "nunique"),
            state_revenue=("payment_value", "sum"),
            state_late_rate=("late_flag", "mean"),
            state_delivery_days=("delivery_days", "mean"),
            state_review=("review_score", "mean"),
        )
        .sort_values("state_late_rate", ascending=False)
    )

    return {
        "order_level": order_level,
        "customer_level": customer_level,
        "seller_level": seller_level,
        "category_level": category_level,
        "monthly_trend": monthly_trend,
        "payment_summary": payment_summary,
        "state_sla": state_sla,
        "daily_order_rate": daily_order_rate,
    }


def calculate_kpis(model: dict[str, object]) -> dict[str, float]:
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
    plot_df = monthly_trend[monthly_trend["orders"] >= 50].copy()
    if plot_df.empty:
        plot_df = monthly_trend.copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=plot_df["order_purchase_month"],
            y=plot_df["revenue"],
            name="Aylık Ciro (R$)",
            marker_color="rgba(28, 25, 23, 0.84)",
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
            line=dict(color=PALETTE["terracotta"], width=2.8),
            marker=dict(size=6, color=PALETTE["terracotta"]),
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
    return style_figure(fig, height=350)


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
    followup_cols = [col for col in range(1, 13) if col in counts.columns]
    if not followup_cols:
        return pd.DataFrame(), cohort_size

    matrix = counts[followup_cols].divide(cohort_size, axis=0).sort_index()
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
        color_continuous_scale=["#FAF7F2", "#EDD6C2", "#D97742", "#9A3412", "#431407"],
        zmin=0.0,
        zmax=max(zmax, 0.005),
        text_auto=".2%",
        title="Aylık Kohort Tutundurma Matrisi (1–12. Aylar)",
    )
    fig.update_coloraxes(colorbar_tickformat=".1%")
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(automargin=True)
    return style_figure(fig, height=500, showlegend=False)


def top_risk_customers(customer_level: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    if customer_level.empty:
        return customer_level
    frame = customer_level.copy()
    review_med = frame["avg_review"].median()
    review_fill = review_med if pd.notna(review_med) else 4.0
    frame["priority_score"] = (
        0.45 * frame["churn_risk"]
        + 0.20 * frame["late_rate"].fillna(0.0)
        + 0.20 * (1.0 - frame["avg_review"].fillna(review_fill).rank(pct=True))
        + 0.15 * frame["monetary"].rank(pct=True)
    )
    return frame.sort_values("priority_score", ascending=False).head(limit)


def compute_ab_plan(
    model: dict[str, object],
    metric_label: str,
    lift_pct: float,
    planned_n_per_group: int,
) -> dict[str, float] | None:
    orders = model["order_level"]
    if orders.empty or abs(lift_pct) < 1e-9:
        return None

    series_map = {
        "Ciro": orders["payment_value"].dropna(),
        "Ortalama Puan": orders["review_score"].dropna(),
        "Teslimat Süresi": orders["delivery_days"].dropna(),
        "Gecikme Oranı": orders["late_flag"].dropna(),
    }
    series = series_map.get(metric_label, orders["payment_value"].dropna())
    if len(series) < 2:
        return None

    baseline = float(series.mean())
    sigma = float(series.std(ddof=1))
    target = baseline * (1.0 + lift_pct)
    effect = abs(target - baseline)
    sigma = sigma if sigma > 0 else max(abs(baseline) * 0.1, 1.0)
    if effect <= 1e-9:
        return None

    dist = NormalDist()
    z_alpha = dist.inv_cdf(1.0 - 0.05 / 2.0)
    z_power = dist.inv_cdf(0.80)

    required_n = math.ceil(2.0 * ((z_alpha + z_power) ** 2) * (sigma**2) / (effect**2))
    ncp = (effect / sigma) * math.sqrt(planned_n_per_group / 2.0)
    achieved_power = min(max((1.0 - dist.cdf(z_alpha - ncp)) + dist.cdf(-z_alpha - ncp), 0.0), 1.0)

    daily_rate = max(float(model["daily_order_rate"]), 1.0)
    required_days = (required_n * 2.0) / daily_rate
    planned_days = (planned_n_per_group * 2.0) / daily_rate

    return {
        "baseline": baseline,
        "target": target,
        "delta": target - baseline,
        "sigma": sigma,
        "effect": effect,
        "required_n": float(required_n),
        "achieved_power": achieved_power,
        "daily_rate": daily_rate,
        "required_days": required_days,
        "planned_days": planned_days,
    }


def build_power_curve_chart(plan: dict[str, float], planned_n: int) -> go.Figure:
    dist = NormalDist()
    z_alpha = dist.inv_cdf(1.0 - 0.05 / 2.0)
    req_n = int(plan["required_n"])
    max_x = max(int(req_n * 1.45), int(planned_n * 1.35), 500)
    xs = np.unique(np.linspace(50, max_x, 80, dtype=int))
    ratio = plan["effect"] / plan["sigma"]
    ys = [
        min(max((1.0 - dist.cdf(z_alpha - ratio * math.sqrt(n / 2.0))) + dist.cdf(-z_alpha - ratio * math.sqrt(n / 2.0)), 0.0), 1.0)
        for n in xs
    ]
    days_hover = [(n * 2.0) / plan["daily_rate"] for n in xs]

    fig = go.Figure()
    fig.add_hrect(y0=0.80, y1=1.02, fillcolor="rgba(15, 118, 110, 0.08)", line_width=0)
    fig.add_hline(
        y=0.80,
        line_dash="dash",
        line_color=PALETTE["forest"],
        annotation_text="Hedef Güvenilirlik (%80)",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name="Güç Eğrisi",
            line=dict(color=PALETTE["ink"], width=2.8),
            customdata=days_hover,
            hovertemplate="Grup başı: %{x:,} sipariş (~%{customdata:.0f} gün)<br>Gerçek farkı yakalama: %{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[req_n],
            y=[0.80],
            mode="markers+text",
            name="Minimum Gerekli (n*)",
            marker=dict(size=11, color=PALETTE["forest"], symbol="diamond"),
            text=[f"Hedef: {req_n:,}"],
            textposition="bottom right",
            hovertemplate=f"Minimum gerekli: {req_n:,} / grup (~{plan['required_days']:.0f} gün)<extra></extra>",
        )
    )
    chosen_text_pos = "bottom center" if plan["achieved_power"] >= 0.88 else "top center"
    fig.add_trace(
        go.Scatter(
            x=[planned_n],
            y=[plan["achieved_power"]],
            mode="markers+text",
            name="Planlanan Örneklem",
            marker=dict(size=12, color=PALETTE["terracotta"]),
            text=[f"Seçiminiz: %{plan['achieved_power'] * 100:.0f}"],
            textposition=chosen_text_pos,
            hovertemplate=f"Planlanan: {planned_n:,} / grup (~{plan['planned_days']:.0f} gün) → %{plan['achieved_power'] * 100:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Örneklem Büyüdükçe Testin Gerçek Farkı Yakalama İhtimali", y=0.97),
        xaxis_title="Grup Başına Sipariş Sayısı (Kontrol ve Test için ayrı ayrı)",
        yaxis_title="Güvenilirlik (İstatistiksel Güç)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.12])
    styled = style_figure(fig, height=390)
    styled.update_layout(margin=dict(l=12, r=14, t=72, b=14))
    return styled


def format_metric_value(metric_label: str, val: float, signed: bool = False) -> str:
    sign = "+" if signed and val > 0 else ""
    if metric_label == "Ciro":
        return f"{sign}R$ {val:,.2f}"
    if metric_label == "Ortalama Puan":
        return f"{sign}{val:.2f} / 5" if not signed else f"{sign}{val:.2f} puan"
    if metric_label == "Teslimat Süresi":
        return f"{sign}{val:.1f} gün"
    return f"{sign}%{val * 100:.2f}"


def build_monthly_anomaly_chart(monthly_trend: pd.DataFrame, late_threshold: float) -> go.Figure:
    plot_df = monthly_trend[monthly_trend["delivered_orders"] >= 100].copy()
    if plot_df.empty:
        plot_df = monthly_trend.dropna(subset=["late_rate"]).copy()

    anomalies = plot_df[plot_df["late_rate"] >= late_threshold]
    y_max = max(float(plot_df["late_rate"].max()) * 1.25 if not plot_df.empty else 0.25, late_threshold * 1.4)

    fig = go.Figure()
    fig.add_hrect(y0=late_threshold, y1=y_max, fillcolor="rgba(185, 28, 28, 0.08)", line_width=0)
    fig.add_hline(
        y=late_threshold,
        line_dash="dash",
        line_color=PALETTE["crimson"],
        annotation_text=f"Alarm Eşiği (%{late_threshold * 100:.0f})",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["order_purchase_month"],
            y=plot_df["late_rate"],
            mode="lines+markers",
            name="Aylık Gecikme Oranı",
            line=dict(color=PALETTE["ink"], width=2.4),
            marker=dict(size=6, color=PALETTE["ink"]),
            customdata=plot_df[["avg_review", "delivered_orders"]].values,
            hovertemplate="%{x|%Y-%m}<br>Gecikme: %{y:.1%}<br>Ort. Puan: %{customdata[0]:.2f}<br>Teslimat: %{customdata[1]:,.0f}<extra></extra>",
        )
    )
    if not anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies["order_purchase_month"],
                y=anomalies["late_rate"],
                mode="markers+text",
                name="Eşiği Aşan Kriz Ayları",
                marker=dict(size=11, color=PALETTE["crimson"], line=dict(width=2, color="#FFFFFF")),
                text=[f"%{v * 100:.1f}" for v in anomalies["late_rate"]],
                textposition="top left",
                textfont=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["crimson"]),
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        title=dict(text="Aylık Gecikme Oranı ve Kriz Anomalileri", y=0.97),
        yaxis_title="Gecikme Oranı",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_yaxes(tickformat=".0%", range=[0, y_max])
    styled = style_figure(fig, height=380)
    styled.update_layout(margin=dict(l=12, r=14, t=72, b=14))
    return styled


def build_state_sla_chart(state_sla: pd.DataFrame, late_threshold: float) -> go.Figure:
    eligible = state_sla[state_sla["state_orders"] >= 100].head(14).copy()
    if eligible.empty:
        eligible = state_sla.head(14).copy()
    eligible["alarm_color"] = np.where(eligible["state_late_rate"] >= late_threshold, PALETTE["crimson"], PALETTE["stone"])

    fig = go.Figure(
        go.Bar(
            x=eligible["state_late_rate"],
            y=eligible["customer_state"],
            orientation="h",
            marker_color=eligible["alarm_color"],
            text=[f"%{v * 100:.1f}" for v in eligible["state_late_rate"]],
            textposition="outside",
            customdata=eligible[["state_orders", "state_review", "state_delivery_days"]].values,
            hovertemplate="%{y}<br>Gecikme: %{x:.1%}<br>Teslimat: %{customdata[0]:,}<br>Ort. Puan: %{customdata[1]:.2f}<br>Ort. Süre: %{customdata[2]:.1f} gün<extra></extra>",
        )
    )
    fig.add_vline(
        x=late_threshold,
        line_dash="dash",
        line_color=PALETTE["crimson"],
        annotation_text=f"Eşik %{late_threshold * 100:.0f}",
        annotation_position="top right",
        annotation_yshift=14,
        annotation_font=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["crimson"]),
    )
    x_max = max(float(eligible["state_late_rate"].max()) * 1.22 if not eligible.empty else 0.28, late_threshold * 1.25)
    fig.update_layout(title=dict(text="Eyalet Bazlı Gecikme Oranı (≥100 Teslimat)", y=0.97), xaxis_title="Gecikme Oranı")
    fig.update_xaxes(tickformat=".0%", range=[0, x_max])
    fig.update_yaxes(categoryorder="total ascending", title_text="", automargin=True)
    styled = style_figure(fig, height=380, showlegend=False)
    styled.update_layout(margin=dict(l=12, r=14, t=72, b=14))
    return styled


def seller_opportunity_table(model: dict[str, object], min_orders: int = MIN_SELLER_ORDERS_DEFAULT) -> pd.DataFrame:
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


def category_opportunity_table(model: dict[str, object]) -> pd.DataFrame:
    category_level = model["category_level"].copy()
    if category_level.empty:
        return category_level
    category_level["opportunity_score"] = (
        category_level["category_revenue"].rank(pct=True)
        + category_level["category_orders"].rank(pct=True)
    ) / 2.0
    return category_level.sort_values("opportunity_score", ascending=False)


def render_kpi_grid(cards: list[tuple[str, str, str, str]]) -> None:
    items_html = "".join(
        f'<div class="kpi-card {tone}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
        for label, value, sub, tone in cards
    )
    st.markdown(f'<div class="kpi-grid">{items_html}</div>', unsafe_allow_html=True)


def render_fact_strip(facts: list[tuple[str, str, str]]) -> None:
    items_html = "".join(
        f'<div class="fact-card {tone}">'
        f'<div class="fact-head">{head}</div>'
        f'<div class="fact-body">{body}</div>'
        f"</div>"
        for head, body, tone in facts
    )
    st.markdown(f'<div class="fact-grid">{items_html}</div>', unsafe_allow_html=True)


def render_section_header(title: str, tag: str) -> None:
    st.markdown(
        f'<div class="section-head"><h2>{title}</h2><span class="section-tag">{tag}</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Olist E-Ticaret Analiz Paneli", layout="wide")
    inject_styles()

    raw = load_raw_data()
    if raw["orders"].empty:
        st.error("Veri dosyaları yüklenemedi. `data/*.parquet` veya ham `*.csv` dosyalarının mevcut olduğunu doğrulayın.")
        return

    min_date = raw["orders"]["order_purchase_timestamp"].min().date()
    max_date = raw["orders"]["order_purchase_timestamp"].max().date()

    with st.sidebar:
        st.header("Analiz Menüsü")
        section = st.radio("Bölüm", list(SECTION_LABELS.keys()))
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
            value=MIN_SELLER_ORDERS_DEFAULT,
            step=5,
        )
        st.caption("Tek-iki siparişlik satıcıların oranları bozmasını önler.")
        min_revenue = st.slider("Satıcı minimum ciro (R$)", 0, 50000, 0, step=1000)

    with st.spinner("Veri modeli hazırlanıyor..."):
        model = build_model(start_date, end_date)
        kpis = calculate_kpis(model)

    if model["order_level"].empty:
        st.warning("Seçilen tarih aralığında sipariş bulunamadı. Lütfen daha geniş bir tarih aralığı seçin.")
        return

    st.markdown(
        f'<div class="masthead">'
        f'<div><div class="masthead-kicker">OLIST MARKETPLACE · E-TİCARET ANALİZİ</div>'
        f'<h1 class="masthead-title">Olist Satış, Müşteri ve Teslimat Paneli</h1></div>'
        f'<div class="masthead-meta">{start_date.strftime("%Y-%m-%d")} → {end_date.strftime("%Y-%m-%d")} · {kpis["order_count"]:,} sipariş</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    late_tone = "crimson" if kpis["late_rate"] >= 0.08 else "forest"
    render_kpi_grid(
        [
            ("Toplam Ciro", f"R$ {kpis['revenue']:,.0f}", f"{kpis['customer_count']:,} tekil müşteri", ""),
            ("Sipariş", f"{kpis['order_count']:,}", f"İptal/eksik: %{kpis['cancel_rate'] * 100:.1f}", ""),
            ("Ortalama Sepet", f"R$ {kpis['aov']:,.2f}", "Sipariş başı ödeme", ""),
            ("Gecikme Oranı", f"%{kpis['late_rate'] * 100:.2f}", "Teslim edilen siparişler", late_tone),
            ("Ortalama Puan", f"{kpis['review_score']:.2f} / 5", "Yorumlanan siparişler", "forest"),
            ("Tekrar Satın Alma", f"%{kpis['repeat_rate'] * 100:.2f}", "2+ sipariş verenler", "accent"),
        ]
    )

    filtered_sellers = model["seller_level"]
    if not filtered_sellers.empty:
        filtered_sellers = filtered_sellers[
            (filtered_sellers["seller_orders"] >= min_seller_orders)
            & (filtered_sellers["seller_revenue"] >= min_revenue)
        ]

    render_section_header(SECTION_LABELS[section], section)

    # ------------------------------------------------------------------
    # 1. KISA ÖZET (Olgusal bulgu kartları + Trend + Kategori + Ödeme)
    # ------------------------------------------------------------------
    if section == "Kısa Özet":
        orders = model["order_level"]
        deliv_rev = orders[orders["is_delivered"] & orders["review_score"].notna()]
        on_time_score = deliv_rev.loc[deliv_rev["late_flag"] == 0, "review_score"].mean()
        late_score = deliv_rev.loc[deliv_rev["late_flag"] == 1, "review_score"].mean()

        worst_month_df = model["monthly_trend"][model["monthly_trend"]["delivered_orders"] >= 500]
        worst_month_note = ""
        if not worst_month_df.empty:
            wm = worst_month_df.sort_values("late_rate", ascending=False).iloc[0]
            worst_month_note = f" En sert gecikme {wm['order_purchase_month'].strftime('%Y-%m')} ayında (%{wm['late_rate'] * 100:.1f}) görüldü."

        fact_1 = (
            "Teslimat ve Puan Farkı",
            f"Zamanında giden siparişlerin ortalama puanı <b>{on_time_score:.2f}</b>, gecikenlerin <b>{late_score:.2f}</b>.{worst_month_note}"
            if pd.notna(on_time_score) and pd.notna(late_score)
            else f"Teslim edilen siparişlerde gecikme oranı <b>%{kpis['late_rate'] * 100:.2f}</b>.",
            "crimson",
        )

        repeat_count = int((model["customer_level"]["order_count"] > 1).sum())
        fact_2 = (
            "Tekrar Sipariş Yapısı",
            f"{kpis['customer_count']:,} tekil müşterinin yalnızca <b>{repeat_count:,}</b> tanesi (<b>%{kpis['repeat_rate'] * 100:.2f}</b>) ikinci kez sipariş verdi.",
            "",
        )

        cats = model["category_level"]
        if len(cats) >= 3:
            top3 = cats.head(3)
            top3_share = float(top3["category_revenue"].sum() / max(cats["category_revenue"].sum(), 1.0))
            top3_names = ", ".join(top3["product_category_name_english"].tolist())
            fact_3 = (
                "Kategori Yoğunluğu",
                f"Toplam ürün cirosunun <b>%{top3_share * 100:.1f}</b>'i ilk 3 kategoriden geliyor: {top3_names}.",
                "forest",
            )
        else:
            fact_3 = ("Kategori Yoğunluğu", "Seçilen aralıkta sınırlı kategori kaydı bulunuyor.", "forest")

        render_fact_strip([fact_1, fact_2, fact_3])

        st.plotly_chart(build_monthly_trend_chart(model["monthly_trend"]), use_container_width=True, theme=None)
        st.caption("50'den az sipariş içeren eksik başlangıç ve kapanış ayları trend grafiğinde hariç tutulmuştur.")

        left, right = st.columns([1.1, 0.9])
        with left:
            if not cats.empty:
                top_categories = cats.head(10).rename(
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
                    color_continuous_scale=["#E6D3C1", "#D97742", "#C2410C", "#7C2D12"],
                    title="Ciroya Göre En Güçlü 10 Kategori",
                )
                fig.update_yaxes(categoryorder="total ascending", title_text="", automargin=True)
                st.plotly_chart(style_figure(fig, height=400), use_container_width=True, theme=None)

        with right:
            pay_df = model["payment_summary"]
            if not pay_df.empty:
                pay_fig = px.bar(
                    pay_df,
                    x="payment_label",
                    y="payment_share",
                    text=[f"%{v * 100:.1f}" for v in pay_df["payment_share"]],
                    title="Ödeme Yöntemine Göre Ciro Payı",
                    color="payment_label",
                    color_discrete_sequence=[PALETTE["ink"], PALETTE["terracotta"], PALETTE["forest"], PALETTE["stone"]],
                )
                pay_fig.update_traces(textposition="outside", cliponaxis=False)
                pay_fig.update_layout(xaxis_title="", yaxis_title="Ciro Payı")
                pay_fig.update_yaxes(tickformat=".0%", range=[0, min(1.12, float(pay_df["payment_share"].max()) * 1.32)])
                st.plotly_chart(style_figure(pay_fig, height=265, showlegend=False), use_container_width=True, theme=None)

                st.dataframe(
                    translate_columns(pay_df[["payment_label", "payment_orders", "payment_total", "avg_installments"]]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Toplam Tutar (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                        "Ort. Taksit": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

    # ------------------------------------------------------------------
    # 2. MÜŞTERİ KAYBI
    # ------------------------------------------------------------------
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
                color_discrete_sequence=[PALETTE["forest"], "#2A9D8F", PALETTE["ochre"], PALETTE["terracotta"], PALETTE["stone"]],
            )
            st.plotly_chart(style_figure(seg_fig, height=360, showlegend=False), use_container_width=True, theme=None)

        with right:
            st.markdown("**Yüksek Harcamalı ve Kayıp Riski Yüksek Müşteriler**")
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

    # ------------------------------------------------------------------
    # 3. OPERASYON
    # ------------------------------------------------------------------
    elif section == "Operasyon":
        deliv_rev = model["order_level"][model["order_level"]["is_delivered"] & model["order_level"]["review_score"].notna()].copy()
        if not deliv_rev.empty:
            deliv_rev["Teslimat Durumu"] = np.where(deliv_rev["late_flag"] == 1, "Geciken Teslimat", "Zamanında Teslimat")
            impact = deliv_rev.groupby("Teslimat Durumu", as_index=False).agg(
                Sipariş=("order_id", "nunique"),
                Ortalama_Puan=("review_score", "mean"),
                Ort_Teslim_Gün=("delivery_days", "mean"),
            )
            facts = []
            for label, tone in [("Zamanında Teslimat", "forest"), ("Geciken Teslimat", "crimson")]:
                row = impact[impact["Teslimat Durumu"] == label]
                if not row.empty:
                    r = row.iloc[0]
                    facts.append(
                        (
                            label,
                            f"<b>{int(r['Sipariş']):,}</b> sipariş · Ortalama puan <b>{r['Ortalama_Puan']:.2f} / 5</b> · Ortalama süre <b>{r['Ort_Teslim_Gün']:.1f} gün</b>",
                            tone,
                        )
                    )
            if facts:
                render_fact_strip(facts)

        op_left, op_right = st.columns([1.08, 0.92])
        with op_left:
            if not filtered_sellers.empty:
                seller_chart = filtered_sellers.dropna(subset=["seller_delivery_days", "seller_late_rate"]).rename(
                    columns={
                        "seller_delivery_days": "Ort. Teslim (Gün)",
                        "seller_late_rate": "Gecikme Oranı",
                        "seller_revenue": "Ciro (R$)",
                        "seller_review": "Satıcı Puanı",
                        "seller_orders": "Sipariş Sayısı",
                    }
                )
                seller_fig = px.scatter(
                    seller_chart,
                    x="Ort. Teslim (Gün)",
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
                    "Ort. Teslim (Gün)": st.column_config.NumberColumn(format="%.1f"),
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

    # ------------------------------------------------------------------
    # 4. SENARYO (MOV)
    # ------------------------------------------------------------------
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

            render_kpi_grid(
                [
                    ("Eşik Altı Mevcut Marj", f"R$ {current_margin:,.0f}", f"{total_sub_mov_count:,} sipariş · ort. R$ {avg_sub_mov_gmv:,.2f}", "crimson" if current_margin < 0 else ""),
                    ("Ekstra Upsell Komisyonu", f"+R$ {extra_upsell_revenue:,.0f}", f"{upsell_count:,} tamamlanan sepet", "forest"),
                    ("Kurtarılan Ops. Maliyeti", f"+R$ {saved_ops_cost:,.0f}", f"{lost_count:,} zararlı sipariş elendi", "forest"),
                    ("Kaybedilen Komisyon", f"-R$ {lost_revenue:,.0f}", "Eşik altında vazgeçenler", "crimson"),
                    ("Net Finansal Etki", f"{'+' if net_impact > 0 else ''}R$ {net_impact:,.0f}", "Pozitif etki" if net_impact > 0 else "Negatif etki", "forest" if net_impact > 0 else "crimson"),
                ]
            )

            fig_waterfall = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["relative", "relative", "relative", "total"],
                    x=["Kaybedilen Komisyon", "Kurtarılan Maliyet", "Ekstra Upsell", "NET ETKİ"],
                    y=[-lost_revenue, saved_ops_cost, extra_upsell_revenue, net_impact],
                    text=[f"-R$ {lost_revenue:,.0f}", f"+R$ {saved_ops_cost:,.0f}", f"+R$ {extra_upsell_revenue:,.0f}", f"R$ {net_impact:,.0f}"],
                    textposition="outside",
                    connector={"line": {"color": "#A8A29E"}},
                    increasing={"marker": {"color": PALETTE["forest"]}},
                    decreasing={"marker": {"color": PALETTE["crimson"]}},
                    totals={"marker": {"color": PALETTE["ink"]}},
                )
            )
            fig_waterfall.update_layout(title="MOV Senaryosu Net Finansal Etki Kırılımı")
            st.plotly_chart(style_figure(fig_waterfall, height=370), use_container_width=True, theme=None)

    # ------------------------------------------------------------------
    # 5. DENEME PLANI (Görsel A/B Testi ve Test Süresi Planlayıcı)
    # ------------------------------------------------------------------
    elif section == "Deneme Planı":
        preset_name = st.selectbox("Hazır İş Senaryosu Seçin", list(AB_PRESETS.keys()), index=0)
        preset = AB_PRESETS[preset_name]
        st.caption(str(preset["desc"]))

        metric_options = ["Ciro", "Ortalama Puan", "Teslimat Süresi", "Gecikme Oranı"]
        default_metric_idx = metric_options.index(str(preset["metric"]))
        default_lift = int(preset["lift"])

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_label = st.selectbox("Ölçülecek Metrik", metric_options, index=default_metric_idx, key=f"ab_metric_{preset_name}")
        with c2:
            lift_pct_int = st.slider("Hedeflenen Değişim (%)", -30, 50, default_lift, step=1, key=f"ab_lift_{preset_name}")
        with c3:
            planned_n = st.number_input(
                "Planlanan Sipariş (Grup Başına)",
                min_value=50,
                max_value=200000,
                value=3000,
                step=250,
            )

        if lift_pct_int == 0:
            st.warning("Hedeflenen değişim %0 iken test büyüklüğü hesaplanamaz. 0'dan farklı bir oran seçin.")
        else:
            plan = compute_ab_plan(model, metric_label, lift_pct_int / 100.0, int(planned_n))
            if plan is not None:
                req_n = int(plan["required_n"])
                power_pct = plan["achieved_power"] * 100.0
                if power_pct >= 80:
                    power_status, power_tone = "Yeterli — Yayına alınabilir", "forest"
                elif power_pct >= 55:
                    power_status, power_tone = "Sınırda — Biraz daha süre gerekir", "accent"
                else:
                    power_status, power_tone = "Düşük — Gerçek fark kaçabilir", "crimson"

                base_txt = format_metric_value(metric_label, plan["baseline"])
                target_txt = format_metric_value(metric_label, plan["target"])
                delta_txt = format_metric_value(metric_label, plan["delta"], signed=True)
                req_weeks = plan["required_days"] / 7.0

                render_kpi_grid(
                    [
                        ("Mevcut → Hedef", f"{base_txt} → {target_txt}", f"Beklenen fark: {delta_txt}", ""),
                        ("Gerekli Minimum Sipariş", f"{req_n:,} / grup", f"Toplam {req_n * 2:,} sipariş (Kontrol + Test)", "forest"),
                        ("Tahmini Test Süresi", f"~{plan['required_days']:.0f} gün", f"Yaklaşık {req_weeks:.1f} hafta (günlük ~{plan['daily_rate']:.0f} sip.)", "accent"),
                        ("Seçilen Örneklemle Güvenilirlik", f"%{power_pct:.1f}", power_status, power_tone),
                    ]
                )

                st.plotly_chart(build_power_curve_chart(plan, int(planned_n)), use_container_width=True, theme=None)

                plain_note = (
                    f"Olist'in son aktif dönemdeki günlük ortalama <b>{plan['daily_rate']:.0f}</b> sipariş hızıyla, "
                    f"<b>{metric_label}</b> metriğinde <b>%{abs(lift_pct_int)}</b>'lik değişimi güvenilir biçimde (%80 güç, %95 güven) "
                    f"yakalamak için iki gruba toplam <b>{req_n * 2:,}</b> sipariş (~<b>{plan['required_days']:.0f} gün</b>) gerekiyor. "
                    f"Planladığınız grup başına <b>{int(planned_n):,}</b> sipariş (~{plan['planned_days']:.0f} gün) ile gerçek farkı yakalama şansı <b>%{power_pct:.1f}</b>."
                )
                render_fact_strip([("Bu Sonuç Ne Anlama Geliyor?", plain_note, power_tone)])

    # ------------------------------------------------------------------
    # 6. ERKEN UYARILAR (Gerçek Operasyon & Anomali Kontrol Merkezi)
    # ------------------------------------------------------------------
    elif section == "Erken Uyarılar":
        t1, t2 = st.columns(2)
        late_alarm_pct = t1.slider("Gecikme Alarm Eşiği (%)", min_value=5, max_value=30, value=12, step=1)
        score_alarm = t2.slider("Düşük Puan Alarm Eşiği", min_value=2.5, max_value=4.3, value=3.8, step=0.1)
        late_threshold = late_alarm_pct / 100.0

        state_sla = model["state_sla"]
        eligible_states = state_sla[state_sla["state_orders"] >= 100]
        alarm_states = eligible_states[
            (eligible_states["state_late_rate"] >= late_threshold) | (eligible_states["state_review"] <= score_alarm)
        ].copy()

        alarm_sellers = filtered_sellers[
            (filtered_sellers["seller_late_rate"] >= late_threshold) | (filtered_sellers["seller_review"] <= score_alarm)
        ].sort_values(["seller_late_rate", "seller_revenue"], ascending=[False, False]).copy()

        cats = model["category_level"]
        eligible_cats = cats[cats["category_orders"] >= 100]
        alarm_cats = eligible_cats[
            (eligible_cats["category_late_rate"] >= late_threshold) | (eligible_cats["category_review"] <= score_alarm)
        ].sort_values("category_review", ascending=True).copy()

        risk_revenue_sellers = float(alarm_sellers["seller_revenue"].sum()) if not alarm_sellers.empty else 0.0
        worst_state_txt = (
            f"En yüksek: {alarm_states.iloc[0]['customer_state']} (%{alarm_states.iloc[0]['state_late_rate'] * 100:.1f})"
            if not alarm_states.empty
            else "Eşik üstünde eyalet yok"
        )
        worst_cat_txt = (
            f"En düşük puan: {alarm_cats.iloc[0]['product_category_name_english']} ({alarm_cats.iloc[0]['category_review']:.2f})"
            if not alarm_cats.empty
            else "Eşik altında kategori yok"
        )

        render_kpi_grid(
            [
                ("Alarm Veren Eyalet", f"{len(alarm_states)} / {len(eligible_states)}", worst_state_txt, "crimson" if len(alarm_states) > 0 else "forest"),
                (f"Alarm Veren Satıcı (≥{min_seller_orders} sip.)", f"{len(alarm_sellers):,}", f"Risk altındaki ciro: R$ {risk_revenue_sellers:,.0f}", "crimson" if len(alarm_sellers) > 0 else "forest"),
                ("Sorunlu Kategori (≥100 sip.)", f"{len(alarm_cats)} / {len(eligible_cats)}", worst_cat_txt, "accent" if len(alarm_cats) > 0 else "forest"),
            ]
        )

        ch_left, ch_right = st.columns([1.1, 0.9])
        with ch_left:
            st.plotly_chart(build_monthly_anomaly_chart(model["monthly_trend"], late_threshold), use_container_width=True, theme=None)
        with ch_right:
            st.plotly_chart(build_state_sla_chart(state_sla, late_threshold), use_container_width=True, theme=None)

        tab_sellers, tab_states, tab_cats = st.tabs(
            [
                f"Satıcı Alarmları ({len(alarm_sellers)})",
                f"Eyalet Alarmları ({len(alarm_states)})",
                f"Kategori Alarmları ({len(alarm_cats)})",
            ]
        )

        with tab_sellers:
            if alarm_sellers.empty:
                st.info("Seçilen eşiklerde alarm veren satıcı bulunmuyor.")
            else:
                cols = ["seller_id", "seller_state", "seller_city", "seller_orders", "seller_revenue", "seller_late_rate", "seller_delivery_days", "seller_review"]
                st.dataframe(
                    translate_columns(alarm_sellers[cols].head(20)),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                        "Gecikme Oranı": st.column_config.NumberColumn(format="percent"),
                        "Ort. Teslim (Gün)": st.column_config.NumberColumn(format="%.1f"),
                        "Satıcı Puanı": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

        with tab_states:
            if alarm_states.empty:
                st.info("Seçilen eşiklerde alarm veren eyalet bulunmuyor.")
            else:
                cols = ["customer_state", "state_orders", "state_revenue", "state_late_rate", "state_delivery_days", "state_review"]
                st.dataframe(
                    translate_columns(alarm_states[cols]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                        "Gecikme Oranı": st.column_config.NumberColumn(format="percent"),
                        "Ort. Teslim (Gün)": st.column_config.NumberColumn(format="%.1f"),
                        "Ortalama Puan": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

        with tab_cats:
            if alarm_cats.empty:
                st.info("Seçilen eşiklerde alarm veren kategori bulunmuyor.")
            else:
                cols = ["product_category_name_english", "category_orders", "category_revenue", "category_late_rate", "category_review"]
                st.dataframe(
                    translate_columns(alarm_cats[cols]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Ciro (R$)": st.column_config.NumberColumn(format="R$ %.0f"),
                        "Gecikme Oranı": st.column_config.NumberColumn(format="percent"),
                        "Ortalama Puan": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

    # ------------------------------------------------------------------
    # 7. İYİLEŞTİRME FIRSATLARI
    # ------------------------------------------------------------------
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
            st.divider()
            churn_cutoff = st.slider("Geri kazanım listesi minimum kayıp riski", 0.30, 0.90, 0.55, step=0.05)
            recovered = (
                model["customer_level"]
                .query("segment == 'At Risk' and churn_risk >= @churn_cutoff")
                .sort_values("monetary", ascending=False)
                .head(12)
            )
            st.markdown("**Geri Kazanım Önceliği Yüksek `At Risk` Müşterileri**")
            if recovered.empty:
                st.info("Seçilen risk eşiğinde `At Risk` müşterisi bulunamadı.")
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
