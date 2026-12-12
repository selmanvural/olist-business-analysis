-- ============================================================================
-- Olist E-Ticaret Veri Analizi — PostgreSQL Sorgu Seti
-- Dashboard'daki temel KPI, RFM, Kohort, Satıcı SLA ve MOV analizlerinin
-- doğrudan ilişkisel veritabanı (PostgreSQL) karşılıklarını içerir.
-- ============================================================================


-- ----------------------------------------------------------------------------
-- 1. Aylık Ciro, Sipariş Hacmi, İptal ve Gecikme Trendi
-- Not: Çoklu ödeme satırlarını tekilleştirmek için ödemeler önce sipariş
--      bazında toplanır; gecikme oranı yalnızca teslim edilen siparişlerde ölçülür.
-- ----------------------------------------------------------------------------
WITH order_payments AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment
    FROM olist_order_payments_dataset
    GROUP BY order_id
),
order_reviews AS (
    SELECT
        order_id,
        AVG(review_score)::NUMERIC(10, 2) AS avg_review_score
    FROM olist_order_reviews_dataset
    GROUP BY order_id
)
SELECT
    DATE_TRUNC('month', o.order_purchase_timestamp)::DATE AS order_month,
    COUNT(DISTINCT o.order_id) AS total_orders,
    ROUND(SUM(p.total_payment)::NUMERIC, 2) AS total_revenue,
    ROUND(AVG(p.total_payment)::NUMERIC, 2) AS avg_order_value,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE o.order_status IN ('canceled', 'unavailable', 'invoiced', 'created'))
        / NULLIF(COUNT(*), 0),
        2
    ) AS cancel_rate_pct,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE o.order_status = 'delivered'
              AND o.order_delivered_customer_date IS NOT NULL
              AND o.order_delivered_customer_date > o.order_estimated_delivery_date
        )
        / NULLIF(
            COUNT(*) FILTER (
                WHERE o.order_status = 'delivered'
                  AND o.order_delivered_customer_date IS NOT NULL
            ),
            0
        ),
        2
    ) AS delivered_late_rate_pct,
    ROUND(AVG(r.avg_review_score)::NUMERIC, 2) AS avg_review_score
FROM olist_orders_dataset AS o
LEFT JOIN order_payments AS p ON p.order_id = o.order_id
LEFT JOIN order_reviews AS r ON r.order_id = o.order_id
GROUP BY 1
HAVING COUNT(DISTINCT o.order_id) >= 50
ORDER BY 1;


-- ----------------------------------------------------------------------------
-- 2. Kategori Bazlı Ciro, Sipariş ve Pazar Payı (Top 15)
-- ----------------------------------------------------------------------------
WITH category_metrics AS (
    SELECT
        COALESCE(t.product_category_name_english, p.product_category_name, 'Unknown') AS category,
        COUNT(DISTINCT oi.order_id) AS order_count,
        COUNT(*) AS item_count,
        COUNT(DISTINCT oi.seller_id) AS seller_count,
        ROUND(SUM(oi.price)::NUMERIC, 2) AS total_gmv,
        ROUND(SUM(oi.freight_value)::NUMERIC, 2) AS total_freight
    FROM olist_order_items_dataset AS oi
    LEFT JOIN olist_products_dataset AS p
        ON p.product_id = oi.product_id
    LEFT JOIN product_category_name_translation AS t
        ON t.product_category_name = p.product_category_name
    GROUP BY 1
)
SELECT
    category,
    order_count,
    item_count,
    seller_count,
    total_gmv,
    ROUND(100.0 * total_gmv / NULLIF(SUM(total_gmv) OVER (), 0), 2) AS revenue_share_pct,
    ROUND(100.0 * total_freight / NULLIF(total_gmv, 0), 2) AS freight_to_gmv_pct
FROM category_metrics
ORDER BY total_gmv DESC
LIMIT 15;


-- ----------------------------------------------------------------------------
-- 3. Tekil Müşteri Bazlı (customer_unique_id) RFM Segmentasyonu
-- Not: Referans tarihi, son aylardaki iptal/eksik kayıtların kayma yaratmaması
--      için teslim edilen son sipariş tarihinden (+1 gün) hesaplanır.
-- ----------------------------------------------------------------------------
WITH reference_point AS (
    SELECT MAX(order_purchase_timestamp) + INTERVAL '1 day' AS analysis_date
    FROM olist_orders_dataset
    WHERE order_status = 'delivered'
      AND order_delivered_customer_date IS NOT NULL
),
order_payments AS (
    SELECT
        order_id,
        SUM(payment_value) AS payment_value
    FROM olist_order_payments_dataset
    GROUP BY order_id
),
customer_rfm AS (
    SELECT
        c.customer_unique_id,
        COUNT(DISTINCT o.order_id) AS frequency,
        ROUND(SUM(COALESCE(p.payment_value, 0))::NUMERIC, 2) AS monetary,
        GREATEST(
            0,
            EXTRACT(DAY FROM (rp.analysis_date - MAX(o.order_purchase_timestamp)))::INT
        ) AS recency_days
    FROM olist_orders_dataset AS o
    JOIN olist_customers_dataset AS c ON c.customer_id = o.customer_id
    LEFT JOIN order_payments AS p ON p.order_id = o.order_id
    CROSS JOIN reference_point AS rp
    GROUP BY c.customer_unique_id, rp.analysis_date
),
segmented AS (
    SELECT
        *,
        CASE
            WHEN frequency >= 2 AND recency_days <= 90  THEN 'Champions'
            WHEN frequency >= 2 AND recency_days <= 180 THEN 'Loyal'
            WHEN frequency = 1  AND recency_days <= 45  THEN 'New'
            WHEN frequency = 1  AND recency_days > 180  THEN 'Hibernating'
            ELSE 'At Risk'
        END AS rfm_segment
    FROM customer_rfm
)
SELECT
    rfm_segment,
    COUNT(*) AS customer_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS customer_share_pct,
    ROUND(AVG(recency_days)::NUMERIC, 1) AS avg_recency_days,
    ROUND(AVG(frequency)::NUMERIC, 2) AS avg_orders,
    ROUND(AVG(monetary)::NUMERIC, 2) AS avg_monetary,
    ROUND(SUM(monetary)::NUMERIC, 2) AS total_segment_revenue
FROM segmented
GROUP BY rfm_segment
ORDER BY customer_count DESC;


-- ----------------------------------------------------------------------------
-- 4. Aylık Kohort Tutundurma (Cohort Retention) Analizi
-- ----------------------------------------------------------------------------
WITH customer_orders AS (
    SELECT
        c.customer_unique_id,
        DATE_TRUNC('month', o.order_purchase_timestamp)::DATE AS order_month
    FROM olist_orders_dataset AS o
    JOIN olist_customers_dataset AS c ON c.customer_id = o.customer_id
),
first_purchase AS (
    SELECT
        customer_unique_id,
        MIN(order_month) AS cohort_month
    FROM customer_orders
    GROUP BY customer_unique_id
),
cohort_activity AS (
    SELECT
        fp.cohort_month,
        (
            (EXTRACT(YEAR FROM co.order_month) - EXTRACT(YEAR FROM fp.cohort_month)) * 12
            + (EXTRACT(MONTH FROM co.order_month) - EXTRACT(MONTH FROM fp.cohort_month))
        )::INT AS period_month,
        COUNT(DISTINCT co.customer_unique_id) AS active_customers
    FROM customer_orders AS co
    JOIN first_purchase AS fp ON fp.customer_unique_id = co.customer_unique_id
    GROUP BY 1, 2
),
cohort_sizes AS (
    SELECT
        cohort_month,
        active_customers AS cohort_size
    FROM cohort_activity
    WHERE period_month = 0
      AND active_customers >= 50
)
SELECT
    ca.cohort_month,
    cs.cohort_size,
    ca.period_month,
    ca.active_customers,
    ROUND(100.0 * ca.active_customers / cs.cohort_size, 2) AS retention_rate_pct
FROM cohort_activity AS ca
JOIN cohort_sizes AS cs ON cs.cohort_month = ca.cohort_month
WHERE ca.period_month BETWEEN 1 AND 6
ORDER BY ca.cohort_month, ca.period_month;


-- ----------------------------------------------------------------------------
-- 5. Teslimat Gecikmesinin Müşteri Memnuniyet Puanına Etkisi
-- Not: Yorum bırakılmamış siparişler (NULL) ortalama hesabına 0 olarak katılmaz.
-- ----------------------------------------------------------------------------
WITH order_reviews AS (
    SELECT
        order_id,
        AVG(review_score) AS review_score
    FROM olist_order_reviews_dataset
    GROUP BY order_id
)
SELECT
    CASE
        WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date
            THEN 'Geciken Teslimat'
        ELSE 'Zamanında Teslimat'
    END AS delivery_status,
    COUNT(DISTINCT o.order_id) AS delivered_orders,
    COUNT(r.review_score) AS reviewed_orders,
    ROUND(AVG(r.review_score)::NUMERIC, 2) AS avg_review_score,
    ROUND(
        AVG(
            EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0
        )::NUMERIC,
        2
    ) AS avg_delivery_days,
    ROUND(
        PERCENTILE_CONT(0.5) WITHIN GROUP (
            ORDER BY EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0
        )::NUMERIC,
        2
    ) AS median_delivery_days
FROM olist_orders_dataset AS o
LEFT JOIN order_reviews AS r ON r.order_id = o.order_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
GROUP BY 1;


-- ----------------------------------------------------------------------------
-- 6. Satıcı SLA Performansı ve Riskli Satıcılar (Minimum 20 Sipariş)
-- Not: Çok kalemli siparişlerin gecikme ve puan hesabını şişirmemesi için
--      SLA ve puan metrikleri tekil (seller_id, order_id) çiftlerinden üretilir.
-- ----------------------------------------------------------------------------
WITH order_reviews AS (
    SELECT
        order_id,
        AVG(review_score) AS review_score
    FROM olist_order_reviews_dataset
    GROUP BY order_id
),
seller_item_totals AS (
    SELECT
        seller_id,
        COUNT(DISTINCT order_id) AS total_orders,
        COUNT(*) AS total_items,
        ROUND(SUM(price)::NUMERIC, 2) AS total_gmv,
        ROUND(SUM(freight_value)::NUMERIC, 2) AS total_freight
    FROM olist_order_items_dataset
    GROUP BY seller_id
),
seller_order_sla AS (
    SELECT DISTINCT
        oi.seller_id,
        o.order_id,
        CASE
            WHEN o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
                THEN CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1.0 ELSE 0.0 END
            ELSE NULL
        END AS is_late,
        CASE
            WHEN o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
                THEN EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0
            ELSE NULL
        END AS delivery_days,
        r.review_score
    FROM olist_order_items_dataset AS oi
    JOIN olist_orders_dataset AS o ON o.order_id = oi.order_id
    LEFT JOIN order_reviews AS r ON r.order_id = o.order_id
),
seller_sla_agg AS (
    SELECT
        seller_id,
        ROUND(100.0 * AVG(is_late)::NUMERIC, 2) AS late_rate_pct,
        ROUND(AVG(delivery_days)::NUMERIC, 2) AS avg_delivery_days,
        ROUND(AVG(review_score)::NUMERIC, 2) AS avg_review_score
    FROM seller_order_sla
    GROUP BY seller_id
)
SELECT
    s.seller_id,
    UPPER(s.seller_state) AS seller_state,
    INITCAP(s.seller_city) AS seller_city,
    it.total_orders,
    it.total_gmv,
    sla.late_rate_pct,
    sla.avg_delivery_days,
    sla.avg_review_score
FROM seller_item_totals AS it
JOIN olist_sellers_dataset AS s ON s.seller_id = it.seller_id
LEFT JOIN seller_sla_agg AS sla ON sla.seller_id = it.seller_id
WHERE it.total_orders >= 20
ORDER BY sla.late_rate_pct DESC NULLS LAST, it.total_orders DESC
LIMIT 15;


-- ----------------------------------------------------------------------------
-- 7. Minimum Sepet Tutarı (MOV) Altındaki Siparişlerin Katkı Marjı Simülasyonu
-- Parametreler: MOV = R$ 50, Komisyon = %12, Sipariş Başı Ops. Maliyeti = R$ 5,
--               Sepet Tamamlama (Upsell) Oranı = %20
-- ----------------------------------------------------------------------------
WITH params AS (
    SELECT
        50.0::NUMERIC AS mov_threshold,
        0.12::NUMERIC AS take_rate,
        5.00::NUMERIC AS ops_cost_per_order,
        0.20::NUMERIC AS upsell_conversion
),
order_gmv AS (
    SELECT
        order_id,
        SUM(price) AS gmv
    FROM olist_order_items_dataset
    GROUP BY order_id
),
sub_mov AS (
    SELECT
        COUNT(*) AS sub_mov_orders,
        SUM(gmv) AS sub_mov_gmv,
        AVG(gmv) AS avg_sub_mov_gmv
    FROM order_gmv, params
    WHERE gmv < params.mov_threshold
)
SELECT
    sm.sub_mov_orders,
    ROUND(sm.avg_sub_mov_gmv::NUMERIC, 2) AS avg_sub_mov_gmv,
    ROUND((sm.sub_mov_gmv * p.take_rate - sm.sub_mov_orders * p.ops_cost_per_order)::NUMERIC, 2) AS current_net_margin,
    ROUND((FLOOR(sm.sub_mov_orders * p.upsell_conversion) * (p.mov_threshold - sm.avg_sub_mov_gmv) * p.take_rate)::NUMERIC, 2) AS extra_upsell_commission,
    ROUND(((sm.sub_mov_orders - FLOOR(sm.sub_mov_orders * p.upsell_conversion)) * p.ops_cost_per_order)::NUMERIC, 2) AS saved_ops_cost,
    ROUND(((sm.sub_mov_orders - FLOOR(sm.sub_mov_orders * p.upsell_conversion)) * sm.avg_sub_mov_gmv * p.take_rate)::NUMERIC, 2) AS lost_commission,
    ROUND(
        (
            FLOOR(sm.sub_mov_orders * p.upsell_conversion) * (p.mov_threshold - sm.avg_sub_mov_gmv) * p.take_rate
            + (sm.sub_mov_orders - FLOOR(sm.sub_mov_orders * p.upsell_conversion)) * p.ops_cost_per_order
            - (sm.sub_mov_orders - FLOOR(sm.sub_mov_orders * p.upsell_conversion)) * sm.avg_sub_mov_gmv * p.take_rate
        )::NUMERIC,
        2
    ) AS projected_net_impact
FROM sub_mov AS sm
CROSS JOIN params AS p;
