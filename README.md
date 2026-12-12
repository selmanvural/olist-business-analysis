# Olist E-Ticaret Veri Analizi ve Karar Destek Paneli

[![Canlı Paneli Aç](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://olist-analytics-selman.streamlit.app/)

> **Canlı Etkileşimli Panel:** https://olist-analytics-selman.streamlit.app/

Brezilya merkezli [Olist E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) içindeki 8 ilişkisel tabloyu (99.441 sipariş, 96.096 tekil müşteri, 3.095 satıcı) Python ve SQL ile temizleyip birleştirerek oluşturduğum interaktif veri analizi ve karar destek uygulaması.

Proje yalnızca geçmiş satışları özetlemek yerine; **tekil müşteri tutundurma (kohort + RFM)**, **satıcı teslimat SLA analizi**, **Minimum Sepet Tutarı (MOV) finansal senaryo simülasyonu** ve **A/B testi örneklem/güç planlaması** modüllerini tek arayüzde birleştirir.

---

## Öne Çıkan Analiz Bulguları

| Metrik | Değer | Not |
|---|---|---|
| Toplam Sipariş / Tekil Müşteri | **99.441** / **96.096** | `customer_unique_id` üzerinden tekilleştirildi |
| Toplam Ödeme Cirosu / Ortalama Sepet | **R$ 16.009.016** / **R$ 160,99** | Çoklu ödeme kayıtları sipariş bazında toplandı |
| Tekrar Satın Alma Oranı | **%3,12** (2.997 müşteri) | Kohortlarda 1. ay tutundurma oranı %0,23–%0,72 bandında |
| Teslimat Gecikme Oranı | **%8,11** | Yalnızca teslim edilen 96.470 sipariş üzerinden ölçüldü |
| Ortalama Müşteri Puanı | **4,09 / 5** | Yorum bırakılmamış 768 sipariş `NULL` olarak hariç tutuldu |
| Gecikmenin Puan Etkisi | **4,29 → 2,57** (-1,72 puan) | Zamanında teslimat ort. 10,9 gün, geciken teslimat 31,4 gün |

- **Teslimat gecikmesi müşteri memnuniyetini en sert düşüren faktör:** Zamanında teslim edilen siparişlerde ortalama puan **4,29** iken, tahmini tarihi aşan siparişlerde **2,57**'ye düşüyor.
- **Müşteri tabanı ağırlıklı tek siparişli:** Tekil müşterilerin %57,8'i `Hibernating` (55.541), %30,4'ü `At Risk` (29.209) segmentinde; yakın dönemde tekrar sipariş veren `Champions` (671) ve `Loyal` (652) grupları küçük ama yüksek değerli.
- **Gelir ilk birkaç kategoride yoğunlaşıyor:** Ciroda ilk üç kategori `health_beauty` (R$ 1,26M), `watches_gifts` (R$ 1,21M) ve `bed_bath_table` (R$ 1,04M).
- **Düşük tutarlı siparişlerde operasyon maliyeti baskısı:** R$ 50 altındaki **29.393** sipariş (ort. R$ 31,82), %12 komisyon ve sipariş başı R$ 5 operasyon maliyeti varsayımıyla mevcut durumda **R$ -34.717** katkı marjı üretiyor; %20 sepet tamamlama oranında MOV politikası net **+R$ 40.595** iyileşme sağlıyor.

---

## Panel Ekran Görüntüleri

### 1. Genel Bakış, Aylık Satış Trendi & Ödeme Kırılımı
![Genel Bakış ve KPI Kartları](assets/01_overview.png)
![Kategoriler ve Ödeme Yöntemi Dağılımı](assets/02_trends_categories.png)

### 2. Kohort Tutundurma & RFM Segmentasyonu
![Aylık Kohort Tutundurma Matrisi](assets/03_cohort_retention.png)

### 3. Operasyon & Satıcı SLA Performansı
![Teslimat ve Satıcı Performansı](assets/04_operations_sla.png)

### 4. Minimum Sepet Tutarı (MOV) Finansal Senaryo Simülasyonu
![MOV Senaryo Simülasyonu](assets/05_mov_scenario.png)

### 5. A/B Testi Örneklem & Süre Planlayıcı (Güç Eğrisi)
![A/B Testi ve Güç Eğrisi](assets/06_ab_power_planner.png)

### 6. Operasyonel Anomali & Eyalet/Satıcı SLA Alarmları
![Operasyonel Anomali ve SLA Alarmları](assets/07_anomaly_alerts.png)

---

## Uygulama Modülleri

1. **Kısa Özet:** Tarih aralığına göre güncellenen 6 ana KPI, dinamik bulgu kartları, aylık ciro & sipariş trendi, en güçlü 10 kategori ve ödeme yöntemi / taksit dağılımı.
2. **Müşteri Kaybı:** İlk sipariş sonrası 1–12. ayları kapsayan kohort tutundurma ısı haritası, Olist'in düşük tekrar satın alma yapısına göre kalibre edilmiş RFM segmentasyonu ve yüksek harcamalı riskli müşteri önceliklendirmesi.
3. **Operasyon:** Zamanında vs. geciken teslimat puan karşılaştırması, minimum sipariş eşiği uygulanmış satıcı SLA dağılım grafiği (küçük örneklem yanlılığına karşı) ve p50 / p75 / p90 teslimat süreleri.
4. **Senaryo (What-If):** Minimum sepet tutarı (MOV), sepet tamamlama oranı (upsell), komisyon oranı ve sipariş başı operasyon maliyeti parametreleriyle net kâr/zarar şelale (waterfall) analizi.
5. **Deneme Planı (A/B Test):** Hazır iş senaryoları, Olist'in son aktif dönem günlük sipariş hızına (~220 sipariş/gün) göre tahmini test süresi (gün/hafta) ve interaktif istatistiksel güç eğrisi.
6. **Erken Uyarılar:** Ayarlanabilir gecikme (%) ve düşük puan eşikleriyle aylık kriz anomali grafiği (Şubat–Mart 2018 gecikme krizi dahil), eyalet bazlı SLA alarm grafiği ve risk altındaki ciroyu gösteren satıcı / eyalet / kategori alarm listeleri.
7. **İyileştirme Fırsatları:** Yüksek potansiyelli satıcı ve kategori skorlaması ile geri kazanım önceliği yüksek `At Risk` müşteri listesi.

---

## SQL Karşılıkları

Paneldeki temel KPI, kategori pazar payı, tekil müşteri RFM segmentasyonu, aylık kohort tutundurma, teslimat gecikmesi–puan ilişkisi, satıcı SLA performansı ve MOV katkı marjı analizlerinin doğrudan ilişkisel veritabanı sorguları [`sql/analysis_queries.sql`](sql/analysis_queries.sql) dosyasında yer alır (PostgreSQL sözdizimi).

---

## Proje Yapısı

```text
.
├── dashboard.py                # Streamlit + Plotly karar destek uygulaması
├── requirements.txt            # Python bağımlılıkları
├── .streamlit/
│   └── config.toml             # Açık tema yapılandırması
├── data/                       # Zstd sıkıştırmalı 8 Parquet veri dosyası (~22.9 MB)
├── sql/
│   └── analysis_queries.sql    # Tüm temel analizlerin PostgreSQL sorguları
└── assets/                     # Canlı uygulamadan alınmış ekran görüntüleri
```

---

## Yerel Kurulum ve Çalıştırma

Uygulama `data/` klasöründeki sıkıştırılmış `.parquet` dosyalarıyla doğrudan çalışır (ek veri indirme gerekmez).

```bash
git clone https://github.com/selmanvural/olist-business-analysis.git
cd olist-business-analysis

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run dashboard.py
```

---

## Kullanılan Teknolojiler

- **Python:** Pandas, NumPy, PyArrow (Parquet)
- **Görselleştirme & Arayüz:** Streamlit, Plotly
- **SQL:** PostgreSQL (CTE, Window Functions, `FILTER`, `PERCENTILE_CONT`)
