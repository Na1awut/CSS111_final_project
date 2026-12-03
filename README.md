# SET50 Stock Trend Prediction (LightGBM + Stationary Technical Indicators)

โปรเจกต์ Machine Learning สำหรับทำนายเทรนด์ราคาหุ้นไทย (SET50) ล่วงหน้า **1 วันทำการ (1D)** และ **1 สัปดาห์ทำการ (5D)** เป็น 3 คลาส (`Down / Sideways / Up`) โดยใช้ **Stationary Technical Indicators** (Multi-EMA 5/10/20/50/200, RSI 7/14, MACD, ADX, ATR%, Bollinger Bands, Volume) แทนราคาดิบ และประเมินผลด้วย **Purged Walk-Forward Cross-Validation** (ไม่มี Data Leakage)

## โครงสร้างไฟล์

- `features.py` — คำนวณ 26 Stationary Technical Indicators ด้วย `numpy`/`pandas`
- `labeling.py` — สร้างเฉลยเทรนด์ 3 คลาสตามความผันผวน (`ATR%`)
- `run_exam.py` — สคริปต์รันทดสอบโมเดลกับไฟล์ข้อสอบ (Unseen Test Set) หรือทำนายหุ้นรายตัว
- `data/daily_history/` — ข้อมูลราคาหุ้น SET50 ย้อนหลัง 49 ตัว (`2023-09-21` ถึง `2026-11-06`)
- `data/exam_test_1d.csv`, `data/exam_test_5d.csv` — ไฟล์ข้อสอบ Unseen Test Set (`2026-09-01` เป็นต้นไป โมเดลไม่เคยเห็นระหว่างเทรน)
- `models/` — โมเดล LightGBM ที่เทรนแล้ว (`lgbm_trend_1d.txt`, `lgbm_trend_5d.txt`, `model_meta.json`)
- `reports/` — กราฟ Confusion Matrix, Walk-Forward Scores, Feature Importance, Equity Curve และ `summary.md`

## วิธีรันทดสอบ (สำหรับอาจารย์)

```bash
pip install -r requirements.txt

# 1. รันตรวจข้อสอบ (Unseen Test Set ทั้ง 1D และ 5D)
python run_exam.py

# 2. ลองทำนายเทรนด์ล่าสุดของหุ้นรายตัว (เช่น AOT, PTT, ADVANC)
python run_exam.py --symbol AOT
```
