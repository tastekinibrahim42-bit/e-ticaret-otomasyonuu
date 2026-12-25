import numpy as np
import pandas as pd
import pytest

from src.analytics import eda
from src.analytics.stats import bootstrap_ci, correlation, describe_numeric, kruskal_test, strength_label
from src.models import anomaly, churn, recommender, rfm
from src.pricing import elasticity
from src.pricing.autods_engine import AutoDSEngine


def test_correlation_matches_scipy_and_handles_small_samples():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=200))
    y = x * 0.5 + rng.normal(size=200)
    res = correlation(x, y)
    assert res["yeterli"] and res["ci_low"] < res["r"] < res["ci_high"] and 0.2 < res["r"] < 0.7
    assert correlation(x.head(5), y.head(5))["yeterli"] is False
    assert correlation(pd.Series([1] * 50), y.head(50))["yeterli"] is False
    perfect = correlation(pd.Series(range(50)), pd.Series(range(50)))
    assert perfect["r"] == pytest.approx(1.0, abs=1e-5)


def test_describe_kruskal_bootstrap_labels():
    d = describe_numeric(pd.Series([1, 2, 3, 4, 100]))
    assert d["n"] == 5 and d["medyan"] == 3 and d["ortalama"] == 22 and d["carpiklik"] > 1
    df = pd.DataFrame({"v": list(range(30)) + list(range(100, 130)), "g": ["a"] * 30 + ["b"] * 30})
    k = kruskal_test(df, "v", "g")
    assert k["yeterli"] and k["p"] < 0.001 and 0 < k["epsilon2"] <= 1
    assert kruskal_test(df[df["g"] == "a"], "v", "g")["yeterli"] is False
    low, high = bootstrap_ci(np.arange(100))
    assert low < 49.5 < high
    assert strength_label(0.05).startswith("yok") and strength_label(-0.6) == "güçlü"


def test_number_format_is_turkish():
    assert eda.num(1234567) == "1.234.567" and eda.num(1234.5) == "1.234,50" and eda.pct(0.1234) == "%12,3"
    assert eda.num(float("nan")) == "-"


def test_rfm_hand_checked(toy_sales):
    table = rfm.compute_rfm(toy_sales, reference_date=pd.Timestamp("2012-01-01"))
    row = table[table["musteri_id"] == 1].iloc[0]
    mine = toy_sales[toy_sales["musteri_id"] == 1]
    assert row["frequency"] == mine["fatura_no"].nunique()
    assert row["monetary"] == pytest.approx(mine["tutar"].sum())
    assert row["recency"] == (pd.Timestamp("2012-01-01") - mine["tarih"].max()).days
    assert set(table["segment"]) <= set(rfm.SEGMENT_ORDER)
    assert rfm.assign_segment(5, 5, 5) == "Şampiyonlar" and rfm.assign_segment(1, 1, 1) == "Kayıp / Uyuyan"
    clustered, summary, info = rfm.fit_clusters(table, 3)
    assert clustered["kume"].nunique() == 3 and summary["musteri_sayisi"].sum() == len(table) and -1 <= info["silhouette"] <= 1


def test_churn_snapshot_has_no_leakage(toy_sales):
    cutoff = pd.Timestamp("2011-06-01")
    snap = churn.build_snapshot(toy_sales, None, cutoff, 90)
    before = toy_sales[toy_sales["tarih"] < cutoff]
    # Öznitelikler yalnız kesim öncesinden: kesim sonrasını değiştirmek öznitelikleri değiştirmemeli
    tampered = toy_sales.copy()
    tampered.loc[tampered["tarih"] >= cutoff, "tutar"] *= 1000
    snap2 = churn.build_snapshot(tampered, None, cutoff, 90)
    pd.testing.assert_frame_equal(snap[churn.FEATURES], snap2[churn.FEATURES])
    assert snap["monetary"].sum() == pytest.approx(before[before["musteri_id"].isin(snap["musteri_id"])]["tutar"].sum())
    future_buyers = set(toy_sales[(toy_sales["tarih"] >= cutoff) & (toy_sales["tarih"] < cutoff + pd.Timedelta(days=90))]["musteri_id"])
    assert all((row.churn == 0) == (row.musteri_id in future_buyers) for row in snap.itertuples())


def test_anomaly_flags_expected_share(toy_sales):
    behavior = anomaly.build_behavior(toy_sales)
    out, summary = anomaly.detect(behavior, contamination=0.1)
    assert len(out) == toy_sales["musteri_id"].nunique()
    assert summary["iso_anomali"] <= len(out) * 0.25 and 0 <= summary["jaccard"] <= 1
    assert set(out["durum"]) <= {"Olağan", "Yalnız Isolation Forest", "Yalnız Autoencoder", "İki yöntem de olağandışı"}


def test_rules_and_elasticity():
    baskets = pd.DataFrame({"fatura_no": [f"F{i}" for i in range(100) for _ in range(2)],
                            "stok_kodu": [c for i in range(100) for c in (("A", "B") if i < 60 else ("C", "D"))]})
    rules, info = recommender.mine_rules(baskets, min_support=0.1, min_confidence=0.5)
    ab = rules[(rules["oncul"] == "A") & (rules["ardil"] == "B")].iloc[0]
    assert ab["destek"] == pytest.approx(0.6) and ab["guven"] == pytest.approx(1.0) and ab["lift"] == pytest.approx(1 / 0.6)
    assert info["sepet_sayisi"] == 100

    weeks = pd.date_range("2011-01-03", periods=30, freq="W-MON")
    price = np.linspace(1.0, 2.0, 30)
    weekly = pd.DataFrame({"stok_kodu": "X", "hafta": weeks, "fiyat": price, "adet": 100 * price ** -2.0})
    est = elasticity.estimate_elasticities(weekly)
    assert est.iloc[0]["esneklik"] == pytest.approx(-2.0, abs=1e-6)
    scen = elasticity.revenue_scenarios(est, changes=(-0.1,))
    assert scen.iloc[0]["medyan_gelir_etkisi"] == pytest.approx(0.9 ** -1 - 1)
    assert elasticity.recommend_direction(-2.0, 0.01).startswith("Fiyat düşürmek")
    assert elasticity.recommend_direction(-2.0, 0.5).startswith("Belirsiz")


def test_legacy_pricing_engine_still_works():
    demo = pd.read_csv("data/synthetic/simulated_products.csv") if __import__("os").path.exists("data/synthetic/simulated_products.csv") \
        else pytest.skip("demo yok")
    out = AutoDSEngine().evaluate_catalog(demo)
    assert (out["recommended_price"] >= out["min_viable_price"] - 0.01).all()
    assert set(out["source_mode"]) == {"simulated"}
