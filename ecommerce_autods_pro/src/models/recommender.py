"""Çapraz satış: birliktelik kuralları (FP-Growth) ve ürün tabanlı işbirlikçi filtreleme.

Değerlendirme zamansaldır: kurallar ve benzerlikler eğitim döneminde öğrenilir,
sonraki dönemdeki gerçek satın almalarla karşılaştırılır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy import sparse
from sklearn.preprocessing import normalize


def _basket_matrix(sales: pd.DataFrame, min_item_support: float) -> pd.DataFrame:
    pairs = sales[["fatura_no", "stok_kodu"]].drop_duplicates()
    n_baskets = pairs["fatura_no"].nunique()
    counts = pairs["stok_kodu"].value_counts()
    keep = counts[counts >= min_item_support * n_baskets].index
    pairs = pairs[pairs["stok_kodu"].isin(keep)]
    matrix = pd.crosstab(pairs["fatura_no"], pairs["stok_kodu"]).astype(bool)
    return matrix.reindex(pd.Index(sales["fatura_no"].unique()), fill_value=False)


def mine_rules(sales: pd.DataFrame, min_support: float = 0.01, min_confidence: float = 0.3,
               max_len: int = 3) -> tuple[pd.DataFrame, dict]:
    """FP-Growth ile sık ürün kümeleri ve lift >= 1 olan kurallar."""
    matrix = _basket_matrix(sales, min_support)
    itemsets = fpgrowth(matrix, min_support=min_support, use_colnames=True, max_len=max_len)
    info = {"sepet_sayisi": int(len(matrix)), "urun_sayisi": int(matrix.shape[1]),
            "sik_kume_sayisi": int(len(itemsets)), "min_destek": min_support, "min_guven": min_confidence}
    if itemsets.empty:
        return pd.DataFrame(), info
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= 1].copy()
    rules["oncul"] = rules["antecedents"].map(lambda s: " + ".join(sorted(s)))
    rules["ardil"] = rules["consequents"].map(lambda s: " + ".join(sorted(s)))
    rules = rules.rename(columns={"support": "destek", "confidence": "guven"})[
        ["oncul", "ardil", "destek", "guven", "lift", "antecedents", "consequents"]]
    info["kural_sayisi"] = int(len(rules))
    return rules.sort_values("lift", ascending=False).reset_index(drop=True), info


def validate_rules(rules: pd.DataFrame, test_sales: pd.DataFrame, top_n: int = 200) -> dict:
    """Eğitimde bulunan kuralların güveni sonraki dönemde de geçerli mi?"""
    if rules.empty:
        return {"n": 0}
    baskets = test_sales.groupby("fatura_no")["stok_kodu"].agg(set)
    rows = []
    for _, rule in rules.head(top_n).iterrows():
        ante, cons = set(rule["antecedents"]), set(rule["consequents"])
        has_ante = baskets.map(lambda b: ante <= b)
        n_ante = int(has_ante.sum())
        if n_ante < 20:
            continue
        rows.append({"egitim_guven": rule["guven"],
                     "test_guven": float(baskets[has_ante].map(lambda b: cons <= b).mean())})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"n": 0}
    return {"n": int(len(frame)), "egitim_guven_ort": float(frame["egitim_guven"].mean()),
            "test_guven_ort": float(frame["test_guven"].mean()),
            "korelasyon": float(frame["egitim_guven"].corr(frame["test_guven"], method="spearman"))}


def evaluate_recommenders(train: pd.DataFrame, test: pd.DataFrame, k: int = 10, min_item_customers: int = 5) -> dict:
    """Ürün tabanlı CF ile popülerlik referansını, test dönemindeki YENİ ürün alımlarında karşılaştırır."""
    train = train[train["musteri_id"].notna()]
    test = test[test["musteri_id"].notna()]
    item_counts = train.groupby("stok_kodu")["musteri_id"].nunique()
    items = item_counts[item_counts >= min_item_customers].index
    train = train[train["stok_kodu"].isin(items)]
    cust_index = pd.Index(train["musteri_id"].unique())
    item_index = pd.Index(items)
    rows = cust_index.get_indexer(train["musteri_id"])
    cols = item_index.get_indexer(train["stok_kodu"])
    matrix = sparse.csr_matrix((np.ones(len(train), dtype=np.float32), (rows, cols)),
                               shape=(len(cust_index), len(item_index)))
    matrix.data[:] = 1.0
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    item_norm = normalize(matrix.T.tocsr(), axis=1)
    similarity = (item_norm @ item_norm.T).tolil()
    similarity.setdiag(0)
    similarity = similarity.tocsr()
    popularity = np.asarray(matrix.sum(axis=0)).ravel()
    pop_order = np.argsort(-popularity)

    test_items = test[test["stok_kodu"].isin(items)].groupby("musteri_id")["stok_kodu"].agg(set)
    hits = {"cf": [], "pop": []}
    precision = {"cf": [], "pop": []}
    for customer, bought in test_items.items():
        pos = cust_index.get_indexer([customer])[0]
        if pos < 0:
            continue
        seen = matrix[pos].indices
        new_items = {i for i in item_index.get_indexer(list(bought)) if i >= 0} - set(seen)
        if not new_items:
            continue
        scores = np.asarray(similarity[seen].sum(axis=0)).ravel()
        scores[seen] = -np.inf
        cf_top = np.argpartition(-scores, k)[:k]
        seen_set = set(seen)
        pop_top = [i for i in pop_order[: k + len(seen_set)] if i not in seen_set][:k]
        for name, top in (("cf", cf_top), ("pop", pop_top)):
            n_hit = len(new_items & set(int(i) for i in top))
            hits[name].append(n_hit > 0)
            precision[name].append(n_hit / k)
    n = len(hits["cf"])
    return {
        "k": k, "degerlendirilen_musteri": n, "urun_sayisi": int(len(item_index)),
        "cf_isabet_orani": float(np.mean(hits["cf"])) if n else float("nan"),
        "pop_isabet_orani": float(np.mean(hits["pop"])) if n else float("nan"),
        "cf_precision": float(np.mean(precision["cf"])) if n else float("nan"),
        "pop_precision": float(np.mean(precision["pop"])) if n else float("nan"),
        "cf_hits": [bool(h) for h in hits["cf"]], "pop_hits": [bool(h) for h in hits["pop"]],
    }
