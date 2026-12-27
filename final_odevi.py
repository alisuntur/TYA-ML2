"""Makine Öğrenmesi Final Ödevi: sentetik müşteri ayrılma tahmini.

pandas ve scikit-learn ile veri inceleme, ön işleme, özellik mühendisliği,
özellik seçimi, model karşılaştırma, çapraz doğrulama ve Grid Search yapılır.
Çalıştırma: py -m pip install -r requirements.txt; py final_odevi.py
CSV dosyası bu dosyayla aynı klasörde olmalıdır.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "musteri_ayrilma_odev_verisi.csv"


def make_features(frame):
    """Yalnızca mevcut girdi sütunlarından iki anlamlı özellik üret."""
    out = frame.copy()
    out["abonelik_yili"] = out["abonelik_suresi_ay"] / 12
    # Eksik destek sayısı eksik kalır ve eğitimde imputasyonla doldurulur.
    out["destek_talebi_var_mi"] = (out["destek_talebi_sayisi"] > 0).astype(float)
    out.loc[out["destek_talebi_sayisi"].isna(), "destek_talebi_var_mi"] = np.nan
    return out


def show_metrics(y_true, y_pred):
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.3f}")


def main():
    df = pd.read_csv(DATA_PATH)
    required = {"musteri_id", "yas", "gelir", "abonelik_suresi_ay",
                "destek_talebi_sayisi", "sehir", "uyelik_tipi", "churn"}
    if not required.issubset(df.columns):
        raise ValueError(f"Eksik sütunlar: {sorted(required - set(df.columns))}")
    if df["churn"].isna().any() or set(df["churn"].unique()) != {0, 1}:
        raise ValueError("churn sütunu eksiksiz ve yalnızca 0/1 içermelidir.")

    print("Problem: İkili sınıflandırma (0=kalır, 1=ayrılır). Veri: sentetik.")
    print("\nİlk beş satır:\n", df.head().to_string(index=False))
    print("\nBoyut:", df.shape)
    print("\nVeri tipleri:\n", df.dtypes.to_string())
    print("\nSayısal özet:\n", df.describe().to_string())
    print("\nEksik değerler:\n", df.isna().sum().to_string())
    print("\nHedef dağılımı:\n", df["churn"].value_counts().sort_index().to_string())

    X = make_features(df.drop(columns=["musteri_id", "churn"]))
    y = df["churn"]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    print(f"\nTrain/validation/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")

    numeric = ["yas", "gelir", "abonelik_suresi_ay", "destek_talebi_sayisi",
               "abonelik_yili", "destek_talebi_var_mi"]
    categorical = ["sehir", "uyelik_tipi"]

    # Aykırılık yalnızca eğitim kümesinde incelenir. Bu sentetik veri için
    # geçerli uç değerleri otomatik olarak silmiyoruz.
    print("\nEğitim verisinde IQR yöntemine göre aykırı değer sayıları:")
    for column in ["yas", "gelir", "abonelik_suresi_ay", "destek_talebi_sayisi"]:
        q1, q3 = X_train[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        count = int(((X_train[column] < q1 - 1.5 * iqr) |
                     (X_train[column] > q3 + 1.5 * iqr)).sum())
        print(f"{column}: {count} (sınırlar: {q1 - 1.5*iqr:.1f}, {q3 + 1.5*iqr:.1f})")
    print("Aykırı gözlemler incelendi; eğitimden otomatik çıkarılmadı.")

    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    # Seçim her eğitim katında ayrı öğrenilir; validation/test verisi kullanılmaz.
    def pipeline(estimator):
        return Pipeline([
            ("preprocess", preprocess),
            ("select", SelectKBest(score_func=f_classif, k=8)),
            ("classifier", estimator),
        ])

    models = {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=1000)),
        "KNN": pipeline(KNeighborsClassifier(n_neighbors=5)),
        "Random Forest": pipeline(RandomForestClassifier(n_estimators=100, random_state=42)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print("\nModel karşılaştırması (F1, yüksek değer daha iyi):")
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        model.fit(X_train, y_train)
        prediction = model.predict(X_val)
        results[name] = f1_score(y_val, prediction, zero_division=0)
        print(f"{name}: CV F1={scores.mean():.3f} ± {scores.std():.3f}; "
              f"validation F1={results[name]:.3f}")

    winner = max(results, key=results.get)
    print(f"\nValidation F1'a göre seçilen model: {winner}")
    parameter_grids = {
        "Logistic Regression": {"classifier__C": [0.1, 1, 10]},
        "KNN": {"classifier__n_neighbors": [3, 5, 7, 9],
                "classifier__weights": ["uniform", "distance"]},
        "Random Forest": {"classifier__n_estimators": [50, 100],
                          "classifier__max_depth": [3, 5, None]},
    }
    search = GridSearchCV(models[winner], parameter_grids[winner], cv=cv,
                          scoring="f1", n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    print("Grid Search parametreleri:", search.best_params_)
    print(f"En iyi CV F1: {search.best_score_:.3f}")
    tuned_val_f1 = f1_score(y_val, search.predict(X_val), zero_division=0)
    print(f"Ayarlı model validation F1: {tuned_val_f1:.3f}")

    # Parametre ayarı validation sonucunu düşürürse başlangıç modelini koru.
    if tuned_val_f1 >= results[winner]:
        final_model = search.best_estimator_
        print("Test için ayarlı model kullanılıyor.")
    else:
        final_model = models[winner]
        print("Test için başlangıç modeli kullanılıyor (validation F1 daha yüksek).")

    print("\nSeçilen özellikler:")
    names = final_model.named_steps["preprocess"].get_feature_names_out()
    mask = final_model.named_steps["select"].get_support()
    print(", ".join(names[mask]))

    # Açıklanabilirlik: yalnızca validation kümesi kullanılarak ham
    # özelliklerin permütasyon önemleri ölçülür; test bağımsız kalır.
    importance = permutation_importance(final_model, X_val, y_val,
                                        scoring="f1", n_repeats=10, random_state=42)
    print("\nValidation permütasyon önemleri (F1 değişimi):")
    for col, value in sorted(zip(X_val.columns, importance.importances_mean),
                             key=lambda pair: pair[1], reverse=True):
        print(f"{col}: {value:.3f}")

    print("\nTEST sonuçları (model seçiminde kullanılmadı):")
    test_pred = final_model.predict(X_test)
    print("Confusion matrix; gerçek satırlar/tahmin sütunları, sıra 0 ve 1:")
    print(confusion_matrix(y_test, test_pred, labels=[0, 1]))
    show_metrics(y_test, test_pred)
    print(f"\nYorum: {winner} validation F1 değerine göre seçildi. "
          "Üstteki önem değerleri validation verisindeki F1 değişimini gösterir; "
          "negatif/küçük değerler güçlü önem kanıtı değildir. "
          "Veri sentetik ve küçük olduğundan gerçek müşterilere genelleme yapılamaz.")


if __name__ == "__main__":
    main()
