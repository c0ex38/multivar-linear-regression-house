# Çok Değişkenli Doğrusal Regresyon - Ev Fiyat Tahmini

Bu proje, çok değişkenli doğrusal regresyon kullanarak ev fiyatlarını tahmin eder.

## Özellikler

- **Metrekare (x1)** ve **Oda Sayısı (x2)** özelliklerine göre ev fiyatı tahmini
- **MSE (Ortalama Kare Hata)** cost fonksiyonu
- **Gradient Descent** optimizasyon algoritması
- Özellik normalizasyonu (feature scaling)

## Proje Yapısı

```
multivar-linear-regression-house/
├── generate_data.py      # Random veri oluşturma ve normalizasyon
├── linear_regression.py  # Model sınıfı (Cost + Gradient Descent)
├── train.py              # Model eğitimi ve görselleştirme
├── predict.py            # Tahmin yapma
├── requirements.txt
└── README.md
```

## Kurulum

```bash
# Virtual environment aktif et
source venv/bin/activate

# Gerekli paketleri yükle
pip install -r requirements.txt
```

## Kullanım

### 1. Model Eğitimi

```bash
python train.py
```

Bu komut:

- Random veri oluşturur
- Veriyi görselleştirir
- Modeli eğitir (Gradient Descent)
- Cost fonksiyonu grafiğini çizer
- Tahminleri görselleştirir
- Modeli `trained_model.pkl` olarak kaydeder

### 2. Tahmin Yapma

```bash
python predict.py
```

Bu komut:

- Eğitilmiş modeli yükler
- Örnek tahminler gösterir
- İnteraktif olarak kendi tahminlerinizi yapmanıza olanak sağlar

## Model

Model şu formülü kullanır:

```
y = w1*x1 + w2*x2 + b
```

Burada:

- `y`: Ev fiyatı (tahmin edilen)
- `x1`: Metrekare
- `x2`: Oda sayısı
- `w1, w2`: Ağırlıklar (weights)
- `b`: Bias (y-kesişimi)

## Cost Fonksiyonu (MSE)

```
MSE = (1/2m) * Σ(y_pred - y_true)²
```

## Gradient Descent

Parametreler şu şekilde güncellenir:

```
w = w - α * (∂J/∂w)
b = b - α * (∂J/∂b)
```

Burada `α` öğrenme oranıdır.
