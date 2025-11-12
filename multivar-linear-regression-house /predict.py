import numpy as np
import pickle
from linear_regression import MultivariateLinearRegression

def load_model(model_path='trained_model.pkl'):
    """
    Eğitilmiş modeli yükle
    """
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data['model'], model_data['mean'], model_data['std']
    except FileNotFoundError:
        print(f"Hata: {model_path} dosyası bulunamadı!")
        print("Önce 'python train.py' komutu ile modeli eğitin.")
        return None, None, None

def predict_price(metrekare, oda_sayisi, model, mean, std):
    """
    Ev fiyatını tahmin et
    """
    # Özellikleri düzenle
    X = np.array([[metrekare, oda_sayisi]])
    
    # Normalize et
    X_norm = (X - mean) / std
    
    # Tahmin yap
    prediction = model.predict(X_norm)[0]
    
    return prediction

def main():
    print("=" * 70)
    print("EV FİYAT TAHMİNİ")
    print("=" * 70)
    
    # Modeli yükle
    print("\n[1] Model yükleniyor...")
    model, mean, std = load_model()
    
    if model is None:
        return
    
    print("    ✓ Model yüklendi")
    
    # Örnek tahminler
    print("\n[2] Örnek tahminler:")
    print("-" * 70)
    
    test_cases = [
        (100, 3),   # 100 m², 3 oda
        (150, 4),   # 150 m², 4 oda
        (80, 2),    # 80 m², 2 oda
        (200, 5),   # 200 m², 5 oda
        (120, 3),   # 120 m², 3 oda
    ]
    
    for metrekare, oda_sayisi in test_cases:
        prediction = predict_price(metrekare, oda_sayisi, model, mean, std)
        print(f"    {metrekare:3.0f} m², {oda_sayisi} oda -> Tahmin: {prediction:,.0f} TL")
    
    # Kullanıcıdan input al
    print("\n[3] Kendi tahmininizi yapın (çıkmak için 'q' girin):")
    print("-" * 70)
    
    while True:
        try:
            user_input = input("\nMetrekare ve oda sayısını girin (örn: 120 3): ").strip()
            
            if user_input.lower() == 'q':
                break
            
            parts = user_input.split()
            if len(parts) != 2:
                print("Hata: Lütfen metrekare ve oda sayısını boşlukla ayırarak girin!")
                continue
            
            metrekare = float(parts[0])
            oda_sayisi = int(parts[1])
            
            if metrekare < 0 or oda_sayisi < 1:
                print("Hata: Metrekare pozitif, oda sayısı en az 1 olmalıdır!")
                continue
            
            prediction = predict_price(metrekare, oda_sayisi, model, mean, std)
            print(f"\n    Tahmin: {prediction:,.0f} TL")
            
        except ValueError:
            print("Hata: Geçerli sayılar girin!")
        except KeyboardInterrupt:
            print("\n\nÇıkılıyor...")
            break
    
    print("\n" + "=" * 70)
    print("TAMAMLANDI! ✓")
    print("=" * 70)

if __name__ == "__main__":
    main()

