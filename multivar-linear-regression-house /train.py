import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from linear_regression import MultivariateLinearRegression
from generate_data import generate_random_data, normalize_features

def visualize_data(X, y):
    """Veriyi görselleştir"""
    fig = plt.figure(figsize=(15, 5))
    
    # 1. Metrekare vs Fiyat
    ax1 = fig.add_subplot(131)
    ax1.scatter(X[:, 0], y, alpha=0.6, c='blue')
    ax1.set_xlabel('Metrekare (m²)', fontsize=11)
    ax1.set_ylabel('Fiyat (TL)', fontsize=11)
    ax1.set_title('Metrekare vs Fiyat', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Oda Sayısı vs Fiyat
    ax2 = fig.add_subplot(132)
    ax2.scatter(X[:, 1], y, alpha=0.6, c='green')
    ax2.set_xlabel('Oda Sayısı', fontsize=11)
    ax2.set_ylabel('Fiyat (TL)', fontsize=11)
    ax2.set_title('Oda Sayısı vs Fiyat', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. 3D görselleştirme
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(X[:, 0], X[:, 1], y, c=y, cmap='viridis', alpha=0.6)
    ax3.set_xlabel('Metrekare (m²)', fontsize=10)
    ax3.set_ylabel('Oda Sayısı', fontsize=10)
    ax3.set_zlabel('Fiyat (TL)', fontsize=10)
    ax3.set_title('3D Veri Görselleştirme', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def plot_cost_history(cost_history):
    """Cost geçmişini görselleştir"""
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(cost_history)), cost_history, 'b-', linewidth=2)
    plt.xlabel('Iterasyon', fontsize=12)
    plt.ylabel('Cost (MSE)', fontsize=12)
    plt.title('Cost Fonksiyonu - Gradient Descent İlerlemesi', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.show()

def visualize_predictions(X, y, model, mean, std):
    """Tahminleri görselleştir"""
    fig = plt.figure(figsize=(15, 5))
    
    # Tahmin yap
    X_norm = (X - mean) / std
    y_pred = model.predict(X_norm)
    
    # 1. Gerçek vs Tahmin
    ax1 = fig.add_subplot(131)
    ax1.scatter(y, y_pred, alpha=0.6, c='red')
    ax1.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='Mükemmel Tahmin')
    ax1.set_xlabel('Gerçek Fiyat (TL)', fontsize=11)
    ax1.set_ylabel('Tahmin Edilen Fiyat (TL)', fontsize=11)
    ax1.set_title('Gerçek vs Tahmin', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 3D - Gerçek veri ve tahmin yüzeyi
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(X[:, 0], X[:, 1], y, c='blue', alpha=0.6, label='Gerçek Veri', s=30)
    
    # Tahmin yüzeyini oluştur
    x1_range = np.linspace(X[:, 0].min(), X[:, 0].max(), 20)
    x2_range = np.linspace(X[:, 1].min(), X[:, 1].max(), 20)
    X1_grid, X2_grid = np.meshgrid(x1_range, x2_range)
    
    # Grid'i normalize et ve tahmin yap
    X_grid = np.column_stack([X1_grid.ravel(), X2_grid.ravel()])
    X_grid_norm = (X_grid - mean) / std
    y_grid = model.predict(X_grid_norm).reshape(X1_grid.shape)
    
    ax2.plot_surface(X1_grid, X2_grid, y_grid, alpha=0.3, color='red', label='Tahmin Yüzeyi')
    ax2.set_xlabel('Metrekare (m²)', fontsize=10)
    ax2.set_ylabel('Oda Sayısı', fontsize=10)
    ax2.set_zlabel('Fiyat (TL)', fontsize=10)
    ax2.set_title('Tahmin Yüzeyi', fontsize=12, fontweight='bold')
    
    # 3. Hata dağılımı
    ax3 = fig.add_subplot(133)
    errors = y - y_pred
    ax3.hist(errors, bins=20, alpha=0.7, color='purple', edgecolor='black')
    ax3.set_xlabel('Hata (Gerçek - Tahmin)', fontsize=11)
    ax3.set_ylabel('Frekans', fontsize=11)
    ax3.set_title('Hata Dağılımı', fontsize=12, fontweight='bold')
    ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Sıfır Hata')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    print("=" * 70)
    print("ÇOK DEĞİŞKENLİ DOĞRUSAL REGRESYON - EV FİYAT TAHMİNİ")
    print("=" * 70)
    
    # 1. Random veri oluştur
    print("\n[1] Random veri seti oluşturuluyor...")
    X, y = generate_random_data(n_samples=100)
    print(f"    ✓ {X.shape[0]} örnek oluşturuldu")
    print(f"    ✓ Özellikler: Metrekare (x1), Oda Sayısı (x2)")
    print(f"    ✓ Hedef: Ev Fiyatı (y)")
    
    # Veriyi görselleştir
    print("\n[2] Veri görselleştiriliyor...")
    visualize_data(X, y)
    
    # 2. Veriyi normalize et
    print("\n[3] Özellikler normalize ediliyor...")
    X_norm, mean, std = normalize_features(X)
    print(f"    ✓ Normalizasyon tamamlandı")
    
    # 3. Model oluştur ve eğit
    print("\n[4] Model eğitiliyor (Gradient Descent)...")
    model = MultivariateLinearRegression(learning_rate=0.01, iterations=1000)
    model.fit(X_norm, y)
    
    # 4. Sonuçları göster
    print("\n[5] Model parametreleri:")
    params = model.get_parameters()
    print(f"    ✓ Ağırlık 1 (w1 - Metrekare): {params['weights'][0]:.2f}")
    print(f"    ✓ Ağırlık 2 (w2 - Oda Sayısı): {params['weights'][1]:.2f}")
    print(f"    ✓ Bias (b): {params['bias']:.2f}")
    print(f"    ✓ Final Cost (MSE): {params['final_cost']:.2f}")
    
    # 5. Cost geçmişini görselleştir
    print("\n[6] Cost fonksiyonu grafiği çiziliyor...")
    plot_cost_history(model.cost_history)
    
    # 6. Tahminleri görselleştir
    print("\n[7] Tahminler görselleştiriliyor...")
    visualize_predictions(X, y, model, mean, std)
    
    # 7. Model parametrelerini kaydet (predict.py için)
    import pickle
    model_data = {
        'model': model,
        'mean': mean,
        'std': std
    }
    with open('trained_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("\n[8] Model kaydedildi: trained_model.pkl")
    
    print("\n" + "=" * 70)
    print("EĞİTİM TAMAMLANDI! ✓")
    print("=" * 70)

if __name__ == "__main__":
    main()

