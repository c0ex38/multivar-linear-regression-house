import numpy as np

def generate_random_data(n_samples=100, seed=42):
    """
    Random ev fiyat verisi oluştur
    """
    np.random.seed(seed)
    
    # Metrekare (50-200 m²) - x1
    x1 = np.random.uniform(50, 200, n_samples)
    
    # Oda sayısı (1-5) - x2
    x2 = np.random.randint(1, 6, n_samples)
    
    # Fiyat = 1000 * metrekare + 50000 * oda_sayısı + gürültü
    # Gerçek ilişki: y = 1000*x1 + 50000*x2 + noise
    y = 1000 * x1 + 50000 * x2 + np.random.normal(0, 20000, n_samples)
    
    # Özellik matrisi
    X = np.column_stack([x1, x2])
    
    return X, y

def normalize_features(X):
    """
    Özellikleri normalize et (feature scaling)
    Z-score normalizasyonu
    """
    
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_norm = (X - mean) / std
    return X_norm, mean, std

