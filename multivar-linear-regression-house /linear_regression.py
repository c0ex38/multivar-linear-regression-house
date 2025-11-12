import numpy as np

# Çok değişkenli doğrusal regresyon sınıfı
# Metrekare ve oda sayısı gibi birden fazla özelliğe göre ev fiyatını tahmin eder
class MultivariateLinearRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        # Öğrenme oranı (alpha) - Gradient descent'te adım boyutu
        self.learning_rate = learning_rate
        # İterasyon sayısı - Gradient descent'in kaç kez çalışacağı
        self.iterations = iterations
        # Ağırlıklar (weights) - Her özellik için katsayılar (w1, w2, ...)
        self.weights = None
        # Bias (y-kesişimi) - Modelin sabit terimi
        self.bias = None
        # Cost geçmişi - Her iterasyondaki MSE değerlerini saklar
        self.cost_history = []
    
    def compute_cost(self, X, y, weights, bias):
        """
        MSE (Ortalama Kare Hata) Cost Fonksiyonu
        """
        # Örnek sayısı
        m = len(y)
        
        # Tahmin: y_pred = X * weights + bias
        # Formül: y = w1*x1 + w2*x2 + b
        y_pred = np.dot(X, weights) + bias
        # MSE formülü: (1/2m) * Σ(y_pred - y_true)²
        cost = (1 / (2 * m)) * np.sum((y_pred - y) ** 2)
        return cost
    
    def fit(self, X, y):
        """
        Modeli eğit (Gradient Descent)
        """
        # m: örnek sayısı, n: özellik sayısı (metrekare, oda sayısı)
        m, n = X.shape
        
        # Ağırlıkları ve bias'ı sıfırla (başlangıç değerleri)
        self.weights = np.zeros(n)
        self.bias = 0
        
        print(f"\nGradient Descent başlatılıyor...")
        print(f"Öğrenme oranı: {self.learning_rate}")
        print(f"Iterasyon sayısı: {self.iterations}\n")
        
        # Gradient descent döngüsü
        for i in range(self.iterations):
            # 1. Adım: Mevcut parametrelerle tahmin yap
            # y_pred = X * weights + bias
            y_pred = np.dot(X, self.weights) + self.bias
            
            # 2. Adım: Cost (MSE) hesapla
            cost = self.compute_cost(X, y, self.weights, self.bias)
            # Cost geçmişine ekle (görselleştirme için)
            self.cost_history.append(cost)
            
            # 3. Adım: Gradyanları hesapla
            # dw: weights için gradyan (∂J/∂w)
            # X.T: X'in transpozu, (y_pred - y): hata vektörü
            dw = (1 / m) * np.dot(X.T, (y_pred - y))
            # db: bias için gradyan (∂J/∂b)
            db = (1 / m) * np.sum(y_pred - y)
            
            # 4. Adım: Parametreleri güncelle (Gradient Descent)
            # w = w - α * (∂J/∂w)  (α: learning_rate)
            self.weights -= self.learning_rate * dw
            # b = b - α * (∂J/∂b)
            self.bias -= self.learning_rate * db
            
            # Her 100 iterasyonda bir ilerlemeyi yazdır
            if (i + 1) % 100 == 0:
                print(f"Iterasyon {i+1}/{self.iterations}, Cost (MSE): {cost:.2f}")
    
    def predict(self, X):
        """
        Tahmin yap
        """
        # Doğrusal regresyon formülü: y = w1*x1 + w2*x2 + b
        return np.dot(X, self.weights) + self.bias
    
    def get_parameters(self):
        """Model parametrelerini döndür"""
        return {
            'weights': self.weights,  # Ağırlıklar (w1, w2, ...)
            'bias': self.bias,        # Bias (b)
            'final_cost': self.cost_history[-1] if self.cost_history else None  # Son MSE değeri
        }