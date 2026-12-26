1. Drive + Yerel SSD Hibrit Kullanımı (I/O Hızı İçin)
Colab sanal makinesinin kendi yerel diski (/content) NVMe SSD hızındadır, Drive (/content/drive) ise ağ üzerinden bağlanır.

Altın Kural: Oturum açılır açılmaz Drive'daki hazır veri setini tek seferde yerel diske kopyala, eğitimi yerel disk üzerinden yap, sadece en iyi model ağırlıklarını (checkpoint) doğrudan Drive'a kaydet.

Python
from google.colab import drive
import shutil

drive.mount('/content/drive')

# 1. Ham/işlenmiş veriyi Drive'dan Colab yerel diskine kopyala (Çok hızlı okuma için)
shutil.copy('/content/drive/MyDrive/borsa_ml/dataset.parquet', '/content/dataset.parquet')

# 2. Eğitim sırasında sadece en iyi modeli doğrudan Drive'a yaz (Oturum düşerse kaybolmasın)
BEST_MODEL_PATH = '/content/drive/MyDrive/borsa_ml/models/best_model.pt'
2. Veriyi CSV Yerine .parquet Formatında Tut
Haber metinleri + zaman damgaları + teknik indikatörler birleştiğinde CSV dosyaları hem çok yer kaplar hem de pd.read_csv() ile yavaş yüklenir.

Tüm veri setini Apache Parquet (df.to_parquet('dataset.parquet')) formatında kaydet. CSV'ye göre 4-5 kat daha az yer kaplar, veri tiplerini (datetime64, float32) bozmaz ve milisaniyeler içinde RAM'e yüklenir.

3. NLP Çıkarımını (Feature Extraction) Önceden Yap ve Dondur
Eğitim döngüsünün (epoch) içine BERT/DeBERTa gibi büyük bir dil modelini koyarsan her epoch'ta aynı haber metinlerini tekrar tekrar GPU'dan geçirirsin ve eğitim saatler sürer.

Hızlandırma Stratejisi:

Tüm geçmiş haberleri tek seferde (batch size 64 veya 128, torch.cuda.amp.autocast(dtype=torch.float16) açıkken) dil modelinden geçir.

Çıkan duygu skorlarını (veya son katman embedding vektörlerini) fiyat verisiyle birleştirip features.parquet olarak Drive'a kaydet.

Artık elinde sadece sayısal tensörler kalacağı için LSTM/MLP veya gradient boosting eğitimlerin T4 GPU üzerinde saniyeler içinde biter; günde 50 farklı hiperparametre denemesi yapabilirsin.

4. Colab'da Hız Kazandıran Teknik Ayarlar
GPU Seçimi ve FP16 (Mixed Precision): Ücretsiz katmanda T4 GPU seç ve PyTorch tarafında mutlaka torch.amp.autocast('cuda', dtype=torch.float16) kullan. T4 GPU'nun Tensor Core çekirdekleri FP16'da yaklaşık 2-3 kat daha hızlı çalışır ve VRAM kullanımını yarıya düşürür.

num_workers=2 ve pin_memory=True: PyTorch DataLoader tanımlarken bu iki parametreyi ekle. Colab'da genelde 2 CPU çekirdeği verilir; num_workers=2 veriyi CPU'da hazırlayıp pin_memory=True ile GPU'ya bekleme yapmadan aktarır.

Modüler Yapı (Notebook Spagettisinden Kaçın): Tek bir dev .ipynb dosyası yerine Drive içinde src/ klasörü aç (dataset.py, model.py, train.py). Notebook içinde sadece %load_ext autoreload ve %autoreload 2 sihirli komutlarını kullanarak Python dosyalarını çağır. Bu sayede kodu VS Code'da veya yerel ortamda temizce yazıp Drive'a atabilir, Colab'da sadece çalıştırma ve görselleştirme yapabilirsin.

Colab Kuralları ekliyorum:

-Uygun çalışma zamanlarını seç. (gereksiz işlem birimi kullanımını önle.)
-Bir günde 15 işlem birimini geçme. (yanlzıca benden izin alarak kullanabilirsin)
-Hiç bir zaman gereğinden fazla RAM-GPU kaynağı kullanma. (Hız-Kredi dengesini gözet)
-Eğer BELİRLENEN EĞİTİM HEDEFİNE ULAŞTIYSAN ve 10-15 dakika boyunca benim tarafımdan bir girdi yoksa colab bağlantısını kes.