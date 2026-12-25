# ENS491 pilotunu tekrar çalıştırma

Bu sürümde modelin ham cevabı, uygulamanın kontrol ettiği karar ve Python ile yapılan hesap ayrı tutulur. Önceki 10 sorunun 7'si konuşma, 3'ü hesap sorusuydu. HiGHS optimizasyonu değişmedi. Hesap modülü, deneylerde verilen sayılardan sonuç üretir. Üretim planını seçmez, sohbete yeni bir işlem türü eklemez.

## Ücretsiz deneme

Depo kökünde proje ortamı etkin olduğunda çalıştırın.

```bash
python -m pytest -q
python -m experiments.pilot --replay "$HOME/ENS491-Sonuclar/ENS491-5c51a66b0a.json"
```

İkinci komut 300 enerji hesabını verilen verilerden yeniden yapar. Ayrıca ilk pilotun kayıtlı yanıtlarını, cevap anahtarıyla ve yeni başlangıç değeri kontrolüyle karşılaştırır. Bu sonuçlar modelin yeni talimatlarla ne yapacağını göstermez. Eski JSON yoksa yalnızca hesaplar için `python -m experiments.pilot` çalışır.

## İsteğe bağlı canlı deneme

```bash
env -u OPENAI_API_KEY OPENAI_MODEL=gpt-4.1 python -m experiments.pilot --live
```

Bu komut onaydan sonra en fazla 7 ücretli istek yapar. Her yanıt için çıktı sınırı 1000 tokendır. Girdi de ücretlidir. İlk teknik hatada durur. Sonuç dosyası `~/ENS491-Sonuclar/ENS491-pilot-v2.json`. Var olan dosyanın üzerine yazılmaz. Bilinçli tekrar için `--out` ile farklı bir yol verin.

Bu denemede aynı yedi diyalog aynı 35 kimlik ile yeniden sorulur. Yeni talimatlar, dahil saat sınırlarını ve desteklenmeyen üst sınır isteklerini açıklığa kavuşturur. Ham model cevabında ve kontrolden sonraki kararda yapısal alanlar puanlanır. Mesajın dil ve açıklama kalitesi puanlanmaz. Sayısal sorular Python'a verildiği için bunları LLM doğruluğuna dahil etmeyin. Küçük pilotu genel başarı oranı olarak kullanmayın.

## Sınırlar

Başlangıç kontrolü kullanıcı iletilerinde sayısal dayanak arar. Sıfır açıkça verilebilir. Sıra numarasıyla düzeltmeler, ondalık virgül ve sıfır kelimesi desteklenir. Bu kontrol, her serbest metinde değerin doğru santrale ait olduğunu ya da sonradan geri alınmadığını garanti etmez. Onay ekranında santral ve başlangıç MW değerlerini kontrol edin. Üç enerji hesabı sabit veri biçimleri kullanır. Bölgesel kapasite aşımı hesabında rampa ve iletim etkileri yoktur. Çözümsüz bir durumda hesaplanamayan üretim ve açık alanları boş kalır.
