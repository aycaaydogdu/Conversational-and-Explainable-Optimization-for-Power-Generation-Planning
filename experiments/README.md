# ENS491 enerji ve diyalog deneyleri

Bu deneyler `yusuf` dalındaki `d5de364` sürümüyle çalıştırıldı. Uygulamanın varsayılan verileri değişmedi. Aşağıdaki komutları depo kökünde, projenin `requirements.txt` bağımlılıklarının kurulu olduğu Python ortamında çalıştırın. Python 3.12 ve HiGHS 1.16.1 kullanıldı. Kontrolleri `-O` ile çalıştırmayın.

## Hızlı kontrol

```bash
python3 -m pytest -q
python3 experiments/energy/verify.py
python3 -m experiments.dialogues.evaluate --repo .
python3 experiments/energy/report.py
```

`energy/ENS491-Enerji.html` dosyasını tarayıcıda açın. Gün ve senaryo seçerek kaynak kayıtlarını, enerji dengesini ve termik üretimi inceleyebilirsiniz. Raporun test özeti bu sürümdeki ölçümleri gösterir. Bu komutlar OpenAI çağrısı yapmaz.

## Uygulamada bir gün deneyin

```bash
RUN="$(mktemp -d)"
python3 experiments/energy/cases.py 1208_S00 --units 35 --out "$RUN/day"
ENS491_SYSTEM_DATA="$PWD/experiments/energy/data/systems/35" ENS491_COST_CURRENCY=TRY python3 -m uvicorn backend.api:app
```

http://127.0.0.1:8000 adresinde komutun yazdırdığı klasörden `demand.csv` ve `plant_state.csv` yükleyin. Yerleşik örnek düğmesi eski 7 üniteli sistem içindir. Canlı sohbet için sunucuda `OPENAI_MODEL` ve `OPENAI_API_KEY` gerekir ve kullanım ücretli olabilir. 8 Aralık referans planının maliyeti 1.215.779.004,11 TL. Filo değiştirirken hem `--units` hem de sistem klasörünü aynı sayıya ayarlayın.

## Enerji verileri

Kaynak, proje deposundaki [2e875a0 sürümünün data/real klasörüdür](https://github.com/aycaaydogdu/Conversational-and-Explainable-Optimization-for-Power-Generation-Planning/tree/2e875a06e71b1216d5dc7ab6adb28ac237b87073/data/real). Depoda EPİAŞ kaynaklı olarak belirtilen 6, 8, 9 ve 10 Aralık 2026 kayıtları `energy/raw` içinde. Bu çalışmada dışarıdan yeni ölçüm alınmadı. Yakıt fiyatları, kapasite ve bölge payları `energy/assumptions` içindeki proje varsayımlarına dayanır. Linyit maliyeti varsayımdır, gaz tarifesinin Aralık için teyidi gerekir. 8 Aralık'ta başlangıç ithal kömür üretimi 9.015,52 MW'tan kapasite sınırı olan 8.886 MW'a indirildi. Ham dosya korundu.

Her gün için S00 referans planı ve 24 sentetik profil üretildi. Profillerde tüm gün veya belli saatlerde talep değişimi, bölgesel artış, yük kaydırma, rüzgâr, güneş ve su üretimi, santral kaybı ve birleşik etkiler var. Saatler başlangıç dahil, bitiş hariçtir. Bir saatlik ortalama 1 MW, 1 MWh enerji verir.

| energy/data içindeki dosya | İçerik |
| --- | --- |
| observed.csv | 96 saatlik tüketim, kaynaklara göre üretim, net ithalat, kayıt farkı ve piyasa takas fiyatı |
| regional.csv | 16.800 bölge ve saat kaydı. Yüzde değişimi brüt talebe uygulanır. |
| hourly.csv | 2.400 saatlik ihtiyaç, planlanan üretim, açık, kapasite ve modelin marjinal fiyatı |
| summary.csv | 100 günlük planın maliyeti, enerji dengesi ve çözüm durumu |
| states.csv ve dispatch_mw.csv | Başlangıç durumları ve çözülebilen 99 planın 35 ünite bazında üretimi |
| scaling.csv ve systems/ | 35, 350, 1.050 ünite için 300 karşılaştırma ve sistem tabloları |
| questions.jsonl | Saatlik denge, günlük enerji ve bölgesel talep için 100'er etiketli soru |

Termik ihtiyaç, brüt tüketimden sabit kabul edilen üretim ve işaretli net ithalat çıkarılarak hesaplanır. Negatif net ithalat ihracattır. Kaynak kaydındaki arz ve tüketim farkı ile modelin hesapladığı açık farklı büyüklüklerdir. Model yedi bölgenin talebini tek düğümde toplar. İletim kısıtları bu deneyde yoktur. 350 ve 1.050 üniteli filolar aynı 35 ünitenin kapasiteleri ve rampaları orantılı bölünerek kuruldu. Ek santral gözlemi yoktur.

67 planda talep tamamen karşılandı. 32 planda önce katı model çözümsüz kaldı, sonra eksik enerjiyi 25.000 TL/MWh ceza ile gösteren esnek çözüm alındı. Bunlar simülasyon sonuçlarıdır. 1208_S08 profilinde 18.00–22.00 talep artışı %15 ve günlük açık 1.101,13 MWh. 1206_S24 profilinde ilk saat 9.797,10 MW alt sınırı 7.789,26 MW ihtiyacı aştı. Fazla üretim atılamadığından iki model de çözümsüz kaldı. Hesaplanamayan değerler boş bırakıldı.

## Sonuçları yeniden üretme

Çıktılar için yeni klasörler kullanın. İlk komuta `--small` eklerseniz yalnızca 35 üniteli filo çözülür.

```bash
RUN="$(mktemp -d)"
python3 experiments/energy/build.py --out "$RUN/energy"
python3 experiments/energy/verify.py "$RUN/energy"
python3 experiments/energy/questions.py "$RUN/energy"
python3 -m experiments.checks --data "$RUN/energy" --out "$RUN/checks"
```

`pytest` hızlı kontroller ve kayıtlı sonuçların tutarlılığı içindir. Tam API ve çözücü deneyi için hazır verilerle `python3 -m experiments.checks --out "$(mktemp -d)/checks"` yeterli olur.

- [API kayıtları](results/api_replay.csv) 100 diyaloğu 4 referans günde tekrarlar. Sadece dil modelinin ayrıştırma adımı etiketli yanıtla değiştirilir. CSV okuma, onay ve çözüm API üzerinden çalışır. 112 istek ek bilgi bekledi, 80 kapsam dışı kaldı. 208 çözüm isteğinin 193'ü optimal sonuç verdi. Q10, Q42 ve Q44 dört günde de negatif net talep yüzünden HTTP 422 aldı. Q43 üç günde çözümsüz kaldı.
- [Fiyat deneyi](results/marginal_prices.csv) 162 açık saatinde ve iki rampa örneğinde talebi 1 MWh artırıp yeniden çözer. 164 farkın tamamı raporlanan marjinal fiyata 0,02 TL toleransla uydu.
- [Saat aralıkları](results/intervals.csv) küçük bir sistemde 300 boş olmayan aralığı üç işlemle sınar. 900 kontrol geçti.

## Dil modeli deneyleri

`dialogues/stress.jsonl` Türkçe ve İngilizce 100 diyalog içerir. 52 hazır, 28 ek bilgi isteyen, 20 kapsam dışı örnek bulunur. İlk 40 örnek ayrıca `cases.jsonl` içinde. Büyük kimlik listelerinde dikkat dağıtıcı ek adlar kullanılır. Bunlar fiziksel filo bölünmesinden bağımsızdır.

[Önceki Qwen2.5-0.5B-Instruct Q4_K_M deneyi](dialogues/results/metrics.json) yerel modelin kayıtlı yanıtlarını içerir. 35, 350 ve 1.050 kimlik ile durum sınıflandırmasında sırasıyla 45, 41 ve 28 doğru yanıt alındı. Alternatif yönergede 35 kimlikle 52 doğru yanıt alındı. Tam JSON denemelerinde 10 yanıt kesildi, 14 yanıt şemadan geçemedi. Bunlar yeni bir OpenAI testi değildir. Kayıtlı yanıtları yeniden puanlamak için `python3 -m experiments.dialogues.analyze --repo .` çalıştırın.

Sayısal denemede cevap anahtarını modele göstermemek için aşağıdaki komutla soruları ayırın. Her soru için modelden yalnızca `answer_fields` alanlarındaki sayıları veya bilinmeyenler için JSON null isteyin.

```bash
python3 experiments/energy/score.py --export questions-blind.jsonl
```

Model çıktısını satır başına bir nesne olarak `{"id":"1206_S00-balance","answer":{...}}` yapısıyla kaydedin. `python3 experiments/energy/score.py --answers answers.jsonl` kategori doğruluğunu ve hatalı alanları verir. Tolerans 0,01 MW veya MWh. Eksik yanıtlar ayrıca sayılır. Beklenen değerler test edildi, bu 300 soruda canlı model çalıştırılmadı.

İsteğe bağlı ücretli diyalog denemesi için `python3 -m experiments.dialogues.evaluate --repo . --live --size 35 --ids Q07` tek soru gönderir. Açıkça seçilmedikçe canlı mod kapalıdır. Her çalıştırmada en fazla beş deneme yapılır. Anahtarları depoya eklemeyin.
