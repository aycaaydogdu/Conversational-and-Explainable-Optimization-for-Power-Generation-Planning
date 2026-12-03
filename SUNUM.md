# Sunum provası

ENS491 gün öncesi ekonomik yük dağıtımı. Bu dosya slayt değil, ağızdan okunacak prova metnidir. Kod değişmedi.

README’de arayüzün API’ye bağlı olmadığı yazar. Bu cümle eskidir. [frontend/bitirme_basic_ui.html](frontend/bitirme_basic_ui.html) `/dispatch` ve `/dispatch/solve` çağırır. Sunumda arayüzün kopuk olduğunu söyleme.

## 30 saniyelik çerçeve

Mühendis, ertesi günün 24 saatlik üretim planını konuşarak ister. Sistem isteği yazılı bir incelemeye çevirir, mühendis onaylar, doğrusal program HiGHS ile çözülür. Ekrandaki maliyet, üretim ve fiyat çözücüden gelir. Model sayıları uydurmaz.

## Şema

Slaytta veya tahtada soldan sağa göster. Yapay zeka kutusunu ve çözücü kutusunu ayrı işaret et.

```mermaid
flowchart LR
  user[Muhendis]
  ui[Arayuz]
  dispatch["POST /dispatch"]
  ai[OpenAI_yapisal_cikti]
  token[Inceleme_jetonu_15dk]
  solve["POST /dispatch/solve"]
  lp[model.py_LP]
  highs[solver.py_HiGHS]
  scenario[scenarios.py]
  user --> ui
  ui --> dispatch
  dispatch --> ai
  ai --> token
  token --> ui
  ui --> solve
  solve --> lp
  lp --> highs
  solve --> scenario
  scenario --> lp
  highs --> ui
```

Katmanlar, tek cümleyle:

- Arayüz: sohbet, örnek CSV, onay, harita, Sonuç / Karşılaştırma / Model / Kanıt.
- [backend/api.py](backend/api.py): CSV kontrolü, inceleme, imzalı jeton. Çözmez.
- [backend/clarify.py](backend/clarify.py): konuşmayı `needs_clarification`, `ready` veya `unsupported` JSON’una çevirir. Çözmez.
- [backend/model.py](backend/model.py): 24 saatlik ekonomik yük dağıtımı. Amaç, saatlik değişken maliyeti küçültmek. Kısıtlar: santral alt/üst sınır, rampa, saatlik talep dengesi.
- [backend/solver.py](backend/solver.py): HiGHS. `verified` ancak kısıt ihlali `1e-4` altında ve göreli dualite aralığı `1e-7` altında ise doğrudur.
- [backend/scenarios.py](backend/scenarios.py): onaylı girdinin kopyasına tek değişiklik uygular. Orijinal plan durur.

Veri: sabit [data/system/plants.csv](data/system/plants.csv) (P01–P07, yedi bölge) ve [data/system/regions.csv](data/system/regions.csv). Yüklenen örnekler [data/examples/demand.csv](data/examples/demand.csv) ve [data/examples/plant_state.csv](data/examples/plant_state.csv). Örneklerde başlangıç üretimleri dolu, hepsi `available=1`. Para birimi `TRY`. API hat dosyası yüklemez; denge tek düğüm (`SYSTEM`) üzerindedir. Bölgesel talep saklanır, haritada hat ancak kanıtta akış varsa çizilir. Bu demoda hat bekleme.

## Yapay zeka kullanıyor mu?

Evet, dar bir iş için. OpenAI Responses API, konuşmayı sabit bir JSON şemasına doldurur: eksikse bir soru, hazırsa inceleme metni ve isteğe bağlı tek senaryo (`what_if`, `why_not`, `repair`).

Jüri sorarsa aynı cümleyle hayır denilecekler:

- Model maliyeti, üretimi, fiyatı veya “olur / olmaz” hükmünü üretmez.
- `clarify.py` talimatı sayı uydurmayı ve “akşam” gibi belirsiz saatleri sessizce yuvarlamayı yasaklar.
- Çözüm anahtarsız da yürür: `/dispatch/solve` yalnızca jeton ister. Anahtar yalnızca `/dispatch` içindir. `OPENAI_API_KEY` ve `OPENAI_MODEL` gerekir (`gpt-4.1` veya Responses API JSON şeması destekleyen bir model).
- Testler OpenAI çağırmaz. Çözücü `pytest` ile ayrı doğrulanır.

## Konuşma (yaklaşık 6–8 dakika)

Dur, şemayı göster, sonra devam et. Cümleleri ezberleme; sırayı bozma.

**1. Problem.** Gün öncesi planda mühendis “en ucuz plan” ya da “şu saatlerde talep artarsa” der. Klasik çözücü ise saat aralığı, yüzde ve santral kimliği ister. Aradaki çeviri hata yaparsa sonuç da yanlış olur. Bu yüzden konuşma ile çözücü arasına onay kondu.

**2. Ne yapıyor.** Yedi bölge, yedi santral, 24 saat. Talep ve santral durumu CSV. Sistem santral sınırlarını, rampayı ve maliyeti sabit dosyadan okur. Konuşma yalnızca isteği netleştirir. Onaydan sonra çözülen şey, jetonun içindeki incelemedir; sonraki cümle sayıları değiştirmez.

**3. Şema.** Soldan sağa: arayüz, netleştirme, onay, LP, HiGHS. “Yapay zeka bu kutuda durur” diye `clarify` kutusunu işaret et. “Sayılar bu kutudan çıkar” diye `solver` kutusunu işaret et.

**4. İki mod.** Temel plan ve what-if / why-not katıdır: talep karşılanamazsa sonuç `infeasible` olur, bu da geçerli bir cevaptır. Repair, açık talebe ceza koyar ve tek esnek plan çözer. Demoda repair yok.

**5. Doğrulama.** Optimal sonuç, `verification.verified` true değilse API kabul etmez. Ekrandaki “doğrulandı” bunu söyler.

Sonra canlı senaryoya geç.

## Ekranda ne açacaksın

Önce terminal, proje kökünden:

```bash
source .venv/bin/activate
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4.1"
python -m uvicorn backend.api:app --reload
```

Tarayıcıda yalnızca `http://127.0.0.1:8000/`. Dosyayı çift tıklayarak açma; sohbet aynı origin üzerinden gider. Yedek sekme: `http://127.0.0.1:8000/docs`.

Anahtar yoksa canlı sohbeti deneme. Şemayı ve Kanıt sekmesinin anlamını anlat, çözücüyü şu komutla göster:

```bash
pytest tests/test_model_solver.py tests/test_execute.py
```

Sohbet 503 döner; bunu saklama.

Solda sohbet ve dosya düğmeleri var. Sağda dört sayı, saat kaydırıcısı, harita ve dört sekme var: Sonuç, Karşılaştırma, Model, Kanıt. Sayılar onaydan sonra çözücü kanıtından gelir.

## Örnek senaryo (canlı, yaklaşık 3 dakika)

Konuşurken tıklama. Her adımdan sonra bir cümle.

1. **Örnek veri.** “Sentetik talep ve santral durumu. Başlangıç MW’ler dosyada, modelden sayı istemiyorum.”
2. Hazır cümle: `Yarının 24 saati için en düşük maliyetli üretim planını çıkar.` “Model bunu senaryosuz temel plan olarak okumalı. Çözmedi.”
3. Gelen incelemede santral sayısı, bölge, saat 0–24 ve “başlangıç üretimleri dosyadan” satırını oku. **Onayla ve çöz.** “Jeton 15 dakika geçerli. Çözülen girdi bu inceleme.”
4. Sağ üst: toplam maliyet, `optimal · doğrulandı`, en yüksek fiyat, çözücü süresi. Saat kaydırıcısında bir akşam saati. **Sonuç:** santral, MW, durum (`at_max`, `marginal`…). **Model:** karar değişkeni `p[santral, saat]`. **Kanıt:** dualite aralığı ve ihlaller. “Haritada hat yok, çünkü bu API tek düğüm çözüyor.”
5. İkinci cümle, hazır çip: `17:00 ile 22:00 arasında talep yüzde 10 artarsa ne olur?` Saat sınırı metinde yazılı; “akşam” deme, model sormak zorunda kalır.
6. Yeni onay. Sistem aynı temel planı ve kopya üzerinde `demand_change` planını ayrı çözer. **Karşılaştırma:** alternatif eksi temel maliyet, santral bazında enerji farkı. “Farkı model yazmadı; iki HiGHS çözümünün özeti.”

Takılırsan:

- İnceleme `needs_clarification` ise soruyu oku, tek cevap ver, tekrar onayla.
- `unsupported` ise kapsam dışıdır. Desteklenenler: temel plan, talep yüzdesi, bir santrale minimum MW, cezalı açık talep.
- Jetonun süresi dolarsa aynı incelemeden yeniden onaylanır. Eski sayılar kullanılmaz.

## Jüriye kısa cevaplar

- Neden iki istek? İlki dili yapıya çevirir ve insan onaylar. İkincisi yalnızca imzalı incelemeyi çözer.
- Optimizasyon nerede? `model.py` kısıtları kurar, HiGHS çözer. Amaç değişken maliyet. Talep eşitliği katıdır; rampa saatler arası değişimi sınırlar.
- Explainable nerede? Fiyat düğüm-saat gölge fiyatıdır. Bağlayıcı rampa, indirgenmiş maliyet ve `verified` kaydı açıklamanın kaynağıdır. Karşılaştırma düz metin uydurmaz, maliyet ve MWh farkını basar.
- Veri gerçek mi? Hayır. Örnek CSV sentetiktir. Ekrandaki alt yazı da bunu söyler.
- İletim? Model `lines` verilirse bölgesel denge kurar. HTTP katmanı hat dosyası yüklemediği için bu sunum tek düğümdür.

## Sunumda söylenmeyecekler

Arayüzün kopuk olduğu, modelin planı “tahmin ettiği”, haritada tıkanıklık görüleceği, testlerin OpenAI kullandığı.
