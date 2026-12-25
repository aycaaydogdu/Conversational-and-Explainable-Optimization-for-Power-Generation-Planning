# Gerçek Türkiye verisi (endüstri bağlantısı)

Bu ek, projedeki sentetik örnek verinin (7 santral, ~760 MW puant) yanına Türkiye elektrik
sisteminin gerçek ölçeğini koyar. Mevcut `backend/` koduna dokunmaz: aynı CSV biçimlerini
üretir, API ve arayüz olduğu gibi çalışır.

## Ne eklendi

| Dosya | İş |
|---|---|
| `tools/real_data/epias_fetch.py` | EPİAŞ Şeffaflık Platformu'ndan bir günün gerçek saatlik tüketimini, kaynaklara göre üretimini ve PTF'sini indirir |
| `tools/real_data/build_case.py` | O günü ve varsayım tablolarını API'nin okuduğu `plants.csv`, `regions.csv`, `demand.csv`, `plant_state.csv` dosyalarına çevirir |
| `tools/real_data/compare_market.py` | Günü projenin kendi LP'si ile çözer; LP fiyatını gerçek PTF ile, LP'nin yakıt dağılımını gerçek üretimle karşılaştırır |
| `data/real/assumptions/*.csv` | Kurulu güç, yakıt fiyatları, verimlilik, bölgesel paylar: her satırda kaynak ya da "VARSAYIM/TAHMİN" notu |
| `data/real/system/` | Gerçek ölçekli termik filo: 35 toplulaştırılmış ünite, 36.449 MW kullanılabilir güç |
| `tools/real_data/calibrate.py` | Varsayımları adım adım değiştirip fiyat hatasını ölçer, ayarları başka günlerde dener |
| `tools/real_data/explain_prices.py` | Her saat için fiyatı hangi santralin belirlediğini Türkçe yazar, grafik çizer |
| `tools/real_data/hydro_report.py` | Barajlı hidroyu sabit ve esnek (LP kararı) modelde karşılaştırır |
| `tests/test_real_data.py` | İnternet ve EPİAŞ hesabı olmadan, **sentetik** bir test günüyle çalışır |
| `tests/test_hydro_and_price_setters.py` | Enerji sınırı (su değeri) ve fiyat açıklaması için küçük, elle kontrol edilebilir sistemler |

## Nasıl çalıştırılır

```bash
# 1) EPİAŞ Şeffaflık Platformu'nda ücretsiz hesap aç (kayit.epias.com.tr), sonra:
export EPIAS_USERNAME="..."  EPIAS_PASSWORD="..."
python tools/real_data/epias_fetch.py 2026-12-01        # geçmiş bir gün (tüketim ~2 saat gecikmeli yayınlanır)

# 2) Günü proje formatına çevir
python tools/real_data/build_case.py 2026-12-01

# 3) Gerçek piyasa ile karşılaştır (comparison.csv / .json / .png)
python tools/real_data/compare_market.py 2026-12-01 --plot

# 4) Aynı günü arayüzde konuşarak çalıştır
ENS491_SYSTEM_DATA=data/real/system python -m uvicorn backend.api:app --reload
#    arayüzde data/real/days/2026-12-01/demand.csv ve plant_state.csv dosyalarını yükle
```

## Model neyi temsil ediyor

- **Talep = o saatin gerçek termik üretimi.** Rüzgâr, güneş, hidro, jeotermal, biyokütle ve
  net ithalat o gün gerçekte nasıl çalıştıysa öyle alınır. LP, geriye kalan yükü termik filoya
  (doğal gaz, ithal kömür, linyit) dağıtır. Türkiye'de fiyatı çoğu saatte termik santraller
  belirlediği için bu, PTF ile karşılaştırma yapmaya uygun bir sınırdır.
- **Filo** gerçek kurulu güçten gelir (ETKB, 2025 sonu): doğal gaz 24.232 MW, ithal kömür
  10.456 MW, yerli kömür 11.550 MW. Her yakıt bölge × verimlilik kademesine bölünür. Böylece
  merit order basamaklı olur ve saatlik fiyat değişir.
- **Maliyet** = yakıt fiyatı / verim (TL/MWh). Doğal gaz kademeleri 2.363, 2.694 ve 3.367 TL/MWh;
  ithal kömür kademeleri 2.370 ve 2.634 TL/MWh; linyit 1.029 TL/MWh.
- **Bölgesel talep payları** 21 dağıtım şirketinin 2024 tüketiminden (ELDER) gelir:
  MAR %35,0 · AKD %20,0 · EGE %16,7 · ICA %16,3 · GDO %4,5 · KAR %4,1 · DOG %3,4.
- **Hat yok:** `data/real/system/` içinde `lines.csv` bulunmaz, yani model tek düğümlüdür.
  Gerçek bölgeler arası iletim kapasiteleri kamuya açık olarak bulunamadı.

## Kaynaklı ve varsayım olan değerler

| Değer | Durum |
|---|---|
| Kurulu güç (yakıta göre) | Kaynaklı: ETKB, 2025 sonu |
| Bölgesel tüketim payı | Kaynaklı: ELDER 2024 Sektör Raporu. Dağıtım şirketi → bölge eşlemesi yaklaşık; Osmangazi, Başkent, Toroslar gibi birden çok bölgeye taşan şirketler tek bölgeye yazıldı |
| Doğal gaz fiyatı | Kaynaklı ama **teyit gerekli**: 12.000 TL/1000 Sm³ tarife × %19,42 (4 Nisan 2026 zammı) = 14.330 TL. Aralık 2026 tarifesi BOTAŞ sitesinden kontrol edilmeli |
| İthal kömür fiyatı | Kaynaklı: 130 $/t (Temmuz 2026) × 50,89 TL/$ (TCMB, 3 Aralık 2026) |
| Linyit yakıt maliyeti | **VARSAYIM** (350 TL/MWh_th): kamuya açık maden-ağzı maliyet bulunamadı |
| Verimlilik, kullanılabilirlik, rampa oranları | **VARSAYIM**: tipik teknoloji değerleri, `fuel_tiers.csv` |
| Yakıtların bölgelere dağılımı | **TAHMİN**: büyük santrallerin bilinen konumlarına göre, `fuel_region_shares.csv` |

Bir varsayımı değiştirmek için ilgili CSV'yi düzenleyip `build_case.py`'yi yeniden çalıştırmak
yeterli. Kod değişmez.

## Sınırlar

- Varsayılan karşılaştırmada barajlı hidro gerçekleşen üretimiyle sabit alınır.
  `--hydro flexible` ile su miktarı modele verilir, zamanlamaya LP karar verir (aşağıda).
- İkili anlaşmalar, yan hizmetler, YEKDEM ve santrallerin teklif stratejisi yoktur. LP fiyatı
  kısa dönem marjinal maliyettir, PTF ise teklif bazlıdır. Fark beklenir ve bulgudur.
- Toplulaştırılmış ünitelerde `p_min = 0` alınmıştır (açma/kapama yok).
- Varsayım değerleriyle doğal gaz A kademesi (2.363 TL/MWh) ile ithal kömür A kademesi
  (2.370 TL/MWh) neredeyse eşit maliyettedir. Gerçek bir günde LP'nin bu iki yakıtı gerçek
  dağılımdan farklı paylaştırması bu yakınlıktan kaynaklanabilir. İlk gerçek karşılaştırmada
  bakılacak ilk yer burasıdır.

## İlk gerçek sonuçlar (Aralık 2026)

`calibrate.py`, varsayımları her adımda tek tek değiştirip fiyat hatasını ölçer.
Ayarlar 10 Aralık'ta bulundu ve aynı haliyle 6, 8 ve 9 Aralık'a uygulandı.

| Gün | Ham varsayımlar | 10 Aralık ayarları | Not |
|---|---|---|---|
| 6 Ara (Cmt) | %20,1 | %11,2 | test günü |
| 8 Ara (Sal) | %25,3 | %13,4 | test günü |
| 9 Ara (Çar) | %21,4 | %14,0 | test günü |
| 10 Ara (Per) | %26,9 | %11,6 | ayar günü |

Değer: ortalama saatlik |LP fiyatı − PTF|, ortalama PTF'nin yüzdesi olarak.
Ayarlar: (1) kömür ve linyitte kullanılabilir kapasite = o günün en yüksek gerçek üretimi × 1,03
(EPİAŞ'ın gün öncesi yayınladığı emre amade kapasitenin yerine geçen bir yaklaşım);
(2) ithal kömür 110 $/t; (3) gaz maliyeti × 1,34.
Kalan zayıflıklar: tavana (4.500 TL/MWh) çıkan saatler yakalanmıyor; hafta sonunda model gazı
gerçekten az kullanıyor. Gaz filosunu daha fazla verim kademesine bölmek sıradaki adım.

```bash
python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09
```

## Fiyatı hangi santral belirledi? (açıklanabilirlik)

`solver.py` artık her saat ve düğüm için `price_setters` döndürür: fiyatı belirleyen santral ve
nedeni. Bu bilgi tahmin değildir, çözücünün dual değerlerinden okunur:

| Neden | Anlamı |
|---|---|
| `marginal_plant` | Sınırları arasında çalışan bir santralin maliyeti fiyata eşit: fiyatı o belirledi |
| `energy_limited` | Günlük enerji sınırı olan bir santral (baraj) marjinal: fiyat = suyun değeri |
| `ramp_limited` | Hiçbir santral serbest değil; rampa sınırları fiyatı belirledi (negatif fiyat da olabilir) |
| `unserved` | Talep karşılanamıyor, fiyat VOLL |
| `demand_response` | Ücretli talep azaltımı marjinal |
| `network` | Fiyat, sıkışık bir hat üzerinden başka bölgede belirlendi |

```bash
python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09
python tools/real_data/explain_prices.py 2026-12-08 --plot      # Türkçe saat saat açıklama + grafik
```

Bulgu: kalibre modelde fiyatı gün boyunca 2–4 santral grubu belirliyor (çoğunlukla doğal gaz A ve B,
gece ve hafta sonu ithal kömür). Model fiyatı bu yüzden basamaklı; gerçek PTF ise her saat değişiyor.
Hatanın büyük kısmı bu basamaklardan ve 4.500 TL tavan saatlerinden geliyor. Sıradaki adım gaz
filosunu daha çok verim kademesine bölmek.

## Barajlı hidro esnek (su değeri)

`model.py` yeni bir kısıt grubu aldı: `energy_limits`. Bir santral grubunun gün boyunca
üretebileceği toplam enerjiyi sınırlar (`eq`: tam bu kadar, `max`: en çok bu kadar). Dual değeri
suyun değeridir: bir MWh daha su olsaydı maliyet ne kadar düşerdi.

`--hydro flexible` modunda barajlar tek bir toplam ünite (`TR_HYD_DAM`) olur. Günün gerçek su
miktarı (günlük barajlı hidro MWh) bu üniteye verilir ve tamamı kullanılmalıdır. Saatlik üretim
günün en düşük gerçek üretimi ile en yüksek gerçek üretimi × 1,03 arasında kalır. Talep termik +
barajlı hidro olur. Hangi saatte ne kadar su kullanılacağına LP karar verir.

```bash
python tools/real_data/calibrate.py 2026-12-10 --validate 2026-12-06 2026-12-08 2026-12-09 --hydro flexible
python tools/real_data/hydro_report.py 2026-12-10 --show 2026-12-09
```

| Gün | Rol | Fiyat hatası, sabit | Fiyat hatası, esnek | Hidro takvimi benzerliği | Su değeri (TL/MWh) |
|---|---|---|---|---|---|
| 6 Ara | test | %11,2 | %17,5 | 0,96 | 2.228 |
| 8 Ara | test | %13,4 | %14,3 | 0,93 | 3.609 |
| 9 Ara | test | %14,0 | %15,7 | 0,96 | 3.609 |
| 10 Ara | ayar | %11,6 | %11,6 | 0,80 | 3.166 |

Benzerlik: modelin saatlik hidro kararı ile barajların gerçek üretimi arasındaki korelasyon.

Bulgular:
- Model, sadece maliyete bakarak suyu gerçek barajlara çok benzer saatlere koyuyor: gece az,
  akşam pikinde çok (korelasyon 0,80–0,96). Bant genişletilince de (günün en düşüğü × 0,5,
  en yükseği × 1,3) korelasyon 0,85–0,95 kalıyor; yani benzerlik bandın dar olmasından gelmiyor.
- Fiyat hatası düşmüyor, test günlerinde biraz artıyor. Model suyu gerçekten biraz daha fazla akşama
  kaydırıyor (akşam 16–21 arası %5–8 fazla), gaz santrallerinin yerini alıyor ve akşam fiyatı
  düşüyor. Gerçek piyasada ise akşam fiyatını teklif davranışı ve kıtlık yukarı çekiyor.
- Bu yüzden fiyat karşılaştırmasında varsayılan `--hydro fixed` kalır. Esnek hidro, senaryo
  analizi için kullanılır: kuraklık (daha az su), rüzgârın düşmesi gibi durumlarda barajların nasıl
  davranacağını ve fiyatın nasıl değişeceğini model kendisi hesaplar.

## Testteki sentetik gün

`tests/fixtures/real_data_synthetic/2099-01-01` gerçek veri değildir. Yalnızca betiklerin
uçtan uca çalıştığını gösterir. Raporda ya da sunumda kullanılmamalıdır.

## Kaynaklar

- EPİAŞ Şeffaflık Platformu teknik dokümanı: https://seffaflik.epias.com.tr/electricity-service/technical/en/index.html
- ETKB 2025 sonu kurulu güç: https://www.alomaliye.com/2026/01/21/2025-yilinda-elektrik-uretim-ve-tuketiminde-rekor/
- ELDER 2024 Elektrik Dağıtım Sektör Raporu: https://www.elder.org.tr/Webkontrol/IcerikYonetimi/Dosyalar/elder-elektrik-dagitim-sektor-raporu-2024_icerik_g815_bP1PYyGN.pdf
- BOTAŞ elektrik üretim tarifesi 12.000 TL/1000 Sm³: https://paratic.com/ekim-ayi-dogal-gaz-zammiyla-geldi/
- Santrallere %19,42 zam (4 Nisan 2026): https://www.bloomberght.com/elektrik-ve-dogalgaza-zam-yapildi-3773760
- 10,64 kWh/Sm³ dönüşümü (EPDK kararı): https://www.lexpera.com.tr/mevzuat/kurul-kararlari/enerji-piyasasi-duzenleme-kurulunun-02-04-2026-tarihli-ve-14451-sayili-karari-14451
- Termal kömür ~130 $/t (Temmuz 2026): https://tr.tradingeconomics.com/commodity/coal/news/565354
- Dolar/TL 50,8851 (3 Aralık 2026): https://www.hisse.net/haber/2026-doviz-karnesi-yilbasindan-bugune-euro-ve-dolarda-aylik-degisim-110164
- PTF düzeyleri (Aralık 2025 ortalaması 2.973 TL/MWh): https://enerji.gov.tr/Media/Dizin/SGB/tr/AYLIK_ENERJI_BULTENI/2026/OCAK/e-BULTEN_Ocak_2026.pdf
