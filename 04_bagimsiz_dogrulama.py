# Kullanım: python 04_bagimsiz_dogrulama.py dosya.csv
# Bağımsız doğrulama (audit() ile ortak kod yok): satır satır python döngüsüyle kurallar yeniden ifade edilir
import sys, pandas as pd
A = 28075.50
d = pd.read_csv(sys.argv[1]); bad = {}
def flag(name, cond):
    if cond: bad[name] = bad.get(name, 0) + 1
for r in d.itertuples(index=False):
    kart = r.kredi_karti_limiti > 0
    flag("kalma", r.bankada_kalma_suresi > min(r.yas - 18, 45) or r.bankada_kalma_suresi < 0)
    flag("kart_aidat", (not kart) and r.yillik_kredi_karti_aidati != 0)
    flag("kart_limit_min", kart and r.kredi_karti_limiti < 3000)
    flag("urun_kart", (kart and r.urun_sayisi < 2) or ((not kart) and r.urun_sayisi > 2) or r.urun_sayisi < 1 or r.urun_sayisi > 6)
    flag("urun_yeni", r.bankada_kalma_suresi < 1 and r.urun_sayisi > 4)
    flag("egitim_yas", (r.egitim_seviyesi == "Üniversite" and r.yas < 21) or (r.egitim_seviyesi == "Yüksek Lisans" and r.yas < 24))
    flag("medeni_yas", (r.medeni_durum == "Evli" and r.yas < 19) or (r.medeni_durum == "Boşanmış" and r.yas < 21) or (r.medeni_durum == "Dul" and r.yas < 25))
    flag("skor_kart", (r.kredi_skoru < 450 and kart) or (r.kredi_skoru < 900 and r.kredi_karti_limiti > 100000))
    legal = max(400000, (4 if r.bankada_kalma_suresi >= 2 else 2) * r.tahmini_gelir)
    pl = (3 if r.bankada_kalma_suresi < 1 else 6 if r.bankada_kalma_suresi < 2 else 10) * r.tahmini_gelir
    flag("limit_ust", r.kredi_karti_limiti > min(legal, pl, 1500000))
    flag("aidat_limit", (r.kredi_karti_limiti < 40000 and r.yillik_kredi_karti_aidati > 1400) or (r.kredi_karti_limiti < 100000 and r.yillik_kredi_karti_aidati > 2600) or r.yillik_kredi_karti_aidati > 6000)
    flag("gelir", r.tahmini_gelir < 0.3 * A - 1 or (r.yas < 21 and r.tahmini_gelir > 2.5 * A) or (r.yas < 25 and r.tahmini_gelir > 5 * A))
    flag("bakiye", r.hesap_bakiyesi < 0 or r.hesap_bakiyesi > min(36, 4 + 2 * (r.yas - 18)) * r.tahmini_gelir + 0.01 or r.hesap_bakiyesi > 3e6)
    flag("islem_sayilari", r.basarisiz_islem_sayisi_6ay > r.toplam_islem_sayisi_6ay or abs(r.islem_sikligi - r.toplam_islem_sayisi_6ay / 6) > 0.051)
    flag("oran", abs(r.basarisiz_islem_orani - (r.basarisiz_islem_sayisi_6ay / r.toplam_islem_sayisi_6ay if r.toplam_islem_sayisi_6ay else 0)) > 1e-4)
    t = r.toplam_islem_sayisi_6ay
    flag("hacim", (t == 0 and r.islem_hacmi != 0) or (t > 0 and not (60 * t - .01 <= r.islem_hacmi <= min(12000 * t, 9 * r.tahmini_gelir) + .01)))
    flag("sikayet", r.cozulemeyen_sikayet_sayisi > r.sikayet_sayisi_6ay or (r.sikayet_sayisi_6ay == 0 and r.ortalama_sikayet_cozum_suresi != 0) or (r.sikayet_sayisi_6ay > 0 and not (1.5 <= r.ortalama_sikayet_cozum_suresi <= 30)))
    flag("araliklar", not (18 <= r.yas <= 85) or not (1 <= r.kredi_skoru <= 1900) or r.churn not in (0, 1) or r.cinsiyet not in ("Kadın", "Erkek") or r.medeni_durum not in ("Bekar", "Evli", "Boşanmış", "Dul"))
print(sys.argv[1], len(d), "satır | NaN:", int(d.isna().sum().sum()), "| kopya:", int(d.duplicated().sum()), "| ihlaller:", bad or "YOK")
