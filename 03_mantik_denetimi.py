# Bağımsız mantık denetimi: python 03_mantik_denetimi.py dosya.csv
import sys, numpy as np, pandas as pd
ASGARI = 28075.50; LIMIT_MAX = 1_500_000; BAK_KAT, BAK_MAX, HACIM_KAT, BILET_MIN, BILET_MAX = 36, 3_000_000, 9, 60, 12000
# --- AUDIT BEGIN (tüm kontrollerin ihlal sayısı 0 olmalı) ---
def audit(d):
    k = d.kredi_karti_limiti > 0; y, g, kal = d.yas, d.tahmini_gelir, d.bankada_kalma_suresi
    legal = np.maximum(400_000, np.where(kal >= 2, 4, 2) * g); plaus = np.where(kal < 1, 3, np.where(kal < 2, 6, 10)) * g
    maxlim = np.minimum(np.minimum(legal, plaus), LIMIT_MAX); tk = d.islem_hacmi / d.toplam_islem_sayisi_6ay.replace(0, np.nan)
    c = lambda m: int(np.asarray(m).sum())
    return {
     "bankada kalma > yaş−18 veya > 45 yıl": c((kal > y - 18) | (kal > 45)),
     "yaş dışında 18–85 / Findeks dışında 1–1900": c((y < 18) | (y > 85) | (d.kredi_skoru < 1) | (d.kredi_skoru > 1900)),
     "eğitim–yaş: Üniversite <21 veya Yüksek Lisans <24": c(((d.egitim_seviyesi == "Üniversite") & (y < 21)) | ((d.egitim_seviyesi == "Yüksek Lisans") & (y < 24))),
     "medeni durum–yaş: Evli <19, Boşanmış <21, Dul <25": c(((d.medeni_durum == "Evli") & (y < 19)) | ((d.medeni_durum == "Boşanmış") & (y < 21)) | ((d.medeni_durum == "Dul") & (y < 25))),
     "gelir tabanı <0,3×asgari veya genç gelir sınırı aşımı": c((g < .30 * ASGARI - 1) | ((y < 21) & (g > 2.5 * ASGARI)) | ((y < 25) & (g > 5 * ASGARI))),
     "bakiye > min(36, 4+2×(yaş−18)) × aylık gelir veya > 3 milyon TL": c((d.hesap_bakiyesi > np.minimum(BAK_KAT, 4 + 2 * (y - 18)) * g + .01) | (d.hesap_bakiyesi > BAK_MAX)),
     "kart yok (limit=0) ama aidat > 0": c((~k) & (d.yillik_kredi_karti_aidati > 0)),
     "limit 0 değil ama < 3.000 TL": c(k & (d.kredi_karti_limiti < 3000)),
     "limit > BDDK/makullük üst sınırı": c(k & (d.kredi_karti_limiti > maxlim + 1)),
     "Findeks <450 iken kartı var": c(k & (d.kredi_skoru < 450)),
     "Findeks <900 iken limit > 100 bin TL": c((d.kredi_skoru < 900) & (d.kredi_karti_limiti > 100_000)),
     "kartsız müşteride ürün sayısı > 2": c((~k) & (d.urun_sayisi > 2)),
     "kartlı müşteride ürün sayısı < 2": c(k & (d.urun_sayisi < 2)),
     "başarısız işlem > toplam işlem veya oran formülü hatalı": c((d.basarisiz_islem_sayisi_6ay > d.toplam_islem_sayisi_6ay) | ((d.basarisiz_islem_sayisi_6ay / d.toplam_islem_sayisi_6ay.clip(lower=1) - d.basarisiz_islem_orani).abs() > 1e-4)),
     "işlem sıklığı ≠ toplam işlem / 6": c((d.toplam_islem_sayisi_6ay / 6 - d.islem_sikligi).abs() > .051),
     "hacim–işlem sayısı tutarsız (biri 0 diğeri >0)": c(((d.islem_hacmi <= 0) & (d.toplam_islem_sayisi_6ay > 0)) | ((d.islem_hacmi > 0) & (d.toplam_islem_sayisi_6ay == 0))),
     "ortalama işlem tutarı <60 veya >12.000 TL; hacim > 9×gelir": c((tk < BILET_MIN - .01) | (tk > BILET_MAX + .01) | (d.islem_hacmi > HACIM_KAT * g + .01)),
     "aidat–limit: limit<40 bin iken aidat>1.400 veya limit<100 bin iken aidat>2.600 TL": c(((d.kredi_karti_limiti < 40_000) & (d.yillik_kredi_karti_aidati > 1400)) | ((d.kredi_karti_limiti < 100_000) & (d.yillik_kredi_karti_aidati > 2600))),
     "ürün–kıdem: 1 yıldan yeni müşteride ürün > 4": c((kal < 1) & (d.urun_sayisi > 4)),
     "çözülemeyen şikayet > şikayet sayısı": c(d.cozulemeyen_sikayet_sayisi > d.sikayet_sayisi_6ay),
     "şikayet–çözüm süresi tutarsız (şikayet varsa <1,5 gün) / süre > 30 gün": c(((d.sikayet_sayisi_6ay > 0) & (d.ortalama_sikayet_cozum_suresi < 1.5)) | ((d.sikayet_sayisi_6ay == 0) & (d.ortalama_sikayet_cozum_suresi > 0)) | (d.ortalama_sikayet_cozum_suresi > 30)),
     "NaN veya kopya satır": c(d.isna().sum().sum() + d.duplicated().sum())}

if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1]); r = audit(d); print(f"{sys.argv[1]}: {len(d)} satır")
    for k, v in r.items(): print(f"{'OK ' if v == 0 else 'HATA'} {v:>6}  {k}")
    print("TOPLAM İHLAL:", sum(r.values()))
