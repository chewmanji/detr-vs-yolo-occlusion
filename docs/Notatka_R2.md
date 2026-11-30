# Notatka: wyniki R2 (c60, jedno ziarno)

Pełna analiza: [Analiza_R2.md](Analiza_R2.md). Recall podaję przy precyzji 0,90 na teście A.

- **Sceny syntetyczne bardzo pomagają, też na prawdziwych zdjęciach.** W teście A recall rośnie z 0,53–0,75 do 0,97–0,98, a mAP@50:95 z 0,37–0,50 do 0,81–0,89. Przecieku danych testowych nie znalazłem.
- **Po R2 test A prawie nie rozróżnia modeli**, rozróżnia je test B. Przy okluzji 60–80% recall: RF-DETR-S 0,93, YOLO26-S z NMS i YOLO11-S 0,86, YOLO26-S bez NMS 0,81.
- **RF-DETR-S gubi najmniej produktów** w teście B: 1,5–2,1 raza mniej niż YOLO11-S na każdym poziomie okluzji (przy 60–80% 7% wobec 14%). Z okluzją nie traci jednak wolniej niż modele YOLO.
- **Brak NMS sam nie pomaga:** YOLO26-S bez NMS jest słabszy od swojej głowicy z NMS. Na stosach tej samej klasy (IoU ramek > 0,7) różnica jest nierozstrzygnięta, a wynik modeli z NMS zależy od progu NMS: 0,5 daje 0,64, 0,8 daje 0,79 (RF-DETR 0,81).
- **Zysku R2 nie przypisuję w całości okluzji:** w teście B jest większy niż w scenach testu A na gołym stole obrotowym (bez podłożonej maty), więc część może być efektem generatora.
- **Pomyłki klas** w teście A spadły z 28–42% do 6–10%, w teście B to 13–16%.

Niepewne: jedno ziarno, mAP bez przedziałów ufności, brak porównania z c1.
