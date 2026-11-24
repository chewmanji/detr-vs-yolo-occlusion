# Analiza treningów R1 (test A)

Stan na 24.11.2026. Zakres: trzy runy R1 · c60 · ziarno 0 po 100 epok (notatnik Kaggle, wersje 2 i 3, commit `8b407ac`). Runów R1 · c1 i drugiego ziarna jeszcze nie ma, a predykcji na teście B też nie, więc wyniki są wstępne.

## TLDR

Modele świetnie radzą sobie w warunkach podobnych do treningu (mAP około 0,99), ale na trudniejszym teście A spadają do 0,37–0,50. Największym problemem jest nowe otoczenie, czyli inne tło i obce przedmioty, a dopiero potem sama okluzja.

Gdy zasłonięcie rośnie z 0–20% do 20–40%, recall spada mniej więcej o połowę, np. z 0,63 do 0,32 w najlepszym modelu. Część tego spadku wynika jednak z tego, że mocniej zasłonięte obiekty często leżą właśnie w trudnych scenach z obcymi przedmiotami.

Najlepszy ogólnie jest YOLO26-S z NMS, który przy precyzji 0,90 znajduje około 57% produktów. RF-DETR-S jest blisko (54%) i nie da się powiedzieć, który z nich jest naprawdę lepszy. RF-DETR-S lepiej znosi nowe tło, ale gorzej radzi sobie ze stykającymi się sztukami tego samego produktu i częściej myli klasy.

Na razie nie wiemy, który model najlepiej znosi silną okluzję, bo test A ma za mało takich obiektów. Odpowiedź powinien dać test B.

## Wnioski

1. **Treningi są poprawne.** Wszystkie przeszły 100 epok bez błędów. Czasy mieszczą się w budżecie z sekcji 9 Planu, więc drugie ziarno pozostaje realne.
2. **Największa strata to zmiana warunków, nie okluzja.** mAP@50:95 spada z 0,99 na walidacji do 0,37–0,50 na teście A. Dla obiektów zasłoniętych najwyżej w 20% recall wynosi 0,81–0,91 w prostych scenach na talerzu, a 0,16–0,29 w scenach z losowym tłem i obiektami obcymi.
3. **Najlepszy ogólny wynik ma YOLO26-S o2m+NMS** (Recall_any 0,567 przy precyzji 0,90). Przewaga nad YOLO11-S i nad głowicą end-to-end tego samego modelu jest istotna. Różnica względem RF-DETR-S (+0,032) jest nierozstrzygnięta.
4. **RF-DETR-S ma wyraźny profil.** Lepiej znosi nowe tło (+0,12 do +0,22 względem modeli YOLO), ale gorzej wykrywa stykające się sztuki tego samego produktu (−0,14 do −0,21). Myli też klasy najczęściej (27% znalezionych obiektów).
5. **Test A nie rozstrzyga RQ1 powyżej 40% okluzji.** Przedziały 40–60% i 60–80% obejmują 10 i 2 sceny, a przedziały ufności modeli mocno się pokrywają. Potrzebny jest test B.

## Przebieg treningu

| Model     | Godziny | s / epokę | Pamięć GPU (GB) | mAP@50:95 walidacji |
| --------- | ------: | --------: | --------------: | ------------------: |
| YOLO11-S  |    1,64 |        59 |            4,63 |               0,990 |
| YOLO26-S  |    1,84 |        66 |            5,42 |               0,992 |
| RF-DETR-S |    9,22 |       332 |            5,66 |               0,997 |

Mozaika nie podwoiła czasu epoki YOLO, więc warunek ponownego liczenia budżetu nie zachodzi. Jedna grupa trzech runów kosztuje ok. 12,7 h.

## Wyniki w punkcie pracy

Próg każdego wariantu daje precyzję 0,90 (dowolna klasa) na całym teście A. Recall przy progu 0,001 nie służy do porównania, bo RF-DETR zwraca 100 ramek na obraz, a modele YOLO 5–11.

| Wariant          | mAP@50:95 | mAP@50 |  Próg | Recall_any [95% CI]  | Recall_cls | Udział pomyłek klasy |
| ---------------- | --------: | -----: | ----: | -------------------- | ---------: | -------------------: |
| YOLO11-S         |     0,370 |  0,416 | 0,202 | 0,475 [0,378; 0,574] |      0,361 |                  24% |
| YOLO26-S e2e     |     0,476 |  0,530 | 0,126 | 0,482 [0,405; 0,563] |      0,400 |                  17% |
| YOLO26-S o2m+NMS |     0,498 |  0,554 | 0,107 | 0,567 [0,489; 0,648] |      0,460 |                  19% |
| RF-DETR-S        |     0,410 |  0,459 | 0,429 | 0,535 [0,447; 0,615] |      0,390 |                  27% |

Recall_any według okluzji (obiekty nieucięte):

| Wariant          | 0–20% (115 scen)     | 20–40% (25 scen)     | 40–60% (10 scen)     |
| ---------------- | -------------------- | -------------------- | -------------------- |
| YOLO11-S         | 0,542 [0,441; 0,639] | 0,185 [0,090; 0,321] | 0,246 [0,007; 0,538] |
| YOLO26-S e2e     | 0,547 [0,467; 0,628] | 0,255 [0,142; 0,411] | 0,193 [0,039; 0,471] |
| YOLO26-S o2m+NMS | 0,633 [0,555; 0,710] | 0,321 [0,191; 0,502] | 0,211 [0,042; 0,515] |
| RF-DETR-S        | 0,600 [0,512; 0,676] | 0,260 [0,142; 0,407] | 0,246 [0,029; 0,545] |

Przedziałów 60–80% (51 obiektów, 2 sceny) i 80–100% (18 obiektów, 1 scena) nie interpretuję. Ich przedziały ufności z bootstrapu są zbyt wąskie, bo prawie nie ma czego losować.

Różnice sparowane w Recall_any (wszystkie obiekty):

| Porównanie                  | Różnica | 95% CI           | Rozstrzygnięte |
| --------------------------- | ------: | ---------------- | -------------- |
| YOLO26 o2m+NMS − YOLO26 e2e |  +0,085 | [+0,063; +0,115] | tak            |
| YOLO26 o2m+NMS − YOLO11     |  +0,092 | [+0,044; +0,153] | tak            |
| RF-DETR − YOLO11            |  +0,060 | [+0,010; +0,115] | tak            |
| RF-DETR − YOLO26 e2e        |  +0,053 | [−0,006; +0,108] | nie            |
| RF-DETR − YOLO26 o2m+NMS    |  −0,032 | [−0,090; +0,017] | nie            |
| YOLO26 e2e − YOLO11         |  +0,007 | [−0,042; +0,064] | nie            |

Porównanie o2m+NMS z e2e dotyczy dwóch różnych głowic tych samych wag, więc nie mierzy samego NMS. Do RQ2 potrzebna jest jeszcze oś IoU ramek i przemiatanie progu NMS.

## Typ sceny

Recall_any obiektów zasłoniętych najwyżej w 20%, według oficjalnych podzbiorów walidacji D2S:

| Typ sceny                                | Sceny | Obiekty | YOLO11-S | YOLO26 e2e | YOLO26 o2m+NMS | RF-DETR-S |
| ---------------------------------------- | ----: | ------: | -------: | ---------: | -------------: | --------: |
| talerz, bez okluzji                      |    22 |    1896 |    0,833 |      0,806 |          0,914 |     0,883 |
| talerz, kilka sztuk tego samego produktu |    20 |    2031 |    0,862 |      0,871 |          0,931 |     0,720 |
| talerz, z okluzją                        |    33 |    3624 |    0,515 |      0,516 |          0,597 |     0,559 |
| losowe tło                               |    27 |    2775 |    0,312 |      0,323 |          0,419 |     0,537 |
| losowe tło i obiekty obce                |    13 |    1203 |    0,155 |      0,202 |          0,293 |     0,217 |

Scena „kilka sztuk tego samego produktu" to 20 scen spoza nazwanych podzbiorów D2S; średnio 2,65 z 3,8 obiektów na obraz powtarza klasę innego obiektu. Różnice RF-DETR względem każdego modelu YOLO w tym wierszu i w wierszu „losowe tło" są istotne, ale to analiza eksploracyjna, bez korekty na wielokrotne porównania.

Skład scen zaburza krzywą okluzji: 558 z 831 obiektów w przedziale 20–40% pochodzi ze scen z obiektami obcymi, gdzie recall jest niski już przy małej okluzji. Część spadku między 0–20% a 20–40% wynika więc z typu sceny. W samych scenach „talerz, z okluzją" spadek jest łagodniejszy (np. YOLO26 o2m+NMS z 0,597 na 0,477), ale przedział 20–40% ma tam tylko 6 scen.

## Jakość predykcji

- RF-DETR zwraca 1042 ramki (0,29%) z `category_id` 61, którego nie ma w danych, oraz 70 ramek o zerowej szerokości. Ich pewność nie przekracza 0,033, a próg punktu pracy RF-DETR to 0,429, więc nie wpływają na wyniki w punkcie pracy. Usunięcie klasy 61 nie zmienia też recallu przy progu 0,001. Warto odfiltrować je w `predict.py` przed runami R2.
- Próg punktu pracy jest wyznaczony na teście A, zgodnie z sekcją 7 Planu. Bootstrap dopasowuje go od nowa w każdym losowaniu, więc CI uwzględniają tę niepewność.

## Następne kroki

1. Wytrenować R1 · c1 (3 runy, ok. 12,7 h). Bez nich nie da się odpowiedzieć na część RQ2 i RQ4.
2. Dodać test B do `predict.py` i wysłać R2 z testem B na Kaggle. Tylko test B rozstrzygnie przedziały 40–80%.
3. Odfiltrować klasę spoza zakresu w `predict.py` przed kolejnymi predykcjami.

## Odtworzenie

Predykcje i logi z notatnika Kaggle (wersje 2 i 3) leżą lokalnie w `runs/kaggle_v2/` i `runs/kaggle_v3/`, poza gitem.

```
uv run python scripts/evaluate.py runs/kaggle_v*/runs/*/pred_test_a*.json
uv run python scripts/analyze.py runs/kaggle_v*/runs/*/pred_test_a*.json
```

Wyniki: `results/test_a.csv`, `results/test_a_op.csv`, `results/test_a_op_diff.csv`.
