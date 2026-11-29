# Analiza treningów R1 (test A)

Stan na 29.11.2026. Zakres: sześć runów R1 · ziarno 0 po 100 epok: c60 (notatnik Kaggle, wersje 2 i 3) i c1 (wersje 4 i 5), wszystkie z commitu `8b407ac`. Drugiego ziarna ani predykcji na teście B jeszcze nie ma, więc wyniki są wstępne.

Od 29.11 punkt pracy liczę po usunięciu podwójnych ramek (Plan, sekcja 7). Liczby według poprzedniej definicji są w sekcji „Wrażliwość na definicję".

## TLDR

Modele świetnie radzą sobie w warunkach podobnych do treningu (mAP około 0,99), ale na trudniejszym teście A mAP modeli 60-klasowych spada do 0,37–0,50. Największym problemem jest nowe otoczenie, czyli inne tło i obce przedmioty, a dopiero potem sama okluzja.

Wśród modeli 60-klasowych (c60) przy precyzji 0,90 najwięcej produktów znajduje RF-DETR-S (75%) i YOLO26-S z NMS (71%); różnica między nimi jest nierozstrzygnięta. YOLO26-S bez NMS znajduje 68%, a YOLO11-S 53%. RF-DETR-S lepiej znosi nowe tło, ale gorzej radzi sobie ze stykającymi się sztukami tego samego produktu i najczęściej myli klasy.

Wśród modeli jednoklasowych (c1) wyraźnie wygrywa RF-DETR-S: znajduje 74% produktów, a modele YOLO 42–51%.

Nie widać, żeby głowica 60-klasowa pogarszała samo znajdowanie produktów. RF-DETR-S znajduje ich tyle samo w obu trybach, a YOLO26-S w trybie c60 więcej.

Gdy zasłonięcie rośnie z 0–20% do 20–40%, recall najlepszych modeli spada o około jedną trzecią (np. z 0,78 do 0,51). Część tego spadku wynika z tego, że mocniej zasłonięte obiekty często leżą w scenach z obcymi przedmiotami. Który model najlepiej znosi silną okluzję, powinien rozstrzygnąć dopiero test B.

## Wnioski

1. **Treningi są poprawne.** Wszystkie sześć przeszło 100 epok bez błędów. Czasy mieszczą się w budżecie z sekcji 9 Planu, więc drugie ziarno pozostaje realne.
2. **Największa strata to zmiana warunków, nie okluzja.** Dla obiektów zasłoniętych najwyżej w 20% recall modeli c60 wynosi 0,89–0,99 w prostych scenach na talerzu, a 0,21–0,49 w scenach z losowym tłem i obiektami obcymi.
3. **Wśród modeli c60 prowadzą RF-DETR-S (0,746) i YOLO26-S o2m+NMS (0,709).** Różnica (+0,037) jest nierozstrzygnięta. Oba są istotnie lepsze od YOLO11-S (0,525). Przewaga RF-DETR-S nad YOLO26-S e2e (+0,069) jest istotna tylko z progiem na całym teście A.
4. **Przewaga głowicy o2m+NMS nad e2e zależy od sposobu liczenia duplikatów:** +0,085 bez ich usuwania, +0,032 po usunięciu niemal identycznych (obie istotne), +0,003 przy NMS 0,7. Duża jej część to duplikaty głowicy e2e, a nie lepsze znajdowanie produktów.
5. **RF-DETR-S c60 ma wyraźny profil.** Lepiej znosi nowe tło (+0,18 do +0,43 względem modeli YOLO), ale gorzej wykrywa stykające się sztuki tego samego produktu (−0,08 do −0,15). Myli też klasy najczęściej (42% znalezionych obiektów).
6. **RQ4, wstępnie: nie widać, żeby głowica 60-klasowa pogarszała lokalizację.** Różnica c1 − c60 to −0,010 dla RF-DETR-S (nieistotna) i −0,17 do −0,20 dla YOLO26-S (istotna). Dla YOLO11-S jest niestabilna: istotna (−0,104) z progiem na całym teście A, nieistotna (−0,047) bez scen z obiektami obcymi.
7. **W trybie c1 najlepszy jest RF-DETR-S** (0,736). Przewaga nad każdym modelem YOLO (+0,23 do +0,32) jest istotna w każdym wariancie analizy.
8. **Test A nie rozstrzyga RQ1 powyżej 40% okluzji.** Przedziały 40–60% i 60–80% obejmują 10 i 2 sceny, a przedziały ufności modeli mocno się pokrywają. Potrzebny jest test B.

## Przebieg treningu

| Model     | Etykiety | Godziny | s / epokę | Pamięć GPU (GB) | mAP@50:95 walidacji |
| --------- | -------- | ------: | --------: | --------------: | ------------------: |
| YOLO11-S  | c60      |    1,64 |        59 |            4,63 |               0,990 |
| YOLO26-S  | c60      |    1,84 |        66 |            5,42 |               0,992 |
| RF-DETR-S | c60      |    9,22 |       332 |            5,66 |               0,997 |
| YOLO11-S  | c1       |    1,51 |        54 |            4,42 |               0,992 |
| YOLO26-S  | c1       |    1,69 |        61 |            5,19 |               0,993 |
| RF-DETR-S | c1       |    8,85 |       318 |            5,63 |               0,995 |

Mozaika nie podwoiła czasu epoki YOLO, więc warunek ponownego liczenia budżetu nie zachodzi. Grupa trzech runów kosztuje ok. 12,0–12,7 h.

## Podwójne ramki i definicja punktu pracy

Precyzja „dowolna klasa" zalicza każdemu obiektowi jedną ramkę, a pozostałe na tym samym obiekcie liczy jako fałszywe alarmy. Modele c60 zostawiają na jednym produkcie kilka ramek różnych klas. YOLO26 e2e i RF-DETR zwracają wręcz tę samą ramkę pod wieloma klasami: to 15% ramek YOLO26 e2e c60 i 79% ramek RF-DETR c60. Fałszywe alarmy w punkcie pracy bez usuwania duplikatów:

| Wariant        | Fałszywe alarmy | na obiekcie już znalezionym (IoU ≥ 0,5) | w tym ramka innej klasy |
| -------------- | --------------: | --------------------------------------: | ----------------------: |
| YOLO11-S c60   |             828 |                               369 (45%) |                     273 |
| YOLO26 e2e c60 |             840 |                               551 (66%) |                     350 |
| YOLO26 o2m c60 |             988 |                               653 (66%) |                     558 |
| RF-DETR-S c60  |             932 |                               482 (52%) |                     447 |
| YOLO11-S c1    |             733 |                                  3 (0%) |                       0 |
| YOLO26 e2e c1  |             883 |                                 16 (2%) |                       0 |
| YOLO26 o2m c1  |             881 |                                 10 (1%) |                       0 |
| RF-DETR-S c1   |            1274 |                               182 (14%) |                       0 |

Dlatego przed doborem progu usuwam niemal identyczne ramki: NMS bez względu na klasę przy IoU 0,9, tak samo dla każdego wariantu c60 i c1. Próg 0,9, a nie 0,7 jak domyślnie w Ultralytics, wynika z GT. Idealny detektor po NMS 0,7 traci w teście B połowę z 1065 obiektów, których ramka nachodzi na ramkę innego obiektu z IoU powyżej 0,7, czyli cały przedział potrzebny do RQ2. Przy 0,9 traci ok. 8 z 16 obiektów o IoU powyżej 0,9. W teście A nie ma ani jednej pary powyżej 0,7.

Zmianę wprowadziłem po obejrzeniu wyników na teście A, więc obok podaję poprzednią definicję.

## Wyniki w punkcie pracy: c60

Próg każdego wariantu daje precyzję 0,90 (dowolna klasa) na całym teście A. Recall przy progu 0,001 nie służy do porównania, bo RF-DETR zwraca 100 ramek na obraz, a modele YOLO 5–11.

| Wariant          | mAP@50:95 | mAP@50 |  Próg | Recall_any [95% CI]  | Recall_cls | Udział pomyłek klasy |
| ---------------- | --------: | -----: | ----: | -------------------- | ---------: | -------------------: |
| YOLO11-S         |     0,370 |  0,416 | 0,075 | 0,525 [0,411; 0,635] |      0,381 |                  28% |
| YOLO26-S e2e     |     0,476 |  0,530 | 0,009 | 0,677 [0,570; 0,768] |      0,478 |                  29% |
| YOLO26-S o2m+NMS |     0,498 |  0,554 | 0,014 | 0,709 [0,604; 0,801] |      0,509 |                  28% |
| RF-DETR-S        |     0,410 |  0,459 | 0,048 | 0,746 [0,658; 0,808] |      0,433 |                  42% |

mAP liczę zgodnie z COCO, bez usuwania duplikatów. Progi są niskie, więc wiele znalezionych obiektów ma ramkę o małej pewności.

Recall_any według okluzji (obiekty nieucięte):

| Wariant          | 0–20% (115 scen)     | 20–40% (25 scen)     | 40–60% (10 scen)     |
| ---------------- | -------------------- | -------------------- | -------------------- |
| YOLO11-S         | 0,593 [0,481; 0,698] | 0,215 [0,109; 0,365] | 0,276 [0,015; 0,558] |
| YOLO26-S e2e     | 0,726 [0,633; 0,807] | 0,447 [0,287; 0,644] | 0,360 [0,124; 0,630] |
| YOLO26-S o2m+NMS | 0,758 [0,660; 0,834] | 0,496 [0,321; 0,693] | 0,329 [0,086; 0,603] |
| RF-DETR-S        | 0,777 [0,697; 0,838] | 0,510 [0,357; 0,660] | 0,364 [0,145; 0,633] |

Przedziałów 60–80% (51 obiektów, 2 sceny) i 80–100% (18 obiektów, 1 scena) nie interpretuję. Ich przedziały ufności z bootstrapu są zbyt wąskie, bo prawie nie ma czego losować.

Różnice sparowane w Recall_any (wszystkie obiekty):

| Porównanie                  | Różnica | 95% CI           | Rozstrzygnięte |
| --------------------------- | ------: | ---------------- | -------------- |
| RF-DETR − YOLO11            |  +0,221 | [+0,146; +0,302] | tak            |
| RF-DETR − YOLO26 e2e        |  +0,069 | [+0,008; +0,134] | tak            |
| RF-DETR − YOLO26 o2m+NMS    |  +0,037 | [−0,019; +0,099] | nie            |
| YOLO26 o2m+NMS − YOLO11     |  +0,183 | [+0,111; +0,258] | tak            |
| YOLO26 e2e − YOLO11         |  +0,152 | [+0,079; +0,228] | tak            |
| YOLO26 o2m+NMS − YOLO26 e2e |  +0,032 | [+0,009; +0,054] | tak            |

Z progiem bez scen z obiektami obcymi RF-DETR − YOLO26 e2e przestaje być istotne (+0,035 [−0,002; +0,073]); pozostałe rozstrzygnięcia się nie zmieniają.

Porównanie o2m+NMS z e2e dotyczy dwóch różnych głowic tych samych wag, więc nie mierzy samego NMS. Do RQ2 potrzebna jest jeszcze oś IoU ramek i przemiatanie progu NMS.

## Wyniki w punkcie pracy: c1

| Wariant          | mAP@50:95 | mAP@50 |  Próg | Recall_any [95% CI]  | 0–20% | 20–40% | 40–60% |
| ---------------- | --------: | -----: | ----: | -------------------- | ----: | -----: | -----: |
| YOLO11-S         |     0,470 |  0,572 | 0,939 | 0,421 [0,241; 0,593] | 0,484 |  0,113 |  0,215 |
| YOLO26-S e2e     |     0,445 |  0,540 | 0,743 | 0,507 [0,404; 0,605] | 0,572 |  0,245 |  0,246 |
| YOLO26-S o2m+NMS |     0,460 |  0,554 | 0,802 | 0,506 [0,398; 0,604] | 0,575 |  0,208 |  0,237 |
| RF-DETR-S        |     0,658 |  0,757 | 0,145 | 0,736 [0,652; 0,797] | 0,777 |  0,467 |  0,329 |

mAP c1 liczę bez rozróżniania klas, więc nie porównuję go z mAP c60.

Różnice sparowane w Recall_any (wszystkie obiekty): RF-DETR − YOLO11 +0,315 [+0,181; +0,441], RF-DETR − YOLO26 e2e +0,229 [+0,163; +0,288], RF-DETR − YOLO26 o2m+NMS +0,230 [+0,167; +0,295] (istotne). YOLO26 e2e i o2m+NMS nie różnią się (−0,002). Przewaga YOLO26 nad YOLO11 (+0,085 i +0,086) jest na granicy istotności i znika z progiem bez scen z obiektami obcymi.

Progi modeli YOLO są wysokie (0,74–0,94). Część tego to sceny z obiektami obcymi, gdzie precyzja YOLO c1 w punkcie pracy to 0,44–0,49. Reszty nie wyjaśniłem, bo także bez tych scen progi YOLO c1 zostają na poziomie 0,43–0,84.

## Porównanie c60 z c1 (RQ4)

Różnica c1 − c60 w Recall_any, wszystkie obiekty, dla progu na całym teście A i bez 18 scen z obiektami obcymi (`D2S_validation_clutter`):

| Model          |   c60 |    c1 | Próg na całym teście A      | Próg bez scen z obiektami obcymi |
| -------------- | ----: | ----: | --------------------------- | -------------------------------- |
| YOLO11-S       | 0,525 | 0,421 | −0,104 [−0,222; −0,010] tak | −0,047 [−0,147; +0,001] nie      |
| YOLO26 e2e     | 0,677 | 0,507 | −0,169 [−0,240; −0,097] tak | −0,209 [−0,271; −0,153] tak      |
| YOLO26 o2m+NMS | 0,709 | 0,506 | −0,203 [−0,285; −0,130] tak | −0,245 [−0,307; −0,174] tak      |
| RF-DETR-S      | 0,746 | 0,736 | −0,010 [−0,031; +0,013] nie | −0,021 [−0,038; −0,002] tak      |

„Tak" i „nie" oznaczają, czy przedział ufności nie zawiera zera. Kolumny c60 i c1 to wartości z progiem na całym teście A.

W scenach z obiektami obcymi nieopisane przedmioty są fałszywymi alarmami, a jeden wspólny próg przenosi ich skutek na pozostałe sceny. Dlatego sprawdzam też próg dobrany bez nich. Najbardziej zmienia on YOLO11 c1 (0,421 → 0,533).

Dlaczego modele YOLO c1 gorzej znajdują produkty, nie jest ustalone. Tracą głównie w scenach z wieloma sztukami tego samego produktu i z losowym tłem (tabela niżej). W czystych scenach są tak samo dobre jak c60.

Rozkładu „nieznaleziony / błędna klasa / poprawny" w przedziałach okluzji tu jeszcze nie ma; udział pomyłek klasy c60 jest w tabeli c60 wyżej.

## Wrażliwość na definicję

Recall_any wszystkich obiektów i wybrane różnice, próg na całym teście A:

|                                | bez usuwania duplikatów | NMS 0,9 (główna) | NMS 0,7 |
| ------------------------------ | ----------------------: | ---------------: | ------: |
| YOLO11-S c60 / c1              |           0,475 / 0,421 |    0,525 / 0,421 | 0,535 / 0,421 |
| YOLO26 e2e c60 / c1            |           0,482 / 0,507 |    0,677 / 0,507 | 0,713 / 0,509 |
| YOLO26 o2m+NMS c60 / c1        |           0,567 / 0,506 |    0,709 / 0,506 | 0,716 / 0,506 |
| RF-DETR-S c60 / c1             |           0,535 / 0,731 |    0,746 / 0,736 | 0,753 / 0,740 |
| RF-DETR-S: c1 − c60            |                 +0,196* |           −0,010 |  −0,013 |
| c60: o2m+NMS − e2e             |                 +0,085* |          +0,032* |  +0,003 |
| c60: RF-DETR − YOLO26 e2e      |                  +0,053 |          +0,069* |  +0,040 |
| c60: RF-DETR − YOLO26 o2m+NMS  |                  −0,032 |           +0,037 |  +0,037 |

Gwiazdka: przedział ufności nie zawiera zera. Bez usuwania duplikatów RF-DETR c1 wygląda na lepszy od c60 o 0,20; to efekt podwójnych ramek. Ranking c60 i różnica między głowicami YOLO26 zależą od definicji, więc wnioski 3 i 4 trzeba czytać razem z tą tabelą.

## Typ sceny

Recall_any obiektów zasłoniętych najwyżej w 20%, według oficjalnych podzbiorów walidacji D2S (c60 / c1):

| Typ sceny                                | Sceny | Obiekty | YOLO11-S      | YOLO26 e2e    | YOLO26 o2m+NMS | RF-DETR-S     |
| ---------------------------------------- | ----: | ------: | ------------- | ------------- | -------------- | ------------- |
| talerz, bez okluzji                      |    22 |    1896 | 0,894 / 0,964 | 0,965 / 0,983 | 0,991 / 0,994  | 0,983 / 0,992 |
| talerz, kilka sztuk tego samego produktu |    20 |    2031 | 0,880 / 0,581 | 0,941 / 0,735 | 0,956 / 0,747  | 0,802 / 0,770 |
| talerz, z okluzją                        |    33 |    3624 | 0,572 / 0,495 | 0,708 / 0,622 | 0,735 / 0,624  | 0,736 / 0,751 |
| losowe tło                               |    27 |    2775 | 0,369 / 0,235 | 0,566 / 0,298 | 0,618 / 0,291  | 0,794 / 0,788 |
| losowe tło i obiekty obce                |    13 |    1203 | 0,209 / 0,103 | 0,408 / 0,135 | 0,450 / 0,135  | 0,493 / 0,506 |

Scena „kilka sztuk tego samego produktu" to 20 scen spoza nazwanych podzbiorów D2S; średnio 2,65 z 3,8 obiektów na obraz powtarza klasę innego obiektu. Różnice RF-DETR c60 względem każdego modelu YOLO w tym wierszu (−0,079 do −0,154) i w wierszu „losowe tło" (+0,176 do +0,425) są istotne, ale to analiza eksploracyjna, bez korekty na wielokrotne porównania. W trybie c1 RF-DETR nie ma już słabości w scenach z wieloma sztukami (+0,02 do +0,19 względem YOLO), a przewaga na losowym tle rośnie do +0,49–0,55.

Skład scen zaburza krzywą okluzji: 558 z 831 obiektów w przedziale 20–40% pochodzi ze scen z obiektami obcymi, gdzie recall jest niski już przy małej okluzji. Część spadku między 0–20% a 20–40% wynika więc z typu sceny. W samych scenach „talerz, z okluzją" recall c60 w przedziale 20–40% wynosi 0,426 (YOLO11), 0,739 (YOLO26 e2e), 0,826 (YOLO26 o2m+NMS) i 0,641 (RF-DETR), czyli dla YOLO26 nie spada względem 0–20%, ale przedział 20–40% ma tam tylko 6 scen.

## Jakość predykcji

- RF-DETR zapisuje 100 ramek na obraz, a w c60 79% z nich to dokładne duplikaty; różnych ramek jest na obraz mediana 17. W punkcie pracy limit 100 ramek zajmuje wszystkie miejsca tylko na 2 z 3600 obrazów, więc na wyniki punktu pracy prawie nie wpływa. Zaniża natomiast recall RF-DETR c60 przy progu 0,001 (0,843 wobec 0,896 dla c1), dlatego nie porównuję tam trybów.
- RF-DETR c60 zwraca 1042 ramki (0,29%) z `category_id` 61, którego nie ma w danych, oraz 70 ramek o zerowej szerokości. Ich pewność nie przekracza 0,033, a próg punktu pracy to 0,048, więc nie wpływają na główne wyniki. Próg bez scen z obiektami obcymi (0,021) część z nich już przepuszcza; skali nie zmierzyłem. Usunięcie klasy 61 nie zmienia recallu przy progu 0,001. Warto odfiltrować je w `predict.py` przed runami R2.
- RF-DETR c1 zwraca 85 829 ramek (24%) z `category_id` 2 spoza danych i 6861 ramek o zerowej szerokości lub wysokości. Pewność ramek klasy 2 nie przekracza 0,006, a zdegenerowanych 0,014; próg punktu pracy to 0,145, a bez scen z obiektami obcymi 0,052, więc nie zmieniają wyniku. Mogą zajmować miejsca w limicie 100 ramek na obraz.
- Próg punktu pracy jest wyznaczony na teście A, zgodnie z sekcją 7 Planu. Bootstrap dopasowuje go od nowa w każdym losowaniu, więc CI uwzględniają tę niepewność.

## Następne kroki

1. Wysłać R2 z testem B na Kaggle (kod do testu B w `predict.py` już jest). Tylko test B rozstrzygnie przedziały 40–80%.
2. Odfiltrować klasę spoza zakresu w `predict.py` przed kolejnymi predykcjami.
3. Policzyć dla c60 rozkład „nieznaleziony / błędna klasa / poprawny" po przedziałach okluzji (RQ4).

## Odtworzenie

Predykcje i logi z notatnika Kaggle (wersje 2–5) leżą lokalnie w `runs/kaggle_v2/` do `runs/kaggle_v5/`, poza gitem (wagi zostały na Kaggle). Typy fałszywych alarmów, liczby dokładnych duplikatów i strata idealnego detektora pochodzą z jednorazowych skryptów, których nie ma w repozytorium.

```
uv run python scripts/evaluate.py runs/kaggle_v[23]/runs/*/pred_test_a*.json
uv run python scripts/evaluate.py runs/kaggle_v[45]/runs/*/pred_test_a*.json --out results/test_a_c1.csv
uv run python scripts/analyze.py runs/kaggle_v*/runs/*/pred_test_a*.json
uv run python scripts/analyze.py runs/kaggle_v*/runs/*/pred_test_a*.json --nms 1 --out results/test_a_op.csv
```

Wyniki: mAP i recall przy progu 0,001 w `results/test_a.csv` (c60) i `results/test_a_c1.csv` (c1). Punkt pracy w `results/test_a_op_nms*.csv` (główna definicja) i `results/test_a_op*.csv` bez `nms` w nazwie (bez usuwania duplikatów). Pliki z `no_clutter` mają próg bez scen z obiektami obcymi, pliki z `diff` różnice sparowane. c1 ma osobny plik `test_a_c1.csv`, żeby nie mieszać mAP bez rozróżniania klas z mAP modeli c60. Kolumny NMS 0,7 w tabeli wrażliwości: `--nms 0.7 --out <plik>`.
