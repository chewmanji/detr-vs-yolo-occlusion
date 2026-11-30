# Analiza treningów R2 · c60 (testy A i B)

Stan na 30.11.2026. Zakres: trzy runy R2 · c60 · ziarno 0 po 50 epok (notatnik Kaggle, wersja 6: modele YOLO, wersja 7: RF-DETR, commit `67a8b8d`) oraz runy R1 · c60 z [Analiza_R1.md](Analiza_R1.md), do których doliczyłem predykcje testu B. Definicje jak w Planie, sekcja 7. Jedno ziarno, więc wyniki są wstępne.

## TLDR

Sceny syntetyczne w treningu dają największą zmianę w całym projekcie. Na teście A (prawdziwe zdjęcia) recall przy precyzji 0,90 rośnie z 0,53–0,75 do 0,97–0,98, a mAP@50:95 z 0,37–0,50 do 0,81–0,89. Po R2 recall w teście A prawie nie rozróżnia już modeli.

Rozróżnia je test B. Przy okluzji 60–80% RF-DETR-S znajduje 93% produktów, YOLO26-S z NMS i YOLO11-S po 86%, a YOLO26-S bez NMS 81%. Przewaga RF-DETR-S w punktach procentowych rośnie z okluzją i jest istotna w każdym wariancie analizy, ale na skali logitowej nie widać, żeby tracił wolniej od modeli YOLO (sekcja RQ1).

Głowica YOLO26-S bez NMS jest w R2 słabsza od głowicy z NMS i od YOLO11-S. Wyjątkiem mogą być stosy tej samej klasy o IoU ramek powyżej 0,7, ale tam różnica jest nierozstrzygnięta. Przemiatanie progu NMS pokazuje, że na tych stosach wynik modeli z NMS zależy od progu: przy 0,8 nie ma już istotnej straty do RF-DETR, a na parach różnych klas próg niczego istotnie nie zmienia.

Zysk R2 − R1 jest w teście B wyraźnie większy niż na talerzu w teście A. Zgodnie z regułą z Planu osłabia to wnioski o zysku dla okluzji 40–80%.

## Przebieg treningu

| Model     | Godziny | s / epokę | Pamięć GPU (GB) | mAP@50:95 walidacji |
| --------- | ------: | --------: | --------------: | ------------------: |
| YOLO11-S  |    1,51 |       109 |            4,67 |               0,991 |
| YOLO26-S  |    1,66 |       119 |            5,46 |               0,991 |
| RF-DETR-S |    9,77 |       703 |            5,66 |               0,996 |

Całe sesje z predykcją testów A i B trwały 3,35 h i 10,08 h. Konfiguracje różnią się od R1 tylko zbiorem, folderem wyjściowym i liczbą epok. Predykcje są kompletne (3600 i 1200 obrazów), a w logach nie ma błędów.

## Czy wynik jest wiarygodny

Skok jest duży, więc sprawdziłem, czy dane testowe nie trafiły do treningu:

- żaden z 7008 obrazów R2 nie ma tej samej sumy MD5 co obraz testu A lub B;
- sceny treningowe i walidacyjne D2S są rozłączne, a generator bierze wycinki R2 tylko z `train/` (przegląd kodu);
- test B na Kaggle to ta sama wersja co lokalnie: YOLO11-S R2 policzony lokalnie daje tyle samo ramek (51 148), a pewności różnią się o najwyżej 3e-5.

R2 nie zawiera losowych teł, a mimo to recall obiektów zasłoniętych najwyżej w 20% rośnie na losowym tle (z obiektami obcymi i bez) z 0,21–0,79 do 0,96–1,00. Nie jest to więc dopasowanie do talerza.

Predykcje testu B modeli R1 policzyłem lokalnie na CPU z wag z Kaggle (wersje 2 i 3). Na 30 obrazach testu A pewności 30 najwyższych ramek RF-DETR różnią się od Kaggle o najwyżej 0,0015.

## Wyniki w punkcie pracy

Próg każdego wariantu daje precyzję 0,90 (dowolna klasa) na całym teście A, po usunięciu niemal identycznych ramek. Ten sam próg stosuję w teście B.

| Wariant          | mAP@50:95 A (R1 → R2) | mAP@50:95 B (R1 → R2) | Próg R2 | Recall_any A, R1 | Recall_any A, R2     | Recall_cls A, R2 |
| ---------------- | --------------------- | --------------------- | ------: | ---------------: | -------------------- | ---------------: |
| YOLO11-S         | 0,370 → 0,807         | 0,116 → 0,692         |   0,199 |            0,525 | 0,978 [0,959; 0,990] |            0,878 |
| YOLO26-S e2e     | 0,476 → 0,817         | 0,165 → 0,696         |   0,107 |            0,677 | 0,966 [0,947; 0,981] |            0,875 |
| YOLO26-S o2m+NMS | 0,498 → 0,814         | 0,183 → 0,704         |   0,180 |            0,709 | 0,979 [0,964; 0,989] |            0,885 |
| RF-DETR-S        | 0,410 → 0,888         | 0,113 → 0,784         |   0,170 |            0,746 | 0,983 [0,969; 0,993] |            0,919 |

mAP liczę zgodnie z COCO, bez usuwania duplikatów i bez przedziałów ufności (w teście B na wszystkich 1200 obrazach).

Recall_any R2 w teście B według okluzji (800 scen losowych):

| Wariant          | 0–20%                | 20–40%               | 40–60%               | 60–80%               |
| ---------------- | -------------------- | -------------------- | -------------------- | -------------------- |
| YOLO11-S         | 0,994 [0,986; 0,998] | 0,985 [0,972; 0,995] | 0,953 [0,920; 0,968] | 0,858 [0,807; 0,897] |
| YOLO26-S e2e     | 0,979 [0,965; 0,988] | 0,959 [0,934; 0,978] | 0,926 [0,889; 0,950] | 0,812 [0,757; 0,861] |
| YOLO26-S o2m+NMS | 0,989 [0,980; 0,995] | 0,979 [0,965; 0,989] | 0,951 [0,919; 0,968] | 0,864 [0,810; 0,897] |
| RF-DETR-S        | 0,997 [0,994; 0,999] | 0,992 [0,985; 0,998] | 0,970 [0,955; 0,981] | 0,933 [0,900; 0,954] |

Różnice sparowane w Recall_any testu B między modelami R2 (gwiazdka: CI nie zawiera zera):

| Porównanie                  | Wszystkie                | 0–20%                    | 60–80%                   |
| --------------------------- | ------------------------ | ------------------------ | ------------------------ |
| RF-DETR − YOLO11            | +0,021 [+0,013; +0,031]* | +0,002 [−0,001; +0,009]  | +0,075 [+0,047; +0,100]* |
| RF-DETR − YOLO26 e2e        | +0,046 [+0,031; +0,063]* | +0,017 [+0,009; +0,029]* | +0,121 [+0,086; +0,152]* |
| RF-DETR − YOLO26 o2m+NMS    | +0,023 [+0,015; +0,036]* | +0,007 [+0,003; +0,015]* | +0,068 [+0,044; +0,102]* |
| YOLO26 o2m+NMS − YOLO26 e2e | +0,023 [+0,013; +0,029]* | +0,010 [+0,004; +0,016]* | +0,053 [+0,030; +0,067]* |
| YOLO26 o2m+NMS − YOLO11     | −0,002 [−0,012; +0,005]  | −0,005 [−0,010; −0,001]* | +0,006 [−0,024; +0,028]  |
| YOLO26 e2e − YOLO11         | −0,025 [−0,036; −0,014]* | −0,015 [−0,023; −0,008]* | −0,046 [−0,073; −0,018]* |

W teście A (wszystkie obiekty) RF-DETR nie różni się istotnie od żadnego modelu YOLO (+0,004 do +0,016), a e2e jest gorsze od YOLO11 (−0,012*) i od własnej głowicy z NMS (−0,013*).

## RQ1: okluzja

Spadek recall między 0–20% a 60–80% w teście B wynosi 0,064 dla RF-DETR, 0,125 dla o2m+NMS, 0,136 dla YOLO11 i 0,167 dla e2e. RF-DETR gubi najmniej produktów: 1,5–2,1 raza mniej niż YOLO11 na każdym poziomie okluzji (60–80%: 6,7% wobec 14,2%; przy 0–20% 0,35% wobec 0,59%, różnica nieistotna). Nie traci jednak wolniej z okluzją; wstępna regresja logistyczna `wykryty ~ okluzja` (jednorazowy skrypt, 500 losowań) daje nachylenie na 10 p.p. okluzji −0,533 [−0,653; −0,443] dla YOLO11, −0,486 [−0,607; −0,422] dla RF-DETR, −0,423 [−0,497; −0,369] dla o2m+NMS i −0,368 [−0,432; −0,317] dla e2e. RF-DETR nie traci więc wolniej niż modele YOLO: nachylenie jest istotnie ostrzejsze niż dla e2e (−0,118 [−0,240; −0,040]), a względem pozostałych różnica jest nierozstrzygnięta. W punktach procentowych wygląda inaczej, bo przy suficie recall różnice blisko 1 są ściśnięte. W teście A przedziały 40–60% i 60–80% (10 i 2 sceny) nadal niczego nie rozstrzygają.

## RQ2: NMS

Recall_any R2 w teście B (wszystkie 1200 scen) według największego IoU ramki z ramką sąsiada i klasy tego sąsiada („inna klasa" w pierwszym przedziale obejmuje też obiekty bez sąsiada):

| IoU ramek | Sąsiad     | Obiekty | YOLO11-S | YOLO26 e2e | YOLO26 o2m+NMS | RF-DETR-S |
| --------- | ---------- | ------: | -------: | ---------: | -------------: | --------: |
| 0–0,3     | ta sama    |     137 |    0,883 |      0,861 |          0,920 |     0,905 |
| 0–0,3     | inna klasa |    5825 |    0,970 |      0,950 |          0,965 |     0,984 |
| 0,3–0,5   | ta sama    |     156 |    0,853 |      0,769 |          0,853 |     0,904 |
| 0,3–0,5   | inna klasa |    1850 |    0,925 |      0,893 |          0,924 |     0,965 |
| 0,5–0,7   | ta sama    |     646 |    0,831 |      0,822 |          0,836 |     0,833 |
| 0,5–0,7   | inna klasa |    1182 |    0,913 |      0,842 |          0,898 |     0,953 |
| > 0,7     | ta sama    |     546 |    0,733 |      0,769 |          0,745 |     0,811 |
| > 0,7     | inna klasa |     519 |    0,882 |      0,857 |          0,861 |     0,933 |

1. Przy IoU > 0,7 pary tej samej klasy są trudniejsze od par różnych klas o 0,09–0,15 także dla modeli bez NMS, więc samo NMS tego nie tłumaczy.
2. Tam, gdzie NMS może szkodzić (> 0,7, ta sama klasa), e2e jest o 0,024 lepsze od o2m+NMS, ale CI [−0,008; +0,064] zawiera zero. RF-DETR wygrywa z YOLO11 (+0,079*) i o2m+NMS (+0,066*), a z e2e nierozstrzygnięcie (+0,042 [−0,007; +0,083]). Bez usuwania duplikatów wygrywa z każdym (+0,066* do +0,092*).
3. W pozostałych przedziałach e2e jest gorsze od o2m+NMS lub nie różni się od niego istotnie. To dwie różne głowice tych samych wag, więc porównanie nie mierzy samego NMS.

### Przemiatanie progu NMS

Te same wagi R2 c60, NMS Ultralytics (per klasa) z progiem 0,5 / 0,6 / 0,7 / 0,8; próg pewności dobrany osobno dla każdego wariantu (precyzja 0,90 na teście A). Recall_any:

| Wariant                | A, wszystkie | B 60–80% | > 0,7, ta sama | > 0,7, inna klasa | 0,5–0,7, ta sama |
| ---------------------- | -----------: | -------: | -------------: | ----------------: | ---------------: |
| YOLO11-S, 0,5          |        0,980 |    0,868 |          0,639 |             0,890 |            0,681 |
| YOLO11-S, 0,6          |        0,980 |    0,869 |          0,689 |             0,892 |            0,771 |
| YOLO11-S, 0,7 (domyślny) |      0,978 |    0,858 |          0,733 |             0,882 |            0,831 |
| YOLO11-S, 0,8          |        0,974 |    0,844 |          0,786 |             0,875 |            0,838 |
| YOLO26 o2m, 0,5        |        0,981 |    0,869 |          0,641 |             0,867 |            0,715 |
| YOLO26 o2m, 0,6        |        0,980 |    0,869 |          0,691 |             0,861 |            0,794 |
| YOLO26 o2m, 0,7 (domyślny) |    0,979 |    0,864 |          0,745 |             0,861 |            0,836 |
| YOLO26 o2m, 0,8        |        0,973 |    0,842 |          0,787 |             0,861 |            0,831 |
| YOLO26 e2e (bez NMS)   |        0,966 |    0,812 |          0,769 |             0,857 |            0,822 |
| RF-DETR-S (bez NMS)    |        0,983 |    0,933 |          0,811 |             0,933 |            0,833 |

1. **NMS kosztuje na stosach tej samej klasy.** Od 0,5 do 0,8 recall na parach > 0,7 tej samej klasy rośnie o ok. 0,15 (YOLO11 0,639 → 0,786), a na parach różnych klas nie zmienia się istotnie, bo NMS per klasa ich nie tłumi. Względem domyślnego 0,7: 0,5 to −0,093* (YOLO11) i −0,104* (o2m), 0,8 to +0,053* i +0,042*.
2. **Wyższy próg ma swoją cenę.** Przy 0,8 zostaje więcej duplikatów, więc próg pewności rośnie i recall całości spada: test A −0,003* i −0,005*, B 60–80% −0,014* i −0,022*.
3. **RF-DETR na stosach nie jest już istotnie lepszy od NMS 0,8** (+0,026 [−0,016; +0,069] wobec YOLO11, +0,024 [−0,022; +0,067] wobec o2m), a przy 0,7 i niżej jest. Jego przewagę w B 60–80% na scenach losowych (+0,063* do +0,090*) próg NMS prawie nie zmienia, więc nie tłumaczy jej NMS.
4. **Przewaga e2e nad NMS na stosach znika przy 0,8** (−0,018 [−0,047; +0,016]), a w B 60–80% e2e jest gorsze przy każdym progu.
5. Bez usuwania duplikatów (`results/test_*_op_sweep*.csv`) wnioski 1–4 się nie zmieniają.

Domyślny próg 0,7 zostaje w wynikach głównych; wartości sweepu nie wybieram według testu. Przemiatanie dla R1 i c1 oraz porównanie z c1 jeszcze do zrobienia.

## RQ3: zysk R2 − R1

Zysk w Recall_any, test A bez obiektów uciętych, test B tylko sceny losowe. Każdy zysk jest istotny.

| Przedział                 | YOLO11-S | YOLO26 e2e | YOLO26 o2m+NMS | RF-DETR-S |
| ------------------------- | -------: | ---------: | -------------: | --------: |
| A 0–20%, talerz           |   +0,255 |     +0,142 |         +0,131 |    +0,165 |
| A 0–20%, losowe tło       |   +0,666 |     +0,451 |         +0,414 |    +0,291 |
| A 20–40%, talerz (9 scen) |   +0,533 |     +0,287 |         +0,222 |    +0,387 |
| A 20–40%, losowe tło      |   +0,837 |     +0,628 |         +0,600 |    +0,519 |
| B 0–20%                   |   +0,671 |     +0,475 |         +0,461 |    +0,495 |
| B 20–40%                  |   +0,796 |     +0,628 |         +0,667 |    +0,673 |
| B 40–60%                  |   +0,859 |     +0,735 |         +0,780 |    +0,802 |
| B 60–80%                  |   +0,804 |     +0,716 |         +0,786 |    +0,852 |

- **Kontrola efektu generatora.** W przedziałach 0–20% i 20–40% CI zysku na talerzu w teście A i w teście B są rozłączne dla każdego wariantu; w teście B zysk jest większy. Według reguły z Planu część zysku może być efektem generatora, więc wnioski dla 40–80% osłabiam.
- **Skąd różnica.** Modele R2 mają w 0–20% podobny recall w obu testach (talerz w A 0,98–0,99, B 0,98–1,00). Różni je punkt startu: R1 ma w A 0,74–0,86, a w B 0,32–0,53. Nie rozdzielam, ile z tego daje ciasnota scen (9,4 obiektu na obraz), a ile nieznane modelom R1 wklejanie. Przy suficie recall różnica zysków mierzy głównie poziom R1.
- **Zysk nie jest samym efektem generatora.** Na prawdziwych zdjęciach wynosi od +0,13 (talerz, 0–20%) do +0,84, także na losowym tle, którego R2 nie zawiera.
- **Zysk rośnie z okluzją.** W teście B z 0,46–0,67 (0–20%) do 0,72–0,85 (60–80%), ale w ostatnich przedziałach R1 jest bliski zera, a R2 ma jeszcze zapas. Interakcji model × reżim nie liczyłem, bo mierzyłaby głównie różne poziomy startu i sufit.

## RQ4 (częściowo): pomyłki klas

Udział pomyłek klasy w teście A spadł z 28–42% (R1) do 6,5% (RF-DETR) i 9–10% (modele YOLO). W teście B wynosi 13–16%, a przy okluzji 60–80% ok. 18% dla każdego modelu. Najczęściej mylone są podobne produkty: `clementine_single` z `orange_single`, dwa piwa Augustiner, herbaty `gepa_bio_und_fair_*` między sobą i dwie wody `adelholzener_alpenquelle_*`. Porównania z c1 jeszcze nie ma.

## Uwagi i ograniczenia

- **Sufit recall.** Przy precyzji 0,90 modele R2 znajdują w teście A prawie wszystko, a próg wyznaczają głównie sceny trudne: 79–88% fałszywych alarmów pochodzi ze scen z losowym tłem, w tym 51–60% ze scen z nieopisanymi obiektami obcymi. Próg bez scen z obiektami obcymi jest niższy (np. YOLO11 0,069 zamiast 0,199). Przewaga RF-DETR w 60–80% testu B zostaje istotna (+0,040 do +0,073 względem modeli YOLO).
- **Precyzja 0,95 zamiast 0,90** (analiza wrażliwości, `results/test_*_op_nms_p95*.csv`, tylko c60). Ranking modeli R2 w teście B się nie zmienia, a przewaga RF-DETR w 60–80% rośnie do +0,102–0,160* (0,84 wobec 0,68–0,74). W teście A wyodrębnia się tylko RF-DETR − e2e (+0,046 [+0,015; +0,084]); pozostałe różnice z RF-DETR są nierozstrzygnięte (+0,018 i +0,021). Na stosach tej samej klasy (IoU > 0,7) RF-DETR wygrywa teraz z każdym wariantem, także z e2e (+0,077 [+0,014; +0,138]). Precyzja w teście B wynosi przy tym progu 0,90–0,92. W R1 ranking zależy od poziomu: przy 0,95 w teście A prowadzi YOLO26 o2m+NMS (0,583), a RF-DETR (0,544) schodzi za nim.
- **Punktu 0,95 nie ma dla RF-DETR R1 c1:** nie osiąga tej precyzji w teście A przy żadnym progu, więc analiza obejmuje runy c60.
- **Precyzja w teście B** przy progu z testu A i precyzji 0,90 to 0,80–0,82 dla każdego modelu R2. Porównanie modeli R2 jest więc uczciwe, ale liczb z testu B nie należy czytać jako recall przy precyzji 0,90.
- **Bez usuwania duplikatów** (`results/test_*_op.csv`) ranking w teście B się nie zmienia: w 60–80% RF-DETR − YOLO11 +0,050*, − o2m+NMS +0,046*, − e2e +0,154*; o2m+NMS − e2e +0,107*.
- **RF-DETR** ma w teście A 145 ramek z klasą spoza danych i 73 o zerowej szerokości lub wysokości, o pewności do 0,0196, a próg to 0,170 (bez scen z obiektami obcymi 0,104). Nie wpływają na wynik.
- **RF-DETR słabiej wypada w scenach z wieloma sztukami tego samego produktu** (0–20%: 0,936 wobec 0,978 dla YOLO11, −0,042 [−0,108; −0,006]; wobec YOLO26 nierozstrzygnięte). Tę samą słabość miał w R1. To analiza eksploracyjna, bez korekty na wielokrotne porównania.

## Następne kroki

1. R2 · c1 na Kaggle, potem predykcje testu B dla R1 · c1 (lokalnie) i RQ4.
2. Regresja logistyczna w `analyze.py` (RQ1; wstępny wynik wyżej).

## Odtworzenie

Predykcje leżą lokalnie w `runs/kaggle_v6/` i `runs/kaggle_v7/`, poza gitem. Predykcje testu B dla R1 wymagają wag końcowych z wersji 2 (`weights/last.pt`) i 3 (`last_ema.pth`) notatnika, pobranych przez `kaggle kernels output <notatnik>/<wersja> --file-pattern ...` do folderów runów; potem `uv run python scripts/predict.py runs/kaggle_v2/runs/<run> --test b`.

```
uv run python scripts/evaluate.py runs/kaggle_v[67]/runs/*/pred_test_a*.json --out results/test_a_r2.csv
uv run python scripts/evaluate.py runs/kaggle_v[2367]/runs/*/pred_test_b*.json --gt data/d2s_yolo/test_b_gt.json --out results/test_b.csv
uv run python scripts/analyze.py runs/kaggle_v[234567]/runs/*/pred_test_a*.json
uv run python scripts/analyze.py runs/kaggle_v[234567]/runs/*/pred_test_a*.json --nms 1 --out results/test_a_op.csv
uv run python scripts/analyze.py runs/kaggle_v[2367]/runs/*/pred_test_a*.json --precision 0.95 --out results/test_a_op_nms_p95.csv
uv run python scripts/predict.py runs/kaggle_v6/runs/<run YOLO> --test {a,b} --nms-iou {0.5,0.6,0.8}
uv run python scripts/analyze.py runs/kaggle_v[67]/runs/*/pred_test_a*.json runs/kaggle_v6/runs/*/pred_iou*_test_a*.json --out results/test_a_op_nms_sweep.csv
uv run python scripts/analyze.py runs/kaggle_v[67]/runs/*/pred_test_a*.json runs/kaggle_v6/runs/*/pred_iou*_test_a*.json --nms 1 --out results/test_a_op_sweep.csv
```

Tabele testu B są w `results/test_b.csv` i `results/test_b_op*.csv`. Rozkład fałszywych alarmów i porównania Kaggle z CPU policzyły jednorazowe skrypty spoza repozytorium.
