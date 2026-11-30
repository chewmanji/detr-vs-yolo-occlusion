# Plan realizacji projektu

Szczegółowy plan prac na podstawie [Temat.md](Temat.md), który pozostaje źródłem prawdy co do zakresu, pytań badawczych i kamieni milowych. Ten plik rozpisuje je na zadania, decyzje metodyczne i kryteria ukończenia etapów. Pola wyboru służą do śledzenia postępu.

**Stan na 03.11.2026:** gotowe są opis tematu i lista literatury, a dane D2S i D2S Amodal leżą w `data/`; nie ma jeszcze kodu. M1 („pierwszy trening") wypada dziś, więc realnie przesuwa się na 10.11. Opóźnienie odrabiam, uruchamiając treningi R1 już w fazie generatora (Etap 4a), bo nie potrzebują one danych syntetycznych. Kamienie M2–M5 zostają bez zmian.

Decyzje, które doprecyzowują lub zmieniają Temat.md, są zebrane w sekcji 13; wszystkie przyjęto 03.11.

## 1. Kluczowe decyzje metodyczne

1. **Dokładna okluzja w teście A (sprawdzone na danych 03.11).** D2S Amodal (Follmann i in., WACV 2019) ma maski amodalne i widoczne dla wszystkich 3600 obrazów walidacji D2S. Obrazy i ich id są te same co w D2S; 1479 obrazów dopełniono zerami (padding) z różnych stron, a przesunięcie wynika z porównania ramek. Maski widoczne z D2S Amodal pokrywają się z maskami D2S (IoU ≥ 0,93; poniżej 0,99 tylko 35 z 15 654 obiektów). Brakuje adnotacji amodalnej jednego obiektu (klasa 33, scena 286, 29 obrazów); pomijam go w analizie per przedział. Okluzję liczę jako `1 − |maska widoczna| / |maska amodalna w kadrze|`, osobno od ucięcia krawędzią kadru (2997 obiektów ma ponad 1% maski amodalnej poza kadrem). Przybliżenie z Temat.md jest niepotrzebne.

   Rozkład okluzji w teście A (obiekty nieucięte):

   | Okluzja | 0%   | 0–20% | 20–40% | 40–60% | 60–80% | 80–100% |
   | ------- | ---- | ----- | ------ | ------ | ------ | ------- |
   | Obiekty | 8553 | 2976  | 831    | 228    | 51     | 18      |
   | Sceny   | 108  | 55    | 25     | 10     | 2      | 1       |

   Każda scena to te same obiekty na 30 zdjęciach, więc o wiarygodności przedziału decyduje liczba scen. Test A wystarcza do 0–40%, słabo do 40–60%; o przedziale 60–80% rozstrzyga test B.

2. **Scena jako jednostka danych.** Każda scena D2S to 30 zdjęć (10 obrotów co 36° × 3 oświetlenia), czyli prawie duplikaty. Numer obrazu koduje scenę, obrót i oświetlenie: `id = scena × 100 + k`, obrót = `k % 10`, oświetlenie = `k // 10` (trening: 146 scen, walidacja: 120). Zdjęcia jednej sceny nigdy nie trafiają jednocześnie do treningu i do testów, a przedziały ufności w teście A liczę bootstrapem po 120 scenach, nie po 3600 obrazach.
3. **Walidacja z obrotów, tylko do monitorowania.** Trening D2S ma tylko 146 scen: 12 klas ma jedną scenę, a 23 klasy dwie. Wydzielenie całych scen usunęłoby więc niektóre klasy z treningu. Do walidacji idą 2 z 10 obrotów każdej sceny treningowej (np. 4 i 9, wszystkie oświetlenia). Taka walidacja jest optymistyczna, więc służy tylko do śledzenia zbieżności i łapania błędów. Do testów biorę wagi końcowe (last/EMA) po ustalonej liczbie epok, bez wybierania najlepszego checkpointu; reguła jest ta sama dla wszystkich modeli.
4. **Wycinki do testu B z walidacji D2S.** Źródłem są obiekty walidacji D2S bez okluzji i nieucięte krawędzią kadru (według D2S Amodal). Spełnia to warunek „obrazy nieużyte w treningu" i nie zabiera i tak skromnych scen treningowych. Wycinki do R2 pochodzą tylko z części treningowej (bez obrotów walidacyjnych).
5. **Jedna konwersja, dwa zestawy etykiet.** Konwersja D2S → YOLO daje jeden zestaw obrazów i dwa zestawy etykiet: `c60` (60 klas) i `c1` (klasa „produkt"). Układ `train/`, `valid/`, `test/` z podkatalogami `images/` i `labels/` plus `data.yaml` czytają oba pakiety (RF-DETR wymaga dokładnie takiego). Tryb class-agnostic to osobne etykiety, a nie `single_cls` z Ultralytics, bo RF-DETR nie ma odpowiednika, a modele mają dostać identyczne dane.
6. **Jeden ewaluator.** Każdy model zapisuje surowe predykcje w formacie wyników COCO (JSON), a wszystkie metryki liczy jeden skrypt (pycocotools i własny recall per przedział). Nie używam wbudowanych `val()`, bo pakiety liczą mAP inaczej. GPU służy tylko do treningu i predykcji, analiza działa lokalnie.
7. **YOLO26 z jawnym `nms=False`.** Według dokumentacji Ultralytics `predict()` i `val()` domyślnie używają głowicy one-to-many z NMS. Te same wagi z `nms=True` dają bez dodatkowego treningu czwarty wariant, „YOLO26-S o2m+NMS", czyli porównanie z NMS i bez na jednym modelu.
8. **R1 i R2 z tą samą liczbą iteracji.** R2 ma ok. 2× więcej obrazów, więc przy tej samej liczbie epok trenowałby dwa razy dłużej. Dla R2 skaluję liczbę epok tak, by łączna liczba obejrzanych obrazów była taka sama. Różnica R2 − R1 wynika wtedy z treści danych, a nie z długości treningu.
9. **Tło scen syntetycznych = tło treningu.** R2 i test B składam na pustym talerzu obrotowym, z wycinkami skorygowanymi do oświetlenia i ekspozycji tła (sekcja 5). Test B mierzy wtedy samą okluzję. Test A dokłada zmianę tła i obiekty obce, czyli warunki realne.
10. **Przepis treningu zamrożony po pilocie.** Każdy model trenuję domyślnym przepisem swojego pakietu (augmentacje, optymalizator), z wejściem 640 px i stałą liczbą epok (punkt 11). Po pilocie zamrażam wersje pakietów, podział danych, rozdzielczość, liczbę epok i regułę checkpointu (sekcja 10).
11. **Stała liczba epok: 100 dla każdego modelu (przyjęte 15.11).** To domyślna liczba epok obu pakietów, więc pasuje do punktu 10. Nie wybieram jej według walidacji, bo:

    - walidacja to inne obroty tych samych scen treningowych, więc nasyca się po kilku epokach (w pilocie mAP@50:95 0,93–0,97 po 3 epokach), a jej plateau nic nie mówi o zatłoczonych scenach testu A;
    - testu nie wolno używać do wyboru;
    - harmonogram Ultralytics jest liczony od zadanej liczby epok (LR maleje liniowo do 1% na koniec, mozaika wyłączona na ostatnie 10 epok), więc zatrzymanie po plateau ucięłoby go w innym miejscu dla każdego modelu. RF-DETR ma domyślnie stałe LR przez pierwsze 100 epok (spadek 10× dopiero po setnej). Przy 100 epokach `optimizer=auto` Ultralytics wybiera AdamW (5500 iteracji, próg 10 000); powyżej ok. 180 epok przełączyłby się na MuSGD;
    - jedna reguła dla wszystkich modeli i znany z góry koszt GPU.

    Ryzyko przeuczenia: prawie pełne mAP walidacji oznacza dopasowanie do warunków treningu (pojedyncze obiekty, jednolite tło), a nie rozwiązanie zadania. Dłuższy trening może mocniej specjalizować model do tych warunków, ale walidacja z tego samego rozkładu i tak by tego nie wykryła, więc wczesne zatrzymanie przed tym nie chroni. Ryzyko ograniczają domyślne regularyzacje pakietów (augmentacje, weight decay, EMA, wagi wstępne), a wszystkie modele mają tę samą liczbę epok. Opisuję je w ograniczeniach (sekcja 8).

## 2. Harmonogram

| Okres       | Etap                                              | Kamień                    |
| ----------- | ------------------------------------------------- | ------------------------- |
| 03.11–09.11 | 1. Dane i konwersja, 2. Pilot                     | M1: 10.11 (planowo 03.11) |
| 10.11–24.11 | 3. Generator i test B, równolegle 4a. Treningi R1 | M2: 24.11                 |
| 25.11–15.12 | 4b. Treningi R2, bieżąca ewaluacja                | M3: 15.12                 |
| 16.12–12.01 | 5. Analiza, drugie ziarno (przerwa 22.12–06.01)   | M4: 12.01                 |
| 13.01–01.02 | 6. Raport i slajdy                                | M5: prezentacja 02.02     |

## 3. Etap 1: dane i konwersja (03–09.11)

**Cel:** D2S w formacie YOLO na Kaggle oraz GT testu A z okluzją każdego obiektu.

- [x] Pobrać D2S i D2S Amodal do `data/` ([źródło](https://www.mvtec.com/company/research/datasets/mvtec-d2s/downloads), licencja CC BY-NC-SA 4.0). Obrazy D2S Amodal (z paddingiem) nie są potrzebne, bo adnotacje przelicza się na oryginalne obrazy D2S.
- [x] Inspekcja danych:
  - [x] pliki: `D2S_training.json` (4380 obrazów / 6900 obiektów), `D2S_validation.json` (3600 / 15 683), obrazy 1920×1440 px, segmentacje jako RLE;
  - [x] scena, obrót i oświetlenie z id obrazu (sekcja 1, punkt 2);
  - [x] id kategorii: 1–60 bez luk we wszystkich plikach, wszystkie 60 klas występują w treningu i walidacji; indeks klasy YOLO = `id − 1`. Nazwy brać z `D2S_training.json` i sortować po id, bo lista kategorii w plikach nie jest posortowana. D2S Amodal ma te same id, ale 9 klas pod niemieckimi nazwami (np. `rocket` → `rucola`);
  - [x] obiekty obce (clutter) nie mają adnotacji (sprawdzone wzrokowo na podzbiorze `_clutter`: 18 scen, 540 obrazów). Ich wykrycie liczy się jako fałszywy alarm, więc wpływa na precyzję i punkt pracy, a nie na recall. D2S Amodal liczy zasłonięcie przez nie jako okluzję (np. butelki częściowo zasłonięte klockiem: 19–21%), więc pula wycinków testu B (okluzja 0) sama pomija takie obiekty.
- [x] Zgodność D2S Amodal z walidacją D2S (sekcja 1, punkt 1).
- [x] Środowisko przez uv: Python 3.11, `pyproject.toml` + `uv.lock` (`ultralytics` 8.4.201, `rfdetr` 1.11.2, `pycocotools`; lokalnie torch 2.15 w wersji CPU). `uv sync` odtwarza środowisko.
- [x] `scripts/prepare_d2s.py` (`uv run python scripts/prepare_d2s.py`, ok. 5 min, wynik w `data/d2s_yolo/`, 1,3 GB):
  - podział treningu: obroty walidacyjne → `valid/`, reszta → `train/`;
  - ramki COCO `[x, y, w, h]` → YOLO (znormalizowane `cx cy w h`), id kategorii → 0–59, nazwy klas w `data.yaml`;
  - etykiety `c60` i `c1` (dwa pliki `data.yaml`);
  - zmniejszenie obrazów do 1024 px dłuższego boku: Kaggle ma tylko kilka rdzeni CPU, a dekodowanie JPEG 1920×1440 spowalnia ładowanie danych; etykiety YOLO są znormalizowane, więc się nie zmieniają;
  - walidacja D2S → `test/` (test A) oraz `test_a_gt.json` (COCO GT w tej samej rozdzielczości) z polami obiektu `occlusion` i `truncated` (ponad 1% maski amodalnej poza kadrem; oba `null` dla obiektu bez adnotacji amodalnej) oraz `scene_id` obrazu;
  - asercje: liczby obrazów i etykiet, ramka po konwersji tam i z powrotem w granicy 1 px, każda klasa obecna w `train/`.
- [x] Kontrola: loadery Ultralytics i RF-DETR wczytują wszystkie podziały w obu trybach z tymi samymi liczbami (train 3504 obrazy / 5520 obiektów, valid 876 / 1380, test 3600 / 15 683). Etykiety narysowane z powrotem na 4 obrazach (train, valid, 2× test) pasują do obiektów.
- [x] Rozkład okluzji testu A (sekcja 1, punkt 1).
- [x] Prywatny dataset na Kaggle (`kaggle datasets create -p 'data\d2s_yolo' --dir-mode zip`) z `data/d2s_yolo/`, bez plików `labels.cache` (Ultralytics tworzy je przy lokalnym wczytaniu i zapisuje w nich lokalne ścieżki). Obrazy `c1` to lokalnie twarde dowiązania do `c60`, więc upload ma ok. 2,6 GB. CLI: `uv tool run --env-file .env --with six kaggle ...`; token jako `KAGGLE_API_TOKEN` w `.env`, który jest w `.gitignore` (pakiet `kaggle` 2.2.5 nie deklaruje zależności `six`). Na Windows ścieżka `-p` musi mieć `\`, nie `/`: CLI 2.2.5 zamienia w nazwie pliku postępu tylko separator systemowy i upload pojedynczych plików się wywraca. Repo jest publiczne, więc notatnik klonuje je zwykłym `git clone`.

**Gotowe, gdy:** oba pakiety wczytują `data.yaml` (sprawdzone lokalnie) i przechodzą 1 epokę bez błędu (w pilocie na Kaggle).

## 4. Etap 2: pilot i M1 (do 10.11)

**Cel:** potok trening → predykcja → ewaluacja działa end-to-end i znam koszt GPU.

- [x] `scripts/train.py`: jeden punkt wejścia `--model {yolo11s,yolo26s,rfdetr-s} --regime {R1,R2} --labels {c60,c1} --seed N`; checkpoint co epokę i wznawianie (`resume`), bo sesja Kaggle trwa najwyżej ok. 12 h. Zrobione 03.11: `--epochs` to epoki R1, a R2 dostaje je przeskalowane stosunkiem liczby obrazów treningowych (sekcja 1, punkt 8); R2 czyta z `<labels>_r2/` obok `c60/` i `c1/`, więc generator musi zapisać tam. Wznowienie = ponowne uruchomienie tej samej komendy (Ultralytics `weights/last.pt`, RF-DETR `last.ckpt`); skończonego runu Ultralytics nie wznawia. Wagi do testów: Ultralytics `weights/last.pt`, RF-DETR `last_ema.pth`. RF-DETR: batch 4 × akumulacja 4 = 16, jak domyślny batch Ultralytics. Sprawdzone lokalnie na CPU na 16 obrazach: wszystkie 3 modele trenują, przerwany run wznawia się. Każda zakończona sesja dopisuje wiersz do `<out>/runs.csv` (wersje, GPU, epoki, godziny, s/epokę, szczytowa pamięć GPU, ostatnie mAP walidacji); z tych wierszy powstaje `results/runs.csv`. Sesja zabita przez limit 12 h wiersza nie zapisze.
- [x] `scripts/predict.py`: predykcje do COCO JSON, próg pewności 0,001, najwyżej 100 detekcji na obraz; YOLO26 w dwóch wariantach (`nms=False` i `nms=True`). Zrobione 15.11: `predict.py <folder runu>` zapisuje w folderze runu `pred_test_a.json` z wag końcowych, a dla YOLO26 także `pred_test_a_nms.json` (głowica one-to-many z NMS; plik bez sufiksu to głowica end-to-end). NMS Ultralytics z ustawieniami domyślnymi (IoU 0,7, osobno dla każdej klasy). RF-DETR zwraca zawsze 300 ramek, zostaje 100 o najwyższej pewności. `category_id` = indeks klasy + 1 (w c1 zawsze 1); RF-DETR zwraca te same indeksy klas co etykiety YOLO (sprawdzone).
- [x] `scripts/evaluate.py` w wersji minimalnej: mAP przez pycocotools i recall per przedział okluzji. Zrobione 15.11: mAP@50:95 i mAP@50 (dla c1 bez podziału na klasy), Recall_any i Recall_cls przy progu 0,001 z dopasowaniem z sekcji 7, w grupach: wszystkie obiekty, przedziały okluzji obiektów nieuciętych, obiekty ucięte; wynik w `results/test_a.csv`. Kontrola: GT podane jako predykcje daje 1,0 we wszystkich metrykach, a liczności przedziałów zgadzają się z tabelą w sekcji 1; asercje sprawdzają dopasowanie na dwóch nakładających się obiektach.
- [ ] Notatnik Kaggle: instalacja `ultralytics` i `rfdetr[train]` (bez dodatku `train` RF-DETR nie trenuje) w wersjach z `uv.lock`, bez nadpisywania torcha z obrazu Kaggle (wersję torcha zapisać w protokole); akcelerator T4 (sprawdzić, czy P100 jest jeszcze wspierany przez aktualny PyTorch), uruchamianie w tle przez „Save & Run All". Sprawdzone 03.11.2026: dataset jest pod `/kaggle/input/datasets/wojtekkosmalski/d2s-yolo/` z folderami `c60/` i `c1/` (liczby obrazów zgodne), 2× T4, torch 2.11.0+cu130 zostaje po `pip install` obu pakietów (lokalnie torch 2.15.0). Notatnik `notebooks/kaggle.ipynb` napisany 04.11 (klon repo, wersje pakietów z `uv.lock`, lista `RUNS` ustawiona na pilota). Uruchomiony 15.11 (pilot) bez błędów; Kaggle ma Pythona 3.13. Dataset pod `/kaggle/input` czyta się wolno (Ultralytics mierzy ok. 1,7 MB/s), więc pierwszy run w sesji traci ok. 6 min na pierwsze wczytanie obrazów; potem obrazy są w pamięci podręcznej systemu. P100 niesprawdzony. Od 15.11 notatnik po każdym udanym treningu uruchamia `predict.py` na teście A, a lista `RUNS` to pełne runy R1/c60 (RF-DETR w osobnej sesji).
- [x] Pomiar: każdy z 3 modeli, 2–3 epoki na R1/c60 → czas epoki, pamięć GPU, czy mAP walidacji rośnie. Zrobione 15.11 (jedna T4, 3 epoki): epoka z walidacją trwa ok. 52 s (YOLO11-S), 64 s (YOLO26-S) i 316 s (RF-DETR-S); szczytowa pamięć GPU 4,6 / 5,4 / 5,7 GB z 15 GB; mAP@50:95 walidacji rośnie w każdej epoce i po 3 epokach wynosi 0,97 / 0,93 / 0,97. Uwagi: (1) 3 epoki Ultralytics mieszczą się w ostatnich 10 (`close_mosaic=10`), więc szły bez mozaiki, a epoka z mozaiką może być wolniejsza; (2) walidacja z obrotów jest już prawie nasycona, więc plateau jej mAP słabo nadaje się do wyboru liczby epok (sekcja 1, punkt 11).
- [x] Rozdzielczość RF-DETR-S: sprawdzić, czy 640 px spełnia wymóg podzielności (natywnie 512 px); jeśli nie, najbliższa dozwolona wartość. Sprawdzone 03.11: wymóg to podzielność przez patch 16 × 2 okna = 32, więc 640 jest dozwolone (kodowanie pozycji 32 → 40, interpolowane z wag wstępnych).
- [x] Decyzja o drugim ziarnie (sekcja 9). Przyjęte 15.11: zostaje (ok. 80–100 h przy progu 120 h).

**Gotowe (M1), gdy:** jeden model przeszedł cały potok, a czasy epok trzech modeli i decyzja o drugim ziarnie są wpisane do sekcji 9.

**M1 osiągnięty 15.11:** wszystkie trzy modele z wagami pilota (3 epoki) przeszły trening na Kaggle, predykcję testu A (lokalnie na CPU: YOLO ok. 10 min na wariant, RF-DETR ok. 38 min) i ewaluację. mAP@50:95 na teście A: YOLO11-S 0,34, YOLO26-S 0,20 bez NMS i 0,34 z NMS, RF-DETR-S 0,44; Recall_any spada z okluzją. Liczby z 3 epok sprawdzają tylko potok. Recall przy progu 0,001 zależy od liczby ramek na obraz (YOLO11-S 21, YOLO26-S 97 bez NMS i 73 z NMS, RF-DETR-S 100), więc modele porównuję dopiero w punkcie pracy z sekcji 7.

## 5. Etap 3: generator scen i test B (10–24.11)

**Cel:** zbiory R2 i test B, w których okluzja każdego obiektu jest znana z konstrukcji. Generator i sposób pomiaru okluzji przechodzą później do pracy magisterskiej, więc mają krótką dokumentację.

Zrobione 15.11: `scripts/generate.py` (`uv run python scripts/generate.py`, ok. 24 min, dopisuje do `data/d2s_yolo/` foldery `c60_r2/`, `c1_r2/`, `test_b/` i plik `test_b_gt.json`; odmawia nadpisania). Sceny składam w rozdzielczości datasetu (1024 × 768), z wycinków z obrazów 1024 px, więc wyglądają jak obrazy R1.

- [x] **Tła:** pusty talerz dla każdej pary scena treningowa × oświetlenie: mediana pikseli po 10 obrotach sceny z pominięciem masek obiektów poszerzonych o 10 px (cienie przy krawędziach); piksele, których żaden obrót nie odsłania, uzupełnia inpainting. Jedna mediana na oświetlenie odpada, bo kolor talerza mocno różni się między scenami (składowa R tła od ok. 110 do 218). Scena, w której ponad 2% kadru nigdy się nie odsłania (obiekt na osi obrotu), nie daje tła, bo cień i odbite światło obiektu zostają w medianie. Zostaje 342 z 438 teł (114 scen). **R2 i test B mają osobne tła (30.11):** test B 117 teł z 39 scen, R2 225 teł z 75 scen; wcześniej losowały z tej samej listy, więc tylko model R2 znał piksele tła testu B. Dzielę całymi sesjami zdjęciowymi, bo losowy podział zostawia po obu stronach prawie kopie (najbliższe tło innej sceny różni się medianowo o 1,4 poziomu szarości). Korelacja drobnej faktury talerza (po odjęciu rozmycia Gaussa σ = 8 px) układa 114 scen w 5 sesji: ok. 0,2–0,3 wewnątrz sesji, najwyżej 0,08 między nimi. Test B dostał 3 sesje (`TEST_B_SCENES`), w których są oba wyglądy stołu, pomarańczowy i szary; R2 też ma oba. Wspólne zostają fizyczny talerz, lampa i kamera, które R1 też widzi na zdjęciach; w ciemnym oświetleniu 2 talerze różnych sesji są więc nadal bardzo podobne. Sprawdzone na gotowych plikach: w każdej z 592 scen (292 R2, 300 testu B) tło zgadza się z tłem z właściwej strony podziału lepiej niż z każdym z drugiej. Etykiety R2 i `test_b_gt.json` są identyczne jak przed podziałem, zmieniły się tylko tła i ekspozycja. Kontrola wzrokowa zrobiona.
- [x] **Pula wycinków:** maska zmniejszona do 1024 px jest kanałem alfa wycinka; zapamiętane oświetlenie źródła. Pula R2: obiekty z `train/` (bez obrotów walidacyjnych), które nie stykają się z innymi maskami ani z krawędzią kadru: 3024 wycinki z oświetleń 0 i 2, każda klasa w obu (oświetlenie 1 to oświetlenie 0 z obciętymi światłami). Pula testu B: obiekty walidacji D2S z okluzją 0 według D2S Amodal, niestykające się z krawędzią kadru, tylko ze scen na talerzu (sceny z losowym tłem nie mają talerza, według którego można skorygować ekspozycję): 3532 wycinki z 1500 obrazów (też oświetlenia 0 i 2). Reguły „nie styka się z inną maską" nie stosuję w teście B, bo okluzja 0 z D2S Amodal już gwarantuje cały obiekt, a ta reguła usuwała jedną klasę. Klasy 2 (`adelholzener_alpenquelle_naturell_075`) i 52 (`cucumber`) nie mają w walidacji żadnego niezasłoniętego obiektu na talerzu, więc **test B obejmuje 58 klas**.
- [x] **Korekta ekspozycji:** sceny D2S różnią się ekspozycją i balansem bieli kamery, a lampa oświetla środek talerza ok. 1,7× mocniej niż brzeg. Kolor obiektu podąża za kolorem talerza pod nim (nachylenie ok. 1). Wycinek mnożę więc przez wzmocnienie na kanał: kolor talerza w miejscu wklejenia podzielony przez kolor talerza w miejscu na zdjęciu źródłowym. Kolor talerza sceny to wielomian w funkcji położenia, dopasowany do 10 obrotów w oświetleniu 2, w którym talerz nigdy nie jest nasycony (oświetlenie 1 to 2× oświetlenie 0 z obcięciem, oświetlenie 2 to 0,5×). Na tła w oświetleniu 1 idą wycinki z oświetlenia 0, podwojone i przepuszczone przez zmierzoną krzywą nasycenia kamery, bo świateł obciętych na zdjęciu źródłowym nie da się odzyskać. Wersja z 15.11 (jedna mediana na cały obiekt, mierzona także w oświetleniu 1) dawała przy brzegu obiekty o 37% za jasne względem talerza (na prawdziwych zdjęciach 4%), w środku o 17% za ciemne i niebieskawe na najjaśniejszych tłach. Sprawdzone na prawdziwych zdjęciach: ten sam produkt przewidziany w innej scenie, z brzegu do środka, ma ×0,97 jasności (95% CI 0,91–1,08).
- [x] **Składanie sceny:** losowe tło, 4–15 obiektów o klasach losowanych równomiernie z wycinków pasujących do oświetlenia tła, wklejanych po kolei z losowym obrotem w płaszczyźnie; środek obiektu losowany równomiernie w kole o promieniu 400 px wokół (502, 384) (99% obiektów walidacji D2S leży w promieniu 425 px), cały obiekt w kadrze. Miękka krawędź maski po zmniejszeniu daje wygładzenie o ok. 1 px.
- [x] **Okluzja:** maska widoczna obiektu = maska pełna minus suma masek wklejonych później; `okluzja = 1 − |widoczna| / |pełna|`.
- [x] **Etykiety:** ramka z maski widocznej, tak jak w D2S. R2: położenie losuję od nowa (do 50 prób, potem obiekt odpada), jeśli po wklejeniu któryś wcześniejszy obiekt ma mniej niż 5000 px widocznych przy 1920 px (reguła z augmentacji D2S). Test B: zamiast oznaczać obiekty zasłonięte w ponad 80% jako ignorowane (`iscrowd=1`), losuję położenie od nowa, jeśli zasłoniłoby wcześniejszy obiekt w ponad 80%. Takich obiektów w teście B więc nie ma, regiony ignorowane są zbędne, a `evaluate.py` czyta `test_b_gt.json` bez zmian.
- [x] **Balans testu B:** sceny powstają partiami po 100, aż każdy przedział ma co najmniej 1000 obiektów. Do przedziałów okluzji wystarcza losowe ułożenie: 800 obrazów, 7546 obiektów, przedziały 0–20 / 20–40 / 40–60 / 60–80%: 3741 / 1054 / 1159 / 1592. Razem ze scenami ze stosami (punkt niżej) test B ma 1200 obrazów i 10 861 obiektów: 5148 / 1346 / 1541 / 2826.
- [x] **Pary o dużym IoU ramek do RQ2:** sceny losowe dawały tylko 61 obiektów z IoU ramek > 0,7, więc test B dostał 400 scen ze stosami: obiekty wklejane parami, drugi na pierwszy, z IoU ramek co najmniej 0,5 lub 0,7 (losowane dla pary, do 200 prób). Połowa par ma tę samą klasę, bo NMS per klasa tłumi tylko takie ramki; pozostałe to obiekty innej klasy o podobnym rozmiarze. Przedziały IoU 0–0,3 / 0,3–0,5 / 0,5–0,7 / > 0,7: 5962 / 2006 / 1828 / 1065 obiektów. Par z IoU > 0,7 jest 536, z czego 273 (51%) tej samej klasy. W teście A par z IoU > 0,7 nie ma wcale, a z IoU 0,5–0,7 jest 33 z 3 scen (12 tej samej klasy, z jednej sceny), więc udział 50% nie odwzorowuje częstości przy kasie, a przedział > 0,7 jest testem obciążeniowym.
- [x] **Rozmiary:** R2 = 3504 obrazy R1 + 3504 sceny syntetyczne (9,5 obiektu na scenę; `train.py` daje więc R2 50 epok); test B = 1200 obrazów (800 losowych + 400 ze stosami, pole `stacked` w `test_b_gt.json`).
- [x] Testy z asercjami: dwa prostokąty o znanym pokryciu dają okluzję 0,5 i oczekiwane ramki; wzmocnienie między jednolitymi obrazami 100 i 50 wynosi 0,5 także tam, gdzie talerz jest zasłonięty; dopasowanie odtwarza znany spadek jasności od środka do brzegu; okluzja w [0; 0,8] i ramki w granicach obrazu w teście B; widoczna część ≥ 5000 px w R2; każda klasa w oświetleniach 0 i 2 w obu pulach. Poza skryptem: etykiety R2 w granicach obrazu, `evaluate.py` z GT testu B podanym jako predykcje daje 1,0.
- [x] Kontrola wzrokowa: siatka scen testu B z ramkami i procentem okluzji oraz scen R2 z etykietami.
- [x] `predict.py --test b` zapisuje `pred_test_b*.json`, `evaluate.py` pomija puste grupy (w teście B 80–100% i ucięte), a notebook Kaggle robi predykcję testu B, jeśli dołączona wersja datasetu go zawiera. Sprawdzone na 8 obrazach modelami YOLO bez treningu; ścieżka RF-DETR nieuruchomiona, bo lokalnie nie ma wag.
- [x] Wysłanie R2 i testu B na Kaggle (nowa wersja datasetu z 30.11, 64 662 pliki, nazwy i rozmiary zgodne z lokalnymi).
- [ ] Szkic rozdziału „Metody" (dane, podział, generator, pomiar okluzji), póki decyzje są świeże.

**Gotowe (M2), gdy:** R2 i test B są na Kaggle, a rozkłady okluzji testów A i B są na wykresie.

## 6. Etap 4: treningi (4a: 10–24.11, 4b: 25.11–15.12)

Runy R1 nie potrzebują generatora, więc ruszają zaraz po M1, równolegle z Etapem 3. Każdy run R1 trwa 100 epok (sekcja 1, punkt 11), a run R2 tyle epok, by obejrzeć tyle samo obrazów (punkt 8). Pierwszy pełny run YOLO pokaże czas epoki z mozaiką, którego pilot nie zmierzył; jeśli przekracza ok. 2× czas z pilota, sprawdzam ponownie budżet z sekcji 9.

Nazwa runu: `{model}_{reżim}_{etykiety}_s{ziarno}`, np. `rfdetrs_R2_c60_s1`.

| Grupa         | Modele                        | Runy | Okno                 | Priorytet |
| ------------- | ----------------------------- | ---- | -------------------- | --------- |
| R1 · c60 · s0 | YOLO11-S, YOLO26-S, RF-DETR-S | 3    | 10–24.11             | 1         |
| R1 · c1 · s0  | jw.                           | 3    | 10–24.11             | 2         |
| R2 · c60 · s0 | jw.                           | 3    | 25.11–15.12          | 1         |
| R2 · c1 · s0  | jw.                           | 3    | 25.11–15.12          | 2         |
| R1 · c60 · s1 | jw.                           | 3    | wolny limit od 10.11 | 3         |
| R2 · c60 · s1 | jw.                           | 3    | wolny limit do 21.12 | 3         |

Bez treningu, na wagach z tabeli: YOLO26-S z `nms=True` (o2m+NMS) oraz przemiatanie progu IoU NMS (0,5 / 0,6 / 0,7 / 0,8) dla YOLO11-S i YOLO26-S o2m. Przemiatanie zrobione 01.12 dla R2 · c60 (`predict.py --nms-iou`); zostały R1 i c1.

Ziarno zmienia tylko losowość treningu (Ultralytics: `seed`, `deterministic=True`; w RF-DETR sprawdzić parametr). Dane, w tym zbiór R2, są te same dla obu ziaren.

Po każdym runie:

- [ ] wagi końcowe i predykcje na testach A i B (B, gdy gotowy) zapisane jako wynik notatnika Kaggle, poza gitem;
- [ ] wiersz w `results/runs.csv`: id runu, wersje pakietów, epoki, godziny GPU, mAP walidacji, gdzie leżą wagi i predykcje;
- [ ] szybka ewaluacja lokalna, żeby błąd wyszedł od razu, a nie po 12 runach.

**Gotowe (M3), gdy:** 12 runów z ziarnem 0 ma predykcje na obu testach.

## 7. Etap 5: ewaluacja i analiza (16.12–12.01)

### Definicje metryk

- **Dopasowanie:** zachłanne według malejącej pewności, IoU ≥ 0,5, każdy obiekt GT najwyżej raz. Regiony ignorowane nie dają ani TP, ani FP.
- **Recall_any** (metryka główna): obiekt trafiony ramką dowolnej klasy, czyli „produkt znaleziony". **Recall_cls**: trafiony ramką właściwej klasy (tylko modele c60).
- **Podwójne ramki:** przed punktem pracy usuwam niemal identyczne ramki przez NMS bez względu na klasę przy IoU 0,9, tak samo dla każdego modelu i trybu etykiet, w testach A i B. Model c60 zostawia na jednym produkcie ramki kilku klas, a bez tego nadmiarowe byłyby fałszywymi alarmami i zaniżały recall c60 względem c1. Nie 0,7, bo w teście B nawet idealny detektor traciłby wtedy połowę obiektów o IoU ramek powyżej 0,7 (RQ2). mAP i recall przy progu 0,001 liczę bez tego kroku. Wyniki bez usuwania podaję jako analizę wrażliwości, bo definicję zmieniłem 29.11, po obejrzeniu wyników R1 na teście A.
- **Punkt pracy:** dla każdego modelu próg pewności, przy którym precyzja (dowolna klasa) na całym teście A wynosi 0,90; ten sam próg stosuję w teście B. Analizy wrażliwości: próg dobrany bez 18 scen z obiektami obcymi oraz precyzja 0,95 zamiast 0,90 (przyjęte 30.11, po obejrzeniu wyników R2; `analyze.py --precision 0.95`, tylko runy c60, bo RF-DETR R1 c1 nie osiąga 0,95 przy żadnym progu). Pewności DETR i YOLO mają różne skale, więc porównuję modele przy tej samej liczbie fałszywych alarmów. Uzupełnienie bez progu: recall przy progu 0,001.
- **mAP@50:95, mAP@50:** pycocotools, `maxDets=100`.
- **Udział pomyłek klasy:** `(Recall_any − Recall_cls) / Recall_any` w każdym przedziale.
- **Przedziały okluzji:** 0–20 / 20–40 / 40–60 / 60–80%; w teście A dodatkowo 80–100% informacyjnie, a obiekty `truncated` osobno. Druga oś do RQ2: największe IoU ramki obiektu z ramką innego obiektu GT (0–0,3 / 0,3–0,5 / 0,5–0,7 / > 0,7). To od niej, a nie od procentu okluzji, zależy, czy NMS może usunąć obiekt.
- **Niepewność:** 95% CI bootstrapem (1000 losowań) po scenach w teście A i po obrazach w teście B. Dla c60 dodatkowo rozrzut między ziarnami; różnice mniejsze od niego opisuję jako nierozstrzygnięte.
- **Latencja:** lokalny CPU, batch 1, 640 px, stała liczba wątków, 20 przebiegów rozgrzewki i 200 obrazów z testu A, mediana ms/obraz z post-processingiem (w tym NMS). W tabeli także liczba parametrów i FLOPs: RF-DETR-S ma 32,1 M parametrów, a modele YOLO-S ok. 10 M, więc porównanie dotyczy tej samej klasy szybkości, nie rozmiaru.

### Analiza per pytanie badawcze

- [ ] **RQ1:** krzywe Recall_any względem przedziału okluzji dla wszystkich modeli, osobno dla testów A i B. Tempo spadku: regresja logistyczna `wykryty ~ okluzja` dla każdego modelu; nachylenie i jego CI bootstrapem po scenach; różnice nachyleń między modelami. W teście B krzywe liczę ze scen losowych (`stacked = false`, 800 obrazów), bo sceny ze stosami służą RQ2 i zmieniają skład przedziałów; `analyze.py` liczy je osobno (grupy `random ...`), a `evaluate.py` nadal wszystkie 1200 obrazów.
- [ ] **RQ2:** YOLO11-S vs YOLO26-S e2e vs YOLO26-S o2m+NMS (te same wagi) vs RF-DETR-S na osi IoU ramek, plus przemiatanie progu NMS. Porównanie c60 i c1: w c1 NMS tłumi każdą nakładającą się ramkę, w c60 tylko ramki tej samej klasy (domyślnie `agnostic_nms=False`), więc efekt NMS powinien być w c1 silniejszy. Obiekty, których najbardziej nachodzący sąsiad ma tę samą klasę, i pozostałe raportuję osobno, bez wspólnej liczby, bo udział par tej samej klasy w scenach ze stosami (50%) jest ustalony konstrukcyjnie. Wyniki podaję z usuwaniem podwójnych ramek i bez niego, bo to usuwanie samo jest rodzajem NMS.
- [ ] **RQ3:** zysk R2 − R1 w każdym przedziale i dla każdego modelu. Zysk w przedziale 0–20% to efekt ogólny (gęstość sceny, kontekst); o okluzji świadczy dopiero jego wzrost w wyższych przedziałach. Zależność od architektury: interakcja model × reżim. **Kontrola efektu generatora:** R2 i test B powstają tym samym wklejaniem (krawędzie, brak cieni), więc porównuję zysk R2 − R1 w teście A (bez uciętych) i w teście B (sceny losowe) w przedziałach 0–20% i 20–40%, z 95% CI bootstrapem po scenach lub obrazach; test A osobno na talerzu i na losowych tłach. Jeśli zysk w teście B jest wyraźnie większy, część to efekt generatora i wnioski dla 40–80% osłabiam. To wskazówka, a nie dowód, bo testy różnią się też obiektami, tłami i klasami. Przedział 20–40% w teście A jest słaby: na talerzu 261 obiektów z 9 scen i 10 klas, na losowych tłach 570 z 16 scen; w 0–20% jest 7551 obiektów z 75 scen i 3978 z 40 scen.
- [ ] **RQ4:** dla modeli c60 rozbicie obiektów w każdym przedziale na: nieznalezione / znalezione z błędną klasą / poprawne. Recall_any modelu c60 vs recall modelu c1: czy głowica 60-klasowa pogarsza samą lokalizację. Najczęstsze pary pomylonych klas przy wysokiej okluzji.
- [ ] Wykresy i tabele: krzywe recall, rozbicie błędów, tabela mAP + latencja; przykłady jakościowe (te same obrazy dla wszystkich modeli).
- [ ] Runy z drugim ziarnem, jeśli zostały, do 21.12.

**Gotowe (M4), gdy:** każde RQ ma tabelę lub wykres z CI i dwa–trzy zdania wniosku.

## 8. Etap 6: raport i prezentacja (13.01–01.02)

- [ ] Raport po polsku: wstęp (SCO), przegląd literatury, metody (szkic z Etapu 3), wyniki per RQ, dyskusja, ograniczenia, wnioski, związek z pracą magisterską (wybór detektora-lokalizatora w trybie class-agnostic, generator, pomiar okluzji).
- [ ] Ograniczenia: sceny syntetyczne bez cieni i fizyki układania; R2 i test B powstają tym samym wklejaniem, więc zysk R2 w teście B może zawierać efekt generatora (kontrola w RQ3); korekta ekspozycji wyrównuje tylko jasność i barwę, a nie kierunek światła (pionowe ścianki wysokich produktów mogą odbiegać od prawdziwych); przezroczyste butelki niosą tło swojego zdjęcia źródłowego; test B bez 2 z 60 klas; sceny ze stosami mają z góry ustalony udział par tej samej klasy i układy częstsze niż w teście A; jeden zbiór danych; zmiana tła między treningiem a testem A; 1–2 ziarna; różna liczba parametrów; różne domyślne augmentacje pakietów (mozaika Ultralytics sama tworzy obrazy z wieloma obiektami); stała liczba epok bez kontroli przeuczenia do warunków treningu, bo walidacja z obrotów go nie wykrywa (sekcja 1, punkt 11).
- [ ] Cytowania: D2S (ECCV 2018), D2S Amodal (WACV 2019), RF-DETR, YOLO26, YOLO11.
- [ ] Slajdy i próba prezentacji.
- [ ] README z instrukcją odtworzenia: dane → `prepare_d2s.py` → `generate.py` → `train.py` → `predict.py` → `evaluate.py`.

**Gotowe (M5):** prezentacja 02.02.2027.

## 9. Budżet GPU i decyzja M1

Kaggle daje ok. 30 h GPU tygodniowo (sprawdzić aktualny limit konta). Okno 10.11–21.12 to 6 tygodni, czyli ok. 180 h. Przy równej liczbie iteracji run R2 kosztuje tyle co R1. Każdy model ma 6 runów (4 z ziarnem 0, 2 z ziarnem 1), a predykcja to ok. 0,3 h na run.

| Model     | s / epokę (R1) | Epoki      | h / run | Runy | h łącznie |
| --------- | -------------- | ---------- | ------- | ---- | --------- |
| YOLO11-S  | 52             | 100        | 1,5     | 6    | 9         |
| YOLO26-S  | 64             | 100        | 1,9     | 6    | 11        |
| RF-DETR-S | 316            | 100        | 8,9     | 6    | 53        |

Czas epoki z pilota 15.11 (sekcja 4), liczba epok z sekcji 1, punkt 11. Razem z predykcją (18 × 0,3 h) wychodzi ok. 80 h; gdyby mozaika podwoiła czas epoki YOLO, ok. 100 h. Od 15.11 do 21.12 zostaje ok. 5 tygodni, czyli ok. 150 h, a 80% z tego to 120 h. **Decyzja M1 (15.11): drugie ziarno zostaje.** Zakłada limit 30 h GPU tygodniowo; jeśli limit konta jest niższy albo epoka YOLO z mozaiką trwa ponad 2× dłużej niż w pilocie, liczę budżet od nowa.

Reguła z Temat.md: jeśli 18 runów przekracza 80% dostępnych godzin, rezygnuję z drugiego ziarna. Kolejność runów z sekcji 6 zapewnia, że przy cięciach odpadają najpierw runy o najniższym priorytecie.

## 10. Protokół (wypełnić po pilocie, potem bez zmian)

| Pole                                        | Wartość                                               |
| ------------------------------------------- | ----------------------------------------------------- |
| Wersje `ultralytics` / `rfdetr` / `torch`   | 8.4.201 / 1.11.2 / 2.11.0+cu130 (Kaggle, Python 3.13) |
| Obroty walidacyjne                          | 4 i 9                                                 |
| Rozdzielczość obrazów w datasecie / wejście | 1024 px / 640 px                                      |
| Epoki R1 (YOLO / RF-DETR)                   | 100 / 100                                             |
| Epoki R2 (równa liczba iteracji)            | 100 × obrazy R1 / obrazy R2 (liczy `train.py`)        |
| Batch, akumulacja gradientu                 | YOLO 16 × 1, RF-DETR 4 × 4                            |
| Checkpoint do testów                        | końcowy (last/EMA)                                    |
| GPU Kaggle                                  | Tesla T4 (jedna z dwóch)                              |
| Drugie ziarno                               | tak                                                   |

## 11. Struktura repozytorium

```
scripts/prepare_d2s.py   konwersja D2S → YOLO (c60, c1), podział, GT testu A z okluzją
scripts/generate.py      generator copy-paste: tła, wycinki, R2 i test B
scripts/train.py         trening dowolnego runu z macierzy
scripts/predict.py       predykcje → COCO JSON
scripts/evaluate.py      mAP, recall per przedział, pomyłki klas, bootstrap
scripts/latency.py       pomiar CPU
notebooks/kaggle.ipynb   cienka nakładka: instalacja, klon repo, train + predict
tests/                   asercje dla konwersji ramek i liczenia okluzji
results/                 runs.csv i tabele metryk (małe pliki); wagi i predykcje poza gitem
pyproject.toml, uv.lock  zależności i przypięte wersje (uv)
```

Dane (`data/`) są w `.gitignore`.

## 12. Ryzyka

| Ryzyko                                                                          | Skutek                             | Reakcja                                                                                                        |
| ------------------------------------------------------------------------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| M1 przesunięty na 10.11                                                         | mniej czasu na generator           | treningi R1 równolegle z Etapem 3; M2 bez zmian                                                                |
| Za mało godzin GPU                                                              | niepełna macierz                   | priorytety runów; rezygnacja z drugiego ziarna; Colab jako zapas                                               |
| D2S Amodal nie pasuje do obrazów D2S                                            | brak dokładnej okluzji w teście A  | przybliżenie z nakładania się masek i ramek (Temat.md)                                                         |
| Mało silnie zasłoniętych obiektów w teście A (40–60%: 10 scen, 60–80%: 2 sceny) | test A nie rozstrzyga powyżej 40%  | wnioski dla 40–80% z testu B; test A tylko potwierdza kierunek trendu                                          |
| Sceny syntetyczne odbiegają od realnych                                         | zysk R2 nie przenosi się na test A | to też wynik dla RQ3; zawsze raportuję oba testy; kontrola efektu generatora w RQ3                                                               |
| Generator nie zdąży na 25.11                                                    | brak danych R2                     | awaryjnie R2 z obrazów augmentowanych dołączonych do D2S; tylko do treningu, bo powstały z całego treningu D2S |
| Zmiany API pakietów                                                             | niespójne runy                     | przypięte wersje od M1                                                                                         |
| Przerwana sesja Kaggle                                                          | utrata postępu                     | checkpoint co epokę i `resume`                                                                                 |

## 13. Decyzje do potwierdzenia

| #   | Decyzja                                                       | Co zmienia w Temat.md                            | Status                                                              |
| --- | ------------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------- |
| 1   | Okluzja testu A z D2S Amodal                                  | zastępuje przybliżenie z nakładania się obiektów | przyjęte, sprawdzone na danych; Temat.md i CLAUDE.md zaktualizowane |
| 2   | Walidacja z 2 obrotów każdej sceny, testy na wagach końcowych | doprecyzowuje „walidację wydzielam z treningu"   | przyjęte                                                            |
| 3   | Wycinki testu B z niezasłoniętych obiektów walidacji D2S      | doprecyzowuje „obrazy nieużyte w treningu"       | przyjęte                                                            |
| 4   | Recall przy precyzji 0,90 oraz recall bez progu               | doprecyzowuje metrykę główną                     | przyjęte                                                            |
| 5   | RF-DETR-S przy 640 px zamiast natywnych 512 px                | doprecyzowuje „ok. 640 px"                       | przyjęte; jeśli 640 niedozwolone, najbliższa dozwolona wartość      |
| 6   | R2 = R1 + tyle samo scen syntetycznych, równa liczba iteracji | doprecyzowuje reżim R2                           | przyjęte                                                            |
| 7   | Obrazy zmniejszone do 1024 px przed wysłaniem na Kaggle       | nowe                                             | przyjęte                                                            |
| 8   | Test B: wycinki tylko ze scen na talerzu, 58 klas             | doprecyzowuje „niezasłonięte obiekty z walidacji D2S" | przyjęte (29.11)                                       |
| 9   | Test B bez obiektów zasłoniętych w ponad 80% zamiast `iscrowd` | zmienia Plan (sekcja 5), nie Temat.md            | przyjęte (29.11)                                            |
| 10  | Korekta ekspozycji wycinków według koloru talerza             | nowe                                             | przyjęte (30.11), R2 i test B przebudowane                                            |
| 11  | Test B: 400 scen ze stosami, 50% par tej samej klasy, RQ2 osobno dla obu typów par, RQ1 tylko ze scen losowych | doprecyzowuje test B i analizę RQ1–RQ2 | przyjęte (29.11) |
| 12  | Punkt pracy po usunięciu podwójnych ramek (NMS bez względu na klasę, IoU 0,9) | doprecyzowuje metrykę główną (decyzja 4) | przyjęte (29.11), po obejrzeniu wyników R1 na teście A; IoU 0,9 do potwierdzenia |
| 13  | Osobne tła R2 i testu B (całe sesje zdjęciowe) oraz kontrola zysku R2 w testach A i B | doprecyzowuje generator i RQ3 | przyjęte (30.11), R2 i test B przebudowane |
| 14  | Precyzja 0,95 jako analiza wrażliwości punktu pracy | doprecyzowuje decyzję 4 | przyjęte (30.11), po obejrzeniu wyników R2 |
