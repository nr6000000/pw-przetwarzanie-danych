# PW Podstawy Przetwarzanie Danych
## Kategoryzacja wiadomości AG News

### Notatki

- Chcemy na którymś etapie przeprowadzić analizę czy modele generalizują się na nowe artykuły (z innego okresu czasu)
- Jest kwestia czy jakoś kwantyfikujemy i uwzględniamy pewność modeli w klasyfikacji

### Do zrobienia

- [x] Dataset
- [x] EDA (Jest stara i nowa - czy coś jeszcze robimy z nową?)
- [ ] Model B0
- [ ] Model B1 (In Progress - Jarek)
- [x] Przetwarzanie P1, P2, P3
- [ ] Przygotowanie 5 slajdów z wynikami na Milestone 2
 
**⬆️ Do zrobienia na 12.11.26 ⬆️**

- [ ] Eksperymenty nad przetwarzaniem P1, P2, P3,
- [ ] Model M
- [ ] Krótka Prezentacja na Milestone 3

**⬆️ Do zrobienia na 03.12.26 ⬆️**

- [ ] Model L
- [ ] Eksperymenty, tabele i wyniki do raportu - wstępnie
- [ ] Krótka Prezentacja na Milestone 4

**⬆️ Do zrobienia na 14.01.27 ⬆️**

- [ ] Raport
- [ ] Prezentacja

**⬆️ Do zrobienia na 28.01.27? ⬆️**

### Treść Zadania

Zadanie: Klasyfikacja wiadomości: World, Sports, Business, Sci/Tech.
Zakres: Z oficjalnego treningu wybrać ustaloną próbkę do 20 tys. rekordów i wydzielić walidację; zachować oficjalny test.

Model bazowy: TF-IDF + regresja logistyczna lub LinearSVC.
Przykładowe eksperymenty: Normalizacja HTML i znaków; normalizacja liczb; usuwanie lub zachowanie stop-słów. Osobny eksperyment: tytuł, opis i ich połączenie.

Metryki: Macro-F1 (główna), accuracy i macierz pomyłek.
Uwaga: Porównanie pola tytułu i opisu wymaga wersji zachowującej te pola. Zapisać źródło konkretnej paczki i warunki użycia danych; licencji kodu repozytorium nie utożsamiać z licencją artykułów.

# Milestony

| Spotkanie | Prezentowany rezultat | Rodzaj |
| --- | --- | --- |
| **1. Początkowe** | Organizacja, skład zespołów, przydział tematów, kryteria oceniania i harmonogram. | Organizacyjne |
| **2. Milestone 1** | Dane i EDA: etykiety, liczebności, braki, duplikaty, podział; trzy hipotezy dotyczące przetwarzania. | Merytoryczne |
| **3. Milestone 2** | Działające B0 i B1; pierwsze wyniki P1-P3, konfiguracje i plan dalszych porównań. | Merytoryczne |
| **4. Milestone 3** | Pełne porównanie wariantów przetwarzania oraz wstępne wyniki modelu M. Ocena jakości i metodologii, wskazanie braków. | Oceniające - etapowe |
| **5. Milestone 4** | Porównanie z LLM, analiza niepewności i błędów, koszty; robocza tabela wyników i wnioski do raportu. | Merytoryczne |
| **6. Końcowe** | Prezentacja całego projektu, końcowe wyniki, wnioski, ograniczenia i indywidualne odpowiedzi na pytania. | Oceniające - końcowe |

### Cel Biznesowy

Klasyfikator wiadomości na platformie typu agregator wiadomości (dobór reklam, sugerowanie innych artykułow, tworzenie zbiorczych zestawień tematycznych)

### Preztwarzanie i Modele

- B0
  Klasyfikator przypisujący każdemu wejściu najczęstszą klasę zbioru treningowego przed zbalansowaniem (Sci/Tech; `train.csv` jest zbalansowany, więc tam wszystkie klasy są równie częste).
- B1
  TF-IDF + LinearSVC
- P1
  Usunięcie artefaktów HTML
- P2
  Usunięcie StopWordów
- P3
  Usunięcie wszystkich słów nienależących do standardowego słownika (a więc też nazw własnych itd.)
- P4
  Usunięcie słów bardzo częstych/bardzo rzadkich
- P5
  Warianty: tytuł+opis, tytuł, opis (pole `"fields"` w konfiguracji modelu: `p5b1-title.json`, `p5b1-description.json`; tytuł+opis to B1)
- P6
  Normalizacja liczb: każda samodzielna liczba (7, 2007, 3.5, 1,000) zamieniona na jeden token `_num_`; cyfry wewnątrz słów (mp3, 3G) zostają
- Połączenia
  `p2p6b1` (P6 + P2) oraz `p1p2p6b1` (P1 + P6 + P2), wybrane po wynikach zmian pojedynczych na walidacji
- M
  
  Może być:

  - Embedding SentenceTransformer lub podobne i prosty model klasyfikujacy
  - BERT wytrenowany do naszych kategorii
  
  A może oba
- L
  LLM w wariantach zero-shot i few-shot

# Dane i odtworzenie wyników

### Dane

- Źródło: oryginalny korpus AG's corpus of news articles (z niego zbudowano benchmark AG News): <http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html>
- Pobranie: <http://groups.di.unipi.it/~gulli/newsSpace.bz2> (plik `newsSpace.bz2` zapisać w katalogu głównym repozytorium; nie jest w gicie)
- Warunki użycia: według opisu korpusu (cytowanego też w `eda/old_ag_news_csv/readme.txt`) dane udostępniono do celów badawczych i innej działalności niekomercyjnej. Licencja kodu repozytorium nie obejmuje artykułów.

### Podział i bliskie duplikaty

`prepare_newsspace.py` dzieli artykuły sprzed 2008 na train / val / test (ok. 70 / 15 / 15) według skrótu md5 **grupy** artykułów; artykuły z 2008 to test-future. Grupa łączy:

- kopie tego samego tytułu (bez względu na wielkość liter i odstępy),
- tytuły równe po usunięciu dopisku agencji, np. „(Reuters)”, HTML, odstępów, cyfr i interpunkcji,
- artykuły z tym samym opisem (po tej samej normalizacji, co najmniej 5 słów),
- zredagowane wersje tej samej wiadomości: cosinus TF-IDF tytułu z opisem co najmniej 0.8 (pary do porównania wybiera MinHash LSH).

Tekst wspólny dla więcej niż 9 tytułów (szablon albo seria, np. „Read full story for latest details”) niczego nie łączy. Z test-future usuwane są bliskie duplikaty starszych artykułów. Regułę, jej liczby, sha256 zrzutu, ziarno 42 i sha256 plików zapisuje `splits/manifest.json`; `runner.py` zapisuje skrót tego manifestu w każdym przebiegu.

Efekt: artykułów walidacyjnych z bardzo podobnym (cosinus ≥ 0.9) artykułem w `train.csv` było 7.4% przed grupowaniem i 0.2% po nim; w test-future, z innego okresu, jest ich 0.1% (`eda/eda_era_b.ipynb`, 3.2).

### Odtworzenie wyników

Wszystkie polecenia uruchamiać z katalogu głównego repozytorium. Zależności: `uv sync` (Python 3.13, `pyproject.toml`), potem polecenia przez `uv run` albo w aktywnym środowisku.

```bash
# 1. Dane: raw_newsspace.csv i newsspace_era_b.csv (do EDA) oraz splits/ (train, val, test, test-future, manifest.json)
python prepare_newsspace.py newsSpace.bz2 --raw --full --train

# 2. B0, B1 i warianty P; wyniki w results/<czas>-<id>/ (P2 przy pierwszym uruchomieniu pobiera stop-słowa NLTK)
python runner.py --models models/b0.json models/b1.json models/p1b1.json models/p2b1.json models/p3b1.json models/p4b1.json

# 2a. Pozostałe warianty (P5, P6, połączenia)
python runner.py --models models/p5b1-title.json models/p5b1-description.json models/p6b1.json models/p2p6b1.json models/p1p2p6b1.json

# 2b. Strojenie wyłącznie na walidacji, np. progów P4 (wyniki w <folder przebiegu>/grid.csv)
python tune.py --base models/p4b1.json --step freqword_cleaner --grid '{"min_df": [0, 0.00003, 0.0001, 0.0003, 0.001, 0.01, 0.05], "max_df": [0.1, 0.3, 1.0]}'

# 2c. Stabilność różnic względem B1: bootstrap walidacji i ponowne uczenie na 5 podpróbkach treningu (80% każdej klasy)
python stability.py --run results/<folder przebiegu>

# 3. Testy
python -m unittest discover -s tests
```

Ziarna z `runner.py` nie mierzą stabilności: LinearSVC dochodzi do tego samego optimum dla każdego ziarna (odchylenie 0), dlatego stabilność sprawdza `stability.py`.

Ocenę na zbiorze testowym (`--evaluate-test`) uruchamiać dopiero po zamrożeniu wyboru wariantów.

Notatniki w `eda/` korzystają z plików z kroku 1 i działają uruchomione zarówno z `eda/`, jak i z katalogu głównego: `newsspace_analysis.ipynb` (cały korpus, ery A i B), `eda_era_b.ipynb` (tekst klas modelowanych w erze B), `old_eda.ipynb` (archiwalne EDA na 4-klasowym AG News).
