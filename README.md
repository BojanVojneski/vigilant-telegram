# VerA - Ednostaven model za emocii

VerA e samostojna programa za prepoznavanje povekje emocii vo tekst.
Koristi TF-IDF i logistichka regresija; ne e del od pogolemiot H1-H5
istrazhuvachki pipeline.

## Podgotovka

Vo `data/simplified/` treba da se najdat `train.tsv`, `dev.tsv`,
`test.tsv` i `emotions.txt`. Toa se standardnite podelbi od GoEmotions.
Ne gi koristete `test.tsv` ili test-rezultatite za izbor na model ili prag.
TSV-datotekite so komentari se lokalni podatoci i ne se dodavaat vo Git.
Nabavete gi od [oficijalniot GoEmotions repo](https://github.com/google-research/google-research/tree/master/goemotions/data).

Instalirajte gi paketite:

```text
python -m pip install -r requirements.txt
```

## Obuka i procenka

```text
python simple_ml.py train
```

Programata sporeduva mal broj TF-IDF postavki na trenirachkiot skup, go
izbira pragot spored makro-F0.5 na razvojnite podatoci, a potoa ednash go
proveruva izbraniot model na test-skupot. F0.5 dava pogolema tezhina na
preciznosta otkolku na odzivot: obichno znachi pomalku pogreshno dodadeni
emocii, no mozhe da propushti povekje vistinski emocii. Grafikonot za
preciznost i odziv go prikazhuva ovoj kompromis. Ne ja namaluva namerno
neutralnata klasa. Makro-merki gi tretiraat emociite podednakvo; ocenite za
retkite emocii se ponepostojani bidejki imaat pomalku primeri.

Rezultatite se vo `results/ml/`: metriki po emocija, pregled na izborot na
postavki, test-rezime i akademski izvestaj. Grafikoni se sozdavaat za
preciznost/odziv po prag, preciznost/odziv po emocija, F1 po emocija,
ko-pojava na oznaki i kalibracija na skorovite.
`model.joblib` e lokalna datoteka i ne se dodava vo Git.

## Predviduvanje

Po obuka, vnesete tekst:

```text
python simple_ml.py predict --text "I am excited about this"
```

Se prikazhuvaat site emocii nad izbraniot prag so nivniot model-skor.
Skorot ne e psiholoshka procenka ili garancija za vistinskoto chuvstvo na
avtorot.

## Opisni izvestai so ML

Po obuka, stavete ja anotiranata CSV-datoteka vo `input/final_scored_comments.csv`
i izvrshite:

```text
python simple_analysis.py
```

Skriptata povtorno gi ocenuva tekstovite so VerA modelot i gi koristi tie
skorovi za dominantna emocija i emocionalna grupa. Dominantna e emocijata so
najvisok skor od site 28 emocii; ova e odvoeno od pragot za povekje oznaki.
Grafikonite za dolzhina, psovki, ton, subjektivnost i Reddit-zaednici gi
prikazhuvaat opisnite podatoci od CSV po VerA ML-grupa; tie ne se metriki za
uspeh na klasifikatorot. Grafikonite gi prikazhuvaat goleminite na grupite;
Reddit-grafikonot prikazhuva procentualen sostav na dominantnite ML-grupi
vo 10te zaednici so najmalku 200 komentari, so brojot na primeri za sekoja.
Kratko tekstualno tolkuvanje se zapishuva vo `results/izvestaj_opisen.md`.

CSV-so komentarite sodrzhi tekst i ne se vkluchuva vo repozitoriumot.

## Nauchnata evaluacija: Stage 2

Po postavuvanje na modelot, ovie skripti go procenuvaat bez da go koristat
test-skupot za izbor na prag ili postavki:

```text
python baselines.py
python learning_curve.py
python bootstrap_ci.py
python reliability.py --raw-dir data/raw
python granularity.py
python threshold_experiments.py
python calibration.py
```

Site izvestai se zapisani vo `results/stage2/`. VADER se sporeduva samo na
chetiri sentiment-grupi; ne se pretstavuva kako klasifikator za 28 emocii.
Krippendorff alpha bara originalni GoEmotions CSV-datoteki so oceni po rater
vo `data/raw/`. Skriptata gi koristi samo ID-ata, rater ID-ata i binarnite
oznaki; komentarite i identifikatorite ne se zapisuvat vo rezultatite.
Bootstrap intervalite ja merat nesigurnosta na fiksniot test-skup, a learning
curve i pragovite se baziraat samo na train/dev. Kalibracijata deli dev na
fit i prag-izbor, pa ima pomalku podatoci za sekoja cel.

Vo `threshold_experiments.py`, per-emotion pragovi se optimiziraat na dev za
F0.5; emocija so pomalku od 30 pozitivni dev primeri go zadrzhuva deleniot
prag. Izbalansiranite klasi se posebna eksperimentska varijanta, ne zamena za
primarniot model. Test rezultatite se za posledna sporedba i ne treba da se
koristat za ponatamoshno doteruvanje.

## Sporedba na modeli: Stage 3

### Sentence embeddings

Sentence-transformers brings in the larger optional PyTorch stack, so it is
kept out of the standard requirements. Use a separate environment:

```text
python -m venv .venv-stage3
.venv-stage3\Scripts\python -m pip install -r requirements.txt -r requirements-stage3.txt
.venv-stage3\Scripts\python embedding_model.py
```

The script uses `all-MiniLM-L6-v2`, trains one-vs-rest logistic regression
models on train embeddings, and selects C and the shared threshold using dev
macro-F0.5. It evaluates test only after selection and reports 1,000-draw
bootstrap intervals. Classifier output is in `results/stage3/`; the pretrained
encoder remains in the external model cache, and the classifier artifact is
gitignored.

The comparison uses the completed TF-IDF and sentence-embedding runs:

```text
python model_comparison.py
```

It reports macro-F1 with 95% bootstrap intervals, micro-F1, recorded training
time, approximate model size, and an explainability note. The original TF-IDF
training duration was not recorded, so the table leaves that value blank
rather than estimating it. Size fields are useful deployment estimates, not
identical serialization measures.

## Understanding the model: Stage 4

The following checks are exploratory and do not tune the model or alter the
fixed test split:

```text
python top_words.py
python run_behavior_tests.py
python domain_shift.py
python error_analysis.py
python subgroup_check.py --raw-dir data/raw
```

`top_words.py` exports the ten largest positive TF-IDF coefficients per
emotion. Coefficients are not causal explanations; a term's effect depends on
its TF-IDF value in the input. The behavioral test set has 80 manually
authored examples in eight categories, and the domain-shift set has 110
manually authored examples across eleven non-Reddit contexts. Each uses one
expected emotion per item, so top-1 accuracy and expected-emotion rank are
stress-test summaries, not multi-label benchmark metrics. Their labels have
not been independently reviewed; do not generalize these results to a
population or tune on these sets.

`error_analysis.py` writes 15 real held-out error candidates, including raw
comment text and IDs, to `results/stage4/error_analysis_candidates.csv`.
That private file is gitignored; do not publish it. `subgroup_check.py`
matches the fixed test IDs to raw subreddit metadata but exports only
aggregate metrics. The test split has no subreddit with 50 examples; the
default minimum is 25, and all subgroup results are descriptive and
uncertain. Outputs are saved under `results/stage4/`.

