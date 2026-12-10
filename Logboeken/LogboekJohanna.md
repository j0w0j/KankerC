# Logboek Casus C Johanna
Dit markdown bestand fungeert als het praktische logboek van onze module/package. Hierbij ga ik datum bijhouden, wat mijn doel is, waarom dit mijn doel is en hoe ik het doel ga behalen.

Dit logboek is specifiek voor casus C van voor het vak "moduleren van Kanker", bij dit casus werk ik samen met Fleur Luten.

## 27-11-2026
### Doel
Vandaag is mijn doel om me intelezen op opdracht/les 2. 

### Aan de slag
$BagOf Words Classificatie$ doet me denken aan een Bag, vorig kwartaal hebben we het gehad over de datastructuur bag en als ik mij goed herinner is dat vergelijkbaar met een set. Alleen bij een bag maakt de volgorde niet uit en mogen duplicaten voorkomen, dus eigenlijk een verzameling van elementen waarvan de volgorde niet uitmaakt en duplicaten zijn toegestaan. <br><br>

Om de opdracht in stukjes te hakken:
- leesbaar txt bestand gegeven met bestaande reeks documenten. Elk document staat hier op 1 regel
    - document kan uit meerdere zinnen bestaan maar bevat geen regeleinden.
- Schrijf een python script bagofword.py dat kan worden aangeroepen vanaf de commandline
    - elk document word omgezet naar een reeks getallen
    - de gebruiker kan aangeven of een multi-hot,telling fruquentie of TF-IDf encoding wilt gebruiken.
    - het resultaat wordt opgeslagen in een .bow bestand met bag of word representatie
- het is mogelijk om meerdere leesbare .txt tekst bestanden mee te geven. 
    - deze worden gezamelijk omgezet naar hun eigen .bow bestand databestanden.
- Elk bestand gebruikt dezelfde TF-IDF berekening
- Geef korte documentatie van het gebruik weer met een -help functie

Het eerste wat ik hier ga doen is in het nlp.py bestand een doc reader maken specifiek het inlezen van het txt bestand met documenten per line. Deze functie noem ik load_docs_per_line. Om meerdere bestanden op deze manier in te lezen maak ik een functie load_multiple_files die de filepaden pakt en load_docs_per_line aanroept en deze opslaat in een dictionairy.
<br><br>

Voor het tokenizen heb ik een functie basic_tokenize() gemaakt. In deze functie split ik de zinnen eerst op in woorden en leestekens, ook zorg ik ervoor dat het lowercase is. Om de tokens te onderscheiden gebruik ik regex. De functie returneerd een lijst met strings van de "tokens"<br><br>

Ook heb ik een functie (count_tokens) aangemaakt die de tokens count, "hoevaak komt elk token in het document voor" Daarnaast heb ik een build_vocab functie aangemaakt die de tokens mapped en die een kolom index teruggeeft

## 30-11-2026
### doel:
Vandaag is mijn doel om het bestand te schrijven met alle documenten op 1 line. 

Hiervoor heb ik een make_pubmed_corpus.py aangemaakt:
<br><br>
Uit de commons/data/NCBI/PubMed map worden de xml.dump bestanden, deze bestanden worden ingelezen met behulp van Pickle. Voor elke publicatie word te ArticleTitle en het Abstract opgehaald en samengevoegd op 1 regel. De publicaties zonder abstract worden hier overgeslagen. De publicaties worden ook geclassificeertd op kanker en niet kanker, dit gebeurt met behulp van zoektermen. Uitendelijk worden er twee bestandjes aangemaakt met publicaties over kanker en publicaties die niet over kanker gaan. 
<br><br>
Om de tokenizer te testen heb ik hem aangroepen en dit kwam er ongeveer uit:
```bash
['[', 'demonstration', 'of', 'tumor', 'inhibiting', 'properties', 'of', 'a', 'strongly', 'immunostimulating', 'low', '-', 'molecular', 'weight', 'substance', '.', 'comparative', 'studies', 'with', 'ifosfamide', 'on', 'the', 'immuno', '-', 'labile', 'ds', 'carcinosarcoma', '.', 'stimulation', 'of', 'the', 'autoimmune', 'activity', 'for', 'approx', '.', '20', 'days', 'by', 'ba', '1', ',', 'a', 'n', '-', '(', '2', '-', 'cyanoethylene', ')', '-', 'urea', '.']
```


De tokenizer doet wat die moet doen en nu ga ik het volgende testen, de count_tokens functie. De uitvoer hiervan:

```python
tokenized_docs = []

for doc in docs[:100]:
    tokenized_docs.append(
        basic_tokenize(doc)
    )

vocab = build_vocab(tokenized_docs)

print("Aantal unieke tokens:", len(vocab))
```

Output:

```bash
Aantal unieke tokens: 3386
```
Mijn doel is voor vandaag gehaald, de volgende stap is Byte-encoding, omdat dit in les 1 word toegepast wacht ik op de code hiervoor zodat we niet dubbel code schrijven.

## 7-12-2026
### doel:
Mijn doel vandaag is om bagofwords.py werkend te krijgen vanuit het jupyternotebook, de bow-bestanden te generen en deze te classificeren.

### aan de slag:
Bagofwords word aangeroepen en pakt hierbij de argumenten uit de commandline. Hij kan:
- argumenten inlezen
- documenten inladen
- BPE trainen en toepassen
- vocubulaire en IDF maken
- vectoren berekenen
- opslaan van de output

Om bagofwords te gebruiken heb ik dit getest in het les2.ipynb notebook. 
```bash
python3 bagofwords.py ../Input/cancer.txt ../Input/non_cancer.txt --encoding multi-hot --merges 5
python3 bagofwords.py ../Input/cancer.txt ../Input/non_cancer.txt --encoding frequency --merges 5
python3 bagofwords.py ../Input/cancer.txt ../Input/non_cancer.txt --encoding tfidf --merges 5
ls -lh ../Output/*.bow
```
In les twee heb ik deze bestanden per encoding ingeladen, gecombineerd met labels 0-1 en gesplit met 80/20 training/test verhouding. Vervolgends heb ik per representatie een MultionialNB-model getrained en geevualueerd:

#### Multinomial naive bayes
[Multinomial naive bayes](https://www.geeksforgeeks.org/machine-learning/multinomial-naive-bayes/) is een classificatie model dat goed werkt bij tekstclassificatie en tellingen:
- **fit op de trainingsdata**, hij kijkt hoe vaak elk token voorkomt bij documenten met label 1 en bij documenten met label 0, hoevaak komen deze klassen voor?
- **prediction**, voor een document uit de testset berekent het model voor beide klassen hoe waarschijnlijk het is dat het document cancer of non cancer hoort op basis van de tokens in dat document.
- **Kiezen van de hoogste score**, de klasse met de hoogste score wint en dit is dan de voorspelling

Uit het resultaat scoort frequency het hoogste, dit was ook wel te verwachten omdat hij echt telt hoevaak de tokens voorkomen. Hierbij kan het model beter getraind worden

## 8-12-26 & 9-12-26 
### doel:
Mijn doel voor vandaag is om een begin te maken aan opdracht 3 **N-gram tekstgeneratie**. 

### aan de slag:
Hoe ik het zie is je hebt een zin bijvoorbeeld: _de kat krabt de krullen van de trap_ en je verdeeld het steeds als volgt
- de kat krabt
- kat krabt krullen
- krabt krullen van
- krullen van de
- de trap de

Wat kan je hier mee? Tellen welk volgend token na de vorige n-1 tokens komt en op basis van die kansen nieuwe tokens trekken.

#### stappen:
1. Data voorbereiden, dit moet in een **(*.tok)** file? eerst kijken wat dit is
2. N-gram model & generatie, voor gekozen n tellen welke tokens volgen op n-1 tokens, kansen bepalen en nieuwe tokens genereren
3. ngram.py voor de argumenten 
4. use-case/notebook verwerken.

Ik heb er trouwens nu ook voor beslote om Input/ mapje niet te gebruiken voor deze opdracht en zet nu een input mapje in les3 specifiek hiervoor.. Ik had dit achteraf gezien niet zo handig gedaan bij les2. 
<br><br>
Voor de tektst heb ik de [boeken](https://www.gutenberg.org/) gecopy paste in een .txt file in /InputLes3. Voor het opschonen van de tekst:
- **clean_gutenberg_text()**, deze functie schoont de headers op zodat uiteindelijk alleen de tekst en licentietekst opgeslagen worden.
- **tokenize_gutenberg_files()**, leest meerdere bestanden in schoont elk bestand op en plakt deze delen aanelkaar tot 1 geheel, ook zet hij de tekst om naar tokens met de al bestaande functie uit nlp.py.

#### N-gram
Het gene wat ik dacht te begrijpen dat de zin opschuift klopt dus niet helemaal... Na wat begrijpend lezen:
Een [n-gram](https://en.wikipedia.org/wiki/N-gram) heeft 3 types (ook nog wel hogere orde) maar de typen die ik voor de opdracht ga gebruiken:
- **unigram**, individuele items dus : "Ik" "ben "Johanna"
- **bigram**, paren van items dus: "Ik ben" "ben Johanna"
- **trigram**, in triplets dus: "Ik ben Johanna"

Mij lijkt het handig om deze 3 typen in verschillende functies te zetten, deze functies staan in het nlp.py bestand. 
<br><br>
In ngram.py worden de juiste functies aangeroepen voor het trainen van het model, ook de commandline opties zijn teogeovoegd. Op basis van die tellingen berekent ngram.py de kansen op het volgende token en trekt het stap voor stap nieuwe tokens om een reeks van de gewenste lengte te maken. Als een combinatie van voorgaande tokens nog niet is voorgekomen, valt het script terug op een kortere context zodat het door kan gaan met genereren. De uitkomst wordt daarna weggeschreven naar een nieuw .tok bestand.

#### de volgende stap
De volgende stap is het vergelijken en netjes uitwerken in het notebook, hier ga ik morgen mee verder.

### is mijn doel behaald?
Ik vind dat mijn doel meer dan geslaagd is, om het een beetje samen te vatten:
- teksten opgeschoond van txt files
- functies geschreven voor uni,bi,tri grams, deze functies weer gebruikt in het commandline script
- ngram script opgezet met commandline opties

Voor vandaag (en eigenlijk gisteren) ga ik afronden en ga ik ook met Fleur overleggen over wat volgt.