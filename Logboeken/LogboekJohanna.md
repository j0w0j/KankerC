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