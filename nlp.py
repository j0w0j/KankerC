from pathlib import Path
import re
import json

def load_docs_per_line(filepath : str | Path):
    """Leest een txt. file in en geeft elk document (elke regel) als item in een lijst terug """
    path =  Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        documents = []
        for line in f:
            line_without_enter = line.rstrip("\r\n")
            # skip empty lines
            if line_without_enter.strip():
                documents.append(line_without_enter)
        return documents

def load_multiple_files(*filepaths):
    """Leest meerdere txt. files in en bewaar de documenten per file naam"""
    result = {}
    for path in filepaths:
        result[path] = load_docs_per_line(path)
    return result

def load_text(filepath: str | Path):
    """Leest een txt. file in en geeft de volledige tekst terug als string"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        text = ""
        for line in f:
            text += line
    return text

def count_pairs(tokens):
    """Telt opeenvolgende paren van letters en cijfers."""
    pairs = {}
    for i in range(len(tokens) - 1):
        first = tokens[i]
        second = tokens[i + 1]
        # Alleen paren van letters en cijfers meenemen
        if first.isalnum() and second.isalnum():
            pair = (first, second)
            # Verhoogt de teller van dit paar met 1 (of begint bij 0 als het er nog niet is)
            pairs[pair] = pairs.get(pair, 0) + 1

    return pairs

def most_common_pair(pairs):
    """Geeft het meest voorkomende paar terug"""
    if not pairs:
        return None
    most_common = max(pairs, key=pairs.get)
    return most_common

def merge_pair(tokens, pair):
    """Voegt dezelfde paren (van het gekozen paar) samen"""
    merged_tokens = []
    i = 0

    while i < len(tokens):
        # Als er nog een token is en de huidige 2 tokens overeenkomen met het paar die samengevoegd moet worden.
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            # Ze worden aan elkaar geplakt als ze overeenkomen
            merged_tokens.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            # Alleen huidige token toevoegen als ze niet overeen komen
            merged_tokens.append(tokens[i])
            i += 1

    return merged_tokens

def train_bpe(text, num_tokens=100, min_frequency=2):
    """Leert BPE-samenvoegregels tot het gewenste aantal verschillende tokens."""
    tokens = list(text)
    merges = []
    # Beginvocabulaire: alle verschillende losse karakters
    vocabulary = set(tokens)

    if num_tokens < len(vocabulary):
        raise ValueError(
            f"Het gewenste aantal tokens ({num_tokens}) is kleiner "
            f"dan het aantal verschillende begintekens ({len(vocabulary)})."
        )
    # Blijf samenvoegen totdat het gewenste vocabulaire is bereikt
    while len(vocabulary) < num_tokens:
        pairs = count_pairs(tokens)
        if not pairs:
            break
        most_common = most_common_pair(pairs)
        # Stop als het meest voorkomende paar te weinig voorkomt
        if pairs[most_common] < min_frequency:
            break

        new_token = most_common[0] + most_common[1]
        merges.append(most_common)
        vocabulary.add(new_token)
        tokens = merge_pair(tokens, most_common)

    return merges

def apply_bpe(text, merges):
    """Past een bestaande BPE-encoding toe op een tekst"""
    tokens = list(text)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    return tokens

def decode_bpe(tokens):
    """Zet BPE-tokens terug naar de oorspronkelijke tekst"""
    return "".join(tokens)

def save_encoding(merges, filepath):
    """Slaat de BPE-encoding op in een bestand"""
    path = Path(filepath)
    with path.open('w', encoding='utf-8') as f:
        json.dump(merges, f, ensure_ascii=False)

def load_encoding(filepath):
    """Leest een opgeslagen BPE-encoding in"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        merges = json.load(f)
    return [tuple(pair) for pair in merges]

def save_tokens(tokens, filepath):
    """Slaat een lijst met tokens op in een bestand"""
    path = Path(filepath)
    with path.open('w', encoding='utf-8') as f:
        json.dump(tokens, f, ensure_ascii=False)

def load_tokens(filepath):
    """Leest een lijst met tokens uit een bestand"""
    path = Path(filepath)
    with path.open('r', encoding='utf-8') as f:
        tokens = json.load(f)
    return tokens

def basic_tokenize(text : str):
    """Zet tekst om naar kleine letters en haalt losse woorden/leestekens op"""
    text = text.lower()
    # pakt hele woorden/cijfers of losse leestekens spaties doen hier niet mee
    return re.findall(r"\w+|[^\w\s]",text, flags=re.UNICODE)

def count_tokens(tokens: list[str]):
    """telt hoevaak elk token in 1 document voorkomt"""
    counts : dict[str,int]= {}
    for token in tokens:
        counts[token] = counts.get(token,0)+1
    return counts

def build_vocab(tokenized_docs: list[list[str]]):
    """Maakt een vaste mapping van token -> kolom-index."""
    vocab: dict[str, int] = {}
    for tokens in tokenized_docs:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

def main():
    # dit gaan we niet zo gebruiken maar voor het testen gebruiken ik even een main
    docs_per_file = load_multiple_files("KankerC/Input/test.txt", "KankerC/Input/test2.txt")
    all_tokenized_docs = []

    for filename, docs in docs_per_file.items():
        print(f"\nPath= {filename}")
        for i, doc in enumerate(docs, start=1):
            tokens = basic_tokenize(doc)
            all_tokenized_docs.append(tokens)
            counts = count_tokens(tokens)
            top_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"  doc {i} ({len(tokens)} tokens): {tokens}")
            print(f"  doc {i} top counts: {top_counts}")

    vocab = build_vocab(all_tokenized_docs)
    print(f"\n=== Vocab ({len(vocab)} unieke tokens) ===")
    for token, idx in vocab.items():
        print(f"{idx}: {token}")

if __name__ == "__main__":
    main()