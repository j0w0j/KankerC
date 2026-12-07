from pathlib import Path
import pickle


CANCER_TERMS = {
    "cancer",
    "tumor",
    "tumour",
    "oncology",
    "carcinoma",
    "melanoma",
    "leukemia",
}


def get_text(publication):

    article = publication["MedlineCitation"]["Article"]

    title = article.get("ArticleTitle", "")

    if isinstance(title, dict):
        title = title.get("#text", "")
    try:
        abstract = article["Abstract"]["AbstractText"]
        if isinstance(abstract, dict):
            abstract = abstract.get("#text", "")
    except KeyError:
        return None

    text = f"{title} {abstract}"
    return " ".join(text.split())


def is_cancer(text):
    text = text.lower()

    return any(
        term in text
        for term in CANCER_TERMS
    )


def main():
    cancer_docs = []
    other_docs = []

    dump_files = sorted(
        Path("/commons/data/NCBI/PubMed").glob("*.xml.dump")
    )

    for dump_file in dump_files[:10]:

        print(f"Verwerken: {dump_file}")

        with open(dump_file, "rb") as f:

            publications = pickle.load(f)[
                "PubmedArticleSet"
            ]["PubmedArticle"]

        for publication in publications:

            text = get_text(publication)

            if not text:
                continue

            if is_cancer(text):
                cancer_docs.append(text)

            else:
                other_docs.append(text)

    limit = min(
        len(cancer_docs),
        len(other_docs),
        5000
    )

    with open("cancer.txt", "w", encoding="utf8") as f:
        for doc in cancer_docs[:limit]:
            f.write(doc + "\n")

    with open("non_cancer.txt", "w", encoding="utf8") as f:
        for doc in other_docs[:limit]:
            f.write(doc + "\n")

    print(f"{limit} documenten per corpus opgeslagen")


if __name__ == "__main__":
    main()