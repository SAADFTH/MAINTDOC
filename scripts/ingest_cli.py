"""Usage : python -m scripts.ingest_cli chemin/vers/document.pdf [--force]"""
import argparse

from rag.ingest import ingest_pdf

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--force", action="store_true", help="réindexer même si déjà présent")
    args = ap.parse_args()
    print(ingest_pdf(args.pdf, force=args.force, progress=print))
