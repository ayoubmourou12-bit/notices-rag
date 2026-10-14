"""FR-08 : réindexation incrémentale. Seules les notices nouvelles ou modifiées sont retraitées."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pymongo import MongoClient

from src.ingestion import bm25, chunk, download, extract, index, store_metadata


def main(strategy: str = "section", with_download: bool = False) -> None:
    if with_download:
        download.main()  # met à jour data/raw et le manifest
    store_metadata.main()  # compare les hashes et met MongoDB à jour

    cfg = yaml.safe_load(Path("configs/mongo.yaml").read_text(encoding="utf-8"))
    col = MongoClient(cfg["url"])[cfg["database"]][cfg["collection"]]
    todo = {
        d["_id"]: d["sha256"]
        for d in col.find({}, {"sha256": 1, "indexed_sha256": 1})
        if d["sha256"] != d.get("indexed_sha256")
    }
    if not todo:
        print("Rien à réindexer : toutes les notices sont à jour.")
        return
    print(f"{len(todo)} notice(s) à réindexer : {sorted(todo)}")

    only = set(todo)
    extract.main(only=only)
    chunk.main(strategy)  # rapide : on redécoupe tout, le résultat est déterministe
    index.main(strategy, only=only)
    bm25.build(strategy)

    # Le hash « indexé » n'est enregistré qu'à la fin : en cas d'échec, la notice sera reprise.
    now = datetime.now(timezone.utc)
    for doc_id, digest in todo.items():
        col.update_one({"_id": doc_id}, {"$set": {"indexed_sha256": digest, "indexe_le": now}})
    print("Réindexation terminée.")


if __name__ == "__main__":
    main(with_download="--download" in sys.argv)