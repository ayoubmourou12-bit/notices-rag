"""FR-07 : enregistre les métadonnées des notices dans MongoDB et détecte celles qui ont changé."""
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pymongo import MongoClient

from src.ingestion.extract import to_iso

RAW = Path("data/raw")


def first(values):
    """Premier élément d'une liste openFDA, ou None si elle est absente ou vide."""
    return values[0] if values else None


def build_fields(doc_id: str, meta: dict, openfda: dict) -> dict:
    """Champs du schéma §4.3, plus quelques identifiants utiles."""
    return {
        "set_id": meta["set_id"],
        "doc_id": doc_id,
        "principe_actif": meta["principe_actif"],
        "nom_commercial": first(openfda.get("brand_name")),
        "classe": meta["classe"],
        "forme": None,  # absente du bloc openfda : on ne l'invente pas
        "voie": openfda.get("route", []),
        "version": int(meta["version"]),
        "date_effet": to_iso(meta["effective_time"]),
        "source": "openfda",
        "source_url": meta["source_url"],
        "langue": "en",
        "fabricant": meta["fabricant"],
        "sha256": meta["sha256"],
        "unii": openfda.get("unii", []),
    }


def main(config_path: str = "configs/mongo.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    client = MongoClient(cfg["url"], serverSelectionTimeoutMS=5000)
    col = client[cfg["database"]][cfg["collection"]]
    col.create_index("principe_actif")
    now = datetime.now(timezone.utc)
    counts = {"nouveau": 0, "modifié": 0, "inchangé": 0}

    for doc_id, meta in manifest.items():
        raw = json.loads((RAW / f"{doc_id}.json").read_text(encoding="utf-8"))
        fields = build_fields(doc_id, meta, raw.get("openfda", {}))
        existing = col.find_one({"_id": doc_id})

        if existing is None:
            status = "nouveau"
        elif existing.get("sha256") != fields["sha256"]:
            status = "modifié"
        else:
            status = "inchangé"

        if status != "inchangé":
            update = {
                "$set": {**fields, "mis_a_jour_le": now},
                "$setOnInsert": {"indexed_sha256": None, "cree_le": now},
            }
            if status == "modifié":
                update["$push"] = {"historique": {
                    "set_id": existing.get("set_id"),
                    "version": existing.get("version"),
                    "date_effet": existing.get("date_effet"),
                    "sha256": existing.get("sha256"),
                    "remplace_le": now,
                }}
            col.update_one({"_id": doc_id}, update, upsert=True)

        counts[status] += 1
        print(f"[{status}] {doc_id}")

    print(counts, "| documents en base :", col.count_documents({}))


if __name__ == "__main__":
    main()