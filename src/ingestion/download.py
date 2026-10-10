"""FR-01 : télécharger une notice par principe actif depuis openFDA."""
import hashlib
import json
import os
import time
from pathlib import Path

import requests
import yaml

RAW = Path("data/raw")
MANIFEST = RAW / "manifest.json"


def load_api_key() -> str:
    """Lit la clé dans l'environnement, sinon dans le fichier .env."""
    key = os.environ.get("OPENFDA_API_KEY")
    if key:
        return key
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENFDA_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("Clé OPENFDA_API_KEY introuvable (voir le fichier .env).")


def fetch_candidates(name: str, api_cfg: dict, api_key: str) -> list[dict]:
    """Récupère les notices les plus récentes pour un nom exact de principe actif."""
    params = {
        "api_key": api_key,
        "search": (
            f'openfda.generic_name.exact:"{name}" AND '
            f'openfda.product_type.exact:"{api_cfg["product_type"]}"'
        ),
        "sort": "effective_time:desc",
        "limit": api_cfg["candidates"],
    }
    resp = requests.get(api_cfg["base_url"], params=params, timeout=60)
    if resp.status_code == 404:  # openFDA répond 404 quand rien ne correspond
        return []
    resp.raise_for_status()
    return resp.json().get("results", [])


def count_sections(record: dict) -> int:
    """Nombre de champs-listes non vides (hors versions '_table')."""
    return sum(
        1 for k, v in record.items()
        if isinstance(v, list) and v and not k.endswith("_table")
    )


def choose(candidates: list[dict]) -> dict:
    """Garde la notice la plus complète ; à égalité, la plus récente (liste déjà triée)."""
    return max(candidates, key=count_sections)


def slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def main(config_path: str = "configs/sources.yaml") -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    api_key = load_api_key()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = (
        json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    )

    for classe, names in cfg["principes_actifs"].items():
        for name in names:
            doc_id = slug(name)
            try:
                candidates = fetch_candidates(name, cfg["api"], api_key)
                if not candidates:
                    print(f"[INTROUVABLE] {name}")
                    continue
                rec = choose(candidates)

                content = json.dumps(rec, ensure_ascii=False, sort_keys=True)
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                unchanged = manifest.get(doc_id, {}).get("sha256") == digest
                if not unchanged:
                    (RAW / f"{doc_id}.json").write_text(content, encoding="utf-8")

                manifest[doc_id] = {
                    "principe_actif": name,
                    "classe": classe,
                    "set_id": rec.get("set_id"),
                    "version": rec.get("version"),
                    "effective_time": rec.get("effective_time"),
                    "fabricant": (rec.get("openfda", {}).get("manufacturer_name") or [None])[0],
                    "sha256": digest,
                    "source_url": f'https://api.fda.gov/drug/label.json?search=set_id:"{rec.get("set_id")}"',
                }
                print(f"[{'inchangé' if unchanged else 'nouveau ou modifié'}] {name}")
            except Exception as e:  # une erreur sur un médicament ne doit pas bloquer les autres
                print(f"[ERREUR] {name} : {e}")
            time.sleep(0.5)  # reste largement sous la limite de 240 requêtes par minute

    MANIFEST.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()