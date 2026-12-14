"""Scarica le foto di prova (pubblico dominio, Wikimedia Commons) in tests/fixtures/photos.

Serve solo a chi sviluppa: le foto sono già nella cartella del progetto. Lo script
rigenera anche CREDITS.md con autore e licenza di ogni file (verificati dall'API di Commons;
lo script si ferma se una licenza non è "Public domain").

Uso:  .venv/bin/python tests/fixtures/fetch_fixtures.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "photos"
UA = {"User-Agent": "TrovaVoltiTestFixtures/1.0 (offline face search app; test images)"}
WIDTH = 1280

# nome locale -> titolo su Wikimedia Commons
FIXTURES = {
    # Persona A (Joe Biden): riferimento + foto dell'album
    "ref_biden_2021.jpg": "File:Joe Biden presidential portrait.jpg",
    "biden_2013.jpg": "File:Biden 2013.jpg",
    "obama_biden_2009.jpg": "File:Obama and Biden in the Oval Office, 24 July 2009.jpg",
    "obama_biden_2015_feb.jpg": "File:Barack Obama jokes with Joe Biden in the Oval Office, Feb. 9, 2015.jpg",
    "obama_biden_2015.jpg": "File:Barack Obama and Joe Biden in the Oval Office - 2015.jpg",
    # Persona B (Barack Obama): riferimento per la seconda ricerca
    "ref_obama_2012.jpg": "File:President Barack Obama.jpg",
    # Altre persone (non devono comparire fra i risultati di A)
    "harris_2021.jpg": "File:Kamala Harris Vice Presidential Portrait.jpg",
    "michelle_obama_2013.jpg": "File:Michelle Obama 2013 official portrait.jpg",
    "bush_2003.jpg": "File:George-W-Bush.jpeg",
    "pence_2017.jpg": "File:Mike Pence official Vice Presidential portrait.jpg",
    "powell_2001.jpg": "File:Colin Powell official Secretary of State photo.jpg",
    "kerry_2013.jpg": "File:John Kerry official Secretary of State portrait.jpg",
}


def api(**params) -> dict:
    params["format"] = "json"
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def strip_tags(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def main() -> None:
    PHOTOS.mkdir(parents=True, exist_ok=True)
    res = api(action="query", titles="|".join(FIXTURES.values()), prop="imageinfo",
              iiprop="extmetadata|url", iiurlwidth=WIDTH,
              iiextmetadatafilter="LicenseShortName|Artist|Credit")
    by_title = {p["title"]: p for p in res["query"]["pages"].values()}
    credits = ["# Foto di prova\n",
               "Tutte le foto sono di **pubblico dominio** (opere del governo federale degli Stati Uniti),",
               f"scaricate da Wikimedia Commons in versione ridotta ({WIDTH} px di larghezza).\n",
               "| File locale | Originale su Commons | Autore | Licenza | SHA-256 |",
               "|---|---|---|---|---|"]
    for local, title in FIXTURES.items():
        page = by_title.get(title)
        if not page or "imageinfo" not in page:
            raise SystemExit(f"non trovato su Commons: {title}")
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        license_name = strip_tags(meta.get("LicenseShortName", {}).get("value", ""))
        if license_name.lower() != "public domain":
            raise SystemExit(f"licenza non di pubblico dominio per {title}: {license_name}")
        artist = strip_tags(meta.get("Artist", {}).get("value", "sconosciuto"))
        url = (info.get("thumburl") or info["url"]).split("?")[0]
        dest = PHOTOS / local
        if not dest.exists():
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                dest.write_bytes(r.read())
            time.sleep(1.0)  # gentile con i server di Wikimedia
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        page_url = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        credits.append(f"| `{local}` | [{title[5:]}]({page_url}) | {artist} | {license_name} | `{digest[:16]}…` |")
        print(f"ok  {local:28s} {license_name}")
    (HERE / "CREDITS.md").write_text("\n".join(credits) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
