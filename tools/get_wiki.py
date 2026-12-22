"""Fetch the WikiText the other tools measure and calibrate on.

    python3 -I tools/get_wiki.py artifacts/wiki.txt

The start of the WikiText-2 (raw) test split, by Merity et al., CC BY-SA 3.0, from Hugging
Face's dataset viewer: 190,118 bytes, checked against the copy PLAN.md's numbers came from.
"""
import hashlib
import json
import sys
import urllib.request

URL = ("https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext"
       "&config=wikitext-2-raw-v1&split=test&length=100&offset=")
SIZE = 190118
SHA256 = "1d2d3a76e32a64074d29214ea0d9ceae46f67eef552089b1b561a7393aef302d"

text, offset = b"", 0
start = -1
while start < 0 or len(text) - start < SIZE:
    with urllib.request.urlopen(URL + str(offset), timeout=30) as r:
        rows = json.load(r)["rows"]
    if not rows:
        sys.exit("ran out of text")
    text += "".join(row["row"]["text"] for row in rows).encode()
    offset += len(rows)
    start = text.find(b" = Robert Boulter = ")
text = text[start:start + SIZE]
if hashlib.sha256(text).hexdigest() != SHA256:
    sys.exit("the text is not the one PLAN.md used")
open(sys.argv[1], "wb").write(text)
print(f"{sys.argv[1]}: {len(text):,} bytes")
