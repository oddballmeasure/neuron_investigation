"""Download a small slice of Wikipedia text (WikiText-103 validation, ~650 KB) to
enrich the neuron atlas. Writes data/wiki.txt, one paragraph per line."""
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
                    repo_type="dataset", local_dir=ROOT / "data" / "hf")
lines = [t.strip() for t in pq.read_table(p).column("text").to_pylist()]
paras = [t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
         for t in lines if len(t) > 200 and not t.startswith("=")]
random.Random(0).shuffle(paras)
paras = [re.sub(r" ([,.;:!?)%]|'s|n't)", lambda m: m.group(1), re.sub(r"\( ", "(", x))[:400] for x in paras[:1500]]
out = ROOT / "data" / "wiki.txt"
out.write_text("\n".join(paras), encoding="utf-8")
print(f"wrote {len(paras)} paragraphs to {out}")
