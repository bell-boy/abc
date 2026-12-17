import json, os, urllib.request
from pathlib import Path
root = Path(os.environ["ROOT"])
def get(path):
    with urllib.request.urlopen("https://huggingface.co/api/datasets/XDOF/ABC-130k"+path) as r:
        assert not r.headers.get("Link"), "paginate catalog before continuing"
        return json.load(r)
rev = get("?expand=sha")["sha"]
def tasks(split):
    return {Path(i["path"]).name for i in get(f"/tree/{rev}/data/{split}") if i["type"]=="directory"}
train, val = tasks("train"), tasks("val")
assert val <= train and val
(root/"catalog.json").write_text(json.dumps([rev,sorted(train,key=lambda t:(t not in val,t)),sorted(val)],indent=2))
print(rev,len(train),len(val))
