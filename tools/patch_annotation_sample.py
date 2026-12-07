#!/usr/bin/env python3
"""Replace some items of an existing blind annotation sample, keeping item ids, positions and label balance.

    python tools/patch_annotation_sample.py --sample annotation/sample_100.csv --key annotation/sample_100_key.csv \
        --fresh annotation/replacements_p9/dialogues.jsonl --bad-ids vsh-s9000-000063

The replaced rows get a new dialogue of the same label from --fresh (taken in id order); the key row of each
replaced item records the new id and ``replaced_id``. The original files are backed up with a ``.before_patch``
suffix on first use. Stdlib only.
"""

import argparse
import csv
import io
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_annotation_sample as mas  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--fresh", required=True, help="JSONL with replacement dialogues")
    ap.add_argument("--bad-ids", nargs="+", required=True, help="dialogue ids to replace")
    args = ap.parse_args(argv)

    with open(args.sample, encoding="utf-8-sig", newline="") as fh:
        reader = list(csv.reader(fh))
    header, rows = reader[0], reader[1:]
    with open(args.key, encoding="utf-8-sig", newline="") as fh:
        key = list(csv.DictReader(fh))
    with open(args.fresh, encoding="utf-8") as fh:
        fresh = [json.loads(line) for line in fh if line.strip()]
    out = mas.replace_items({"header": header, "rows": rows, "key": key}, args.bad_ids, fresh)
    for path in (args.sample, args.key):
        backup = path + ".before_patch"
        if not os.path.exists(backup):
            shutil.copyfile(path, backup)
    with open(args.sample, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(mas.rows_to_csv(out["header"], out["rows"]))
    fields = []
    for k in out["key"]:
        for f in k:
            if f not in fields:
                fields.append(f)
    with open(args.key, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out["key"])
    for item, old, new in out["replaced"]:
        print("%s: %s -> %s" % (item, old, new))
    print("replaced %d item(s)" % len(out["replaced"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
