"""Validate bench/results/*.json against the rules in plan/08_EVIDENCE.md (stdlib only)."""
import json, pathlib, re, sys

REQ = ["schema", "name", "date", "commit", "runner", "metrics", "command", "label"]

def check(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    errs = [f"missing {k}" for k in REQ if k not in d]
    if d.get("schema") != 1: errs.append("schema != 1")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(d.get("date", ""))): errs.append("bad date")
    if d.get("label") not in ("MEASURED", "FAILED"): errs.append("bad label")
    if not str(d.get("command", "")).strip(): errs.append("empty command")
    if not isinstance(d.get("runner"), dict) or "os" not in d["runner"]: errs.append("runner.os missing")
    return errs

def main():
    root = pathlib.Path(__file__).parent / "results"
    bad = 0
    for p in sorted(root.glob("*.json")):
        e = check(p)
        if e: bad += 1; print(f"FAIL {p.name}: {', '.join(e)}")
        else: print(f"ok   {p.name}")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
