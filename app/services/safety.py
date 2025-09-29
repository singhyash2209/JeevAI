import json
import os
import re
from typing import List, Dict

HELPLINES_PATH = os.path.join("app", "resources", "helplines.json")

_red_flag_patterns = [
    r"\bsuicide\b", r"\bkill myself\b", r"\bend my life\b", r"\bi want to die\b",
    r"\bself[- ]?harm\b", r"\bcutting\b", r"\bhurt myself\b"
]

def detect_red_flags(text: str) -> List[str]:
    flags = []
    t = text.lower()
    for pat in _red_flag_patterns:
        if re.search(pat, t):
            flags.append(pat)
    return flags

def load_helplines() -> Dict[str, List[Dict[str,str]]]:
    with open(HELPLINES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def helpline_banner(country_code: str | None) -> List[Dict[str,str]]:
    data = load_helplines()
    cc = (country_code or "").upper()
    lines = []
    if cc in data:
        lines.extend(data[cc])
    lines.extend(data.get("default", []))
    return lines