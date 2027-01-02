import argparse
import ast
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen


_WS_RE = re.compile(r"[ \t]+")
_NL_RE = re.compile(r"\n{3,}")
_TAG_RE = re.compile(r"<\|[a-zA-Z0-9_:-]+\|>")
_LEADING_TAGS_RE = re.compile(r"^\s*((?:<\|[a-zA-Z0-9_:-]+\|>\s*)+)")
_TAG_ORDER = ("type", "genre", "role", "mood", "tone")

OPEN5E_ENDPOINTS = (
    ("monsters", "https://api.open5e.com/v1/monsters/?limit=100"),
    ("spells", "https://api.open5e.com/v1/spells/?limit=100"),
    ("magicitems", "https://api.open5e.com/v1/magicitems/?limit=100"),
    ("sections", "https://api.open5e.com/v1/sections/?limit=100"),
)

_DRY_RUN_SAMPLES = {
    "tinystories": [
        "Once upon a time, a small fox found a glowing lantern beneath an old oak tree. It carried the warm light back to its den before the winter snow began to fall.",
        "Mira baked three honey loaves for the village baker. Every traveler who passed the square smelled the sweet crust and smiled.",
    ],
    "light": [
        "Setting: A smoky stone tavern near the harbor. Persona: Gruff dwarven innkeeper who keeps a ledger under the counter. Dialogue: Keep your muddy boots off the hearth, stranger, or pay for the scrubbing.",
        "Setting: Mossy ruins beneath a silver moon. Persona: Wandering herbalist searching for nightbloom. Dialogue: Step lightly here; these flagstones remember older footsteps than ours.",
    ],
    "srd": [
        "Fireball (3rd-level evocation): A bright streak flashes from your pointing finger to a point you choose within range and then blossoms with a low roar into an explosion of flame.",
        "Bag of Holding (Wondrous item, uncommon): This bag has an interior space considerably larger than its outside dimensions, roughly 2 feet in diameter at the mouth and 4 feet deep.",
    ],
    "synthetic": [
        {
            "type": "npc",
            "genre": "fantasy",
            "role": "blacksmith",
            "mood": "grumpy",
            "text": "Iron's scarce enough without you waving that rusted {ITEM} in my shop, {PLAYER}.",
        },
        {
            "type": "npc",
            "genre": "scifi",
            "role": "merchant",
            "mood": "friendly",
            "text": "Welcome to {CITY}, {PLAYER}. Fresh power cells today, only {GOLD} credits a crate.",
        },
        {
            "type": "item",
            "genre": "fantasy",
            "mood": "cursed",
            "text": "{ITEM}: Warm to the touch. Grants {STAT}, but merchants in {CITY} charge you double.",
        },
        {
            "type": "lore",
            "genre": "horror",
            "mood": "mysterious",
            "text": "The beacon above {CITY} has burned green since the night the third fleet vanished.",
        },
    ],
}


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def format_doc(body: str, tags: str = "") -> str:
    cleaned = clean_text(body)
    if not cleaned:
        return ""
    if "<|end|>" in cleaned:
        return cleaned
    prefix = f"{tags.strip()} " if tags.strip() else ""
    return f"{prefix}{cleaned} <|end|>"


def _take_until_budget(docs: list[str], char_budget: int) -> list[str]:
    selected: list[str] = []
    total = 0
    for doc in docs:
        if not doc:
            continue
        selected.append(doc)
        total += len(doc) + 1
        if total >= char_budget:
            break
    return selected


def fetch_tinystories(char_budget: int, dry_run: bool) -> list[str]:
    if char_budget <= 0:
        return []
    try:
        # pyrefly: ignore[missing-import]
        from datasets import load_dataset
    except ImportError:
        if dry_run:
            return _take_until_budget(
                [format_doc(t, "<|type:story|>") for t in _DRY_RUN_SAMPLES["tinystories"]],
                char_budget,
            )
        raise

    for name in ("roneneldan/TinyStories", "roneneldan/TinyStoriesV2-GPT4"):
        try:
            ds = load_dataset(name, split="train", streaming=True)
            docs: list[str] = []
            total = 0
            for row in ds:
                text = row.get("text", "")
                doc = format_doc(text, "<|type:story|>")
                if not doc:
                    continue
                docs.append(doc)
                total += len(doc) + 1
                if total >= char_budget or (dry_run and len(docs) >= 10):
                    break
            return docs
        except Exception:
            continue
    if dry_run:
        return _take_until_budget(
            [format_doc(t, "<|type:story|>") for t in _DRY_RUN_SAMPLES["tinystories"]],
            char_budget,
        )
    raise RuntimeError("Failed to stream TinyStories from Hugging Face.")


def _maybe_literal_eval(val):
    if isinstance(val, str):
        stripped = val.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                return val
    return val


def _format_light_row(row: dict) -> str:
    if "dialogue_text" in row and row["dialogue_text"]:
        return format_doc(str(row["dialogue_text"]), "<|type:npc|>")
    if "Text" in row and row["Text"]:
        title = str(row.get("Title", "")).strip()
        body = f"{title}: {row['Text']}" if title else str(row["Text"])
        return format_doc(body, "<|type:npc|>")

    parts: list[str] = []
    setting = _maybe_literal_eval(row.get("setting") or row.get("room") or "")
    if isinstance(setting, dict):
        setting = setting.get("description") or setting.get("name") or ""
    if setting:
        parts.append(f"Setting: {setting}")

    chars = _maybe_literal_eval(row.get("characters") or "")
    if isinstance(chars, dict):
        name = chars.get("self_name", "").strip()
        persona = chars.get("self_persona", "").strip()
        if name and persona:
            parts.append(f"Persona ({name}): {persona}")
        elif persona:
            parts.append(f"Persona: {persona}")
    elif row.get("persona") or row.get("character"):
        parts.append(f"Persona: {row.get('persona') or row.get('character')}")

    dialogue = _maybe_literal_eval(
        row.get("dialogue") or row.get("speech") or row.get("text") or row.get("utterance") or ""
    )
    if isinstance(dialogue, list):
        dialogue = " ".join(str(turn).strip() for turn in dialogue if str(turn).strip())
    if dialogue:
        parts.append(f"Dialogue: {dialogue}")

    return format_doc(" ".join(parts), "<|type:npc|>")


def fetch_light(char_budget: int, dry_run: bool) -> list[str]:
    if char_budget <= 0:
        return []
    try:
        from datasets import load_dataset
    except ImportError:
        if dry_run:
            return _take_until_budget(
                [format_doc(t, "<|type:npc|>") for t in _DRY_RUN_SAMPLES["light"]],
                char_budget,
            )
        raise

    candidates = (
        "dap-exp/light_dialog",
        "dap-exp/light_dialog_wild",
        "npc-engine/light-batch-summarize-dialogue",
        "dprashar/npc_dialogue_rpg_quests",
    )
    for name in candidates:
        try:
            ds = load_dataset(name, split="train", streaming=True)
            docs: list[str] = []
            total = 0
            for row in ds:
                doc = _format_light_row(row)
                if not doc:
                    continue
                docs.append(doc)
                total += len(doc) + 1
                if total >= char_budget or (dry_run and len(docs) >= 10):
                    break
            if docs:
                return docs
        except Exception:
            continue

    print("Warning: Could not stream LIGHT dataset from Hugging Face; skipping LIGHT.")
    return []


def _http_get_json(url: str) -> dict:
    try:
        import requests

        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except ImportError:
        with urlopen(url, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _format_open5e_entry(kind: str, entry: dict) -> str:
    name = entry.get("name", "").strip()
    desc = entry.get("desc", "").strip()
    if kind == "monsters":
        size = entry.get("size", "")
        mtype = entry.get("type", "")
        cr = entry.get("challenge_rating", "")
        header = f"{name} ({size} {mtype}, CR {cr}):".strip()
        actions = entry.get("actions") or []
        action_text = " ".join(
            f"{a.get('name', '')}: {a.get('desc', '')}" for a in actions[:2]
        )
        return format_doc(f"{header} {desc} {action_text}", "<|type:lore|>")
    if kind == "spells":
        level = entry.get("level", "")
        school = entry.get("school", "")
        return format_doc(f"{name} ({level} {school}): {desc}", "<|type:lore|>")
    if kind == "magicitems":
        rarity = entry.get("rarity", "")
        itype = entry.get("type", "")
        return format_doc(f"{name} ({itype}, {rarity}): {desc}", "<|type:item|>")
    return format_doc(f"{name}: {desc}" if name else desc, "<|type:lore|>")


def fetch_srd(char_budget: int, dry_run: bool) -> list[str]:
    if char_budget <= 0:
        return []
    docs: list[str] = []
    total = 0
    for kind, url in OPEN5E_ENDPOINTS:
        next_url: str | None = url
        pages = 0
        while next_url and total < char_budget:
            try:
                payload = _http_get_json(next_url)
            except Exception:
                break
            for entry in payload.get("results", []):
                doc = _format_open5e_entry(kind, entry)
                if not doc:
                    continue
                docs.append(doc)
                total += len(doc) + 1
                if total >= char_budget or (dry_run and len(docs) >= 8):
                    return docs
            next_url = payload.get("next")
            pages += 1
            if dry_run or pages >= 15:
                break
    if not docs and dry_run:
        return _take_until_budget(
            [format_doc(t, "<|type:lore|>") for t in _DRY_RUN_SAMPLES["srd"]],
            char_budget,
        )
    return docs


def format_record_tags(rec: dict) -> str:
    """Build canonical ordered control tags from a structured JSONL record."""
    tags: list[str] = []
    for key in _TAG_ORDER:
        raw = rec.get(key)
        if raw is None:
            continue
        val = str(raw).strip().lower().replace(" ", "_")
        if not val:
            continue
        tags.append(f"<|{key}:{val}|>")
    if not tags:
        tags.append("<|type:lore|>")
    return " ".join(tags)


def preserve_or_default_tags(doc: str, default_tags: str = "<|type:lore|>") -> str:
    """Keep a document's original leading tags during Stage 2 replay."""
    cleaned = clean_text(doc)
    if not cleaned:
        return ""
    if _LEADING_TAGS_RE.match(cleaned):
        return cleaned if "<|end|>" in cleaned else f"{cleaned} <|end|>"
    return format_doc(cleaned, default_tags)


def load_synthetic_jsonl(path: Path | None, dry_run: bool) -> list[str]:
    records: list[dict] = []
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    elif dry_run:
        records = list(_DRY_RUN_SAMPLES["synthetic"])

    docs: list[str] = []
    for rec in records:
        text = str(rec.get("text", "")).strip()
        if not text:
            continue
        tags = format_record_tags(rec)
        doc = format_doc(text, tags)
        if doc:
            docs.append(doc)
    return docs


def _repeat_to_budget(docs: list[str], char_budget: int, rng: random.Random) -> list[str]:
    if not docs or char_budget <= 0:
        return []
    out: list[str] = []
    total = 0
    pool = list(docs)
    while total < char_budget:
        rng.shuffle(pool)
        for doc in pool:
            out.append(doc)
            total += len(doc) + 1
            if total >= char_budget:
                break
    return out


def _print_stats(label: str, path: Path, docs: list[str]) -> None:
    chars = path.stat().st_size
    est_tokens = max(1, int(chars / 3.5))
    print(
        f"{label}: {path} | docs={len(docs):,} | chars={chars:,} | est_tokens≈{est_tokens:,}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download, clean, and mix datasets into Stage 1 and Stage 2 text files."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--synthetic-jsonl", type=Path, default=None)
    parser.add_argument(
        "--stage1-chars",
        type=int,
        default=12_000_000,
        help="Target character budget for stage1_foundation.txt (default: 12M).",
    )
    parser.add_argument(
        "--stage2-chars",
        type=int,
        default=4_000_000,
        help="Target character budget for stage2_tagged_game.txt (default: 4M).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with tiny budgets and offline fallbacks to verify the pipeline.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    s1_budget = 6_000 if args.dry_run else args.stage1_chars
    s2_budget = 3_000 if args.dry_run else args.stage2_chars

    tinystories = fetch_tinystories(int(s1_budget * 0.40), args.dry_run)
    light = fetch_light(int(s1_budget * 0.35), args.dry_run)
    srd = fetch_srd(int(s1_budget * 0.20), args.dry_run)
    synthetic = load_synthetic_jsonl(args.synthetic_jsonl, args.dry_run)

    s1_syn = _repeat_to_budget(synthetic, int(s1_budget * 0.05), rng)
    stage1_docs = tinystories + light + srd + s1_syn
    rng.shuffle(stage1_docs)

    # Stage 2: 80% synthetic + 20% Stage 1 replay preserving original leading tags.
    s2_syn = _repeat_to_budget(synthetic, int(s2_budget * 0.80), rng)
    replay_pool = [
        preserve_or_default_tags(doc, "<|type:lore|>")
        for doc in tinystories + light + srd
    ]
    replay_pool = [doc for doc in replay_pool if doc]
    s2_replay = _take_until_budget(replay_pool, int(s2_budget * 0.20))
    stage2_docs = s2_syn + s2_replay
    rng.shuffle(stage2_docs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stage1_path = args.out_dir / "stage1_foundation.txt"
    stage2_path = args.out_dir / "stage2_tagged_game.txt"

    s1_text = "\n\n".join(stage1_docs) + "\n"
    s2_text = "\n\n".join(stage2_docs) + "\n"
    stage1_path.write_text(s1_text, encoding="utf-8")
    stage2_path.write_text(s2_text, encoding="utf-8")

    _print_stats("Stage 1", stage1_path, stage1_docs)
    _print_stats("Stage 2", stage2_path, stage2_docs)
    all_tags = sorted(set(_TAG_RE.findall(s1_text)) | set(_TAG_RE.findall(s2_text)))
    print(f"Discovered {len(all_tags)} control tags: {', '.join(all_tags)}")


if __name__ == "__main__":
    main()
