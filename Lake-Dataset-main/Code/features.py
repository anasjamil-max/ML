"""Hand-crafted features (explicit columns) + loader for the 100 real labelled examples."""
import json, re
import pandas as pd

PRON = {"him", "her", "them", "it", "that", "this", "those", "these", "same"}
GENERIC_OBJ = {"file", "files", "document", "attachment", "logs", "link", "notes", "invoice", "thing", "junk"}
VAGUE = {"old", "unused", "temporary", "duplicate", "large", "junk", "usual", "problem", "settings"}
CONJ = {"and", "then", "after", "also", "next"}
ACTIONS = {"open", "send", "email", "message", "search", "find", "save", "write", "create", "calculate", "delete", "copy", "move",
           "summarize", "take", "play", "close", "run", "schedule", "remind", "read", "draft", "download", "compress", "rename", "print",
           "go", "text", "tell", "reply", "call", "turn", "set", "launch", "start", "make", "google", "look", "paste", "bookmark", "divide", "execute"}
APPS = {"whatsapp", "chrome", "word", "excel", "notepad", "spotify", "outlook", "teams", "vscode", "calculator", "powerpoint", "slack", "youtube"}
PEOPLE = {"sara", "ali", "ayesha", "hamza", "bilal", "fatima", "usman", "zainab", "supervisor", "manager", "professor", "lead"}
TIME = {"am", "pm", "tomorrow", "tonight", "noon", "friday", "monday", "hours", "minutes", "morning"}
EXT = re.compile(r"\b\w+(\.|\s+dot\s+)(pdf|xlsx|docx|pptx|txt|com)\b")

NUM_COLS = ["n_words", "n_chars", "avg_word_len", "n_conj", "n_actions", "has_pronoun_ref", "has_generic_obj", "has_vague_word",
            "has_named_person", "has_file_ext", "has_app", "has_time_expr", "history_len", "pron_without_history"]

def make_features(df):
    out = pd.DataFrame(index=df.index)
    toks = df["task"].str.lower().str.findall(r"[a-z0-9']+")
    out["n_words"] = toks.str.len()
    out["n_chars"] = df["task"].str.len()
    out["avg_word_len"] = toks.apply(lambda t: sum(map(len, t)) / max(len(t), 1))
    out["n_conj"] = toks.apply(lambda t: sum(w in CONJ for w in t))
    out["n_actions"] = toks.apply(lambda t: sum(w in ACTIONS for w in t))
    out["has_pronoun_ref"] = toks.apply(lambda t: int(any(w in PRON for w in t)))
    out["has_generic_obj"] = toks.apply(lambda t: int(any(w in GENERIC_OBJ for w in t)))
    out["has_vague_word"] = toks.apply(lambda t: int(any(w in VAGUE for w in t)))
    out["has_named_person"] = toks.apply(lambda t: int(any(w in PEOPLE for w in t)))
    out["has_file_ext"] = df["task"].str.lower().apply(lambda s: int(bool(EXT.search(s))))
    out["has_app"] = toks.apply(lambda t: int(any(w in APPS for w in t)))
    out["has_time_expr"] = toks.apply(lambda t: int(any(w in TIME for w in t)))
    out["history_len"] = df["history_len"].values
    out["pron_without_history"] = ((out["has_pronoun_ref"] == 1) & (out["history_len"] == 0)).astype(int)
    return out[NUM_COLS]

def load_real(path):
    """Parse the 100 hand-labelled examples (mixed pretty/one-line JSON) -> DataFrame with same schema."""
    s = open(path, encoding="utf-8").read()
    dec, i, rows = json.JSONDecoder(), 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        n = len(o["output"]["subtasks"])
        label = "clarify" if o["output"]["status"] == "needs_clarification" else ("single" if n == 1 else "multi")
        h = o["input"]["history"]
        rows.append(dict(task=o["input"]["task"], history_len=len(h), history_text=" ".join(x["done"] for x in h), label=label))
    return pd.DataFrame(rows)
