"""Deterministic tools the agents call: a safe calculator, a local search index, image metadata."""

from __future__ import annotations

import ast
import base64
import json
import math
import operator
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# ---- math: an AST-whitelisted evaluator (never eval()) --------------------------------
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp, "sin": math.sin,
          "cos": math.cos, "tan": math.tan, "abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


class MathError(ValueError):
    pass


def safe_eval(expr: str) -> float:
    if len(expr) > 200:
        raise MathError("expression too long")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise MathError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        raise MathError(f"unsupported syntax: {ast.dump(node)[:60]}")

    try:
        return ev(ast.parse(expr.replace("^", "**"), mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        raise MathError(str(exc)) from exc


_PERCENT_OF = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)")
_WORD_OPS = [("multiplied by", "*"), ("divided by", "/"), ("to the power of", "**"), ("plus", "+"),
             ("minus", "-"), ("times", "*"), ("squared", "**2")]
_RUN = re.compile(r"(?:(?:sqrt|log10|log|exp|sin|cos|tan|abs|pi)\s*|[\d.+\-*/^%()]\s*)+")


def extract_expression(text: str) -> str | None:
    """Pull the arithmetic out of a natural-language question (heuristic; the LLM path is better)."""
    t = text.lower()
    m = _PERCENT_OF.search(t)
    if m:
        return f"{m.group(1)}/100*{m.group(2)}"
    for word, op in _WORD_OPS:
        t = re.sub(rf"\b{word}\b", op, t)
    runs = [r.strip().rstrip("+-*/^%. ") for r in _RUN.findall(t)]
    runs = [r for r in runs if re.search(r"\d", r) and (re.search(r"[+\-*/^%]", r) or "(" in r)]
    return max(runs, key=len) if runs else None


# ---- search: BM25 over a local JSONL knowledge base -------------------------------------
_WORD = re.compile(r"[a-z0-9]+")
# On a small corpus a word like "is" can appear in one doc only and get a huge IDF; drop them.
_STOP = frozenset(["a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in", "on", "at", "by", "for", "with", "and", "or", "it", "its", "this", "that", "what", "how", "why", "who", "which", "do", "does", "explain", "tell", "me", "about"])


def _terms(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass
class Doc:
    id: str
    title: str
    text: str


class SearchIndex:
    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tfs = [Counter(_terms(f"{d.title} {d.text}")) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_jsonl(cls, path: Path) -> SearchIndex:
        with open(path, encoding="utf-8") as f:
            return cls([Doc(**json.loads(line)) for line in f if line.strip()])

    def search(self, query: str, k: int = 3) -> list[tuple[Doc, float]]:
        terms = _terms(query)
        scored = []
        for doc, tf, length in zip(self.docs, self.tfs, self.lens, strict=True):
            s = 0.0
            for t in terms:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            if s > 0:
                scored.append((doc, round(s, 3)))
        return sorted(scored, key=lambda x: -x[1])[:k]


# ---- vision: image metadata without heavy dependencies ----------------------------------
def image_info(data: bytes) -> dict:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return {"format": "png", "media_type": "image/png", "width": w, "height": h}
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            marker, size = data[i + 1], struct.unpack(">H", data[i + 2 : i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return {"format": "jpeg", "media_type": "image/jpeg", "width": w, "height": h}
            i += 2 + size
        return {"format": "jpeg", "media_type": "image/jpeg"}
    raise ValueError("unsupported image format (png or jpeg only)")


def load_image(path: str) -> tuple[dict, str]:
    data = Path(path).read_bytes()
    return image_info(data), base64.b64encode(data).decode()
