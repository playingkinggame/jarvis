"""Turn a chat reply (markdown, links, IDs, emoji) into something worth saying out loud."""

from __future__ import annotations

import re

MAX_SPOKEN_CHARS = 420
SCREEN_NOTE = "The rest is on your screen."

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]*)\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_SUGGESTIONS = re.compile(r"(?im)^\s*suggestions?\s*:.*$")
_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_BULLET = re.compile(r"(?m)^\s*(?:[-*+•]|\d+[.)])\s+")
_EMPHASIS = re.compile(r"\*\*|__|~~|\*")
_UNDERSCORE_EMPHASIS = re.compile(r"(?<![\w@])_(\S(?:[^_\n]*\S)?)_(?![\w])")  # _word_ yes, @user_name no
_LABEL_ONLY = re.compile(r"(?m)^[ \t]*[\w ]{1,24}:[ \t]*$")  # "Job ID:" left alone after an ID was removed
_TABLE_BAR = re.compile(r"[|]")
_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+"
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def speakable(text: str | None, max_chars: int = MAX_SPOKEN_CHARS) -> str:
    """Plain spoken text, short enough to listen to.

    Long answers are cut at a sentence boundary and end with a pointer to the
    screen, where the full reply is always shown.
    """
    if not text:
        return ""
    s = str(text)
    s = _CODE_BLOCK.sub(" ", s)
    s = _IMAGE.sub(" ", s)
    s = _LINK.sub(r"\1", s)
    s = _URL.sub(" the link ", s)
    s = _UUID.sub(" ", s)
    s = _SUGGESTIONS.sub(" ", s)
    s = _INLINE_CODE.sub(r"\1", s)
    s = _HEADING.sub("", s)
    s = _BULLET.sub("", s)
    s = _LABEL_ONLY.sub("", s)
    s = _EMPHASIS.sub("", s)
    s = _UNDERSCORE_EMPHASIS.sub(r"\1", s)
    s = _TABLE_BAR.sub(" ", s)
    s = _EMOJI.sub("", s)
    # list items and line breaks become sentence breaks so TTS pauses naturally
    s = re.sub(r"\s*\n+\s*", ". ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"([.!?:;,])(\s*\.)+", r"\1", s)  # "done.. next" -> "done. next"
    s = re.sub(r"\s+([.,!?;:])", r"\1", s).strip(" .")
    if not s:
        return ""
    s = s if s[-1] in ".!?" else s + "."
    if len(s) <= max_chars:
        return s

    kept: list[str] = []
    total = 0
    for sentence in _SENTENCE_END.split(s):
        if kept and total + len(sentence) + 1 > max_chars:
            break
        kept.append(sentence)
        total += len(sentence) + 1
        if total >= max_chars:
            break
    spoken = " ".join(kept).strip()
    if len(spoken) > max_chars:  # one enormous sentence
        spoken = spoken[:max_chars].rsplit(" ", 1)[0].rstrip(",;: ") + "."
    return f"{spoken} {SCREEN_NOTE}"
