"""Instant replies to a plain "hi", "thanks" or "bye": no model, no tools, no tokens, no waiting.

Before this, a one-word "hi" sent after a GitHub request was handed to the GitHub agent (short messages follow the
app you used last), which attaches a dozen tool schemas, burns the Groq per-minute budget and then waits ~15 s on
Gemini.  Only pure social phrases match here; "hi, show my repos" or "ok"/"yes" (which may answer a question) do not.
"""
from __future__ import annotations

import random
import re
import time

_TAIL = r"(?:\s+(?:jarvis|buddy|bro|man|mate|there|again|so\s+much|a\s+lot|very\s+much|everyone))*"
_END = r"\s*[.!?]*\s*$"
_GREETING = re.compile(r"^\s*(?:hey|hi+|hello+|hola|yo|namaste|hey\s+there|good\s+(?:morning|afternoon|evening))" + _TAIL + _END, re.I)
_THANKS = re.compile(r"^\s*(?:thanks?|thank\s+you|thx|thnx|ty|cheers|many\s+thanks)" + _TAIL + _END, re.I)
_BYE = re.compile(r"^\s*(?:bye|goodbye|see\s+you|see\s+ya|cya|good\s*night|talk\s+later)" + _TAIL + _END, re.I)
_HOW_ARE_YOU = re.compile(r"^\s*(?:hey\s+|hi\s+)?(?:jarvis[,\s]+)?(?:how\s+are\s+you|how'?s\s+it\s+going|what'?s\s+up|sup)(?:\s+jarvis)?" + _END, re.I)

_THANKS_REPLIES = ("Anytime! Tell me whenever you need something else.", "You're welcome!", "Happy to help.")
_BYE_REPLIES = ("Bye! I'm here whenever you need me.", "See you soon.", "Talk to you later.")
_HOW_REPLIES = ("Doing great and ready to help. What's next?", "All good here. What shall we do?")


def _part_of_day(hour: int) -> str:
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"


def reply(text: str, owner: str = "", hour: int | None = None) -> str | None:
    """The instant answer, or None when the message is anything more than a social phrase."""
    t = (text or "").strip()
    if not t or len(t) > 40:
        return None
    name = f", {owner}" if owner else ""
    if _GREETING.match(t):
        h = time.localtime().tm_hour if hour is None else hour
        opener = _part_of_day(h) if re.search(r"good\s+(morning|afternoon|evening)", t, re.I) else random.choice(("Hi", "Hello", "Hey"))
        return f"{opener}{name}! What can I do for you?"
    if _THANKS.match(t):
        return random.choice(_THANKS_REPLIES)
    if _BYE.match(t):
        return random.choice(_BYE_REPLIES)
    if _HOW_ARE_YOU.match(t):
        return random.choice(_HOW_REPLIES)
    return None
