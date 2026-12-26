"""The thinking cap (--think-cap): where a reply's thinking is ended for the model, and the text that ends it."""
import codecs

CAP_AUTO_MIN = 1024  # a reply limit below this has no cap under auto: an eighth of it holds the line, but hardly an answer
CAP_AUTO_MOST = 65536  # auto's cap for a request without a limit of its own (the context is its limit)
CAP_GRACE = 128  # thinking tokens past the cap in which a line's end is waited for
THINK_CLOSE = "</think>"
# a line in the model's voice, then the tag framed as Qwen's template and the model itself write it. Without the line a
# cut thought tends to go on inside the answer
THINK_LINE = f"\nOK, I should stop here and answer from what I've worked out.\n{THINK_CLOSE}\n\n"


def parse_cap(text):
    """--think-cap's value: "auto", None (off, 0) or a number of tokens; ValueError for anything else"""
    v = str(text).strip().lower().replace(",", "")
    if v == "auto":
        return v
    if v == "off":
        return None
    if not (v.isascii() and v.isdecimal()):
        raise ValueError(f"expected auto, off or a number of tokens, not {str(text)[:40]!r}")
    return int(v) or None


def cap_text(cap):
    """parse_cap's result for the console and /props"""
    return "off" if cap is None else cap if cap == "auto" else f"{cap:,} tokens"


def cap_for(setting, limit, own, budget=None):
    """(the thinking tokens after which a reply's thinking is cut, why), (None, "") for never. setting: parse_cap's;
    limit: the tokens the reply may have, own: they are the request's (not the context's); budget: the thinking budget
    the request carries, which can lower the cap but not raise it"""
    if setting is None:
        return None, ""
    cap, why = None, ""
    if limit >= CAP_AUTO_MIN:  # (under a number too: a reply whose limit is below it must not end inside its thinking)
        cap, why = limit - limit // 8, "an eighth of the reply's limit was left"
    if setting == "auto":
        if cap is not None and not own and cap > CAP_AUTO_MOST:
            cap, why = CAP_AUTO_MOST, "only the context limits the reply"
    elif cap is None or setting < cap:
        cap, why = setting, f"--think-cap {setting}"
    if budget is not None and (cap is None or budget < cap):
        cap, why = budget, f"the request's thinking budget of {budget:,}"
    return cap, why


class ThinkCap:
    """one reply's thinking and its cap. look() gets the tokens of each engine cycle before anything else reads them: by the
    request's thread, with --agents by the slot scheduler's, which runs ahead of it. The cut follows from the token ids
    alone, so a reply is cut at the same token however many drafts its cycles accepted, and never before its last cycle:
    the tokens dropped lie past the engine's committed position"""

    def __init__(self, eng, cap, why, limit, close=None, controls=()):
        """limit: the most tokens of the reply; close: the id of </think> (None: the vocabulary has no such token);
        controls: ids whose text does not stand for them"""
        self.eng, self.cap, self.why, self.limit, self.close, self.controls = eng, cap, why, limit, close, controls
        self.grace = max(0, min(CAP_GRACE, (limit - cap) // 4))  # (most of what is left is for the answer)
        self.n = 0  # thinking tokens so far
        self.open = True  # the model still thinks (_generate clears it for a tag written in several tokens)
        self.cut = None  # (the thinking tokens kept, the tokens fed), once the thinking was cut
        self.recent = []  # the last tokens of the cycles before: a character's bytes can span four

    def left(self):
        """how many tokens the next cycle can hold before the cut may lie in it, and one more: a cycle of fewer leaves nothing
        to drop, so the one after it may be launched before these tokens are looked at (Engine.step_ahead's left)"""
        return self.cap - self.n + 1

    def look(self, toks):
        """toks: the reply's next tokens. None: they stay as they are. (keep, ids): the thinking is cut inside them, after
        their first keep tokens, and ids are fed in place of the rest"""
        if not self.open:
            return None
        n0, self.n = self.n, self.n + len(toks)
        if self.n > self.cap:
            seen = self.recent + toks
            for i, t in enumerate(toks):
                if t == self.close or self.eng.is_eog(t):  # (the model ends it itself)
                    self.open = False
                    return None
                past = n0 + i + 1 - self.cap
                if past <= 0:
                    continue
                text = b"".join(map(self.eng.piece, seen[max(0, len(self.recent) + i - 3):len(self.recent) + i + 1]))
                if THINK_CLOSE.encode() in text:
                    self.open = False
                    return None
                if text.endswith(b"\n") or past >= self.grace and self._whole(text):
                    self.open = False
                    return self._end(n0, i, t)
        elif self.close in toks:
            self.open = False
        self.recent = (self.recent + toks)[-3:]
        return None

    def _end(self, n0, i, t):
        """the cut at token i of the cycle, the reply's token n0 + i. That token goes too and comes back as the start of the
        text fed: a line's end and THINK_LINE's own can be one token, as they are when the client sends the reply back, and then
        the next prompt matches the sequence past the cut. None without room for the text and one more token"""
        keep, text = i, ""
        try:
            text = self.eng.piece(t).decode() if t not in self.controls else ""
        except UnicodeDecodeError:  # (the end of a character that began in the token before)
            pass
        if not text:
            keep += 1
        ids = self.eng.tokenize(text + THINK_LINE)
        if n0 + keep + len(ids) + 1 > self.limit:
            return None
        self.cut = n0 + keep, len(ids)
        return keep, ids

    @staticmethod
    def _whole(data):
        """the bytes end where a character does"""
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        dec.decode(data)
        return not dec.getstate()[0]
