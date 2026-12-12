r"""
The verdict, said in words a person can act on.

Everything else in src/pipeline/ produces evidence: scores, log-odds
contributions, coefficients, which layer was decisive. fusion.build_explanation
already accounts for all of it, and that account is correct and complete - and
it is written for someone who wants to audit the model. A person who has just
been handed a message asking for their KYC details needs a different thing:
what this is, why, and what to do about it, in a sentence each.

This module produces that second thing, and NOTHING HERE DECIDES ANYTHING. It
reads the finished result dict and rewords it. No score is recomputed, no
threshold is applied, no label is changed. If this file were deleted the
pipeline's verdict on every message would be identical - which is the property
that makes it safe to word things loosely here, where loose wording is what
makes it readable.

Two things it adds that the technical explanation has no place for:

  Red flags. Scam messages ask for things, and the asking is visible in the
  words regardless of what any model scored: a deadline, a frozen account, a
  request for an OTP, a fee to pay. These are found by matching phrases, not by
  the SVM, and they are reported as what they are - things the message SAYS,
  not evidence of anything. A real bank really does send "your account will be
  debited", so a flag on its own proves nothing. See RED_FLAGS.

  The cross-verify warning. A message can come out LEGITIMATE and still ask the
  reader to do something irreversible in a hurry. The verdict stands - it is
  what the measurement said and this module does not get to second-guess it -
  but a reader told only "LEGITIMATE" has been told something true and
  incomplete. When a legitimate-looking message carries red flags, the advice
  is to check through a channel the message did not supply. That costs the
  reader a phone call when the message was genuine, and saves them the whole
  loss when it was the one the model got wrong.

Language: the red-flag phrases are English, and they are matched against the
ENGLISH text layer 1 scored - the translation, for a message that arrived in
another language. That is the same reason layer 1 itself works in every
language without being retrained, applied to one more step. See speech.py for
getting this back out in the reader's own language.
"""
import re
from typing import Dict, List, Optional

from .layer3_sender import (
    STATUS_INVALID,
    STATUS_MISSING,
    STATUS_REGISTERED,
    STATUS_UNKNOWN,
    TIER_HIGH,
)

# Where the plain wording changes, per score band. The bands are for WORDING
# only and carry no decision: the verdict came from the fusion model against its
# own threshold long before this file is reached.
STRONG = 0.8
LEANING = 0.5
MILD = 0.2

# --- Red flags -------------------------------------------------------------
# What a message ASKS FOR, found by phrase match.
#
# Deliberately not a model, and deliberately not fed into one. These are the
# handful of things a scam message has to do to work - create a deadline,
# threaten an account, ask for a secret, ask for money, promise a prize - and
# naming them lets the advice say "it is asking you for an OTP" instead of "the
# wording scored 0.91". A bank's own SMS matches some of these too, which is
# exactly why they are presented as observations rather than as evidence.
#
# `why` is written for a reader who has never thought about how a scam works. It
# says what the technique is FOR, because someone who knows why a deadline is
# there can recognise the next one in a message this list does not cover.
RED_FLAGS = [
    {
        "id": "urgency",
        "label": "It is rushing you",
        "patterns": [
            r"\burgent(ly)?\b", r"\bimmediate(ly)?\b", r"\bright now\b",
            r"\bwithin \d+ ?(hour|hrs|minute|min|day)s?\b",
            r"\blast (chance|warning|date)\b", r"\bfinal (notice|warning|reminder)\b",
            r"\bexpir(e|es|ing|ed)\b", r"\bdeadline\b", r"\btoday only\b",
            r"\bact (now|fast|quickly)\b", r"\bhurry\b", r"\bas soon as possible\b",
        ],
        "why": (
            "Scams put a clock on it so you act before you have time to check. "
            "A real bank or office will still be there tomorrow."
        ),
    },
    {
        "id": "account_threat",
        "label": "It is threatening your account",
        "patterns": [
            r"\bblock(ed|ing)?\b", r"\bsuspend(ed|ing)?\b",
            r"\bfroz(e|en)\b", r"\bfreez(e|ing)\b", r"\bdeactivat(e|ed|ion)\b",
            r"\bdisabl(e|ed)\b", r"\b(will be|has been) clos(ed|ing)\b",
            r"\bterminat(e|ed|ion)\b", r"\bseiz(e|ed|ure)\b",
            r"\bpenalty\b", r"\blegal action\b", r"\bwarrant\b",
        ],
        "why": (
            "Fear is the other half of the rush. The threat is there to stop you "
            "asking questions, and it is usually about something you can check "
            "calmly for yourself."
        ),
    },
    {
        "id": "secret_ask",
        "label": "It is asking for a secret",
        "patterns": [
            r"\bo\.?t\.?p\b", r"\bone[- ]time (password|pin|code)\b",
            r"\bpin\b", r"\bc\.?v\.?v\b", r"\bpassword\b", r"\bpasscode\b",
            r"\bupi pin\b", r"\bmpin\b", r"\bnet ?banking (id|login)\b",
            r"\bcard (number|details)\b", r"\bexpiry date\b",
            r"\blogin (credential|detail)s?\b", r"\bshare (the |your )?(code|otp|pin)\b",
        ],
        "why": (
            "No bank, no government office and no company will ever ask for an "
            "OTP, a PIN, a CVV or a password - not by SMS, not on a call, not "
            "ever. Anyone who asks is trying to take your money."
        ),
    },
    {
        "id": "identity_ask",
        "label": "It is asking for your identity documents",
        "patterns": [
            r"\bk\.?y\.?c\b", r"\baadhaa?r\b", r"\bpan (card|number|details)\b",
            r"\bre[- ]?kyc\b", r"\bupdate (your )?(detail|document|record)s?\b",
            r"\bverify (your )?(account|identity|detail|document)s?\b",
            r"\bcomplete (your )?verification\b", r"\bsubmit (your )?document\b",
        ],
        "why": (
            "KYC and Aadhaar updates are the most common cover story in India, "
            "because they sound official and routine. A real update is done in "
            "the bank's own app or branch, never through a link in a message."
        ),
    },
    {
        "id": "money_ask",
        "label": "It is asking you to pay",
        "patterns": [
            r"\bpay (now|rs|inr|a |the )", r"\bpayment (is )?(due|pending|required)\b",
            r"\b(processing|service|handling|delivery|customs|clearance) (fee|charge)s?\b",
            r"\bfine\b", r"\boutstanding (amount|bill)\b",
            r"\brecharge\b", r"\btransfer (rs|inr|the )", r"\bsend (rs|inr)\b",
            r"\bscan (the |this )?(qr|code)\b", r"\bdeposit\b",
        ],
        "why": (
            "A small fee to unlock something bigger is a standard scam shape - a "
            "refund, a prize, a parcel, a reconnection. The fee is the scam; "
            "there is nothing behind it."
        ),
    },
    {
        "id": "prize",
        "label": "It is promising you money or a prize",
        "patterns": [
            r"\bcongratulat(e|ions)\b", r"\byou (have )?(won|win)\b", r"\blottery\b",
            r"\bprize\b", r"\blucky (winner|draw)\b", r"\bjackpot\b",
            r"\bcash ?back\b", r"\brefund\b",
            r"\bclaim (your|the) (prize|reward|amount)\b",
            r"\bfree (gift|recharge|data)\b",
            r"\bguaranteed (profit|return|income)\b", r"\bwork from home\b",
        ],
        "why": (
            "You cannot win a lottery you never entered, and a refund you did not "
            "ask for is bait. The offer exists to get you to the next step, where "
            "the fee or the OTP is waiting."
        ),
    },
    {
        "id": "click_push",
        "label": "It is pushing you to open a link",
        "patterns": [
            r"\bclick (here|the link|below|on)\b", r"\btap (here|the link|below)\b",
            r"\bopen (the |this )?link\b", r"\bvisit (the )?link\b",
            r"\bfollow (the )?link\b", r"\blogin (here|now|through)\b",
            r"\bdownload (the |this )?(app|apk|file)\b", r"\bapk\b",
        ],
        "why": (
            "The link is where the scam actually happens - a page built to look "
            "like the real one, collecting what you type. Reaching the same place "
            "through the official app instead costs nothing and removes the risk."
        ),
    },
    {
        "id": "call_push",
        "label": "It is pushing you to call a number it supplied",
        "patterns": [
            r"\bcall (us|now|immediately|on|at)\b", r"\bcontact (us|on|at)\b",
            r"\bdial\b", r"\bwhats ?app (us|on|at)\b",
            r"\bcustomer (care|support) (number|no)\b", r"\bhelpline\b",
        ],
        "why": (
            "The number in the message reaches whoever sent it. The number on the "
            "back of your card, or in the bank's own app, reaches the bank."
        ),
    },
]

# Every red flag's id, so a caller can name one without re-spelling the string.
RED_FLAG_IDS = tuple(flag["id"] for flag in RED_FLAGS)

_COMPILED = {
    flag["id"]: [re.compile(pattern, re.IGNORECASE) for pattern in flag["patterns"]]
    for flag in RED_FLAGS
}

# --- Verdict wording -------------------------------------------------------
# One plain phrase per label, plus the tone a UI can colour by. The labels are
# fusion's, listed here by the exact strings it produces; an unrecognised label
# falls through to the unsure wording rather than being guessed at, because a
# label this file has never seen is precisely the case where confident wording
# would be wrong.
TONE_SCAM = "scam"
TONE_SAFE = "safe"
TONE_UNSURE = "unsure"

VERDICT_WORDING = {
    "PHISHING": (TONE_SCAM, "This looks like a scam message."),
    "PHISHING - SENDER IMPERSONATION": (
        TONE_SCAM, "This looks like a scam message pretending to be a company you know."),
    "PHISHING - INVALID SENDER": (
        TONE_SCAM, "This looks like a scam message, and it was not sent by a real "
                   "registered company."),
    "LEGITIMATE": (TONE_SAFE, "Nothing in this message looks like a scam."),
    "UNCERTAIN": (TONE_UNSURE, "This one is too close to call."),
    "INSUFFICIENT EVIDENCE": (
        TONE_UNSURE, "There was not enough in this message to check."),
}

UNSURE_FALLBACK = (TONE_UNSURE, "This message could not be clearly judged.")


def find_red_flags(text: str) -> List[Dict]:
    """
    The red flags present in `text`, each with the words that matched.

    `text` should be the ENGLISH text - the translation for a message that
    arrived in another script - because the patterns are English. One entry per
    flag, in RED_FLAGS order rather than in the order they appear in the
    message, so the same message always reads the same way; the quotes inside an
    entry are in the order the message says them.

    The quote is lifted from `text` with its original capitalisation, not
    lowercased, so what the reader is shown back is what the message said.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    found = []
    for flag in RED_FLAGS:
        quotes = []
        seen = set()
        for pattern in _COMPILED[flag["id"]]:
            for match in pattern.finditer(text):
                quote = match.group(0).strip()
                if quote and quote.lower() not in seen:
                    seen.add(quote.lower())
                    quotes.append(quote)
        if quotes:
            found.append({
                "id": flag["id"],
                "label": flag["label"],
                "why": flag["why"],
                "quotes": quotes,
            })
    return found


def english_text(result: Dict) -> str:
    """
    The English text this result was actually reasoned about, for flag matching.

    The translation when there was one, the message body when there was not, and
    whatever OCR read out of an attached image appended to either - a message
    delivered as a screenshot carries its words in the picture, and a flag list
    that ignored them would be empty on exactly the messages where the words are
    hidden on purpose.

    OCR text from a degraded or empty read is left out, the same rule the
    pipeline applies before scoring it: text too damaged to score is also too
    damaged to quote back at a reader as something their message said.
    """
    layer1 = result.get("layer1_sms") or {}
    body = layer1.get("translated_text") or (result.get("input") or {}).get("text") or ""

    layer4 = result.get("layer4_image") or {}
    ocr = ""
    if not (layer4.get("ocr_degraded") or layer4.get("ocr_empty")):
        ocr = layer4.get("ocr_text") or ""

    return " ".join(part for part in (body.strip(), ocr.strip()) if part)


def _wording_reason(layer1: Dict) -> Optional[str]:
    """What layer 1 found, in plain words. None when it scored nothing."""
    probability = layer1.get("smish_probability")

    if probability is None:
        note = layer1.get("note") or ""
        if "translation_failed" in note:
            return (
                f"The message is in {layer1.get('detected_language')} and could not "
                "be translated, so its wording was never checked. Treat everything "
                "below as incomplete."
            )
        return "There was no readable text in this message to check."

    if probability >= STRONG:
        return ("The way this message is written closely matches known scam "
                "messages - the same phrases, in the same order.")
    if probability >= LEANING:
        return "The wording leans towards a scam message, without being certain."
    if probability >= MILD:
        return "The wording reads more like an ordinary message than a scam."
    return "The wording reads like an ordinary, genuine message."


def _link_reason(layer2: Dict, urls: List[str]) -> Optional[str]:
    """What layer 2 found, in plain words. None when there was no link."""
    score = layer2.get("url_phish_score")
    worst = layer2.get("worst_url")

    if score is None:
        if not urls:
            return None  # No link is not a finding. See _why.
        return ("This message has a link, but it could not be checked - the page "
                "did not respond. An unchecked link is not a safe link.")

    if score >= STRONG:
        return (f"The link in this message ({worst}) looks like the kind of address "
                "used by fake websites built to copy real ones.")
    if score >= LEANING:
        return f"The link in this message ({worst}) has several things wrong with it."
    if score >= MILD:
        return f"The link ({worst}) looks mostly ordinary, with a couple of oddities."
    return f"The link in this message ({worst}) looks like a normal, real website."


def _sender_reason(layer3: Dict) -> Optional[str]:
    """What layer 3 found, in plain words. None when there was no sender."""
    status = layer3.get("status")
    shown = layer3.get("sender_id") or layer3.get("header")

    if status == STATUS_MISSING:
        return None  # Nothing arrived to check. See _why.

    if layer3.get("impersonation") and layer3.get("impersonation_tier") == TIER_HIGH:
        brand = layer3.get("resembles")
        entity = layer3.get("resembles_entity") or "a registered company"
        return (f"The sender ID '{shown}' is a near-copy of '{brand}', which belongs "
                f"to {entity}. Real messages from them come from the real ID, not a "
                "lookalike - this one was built to be misread at a glance.")

    if layer3.get("impersonation"):
        brand = layer3.get("resembles")
        return (f"The sender ID '{shown}' is one character away from '{brand}'. That "
                "can be a scam, and it can equally be the same company using a second "
                "ID of its own, so it is worth noticing and not worth panicking over.")

    if status == STATUS_INVALID:
        return (f"No real registered company has a sender ID shaped like '{shown}'. "
                "Every company that sends SMS in India has to register its ID, and "
                "registered IDs do not look like this.")

    if status == STATUS_REGISTERED:
        entity = layer3.get("entity_name")
        who = f", and it belongs to {entity}" if entity else ""
        return (f"The sender ID '{shown}' is on the official register of companies "
                f"allowed to send SMS{who}.")

    if status == STATUS_UNKNOWN:
        return (f"The sender ID '{shown}' is not on the register this system holds. "
                "That by itself means very little - the register is not complete - so "
                "it counts as neither good nor bad news.")

    return None


def _why(result: Dict) -> List[str]:
    """
    The reasons for this verdict, in plain words, strongest finding first.

    Ordered by the same thing fusion ranks by - how far each layer moved the
    score - so the plain reasons and the technical breakdown put the same
    finding at the top. A reader who opens the detailed view after reading this
    one sees them agree, because they are the same ordering of the same facts.
    """
    layer1 = result.get("layer1_sms") or {}
    layer2 = result.get("layer2_url") or {}
    layer3 = result.get("layer3_sender") or {}
    urls = (result.get("input") or {}).get("urls") or []

    by_layer = {
        "l1": _wording_reason(layer1),
        "l2": _link_reason(layer2, urls),
        "l3": _sender_reason(layer3),
    }

    explanation = (result.get("fusion") or {}).get("explanation") or {}
    movement = {
        entry["layer"]: abs(entry.get("contribution") or 0.0)
        for entry in explanation.get("layers") or []
    }

    ranked = sorted(by_layer, key=lambda key: movement.get(key, 0.0), reverse=True)
    reasons = [by_layer[key] for key in ranked if by_layer[key]]

    # Said last, and only when there was nothing to check, because an absence
    # explains a gap rather than contributing a finding: a message with no link
    # is not safer for it, it just gave layer 2 nothing to measure.
    if not urls:
        reasons.append("There is no link in this message, so there was none to check.")
    if layer3.get("status") == STATUS_MISSING:
        reasons.append(
            "No sender ID came with this message, so there was nothing to look up.")

    return reasons


def _what_to_do(tone: str, flags: List[Dict], urls: List[str]) -> List[str]:
    """
    What the reader should actually do, as instructions rather than advice.

    Driven by the tone and by WHICH flags fired, not by a fixed list: telling
    someone not to share an OTP when the message never mentioned one is noise,
    and noise is how a safety notice gets skipped on the message that mattered.
    """
    fired = {flag["id"] for flag in flags}
    actions = []

    if tone == TONE_SCAM:
        if urls or "click_push" in fired:
            actions.append("Do not open the link.")
        if "secret_ask" in fired:
            actions.append(
                "Do not share the OTP, PIN, CVV or password with anyone, on any call.")
        if "money_ask" in fired:
            actions.append("Do not pay anything and do not scan any QR code from this.")
        if "call_push" in fired:
            actions.append("Do not call the number in this message.")
        if "identity_ask" in fired:
            actions.append(
                "Do not send your Aadhaar, PAN or any document in reply to this.")
        actions.append(
            "If you are worried the message might be about something real, open the "
            "company's own app, or call the number printed on your card or bill.")
        actions.append(
            "Report it: forward the message to 1930 or report it at cybercrime.gov.in, "
            "then delete it.")
        return actions

    if tone == TONE_UNSURE:
        actions.append("Do not act on this message yet.")
        if urls:
            actions.append("Do not open the link until you have checked another way.")
        if "secret_ask" in fired:
            actions.append("Whatever else you do, do not share an OTP, PIN or password.")
        actions.append(
            "Check with the company directly, using a number or app you already had - "
            "not one from this message.")
        return actions

    # Safe.
    if flags:
        actions.append(
            "This message looks genuine, but it is asking you to do something. Confirm "
            "it through the company's own app or a number you already had before you "
            "do it.")
        if "secret_ask" in fired:
            actions.append(
                "Even for a genuine-looking message: never share an OTP, PIN, CVV or "
                "password. A real company will not ask.")
        return actions

    actions.append("Nothing here needs you to do anything.")
    actions.append(
        "As always, if a message ever asks for an OTP, a PIN or a password, that part "
        "is a scam no matter how real the rest of it looks.")
    return actions


def _cross_verify(tone: str, flags: List[Dict]) -> Optional[str]:
    """
    The warning that goes on a message the system called legitimate.

    None unless the verdict is safe AND the message asks for something. The
    point is narrow and worth keeping narrow: a notice printed on every safe
    message is a notice nobody reads, so it appears only where the reader has
    something to lose by trusting a verdict that could be wrong.
    """
    if tone != TONE_SAFE or not flags:
        return None

    # "It is rushing you" -> "rushing you", so the labels read as a list inside
    # a sentence instead of as three sentences jammed together.
    asks = ", ".join(flag["label"].replace("It is ", "", 1) for flag in flags)
    return (
        f"This message was judged safe, but it is still {asks}. No check is perfect, "
        "and the cost of confirming is a phone call while the cost of being wrong is "
        "your money. Confirm it through the company's own app, or a number you already "
        "had - never a number or link from the message itself."
    )


def plain_explanation(result: Dict) -> Dict:
    """
    One verdict, reworded for the person who received the message.

    Returns:
        tone         : "scam" / "safe" / "unsure" - what to colour it by
        headline     : one sentence saying what this is
        why          : plain reasons, strongest finding first
        red_flags    : what the message asks for, each with the words that said it
        cross_verify : the warning for a safe-looking message that still asks for
                       something; None otherwise
        what_to_do   : instructions, chosen by tone and by which flags fired
        confidence   : how much of the message could be checked, in plain words
        label        : fusion's label, carried through unchanged for reference
        narration    : all of the above as prose, for reading aloud

    Reads the result and nothing else. The verdict, the score and the label are
    whatever the pipeline already decided; this adds no judgement of its own.
    """
    fusion = result.get("fusion") or {}
    label = fusion.get("label") or ""
    tone, headline = VERDICT_WORDING.get(label, UNSURE_FALLBACK)

    flags = find_red_flags(english_text(result))
    urls = (result.get("input") or {}).get("urls") or []

    # fusion's own top-level "confidence" is a word ("high"/"medium"/...), not
    # a count; layers_used beside it is the number. Read the number, because the
    # sentence below says how many of the three could be measured.
    used = fusion.get("layers_used")
    if used == 3:
        confidence = ("All three checks - the wording, the link and the sender - had "
                      "something to go on, which is as much as this system can use.")
    elif used:
        confidence = (f"Only {used} of the 3 checks had anything to go on, so this "
                      "verdict rests on less than a full reading.")
    else:
        confidence = ("None of the checks could measure anything in this message, so "
                      "there is no real reading here at all.")

    plain = {
        "tone": tone,
        "headline": headline,
        "why": _why(result),
        "red_flags": flags,
        "cross_verify": _cross_verify(tone, flags),
        "what_to_do": _what_to_do(tone, flags, urls),
        "confidence": confidence,
        "label": label,
    }
    plain["narration"] = narration(plain)
    return plain


def narration(plain: Dict) -> str:
    """
    The whole plain explanation as one block of prose, for reading aloud.

    Built from the same dict that is displayed, so the spoken version and the
    written one cannot drift: anything added to plain_explanation is spoken as
    soon as it is shown.

    Written to be HEARD, which is a different constraint from being read: no
    bullet markers, no bracketed asides, and each point a whole sentence,
    because a listener cannot glance back at the one before.
    """
    parts = [plain["headline"]]

    if plain["why"]:
        parts.append("Here is why. " + " ".join(plain["why"]))

    if plain["red_flags"]:
        parts.append("Things to notice in this message. "
                     + " ".join(flag["label"] + "." for flag in plain["red_flags"]))

    if plain["cross_verify"]:
        parts.append(plain["cross_verify"])

    if plain["what_to_do"]:
        parts.append("What to do. " + " ".join(plain["what_to_do"]))

    return " ".join(parts)
