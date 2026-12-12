"""
Streamlit demo app for panel presentation.

Runs the full pipeline, not just the text model:
  stage 0  extract sender ID + URLs from the incoming SMS
  layer 1  TF-IDF + SVM (v3) on the message text
  layer 2  stage 2 URL model on each extracted link
  layer 3  sender ID against the TRAI header register + impersonation rules
  layer 4  decode attached images -> QR links to layer 2, OCR text to layer 1,
           and the header on the top line of a screenshot to layer 3
  fusion   logistic regression over the three scores -> verdict, plus the
           structured breakdown of how that verdict was reached

Layer 4 has no vote in the fusion layer. Its image-only score is displayed
because it is useful to a human reading the result, but the fusion model was
trained on a dataset containing no images and has no coefficient for it.

Uses st.form to wrap the input + submit button. Without a form, a bare
st.button can trigger the widget to visually reset/show its placeholder
right after rerun (a known Streamlit timing quirk) even though the
prediction itself is computed correctly from the submitted text. A form
only reruns once on submit, which avoids this entirely.

Note layer 2 fetches each URL over the network (5s timeout), so analysis of
a message containing links takes a few seconds - hence the spinner.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from src.pipeline import speech
from src.pipeline.message import Message
from src.pipeline.pipeline import analyze_message, analyze_sms, image_urls

st.set_page_config(page_title="Smishing Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Smishing Detection System")
st.caption(
    "SMS text model → URL model → sender ID register → image decoder → fusion. "
    "Reproduction of: Enhancing Mobile Security through Robust Smishing Detection "
    "(Piyumal & Perera, 2026)"
)

EXAMPLES = {
    "— pick an example —": ("", ""),
    "Phishing: fake bank alert": (
        "VK-YES8NK",
        "Dear User, INR 499 debited from your account. If not done by you, "
        "verify at http://secure-yesbank-verify.click/account",
    ),
    "Phishing: prize bait, numeric sender": (
        "741247",
        "Congratulations! You have won a free flight voucher. Claim now: http://rebrand.ly/mjQ1Uqy",
    ),
    "Legitimate: booking confirmation": (
        "VK-OYOROO",
        "Booking confirmed! Your OYO Rooms hotel stay on 25 Sep. Details https://www.oyorooms.com/booking",
    ),
    "Legitimate: bank debit alert": (
        "JM-ICICIB",
        "Rs.2,340 debited from A/c XX8891 on 04-09-26. Not you? Call 18001080.",
    ),
}


@st.cache_resource
def warm_up():
    """Load every model once so the first real submit isn't slow."""
    analyze_sms("warm up message", sender_id="AD-AMAZON")
    return True


def score_bar(label: str, score, caption: str):
    """One layer's contribution, or why it had nothing to say."""
    if score is None:
        st.markdown(f"**{label}**")
        st.caption(f"— {caption}")
        return
    st.markdown(f"**{label}** &nbsp; `{score:.3f}`", unsafe_allow_html=True)
    st.progress(min(max(float(score), 0.0), 1.0))
    st.caption(caption)


LAYER_NUMBERS = {"l1": 1, "l2": 2, "l3": 3}


def layer_title(entry: dict) -> str:
    """"Layer 2 · URL model", matching the headings used further down."""
    return f"Layer {LAYER_NUMBERS[entry['layer']]} · {entry['name']}"


def render_breakdown(explanation: dict):
    """
    The arithmetic, as a table.

    What each layer measured, how far that moved the log-odds, and the running
    total. The last column is the counterfactual - what the score would have
    been with that layer silent - which is the only column that answers "did
    this layer decide it?".

    Deliberately NO "measurement x weight" column. A layer's push is the sum
    over all of its feature columns, and layer 1 owns two of them, so the
    product of the two numbers shown would not equal the push beside them. The
    full term-by-term arithmetic is printed under each layer's findings instead,
    where it fits honestly.
    """
    baseline = explanation["baseline"]
    arithmetic = explanation["arithmetic"]

    rows = [
        "| | Measured | Push (log-odds) | Score without it |",
        "|---|---|---|---|",
        f"| *baseline — no layer contributing* | — | `{baseline['logit']:+.3f}` "
        f"| **{baseline['score']:.3f}** |",
    ]

    for entry in explanation["layers"]:
        if not entry["contributed"]:
            rows.append(
                f"| {layer_title(entry)} | *did not contribute* | `0.000` | — |"
            )
            continue

        flag = " ⚠️" if entry["decisive"] else ""
        rows.append(
            f"| {layer_title(entry)} | `{entry['score']:.3f}` "
            f"| `{entry['contribution']:+.3f}` "
            f"| {entry['score_without']:.3f}{flag} |"
        )

    rows.append(
        f"| **final** | | `{arithmetic['logit']:+.3f}` "
        f"| **{arithmetic['score']:.3f}** |"
    )
    st.markdown("\n".join(rows))

    st.caption(
        "The pushes sum to the final log-odds exactly — this is a logistic "
        "regression, so the breakdown is the model's own arithmetic rather than "
        "an estimate of it. *Score without it* re-runs the model with that one "
        "layer silent; ⚠️ marks a layer whose removal flips the verdict. "
        f"Baseline {baseline['score']:.3f} is {baseline['what']}."
        "  Each layer's term-by-term arithmetic is under its findings below."
    )


def render_findings(explanation: dict):
    """What each layer actually measured, in the order layer 1, 2, 3."""
    for entry in explanation["layers"]:
        if entry["contributed"]:
            heading = (f"**{layer_title(entry)}** — {entry['direction']}, "
                       f"{entry['share']:.0%} of all the movement in this verdict")
            if entry["decisive"]:
                heading += " · **decisive on its own**"
        else:
            heading = f"**{layer_title(entry)}** — did not contribute"

        st.markdown(heading)
        st.markdown(f"> {entry['finding'] or entry['absence_reason']}")
        for detail in entry["details"]:
            st.caption(f"· {detail}")
        if entry.get("arithmetic_text"):
            st.caption(f"· arithmetic: {entry['arithmetic_text']}")


def render_rules(explanation: dict):
    """
    Every rule that sits beside the model, fired or not.

    The ones that did not fire are shown on purpose. "Nothing overrode this
    verdict" is worth being able to say, and it cannot be said from a list that
    only ever contains what happened.
    """
    for rule in explanation["rules"]:
        line = f"**{rule['name']}** — {rule['effect']}"
        if rule["fired"]:
            st.markdown(f"🚨 {line}")
        else:
            st.caption(f"✓ {line}")


def render_explanation(fusion: dict):
    """The whole structured account of one verdict."""
    explanation = fusion.get("explanation")
    if not explanation:
        # Older result shape: the flat reason list is all there is.
        st.subheader("Why")
        for reason in fusion.get("reasons", []):
            st.markdown(f"- {reason}")
        return

    st.subheader("Why this verdict")
    st.markdown(explanation["summary"])

    st.markdown("**How the score was built**")
    render_breakdown(explanation)

    st.markdown("**What each layer found**")
    render_findings(explanation)

    st.markdown("**Rules checked beside the model**")
    render_rules(explanation)

    confidence = explanation["confidence"]
    st.caption(
        f"Confidence **{confidence['level'].upper()}** — "
        f"{confidence['layers_used']} of {confidence['layers_total']} layers "
        f"contributed. {confidence['basis'][0].upper()}{confidence['basis'][1:]}."
    )



def render_plain(plain: dict):
    """
    The verdict in plain words, with the audio button, above the breakdown.

    Every sentence comes from src/pipeline/advice.py, the same source the web
    frontend and the spoken audio read from. Nothing is reworded here: a second
    wording would be the one the audio does not match.
    """
    if not plain or not plain.get("headline"):
        return

    st.subheader("In plain words")

    banner = {"scam": st.error, "safe": st.success}.get(plain["tone"], st.warning)
    banner(plain["headline"])

    if plain.get("why"):
        st.markdown("**Why**")
        for reason in plain["why"]:
            st.markdown(f"- {reason}")

    if plain.get("red_flags"):
        with st.expander(
                f"What this message is asking for ({len(plain['red_flags'])})"):
            for flag in plain["red_flags"]:
                quoted = ", ".join(f'"{q}"' for q in flag["quotes"])
                st.markdown(f"**{flag['label']}** — it says {quoted}")
                st.caption(flag["why"])
            st.caption(
                "These are things the message says, not proof on their own — a "
                "real bank writes some of them too.")

    if plain.get("cross_verify"):
        st.warning(plain["cross_verify"])

    if plain.get("what_to_do"):
        st.markdown("**What to do**")
        for i, action in enumerate(plain["what_to_do"], 1):
            st.markdown(f"{i}. {action}")

    if plain.get("confidence"):
        st.caption(plain["confidence"])

    render_listen(plain.get("narration"))


def render_listen(narration: str):
    """
    The explanation read aloud, in a chosen language.

    Synthesised only when the button is pressed. It is a translation plus a TTS
    call to free endpoints, and most readers will not want it - so nothing is
    spent until someone asks for it.
    """
    if not narration:
        return

    languages = speech.supported_languages()
    labels = {
        language["code"]: (
            language["name"] if language["native"] == language["name"]
            else f"{language['native']} - {language['name']}"
        )
        for language in languages
    }

    st.markdown("**Listen**")
    chosen = st.selectbox(
        "Hear this explanation read out, in your language:",
        list(labels),
        format_func=lambda code: labels[code],
        key="speak_language",
    )

    if not st.button("Listen to this explanation", key="speak_button"):
        return

    with st.spinner("Translating and reading it out…"):
        spoken = speech.speak(narration, chosen)

    if not spoken["ok"]:
        st.warning(
            "The explanation could not be translated into that language just now. "
            "The free translation endpoints rate-limit; try again in a moment.")
        return

    if spoken["spoken"]:
        st.audio(spoken["audio"], format="audio/mp3")
        if spoken["voice_is_approximate"]:
            st.caption(
                f"Read by the {spoken['voice'].upper()} voice, which reads this "
                "script but not this language exactly, so the pronunciation is "
                "approximate.")
    elif spoken["reason"] == speech.REASON_NO_VOICE:
        st.info(
            "There is no recorded voice for this language yet, so there is nothing "
            "to play. The translation below is the same explanation.")
    else:
        st.warning(
            "The text was translated but the voice service did not answer. The "
            "translation below is the full explanation.")

    if spoken["translated"] and spoken["text"]:
        st.markdown(f"**{spoken['language_name']}**")
        st.write(spoken["text"])
        st.caption("Translated automatically, so the wording may be rough.")


try:
    warm_up()
except FileNotFoundError as exc:
    st.error(f"{exc}\n\nRun `python scripts/11_train_fusion.py` to build the fusion model.")
    st.stop()

choice = st.selectbox("Try an example, or write your own below:", list(EXAMPLES))
example_sender, example_text = EXAMPLES[choice]

with st.form("sms_form"):
    sender_id = st.text_input(
        "Sender ID (optional)",
        value=example_sender,
        placeholder="e.g. VM-HDFCBK — on a real handset this arrives as carrier metadata",
    )
    message = st.text_area(
        "Incoming SMS:",
        value=example_text,
        height=110,
        placeholder="e.g. Your account has been suspended. Verify at http://hdfc-secure.tk/login",
    )
    uploaded = st.file_uploader(
        "Attached image(s) — optional",
        type=["png", "jpg", "jpeg", "bmp", "gif", "webp"],
        accept_multiple_files=True,
        help="A screenshot or a QR code. Layer 4 decodes it; the links inside go "
             "to layer 2 and the text inside goes to layer 1.",
    )
    submitted = st.form_submit_button("Analyze Message", type="primary")

if submitted:
    images = [f.getvalue() for f in (uploaded or [])]

    if not message.strip() and not images:
        st.warning("Please enter a message or attach an image.")
        st.stop()

    with st.spinner("Running all layers (layer 2 fetches each link, this can take a few seconds)…"):
        # Kept in session state rather than in a local, because Streamlit reruns
        # this whole script on every widget interaction and a form's `submitted`
        # is False on that rerun. Without this, pressing the Listen button - or
        # changing the language beside it - would clear the result off the page
        # and answer the press with a blank screen.
        st.session_state["result"] = analyze_message(Message(
            sender=sender_id.strip() or None,
            text=message,
            images=images,
            channel="mms" if images else "sms",  # recorded only; no layer reads it
        ))

# Rendered from session state, so the result survives every rerun the audio
# controls cause. Re-analysing on each one is not an option: layer 2 fetches
# each link live, and pressing play is not a reason to request someone's
# phishing link again.
result = st.session_state.get("result")
if result:
    inp, l1, l2, l3, l4, fz = (
        result["input"], result["layer1_sms"], result["layer2_url"],
        result["layer3_sender"], result["layer4_image"], result["fusion"],
    )

    st.divider()

    # --- Final verdict ---
    # The label rather than the raw verdict: INSUFFICIENT EVIDENCE and UNCERTAIN
    # get their own neutral banner instead of a green tick, because a green tick
    # is read as a clearance. The score is shown in every case.
    banner = f"**{fz['label']}** — score {fz['score']:.3f} (threshold {fz['threshold']})"
    if fz["label"].startswith("PHISHING"):
        # startswith, not ==, so the layer 3 rule labels ("PHISHING - SENDER
        # IMPERSONATION") get the red banner rather than falling through to the
        # neutral one.
        st.error(f"🚨 {banner}")
    elif fz["label"] == "LEGITIMATE":
        st.success(f"✅ {banner}")
    else:
        st.warning(f"❓ {banner}")

    if fz.get("label_reason"):
        st.caption(fz["label_reason"])
    if fz.get("sender_override"):
        st.caption(f"The fusion model on its own said: **{fz['model_label']}**. "
                   "The label above comes from a sender rule, not the model.")

    confidence = fz["confidence"].upper()
    st.caption(f"Confidence: **{confidence}** — {fz['layers_used']} of 3 layers contributed")
    if fz["layers_used"] < 3:
        st.info(
            "Fewer than three layers had anything to say, so this verdict rests on less "
            "evidence than usual. A missing layer is treated as *no information*, not as *safe*."
        )

    # --- The answer first, then the evidence ---
    # The breakdown below is unchanged and is still the honest account of how
    # the number was reached. This is what the number MEANS, for a reader who
    # came here to find out what to do rather than to audit a model.
    render_plain(result.get("plain"))

    # --- Why: the structured account, not a flat list of one-liners ---
    render_explanation(fz)

    # --- What was extracted ---
    st.subheader("Extracted from the message")

    # Every link that actually reached layer 2, whatever its source. Counting
    # only the body links reported "Links found: 0" for a message whose QR code
    # had produced a link and had it scored at 0.603 — the headline number
    # contradicting the layer below it.
    scored_links = [r["url"] for r in l2["results"]]
    body_links = inp["urls"]
    image_links = [u for u in scored_links if u not in body_links]

    left, right = st.columns(2)
    left.metric("Sender ID", inp["sender_id"] or "—")
    right.metric("Links found", len(scored_links))

    # Where the sender came from, because the three sources are not equally
    # strong. Carrier metadata is a fact; a header OCR'd off a screenshot is a
    # reading, and the reader should be told which one layer 3 was given.
    if inp.get("sender_source"):
        from_image = inp.get("sender_from_image")
        if from_image:
            st.caption(
                f"Sender ID **{inp['sender_id']}** was read out of the image — "
                f"line {from_image['line_index']} of image {from_image['image']}, "
                f"matched as: {from_image['tier']}. No sender arrived as metadata "
                "and none was written in the message body, so layer 3 would "
                "otherwise have had nothing to look up."
            )
            if from_image.get("alternatives"):
                st.caption(
                    "Other lines near the top that could have been a header: "
                    + ", ".join(f"`{alt}`" for alt in from_image["alternatives"])
                )
        else:
            st.caption(f"Sender ID source: {inp['sender_source']}.")

    if image_links:
        st.caption(
            f"{len(body_links)} in the message body, "
            f"{len(image_links)} decoded from the image — all sent to layer 2."
        )
    for url in scored_links:
        origin = "" if url in body_links else "   (from the image)"
        st.code(f"{url}{origin}", language=None)

    # --- Per-layer detail ---
    st.subheader("Layer scores")

    score_bar(
        "Layer 1 · SMS text model",
        l1["smish_probability"],
        f"predicted {l1['prediction']}" if l1["smish_probability"] is not None
        else (l1["note"] or "no text signal"),
    )
    score_bar(
        "Layer 2 · URL model",
        l2["url_phish_score"],
        f"worst of {len(l2['results'])} link(s): {l2['worst_url']}" if l2["url_phish_score"] is not None
        else "no link in the message",
    )
    score_bar(
        "Layer 3 · Sender ID register",
        l3["sender_phish_score"],
        f"registered to {l3['entity_name']}" if l3.get("entity_name")
        else (l3["note"] or "no sender information"),
    )

    if l3.get("sender_id"):
        wrapping = []
        if l3.get("prefix"):
            wrapping.append(f"prefix `{l3['prefix']}`")
        if l3.get("suffix"):
            wrapping.append(f"suffix `{l3['suffix']}`")
        stripped = f", stripped {' and '.join(wrapping)}" if wrapping else ""
        st.caption(
            f"Received as `{l3['sender_id']}` → normalised to `{l3['header']}`{stripped} "
            f"— state **{l3['status'].upper()}**"
        )

    if l3.get("impersonation") and l3.get("impersonation_tier") == "high":
        st.error(
            f"🚨 **Sender impersonation (high)** — `{l3['header']}` is not on the register "
            f"and differs from `{l3['resembles']}`, registered to "
            f"**{l3.get('resembles_entity') or 'an unnamed entity'}**, by one "
            f"{l3.get('impersonation_edit')}. This is a rule, not a model score, and it "
            "overrides the verdict."
        )
    elif l3.get("impersonation"):
        # MEDIUM gets a neutral note, not an alarm. The same single edit is how a
        # brand extends its own header range, so this is context for the reader
        # rather than a finding — and it does not touch the verdict.
        st.info(
            f"ℹ️ Resembles `{l3['resembles']}` "
            f"(**{l3.get('resembles_entity') or 'an unnamed entity'}**) — one "
            f"{l3.get('impersonation_edit')} apart. Registered brands often extend "
            "their own header range this way, so this is noted but does **not** "
            "change the verdict."
        )
    elif l3.get("invalid_header"):
        st.error(
            f"🚨 **Invalid sender header** — `{l3['header']}` is a {len(l3['header'])}-digit "
            "number. No registered sender header has that shape. This is a rule, not a "
            "model score."
        )

    # --- Layer 4: shown like the others, but explicitly not a fusion input ---
    if l4["images_scored"]:
        score_bar(
            "Layer 4 · Image decoder",
            l4["image_score"],
            f"image-only signals across {l4['images_scored']} image(s) — "
            "not a fusion input, see below",
        )

        if l4["ocr_degraded"]:
            st.warning(
                "⚠️ **OCR output was degraded** — too little readable text came out of "
                "the image, so it was discarded rather than scored. "
                + (
                    "Layer 1 fell back to the message body."
                    if l1["smish_probability"] is not None
                    else "There was no body text either, so **layer 1 abstained** rather "
                         "than return a low score for text it could not read. A damaged "
                         "image is not evidence of safety."
                )
            )
        elif l4.get("ocr_empty"):
            # Deliberately a caption, not a warning. Most images contain no text
            # and a QR code on a plain background is the commonest of them —
            # there is nothing wrong here to alarm anyone about, and crying wolf
            # on the ordinary case is what makes the real warning above ignorable.
            st.caption(
                "No text found in this image — nothing for layer 1 to read. "
                + (
                    "The message body was scored instead."
                    if l1["smish_probability"] is not None
                    else "The message has no body text either, so layer 1 has nothing "
                         "to score."
                )
            )

        found_links = image_urls(l4)
        if found_links:
            st.caption("Links found in the image, and sent to layer 2:")
            for url in found_links:
                origin = "QR code" if url in l4["qr_urls"] else "OCR text"
                st.code(f"{url}   ({origin})", language=None)

        if l4["notes"]:
            with st.expander("Image findings"):
                for note in l4["notes"]:
                    st.markdown(f"- {note}")
                st.caption(
                    "These drive the image-only score above. The decoded text and links "
                    "are deliberately excluded from it — they are scored by layers 1 and "
                    "2 instead, so no signal is counted twice."
                )

        if l1.get("ocr_used"):
            def probability(value):
                """'n/a' for a text layer 1 had nothing to score."""
                return "n/a" if value is None else f"{value:.3f}"

            st.caption(
                f"Layer 1 scored the message body {probability(l1.get('body_smish_probability'))} "
                f"and the text read out of the image "
                f"{probability(l1.get('ocr_smish_probability'))}, and kept the higher "
                "of the two."
            )

    if l2["results"]:
        with st.expander("Per-link detail"):
            for r in l2["results"]:
                if r["error"]:
                    st.write(f"`{r['url']}` — error: {r['error']}")
                elif r.get("abstained"):
                    st.write(f"`{r['url']}` — abstained: {r.get('note')}")
                else:
                    st.write(f"`{r['url']}` — {r['phish_score']:.3f}")

    with st.expander("See cleaned text (what layer 1 actually sees)"):
        st.code(l1["cleaned_text"] or "(empty after cleaning)", language=None)

st.divider()
st.caption(
    "Layer 1: TF-IDF + SVM v3 (adds transactional SMS to the legitimate class). "
    "Layer 2: stage 2 URL model. Layer 3: TRAI sender-header register (23,237 headers) "
    "plus impersonation and invalid-shape rules. "
    "Layer 4: QR + OCR decoder — feeds layers 1 and 2, and is not a fusion input, "
    "because the fusion training data contains no images. "
    "Fusion: logistic regression, 5-fold CV accuracy 0.9815 / recall 1.000 on the custom dataset."
)
