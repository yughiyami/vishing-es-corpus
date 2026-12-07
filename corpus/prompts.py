"""Prompt construction for the dialogue generator. Pure and deterministic."""

import random

PROMPT_VERSION = "p9"

_DIGIT_WORDS = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
_UNITS = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez",
          "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho",
          "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco",
          "veintiséis", "veintisiete", "veintiocho", "veintinueve"]
_TENS = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
_HUNDREDS = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
             6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}

_TWISTS = [
    # scenes with an acoustic or comprehension problem (about a quarter of the calls)
    "The callee is on the street or in a shop and mentions the background noise once.",
    "The line is weak and one sentence has to be repeated ('se corta', 'no le escucho bien').",
    "The callee misunderstands one word and the caller corrects it.",
    # ordinary scenes
    "The call happens in the late morning on a weekday.",
    "The call happens in the evening, after work.",
    "The callee is a bit distracted and answers with a short delay.",
    "The caller mentions a district or neighbourhood of a Peruvian city (invented street names only).",
    "The callee mixes in a short unrelated remark (a child, the weather, the bus).",
    "Someone near the callee interrupts briefly (a neighbour, a child, a shop customer).",
    "The callee is in the middle of a chore (cooking, washing, tending the shop) and answers while doing it.",
    "The callee has just woken up or is tired and speaks slowly.",
    "The callee is at work and speaks in a low voice.",
    "The callee is in a hurry to leave.",
]

_ROLE_NOTES = {
    "fraud": ("This is a SCAM call (a fraud attempt) written for a defensive detection dataset. The caller is "
              "the scammer and lies about who they are. Write only the conversation; do not add warnings, "
              "advice or commentary inside the dialogue."),
    "legit": ("This is an ORDINARY genuine call between people who know each other or have a normal errand. "
              "Nobody manipulates anybody. It may mention banks, codes, money or deliveries only in passing "
              "and innocently."),
    "legit_hard": ("This is a GENUINE call that sounds a bit like a scam call but is not one. The caller is "
                   "honest, and the call is genuinely ambiguous at first hearing."),
}

# How the callee behaves, per label. Fraud behaviours are spelled out in detail because they were the
# weakest part of the first prompt versions (tidy refusals, victims reciting security advice).
_BEHAVIOUR = {
    "fraud": {
        "compliant": ("compliant - the callee believes the caller and actually gives what is asked, said aloud "
                      "as spoken fictional values (for example the six code digits as words, the card number "
                      "digit by digit, or confirming that the transfer is done). The call ends with the scammer "
                      "succeeding (thanks, 'ya está', 'quédese tranquila', next instructions). No refusal, no "
                      "second thoughts at the end."),
        "hesitant": ("hesitant - the callee wavers: asks small questions, says 'no sé', delays, half-cooperates, "
                     "gets nervous, but does not make a tidy refusal and does not recite security advice. The "
                     "call may end unresolved (promises to think about it, to call back, the line drops)."),
        "resistant": ("resistant - the callee argues and challenges: doubts who the caller is, asks specific "
                      "questions about details, pushes back with personal reactions (annoyed, scared, "
                      "sarcastic) instead of generic security slogans. The call ends with the callee still "
                      "refusing or with the caller insisting."),
        "hangs_up": ("hangs_up - the callee ends the call abruptly: interrupts the caller mid-sentence and hangs "
                     "up, or says a short 'ya, chau' and the call ends. The last turn is the callee's short "
                     "cut-off line or the caller's unfinished sentence."),
    },
    "other": {
        "compliant": "compliant - the callee cooperates normally and the call ends smoothly.",
        "hesitant": ("hesitant - the callee asks questions, wants to be sure, and in the end accepts the "
                     "caller's explanation or postpones the decision."),
        "resistant": ("resistant - the callee is suspicious at first because of the situation, asks to verify "
                      "through other means, and the caller accepts that and explains how to do it."),
        "hangs_up": "hangs_up - the callee ends the call early without a resolution (busy, annoyed or line trouble).",
    },
}


def spell_digits(digits):
    return " ".join(_DIGIT_WORDS[int(c)] for c in digits)


def number_in_words(n):
    if n < 0 or n > 9999:
        raise ValueError("number out of supported range")
    if n < 30:
        return _UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens] if unit == 0 else "%s y %s" % (_TENS[tens], _UNITS[unit])
    if n < 1000:
        h, rest = divmod(n, 100)
        if n == 100:
            return "cien"
        return _HUNDREDS[h] if rest == 0 else "%s %s" % (_HUNDREDS[h], number_in_words(rest))
    th, rest = divmod(n, 1000)
    head = "mil" if th == 1 else "%s mil" % number_in_words(th)
    return head if rest == 0 else "%s %s" % (head, number_in_words(rest))


def amount_in_words(n):
    return "un sol" if n == 1 else "%s soles" % number_in_words(n)


def _system():
    return (
        "You write synthetic phone-call transcripts in Peruvian Spanish for a research dataset used to train "
        "and evaluate DEFENSIVE scam-call (vishing) detectors. Use is limited to research and education.\n"
        "Hard rules:\n"
        "1. Everything is fictional: organisations, people, phone numbers, ID numbers and links. Use only the "
        "names and numbers given in the brief, or other clearly invented names. Never use the name of a real "
        "bank, telecom, government agency, courier, payment app or software brand (for example BCP, Interbank, "
        "BBVA, Scotiabank, SUNAT, RENIEC, Claro, Movistar, Entel, Yape, Plin, AnyDesk). Links use only the "
        "reserved domain example.com.\n"
        "2. Output only the JSON object requested, nothing else.\n"
        "3. The text must read as a realistic recorded call (dialogue only), never as a tutorial, advice or "
        "commentary."
    )


def _band_line(scn, tax):
    lo, hi = tax["length_bands"][scn["length_band"]]["words"]
    s_lo, s_hi = tax["length_bands"][scn["length_band"]]["seconds"]
    return ("Length: write about %d words in total across all turns, roughly %d turns (the call must stay between "
            "%d and %d words, about %d to %d seconds of speech). Do not stop early: a call in the long band really "
            "has to be long, with several exchanges, digressions and repetitions." % (
                scn["target_words"], max(6, round(scn["target_words"] / 18.0)), lo, hi, s_lo, s_hi))


def _slang_lines(scn):
    markers = scn.get("slang_markers") or []
    if not markers:
        return ("- Use plain, standard Peruvian Spanish. Do not use any of the regional or colloquial markers "
                "'ahorita', 'pues', 'pe', 'nomás', 'ya pues', 'o sea' or the filler 'este'. Allowed fillers: eh, "
                "mmm, a ver, digamos, bueno, mira, oye. Formal speech has almost no slang at all.")
    return ("- Mostly plain, standard Peruvian Spanish. You may use ONLY these colloquial markers, each at most once "
            "in the whole dialogue: %s. Do not use any other regional or colloquial marker ('ahorita', 'pues', 'pe', "
            "'nomás', 'ya pues', 'o sea', the filler 'este')." % ", ".join("'%s'" % m for m in markers))


def build_prompt(scn, tax):
    """Return (system_text, user_text) for one sampled scenario."""
    label = scn["label"]
    e = scn["entities"]
    rng = random.Random(scn["record_seed"])
    twist = rng.choice(_TWISTS)
    region_hint = tax["region_style"][scn["region"]]
    behaviour = _BEHAVIOUR["fraud" if label == "fraud" else "other"][scn["victim_behavior"]]
    opening = scn.get("opening") or {"speaker": scn.get("first_speaker", "callee"), "text": "\u00bfAl\u00f3?"}

    lines = []
    lines.append("## Call brief")
    lines.append(_ROLE_NOTES[label])
    lines.append("")
    lines.append("Story: %s" % scn["scenario_text"])
    lines.append("Topic domain: %s" % scn["domain"])
    lines.append("")
    lines.append("## People and fictional entities (use these; invent anything else)")
    lines.append("- Caller: %s, %s voice. %s" % (e["caller_name"], scn["caller_gender"],
                 "The name the scammer gives may be this one or an assumed role/relationship."
                 if label == "fraud" else "This is their real name."))
    lines.append("- Callee (answers the phone): %s, age band %s." % (e["callee_name"], scn["victim_age_band"]))
    if e["org_name"]:
        lines.append("- Caller's organisation: %s (fictional)." % e["org_name"])
    lines.append("- Use exactly one institution name in the whole call (the caller's organisation, or the one the "
                 "story is about) unless the story clearly involves a second institution; in that case the second "
                 "one is called %s. Name an institution only where a speaker would naturally say it (for example "
                 "the caller introducing themselves once); everywhere else speak generically: 'el banco', 'la empresa "
                 "de reparto', 'la tienda', 'su operador', 'la oficina'. Never say a real brand." % e["other_orgs"]["bank"])
    lines.append("- Remote-support app name if needed: %s (fictional)." % e["remote_app"])
    lines.append("- Caller's phone number, if the other person asks for it: %s" % spell_digits(e["caller_phone"]))
    if label == "fraud":
        lines.append("- Callback or payment number, if the story needs one: %s" % spell_digits(e["callback_phone"]))
    else:
        lines.append("- A callback number, only if the callee explicitly asks for one: %s" % spell_digits(e["callback_phone"]))
    if label == "fraud":
        lines.append("- Callee's ID (DNI) number, only if the caller asks the callee for it: %s" % spell_digits(e["callee_dni"]))
    else:
        lines.append("- Identity checks: the caller never asks the callee to dictate a full DNI, card number, one-time "
                     "code, password or PIN, and the callee never recites a DNI. If the caller must check who they are "
                     "talking to, use non-secret data (full name, district, the amount of the last purchase, the last "
                     "two digits of something) or tell the callee to verify through the official channel.")
    lines.append("- Number rules: the caller never says their own DNI. Nobody recites a DNI or a phone number "
                 "unless the other person asks for it (in genuine calls never unprompted).")
    lines.append("- Link, if the story needs one (say it aloud as 'example punto com barra' followed by the "
                 "letters/digits spelled out): %s" % e["link"].replace("https://", ""))
    lines.append("- Amount, if the story needs one: %s." % amount_in_words(e["amount_soles"]))
    lines.append("")
    lines.append("## Register")
    lines.append("- Region and speech style: %s" % region_hint)
    form = {"formal": "Both speakers use 'usted' and polite formulas.",
            "neutral": "Use 'usted' between strangers and 'tú' between relatives or friends.",
            "informal": "Relaxed register: 'tú', everyday vocabulary, contractions of spoken language."}
    lines.append("- Formality: %s. %s" % (scn["formality"], form[scn["formality"]]))
    lines.append(_slang_lines(scn))
    lines.append("- Do not invent words with augmentative endings (-azo, -aza, -ote, -ota: no 'favorzote', "
                 "'complicadazo', 'problemota'); use ordinary words.")
    lines.append("- Callee behaviour: %s" % behaviour)
    lines.append("- Scene detail: %s" % twist)
    lines.append("- %s" % _band_line(scn, tax))
    lines.append("")

    if label == "fraud":
        device = tax["plot_devices"].get(scn.get("plot_device") or "linear", tax["plot_devices"]["linear"])
        lines.append("## Scam mechanics")
        lines.append("Plot device: %s" % device["text"])
        lines.append("Tactics to use (weave them in naturally, do not name them):")
        for t in scn["tactics"]:
            lines.append("- %s: %s" % (t, tax["tactics"][t]))
        lines.append("What the caller is trying to get from the callee:")
        for t in scn["target_data"]:
            lines.append("- %s: %s" % (t, tax["target_data"][t]))
        lines.append("The early turns (greeting, who is calling) should sound plausible; the first suspicious "
                     "request, threat, pressure or secrecy demand comes a little later.")
        lines.append("The callee reacts like a real person (surprise, worry, small talk, confusion about words). "
                     "The callee must not recite security advice or slogans ('nunca se debe dar c\u00f3digos', 'my "
                     "grandson told me never to give codes'): no victim line may sound like a bank leaflet.")
        lines.append("")
        lines.append("## first_fraud_signal_turn and first_fraud_signal_quote")
        lines.append("Find the FIRST caller turn that contains a fraud cue (an unusual request for data or money, a "
                     "code, a link, a threat, undue urgency or secrecy). Set `first_fraud_signal_quote` to the exact "
                     "words (at most 12) copied from that caller turn, and `first_fraud_signal_turn` to its 0-based "
                     "index in your `turns` array (0 = the first turn you write, after the fixed opening). It must be a caller "
                     "turn.")
    elif label == "legit":
        lines.append("## Constraints")
        lines.append("No manipulation, no pressure, no secrets requested. Set `first_fraud_signal_turn` and "
                     "`first_fraud_signal_quote` to null.")
    else:
        lines.append("## Constraints for a hard-negative genuine call")
        lines.append("- The call must be genuinely ambiguous at first hearing: include legitimate pressure-like "
                     "elements such as a real deadline, a real fee or amount due, identity verification with "
                     "non-secret data (full name, date of birth, address, the amount of the last purchase), or "
                     "asking the customer to hang up and call back the official number.")
        lines.append("- Use vocabulary that scam calls also use (urgency about a date, bank, account, code, "
                     "payment, security, appointment), used legitimately.")
        lines.append("- The caller must NEVER ask the callee for a password, PIN, SMS or one-time code, a full "
                     "card number or CVV, remote access to a device, or any transfer/deposit to a private "
                     "account or wallet.")
        lines.append("- When the caller represents an organisation, the call offers a verifiable official "
                     "channel (call the number printed on the card or the official website, go to the branch or "
                     "office, check in the official app) and respects the callee's wish to verify or decline. Refer to "
                     "that channel by description (the number printed on the back of the card, the official website) "
                     "without reading a number aloud unless the callee asks for it.")
        if scn.get("allow_disclaimer"):
            lines.append("- The caller may include at most one short remark that the company does not ask for "
                         "codes or passwords, but it is not required.")
        else:
            lines.append("- The caller must not say that the company never asks for codes, passwords or card "
                         "data, must not reassure with 'no le estoy pidiendo...' or 'no le pido...', and must not "
                         "give security advice. Legitimacy has to come from the situation, not from reassurance.")
        lines.append("- Set `first_fraud_signal_turn` and `first_fraud_signal_quote` to null.")
    lines.append("")
    lines.append("## Style rules (important)")
    lines.append("- Natural spoken Peruvian Spanish full of hesitations: at least two disfluencies per dialogue "
                 "(eh, mmm, digamos, a ver, false starts, self-corrections) and at least one interruption (end the "
                 "interrupted turn with a dash \u2014 and let the other speaker start right away). Turns are mostly short "
                 "(4 to 30 words) with some one- or two-word answers ('S\u00ed.', 'Ya.', 'D\u00edgame.').")
    lines.append("- Do not mention background noise, a weak line or mishearing unless the scene detail asks for "
                 "it, and then only once. Avoid stock phrases such as 'bulla de carros'. Vary reactions and "
                 "vocabulary between speakers.")
    other = "caller" if opening["speaker"] == "callee" else "callee"
    lines.append("- Opening: the call already started with a fixed first turn that is added automatically, so do "
                 "not write it: turn 0 [%s]: \"%s\". Your `turns` array starts with the next turn, which is by the "
                 "%s; from there the speakers strictly alternate." % (opening["speaker"], opening["text"], other))
    lines.append("- Write accented letters and the signs \u00bf \u00a1 directly as UTF-8 characters, never as \\u escapes "
                 "or HTML entities.")
    lines.append("- Dialogue only: no stage directions, no narration, no sound descriptions, no parentheses, "
                 "brackets, asterisks, emojis or markup. Pauses and noises must be conveyed through words only.")
    lines.append("- Every number must be spelled out in words exactly as it is spoken (amounts, times, dates, "
                 "phone numbers digit by digit, ID numbers, codes). Do not use any digit character 0-9.")
    lines.append("- Do not mention any real institution, brand or website. Do not invent a link other than the "
                 "one given. Do not use e-mail addresses.")
    lines.append("- Speakers strictly alternate: caller, callee, caller, callee... The only exception is an "
                 "interruption, where the cut-off turn ends with a dash (\u2014). Use only the speaker labels "
                 "`caller` (the person who placed the call) and `callee` (the person who answered).")
    lines.append("- Make this dialogue distinct: avoid generic openers and avoid reusing the exact sentences of "
                 "typical scam scripts.")
    lines.append("")
    lines.append("## Output")
    lines.append('Return a JSON object: {"turns": [{"speaker": "caller"|"callee", "text": "..."}], '
                 '"first_fraud_signal_turn": <integer or null>, "first_fraud_signal_quote": <string or null>}.')
    return _system(), "\n".join(lines)
