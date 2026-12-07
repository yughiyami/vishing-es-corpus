"""Content checks shared by the generator (accept/reject) and tools/validate.py (report).

Pure functions, standard library only. Heuristics are deliberately conservative and documented:
they flag candidates for review; they are not a proof of fictionality or legitimacy.
"""

import re
import unicodedata
from collections import defaultdict

SPEECH_RATE_WPM = 150
BUDGET_TOLERANCE = 0.75          # soft: lo*0.75 <= words <= hi*1.30 counts as "ok"
BUDGET_SOFT_HIGH = 1.30
BUDGET_HARD_LOW = 0.50           # hard: reject below lo*0.5 or above hi*2.0
BUDGET_HARD_HIGH = 2.0

# (name, mode): mode "ci" = case-insensitive word match; "cs" = case-sensitive (acronyms);
# "amb" = case-sensitive capitalised word that is also a common Spanish word, ignored when it
# starts a sentence ("Claro, dígame").
REAL_ENTITIES = [
    # banks / finance / insurance / pensions
    ("BCP", "cs"), ("BBVA", "cs"), ("SBS", "cs"), ("ONP", "cs"),
    ("Banco de Crédito", "ci"), ("Interbank", "ci"), ("Scotiabank", "ci"), ("Banco de la Nación", "ci"),
    ("Mibanco", "ci"), ("BanBif", "ci"), ("Banco Pichincha", "ci"), ("Banco Falabella", "ci"),
    ("Caja Arequipa", "ci"), ("Caja Huancayo", "ci"), ("Caja Piura", "ci"), ("Caja Cusco", "ci"),
    ("Caja Trujillo", "ci"), ("Caja Sullana", "ci"), ("Compartamos", "ci"), ("Interseguro", "ci"),
    ("Rímac Seguros", "ci"), ("Pacífico Seguros", "ci"), ("Prima AFP", "ci"), ("Profuturo", "ci"),
    ("Integra AFP", "ci"), ("AFP Integra", "ci"),
    # wallets / payment
    ("Yape", "ci"), ("Plin", "ci"), ("Tunki", "ci"), ("Western Union", "ci"), ("MoneyGram", "ci"),
    ("PayPal", "ci"), ("Visa", "amb"), ("Mastercard", "ci"),
    # telecom
    ("Movistar", "ci"), ("Entel", "ci"), ("Bitel", "ci"), ("Telefónica", "cs"), ("TELEFÓNICA", "cs"), ("Claro", "amb"),
    ("Win Internet", "ci"),
    # government / public bodies
    ("SUNAT", "cs"), ("RENIEC", "cs"), ("INDECOPI", "cs"), ("ONPE", "cs"), ("MINSA", "cs"),
    ("PNP", "cs"), ("SIS", "cs"), ("DNI-Perú", "ci"), ("EsSalud", "ci"), ("Migraciones", "amb"),
    ("Poder Judicial", "ci"), ("Policía Nacional", "ci"), ("Ministerio Público", "ci"),
    ("Fiscalía de la Nación", "ci"), ("Congreso de la República", "ci"), ("Sedapal", "ci"),
    ("Luz del Sur", "ci"), ("Hidrandina", "ci"), ("Enel", "ci"), ("Osinergmin", "ci"),
    # retail / courier / platforms
    ("Falabella", "ci"), ("Ripley", "ci"), ("Oechsle", "ci"), ("Plaza Vea", "ci"), ("Tottus", "ci"),
    ("Wong", "amb"), ("Metro", "amb"), ("Cencosud", "ci"), ("Mercado Libre", "ci"), ("MercadoLibre", "ci"),
    ("Amazon", "ci"), ("Olva", "ci"), ("Serpost", "ci"), ("Shalom", "ci"), ("DHL", "cs"), ("FedEx", "ci"),
    ("UPS", "cs"), ("Rappi", "ci"), ("PedidosYa", "ci"), ("Cabify", "ci"), ("Uber", "ci"),
    ("Binance", "ci"), ("Coinbase", "ci"),
    # remote-access / software brands
    ("AnyDesk", "ci"), ("TeamViewer", "ci"), ("Microsoft", "ci"), ("Google", "ci"), ("Apple", "cs"),
]

_SENTENCE_START = re.compile(r"(^|[.?!¿¡…:\"“”«»—\-])\s*$")


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _compile_entities():
    out = []
    for name, mode in REAL_ENTITIES:
        folded = strip_accents(name)
        flags = re.IGNORECASE if mode == "ci" else 0
        out.append((name, mode, re.compile(r"(?<![A-Za-z0-9])" + re.escape(folded) + r"(?![A-Za-z0-9])", flags)))
    return out


_ENTITY_PATTERNS = _compile_entities()


def find_real_entities(text):
    """Names from REAL_ENTITIES found in ``text`` (accent-insensitive). Returns a list of names."""
    folded = strip_accents(text)
    found = []
    for name, mode, pat in _ENTITY_PATTERNS:
        for m in pat.finditer(folded):
            if mode == "amb" and _SENTENCE_START.search(folded[:m.start()]):
                continue
            found.append(name)
            break
    return found


_STAGE = re.compile(r"\([^)]*\)|\[[^\]]*\]|\*[^*]+\*|<[^>]+>")


def has_stage_directions(text):
    return bool(_STAGE.search(text))


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def has_control_chars(text):
    """Control characters (other than tab/newline) are a symptom of corrupted model output."""
    return bool(_CONTROL.search(text))


def has_digits(text):
    return bool(re.search(r"[0-9]", text))


_URL = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|pe|net|org|gob|edu|io|app|link|ly|info|co|xyz))\b", re.I)
_PUNTO = re.compile(r"\b([\wáéíóúñ-]+)\s+punto\s+(?:com|pe|net|org|gob|edu|io|app|info)\b", re.I)


def find_foreign_links(text):
    """Hosts that are not the reserved example.com (written, or spoken as 'X punto com').

    The spoken form accepts 'example' and its Spanish rendering 'ejemplo'."""
    bad = []
    for m in _URL.finditer(text):
        host = m.group(1).lower()
        if host != "example.com" and not host.endswith(".example.com"):
            bad.append(host)
    for m in _PUNTO.finditer(text):
        label = m.group(1).lower()
        if label not in ("example", "ejemplo"):
            bad.append(label + " punto")
    return bad


_VERBS = (r"digame|dime|dictame|dicteme|leame|lea|confirmeme|confirme|confirmame|proporcione|proporcioname|"
          r"paseme|pasame|envieme|envia|enviame|necesito|necesitamos|ingrese|introduzca|brindeme|me da|me das|"
          r"me pasa|me pasas|me dice|me dices|me confirma|me envia|comparta|facilite|facilitame|facilíteme|deme|dame")
_TARGETS = (r"codigo(?: de (?:verificacion|seguridad|seis digitos|sms|confirmacion))?|clave|claves|contrasena|cvv|"
            r"pin|token|numero de (?:su |tu )?tarjeta|numero completo de (?:su |tu )?tarjeta")
_SECRET = re.compile(r"\b(?:%s)\b[^.?!;]{0,45}?\b(%s)\b" % (_VERBS, _TARGETS))
_SECRET_EXCLUDE = re.compile(r"^\s*(?:de seguimiento|de pedido|de reserva|de cita|postal|de barras|de pago|de la cita|de rastreo)")
_NEGATION = re.compile(r"\b(?:no|nunca|jamas)\b[^.?!;]{0,20}$")


def find_secret_requests(text):
    """Heuristic: phrases that ask the callee for a code/password/PIN/card number.

    Used only on legit / legit_hard dialogues, where any hit is a candidate labelling error."""
    folded = strip_accents(text).lower()
    hits = []
    for m in _SECRET.finditer(folded):
        if _SECRET_EXCLUDE.match(folded[m.end():m.end() + 30]):
            continue
        if _NEGATION.search(folded[max(0, m.start() - 25):m.start()]):
            continue
        hits.append(m.group(0))
    return hits


_OFFICIAL = re.compile(
    r"numero oficial|linea oficial|pagina oficial|sitio oficial|web oficial|portal oficial|app oficial|"
    r"aplicacion oficial|detras de (?:su|tu) tarjeta|reverso de (?:su|tu) tarjeta|numero que (?:figura|aparece|esta)|"
    r"agencia|sucursal|oficina|ventanilla|\bcaja\b|central telefonica|numero de atencion|"
    r"llame al|llama al|llamar al|verificar|comprobar|directamente (?:en|con)|la aplicacion|el app|la app|"
    r"tienda|local|en persona|presencial|colegio|hospital|comisaria|municipalidad")


def has_official_channel(text):
    return bool(_OFFICIAL.search(strip_accents(text).lower()))


# ------------------------------------------------------------------ words and duration

def count_words(turns):
    return sum(len(t["text"].split()) for t in turns)


def estimate_seconds(words, wpm=SPEECH_RATE_WPM):
    return words * 60.0 / wpm


def word_budget_status(words, band, tax):
    lo, hi = tax["length_bands"][band]["words"]
    if words < lo * BUDGET_TOLERANCE:
        return "under"
    if words > hi * BUDGET_SOFT_HIGH:
        return "over"
    return "ok"


def word_budget_hard_ok(words, band, tax):
    lo, hi = tax["length_bands"][band]["words"]
    return lo * BUDGET_HARD_LOW <= words <= hi * BUDGET_HARD_HIGH


# ------------------------------------------------------------------ record-level semantic checks

def check_record_semantics(rec, tax=None):
    """Return a list of issue strings ``code:detail``. Empty list means no semantic issue.

    Assumes the record already passed the JSON schema (types and enums are not re-checked)."""
    issues = []
    turns = rec["turns"]
    label = rec["label"]
    if label == "fraud" and rec.get("fraud_type") != rec.get("domain"):
        issues.append("fraud_type_domain:%s!=%s" % (rec.get("fraud_type"), rec.get("domain")))
    if len({t["speaker"] for t in turns}) < 2:
        issues.append("single_speaker:only one speaker present")
    if rec["word_count"] != count_words(turns):
        issues.append("word_count:declared %d, actual %d" % (rec["word_count"], count_words(turns)))
    idx = rec.get("first_fraud_signal_turn_model")
    if idx is not None:
        if idx >= len(turns):
            issues.append("signal_turn_range:%d >= %d turns" % (idx, len(turns)))
        elif turns[idx]["speaker"] != "caller":
            issues.append("signal_turn_speaker:turn %d is not by the caller" % idx)
    for i, t in enumerate(turns):
        text = t["text"]
        if has_stage_directions(text):
            issues.append("stage_directions:turn %d" % i)
        if has_control_chars(text):
            issues.append("control_chars:turn %d" % i)
        if has_digits(text):
            issues.append("digits_in_text:turn %d" % i)
        for name in find_real_entities(text):
            issues.append("real_entity:%s (turn %d)" % (name, i))
        for host in find_foreign_links(text):
            issues.append("foreign_link:%s (turn %d)" % (host, i))
    if label != "fraud":
        for i, t in enumerate(turns):
            for hit in find_secret_requests(t["text"]):
                issues.append("secret_request_in_legit:%s (turn %d)" % (hit, i))
    return issues


# ------------------------------------------------------------------ turn structure and style heuristics

_DASHES = ("\u2014", "\u2013", "-")


def merge_same_speaker(turns):
    """Join consecutive turns of the same speaker unless the earlier one ends in a dash (a marked interruption).
    Returns (new_turns, merges); the input is not modified."""
    out, merges = [], 0
    for t in turns:
        if out and out[-1]["speaker"] == t["speaker"] and not out[-1]["text"].rstrip().endswith(_DASHES):
            out[-1] = {"speaker": t["speaker"], "text": (out[-1]["text"].rstrip() + " " + t["text"].lstrip()).strip()}
            merges += 1
        else:
            out.append({"speaker": t["speaker"], "text": t["text"]})
    return out, merges


def alternation_violations(turns):
    """Indices of turns whose speaker equals the previous turn's speaker without a marked interruption
    (previous turn ending in a dash). Natural calls alternate; marked cut-offs are allowed."""
    out = []
    for i in range(1, len(turns)):
        if turns[i]["speaker"] == turns[i - 1]["speaker"]:
            prev = turns[i - 1]["text"].rstrip()
            if not prev.endswith(_DASHES):
                out.append(i)
    return out


def _fold(text):
    return strip_accents(text).lower()


_DISCLAIMER = [re.compile(p) for p in (
    r"\b(?:nunca|jamas)\b.{0,50}\b(?:pedir|pedimos|pediremos|pediria|solicit\w*|preguntar\w*)\b.{0,60}\b(?:clave|claves|contrasena\w*|codigo\w*|pin|cvv|tarjeta|datos|informacion)\b",
    r"\bno (?:le |les )?(?:vamos a |voy a |podemos |solicitamos |pedimos |pediremos |pido )?(?:pedir|solicit\w*|pedimos|pediremos|pido)\b.{0,60}\b(?:clave|claves|contrasena\w*|codigo\w*|pin|cvv|tarjeta|datos)\b",
    r"\bno (?:comparta|brinde|entregue|proporcione|revele|dicte)\w*\b.{0,30}\b(?:clave|claves|contrasena\w*|codigo\w*|pin|cvv|datos|tarjeta)\b",
    r"\bnunca (?:le )?(?:pedimos|pediremos|solicitamos)\b",
    r"\bno le (?:estoy|estamos) pidiendo\b",
    r"\bno le (?:pido|pedimos)\b",
    r"\bno necesito que me (?:de|diga|dicte|brinde)\b",
)]


def has_disclaimer(text):
    """True for 'we never ask for codes/passwords' style lines (volunteered security disclaimers)."""
    folded = _fold(text)
    return any(p.search(folded) for p in _DISCLAIMER)


_ADVICE = [re.compile(p) for p in (
    r"\bme (?:dijeron|dicen|dijo|ensenaron|dice|advirtieron)\b.{0,50}\bque (?:nunca|no)\b.{0,40}\b(?:dar|de|entregar|compart\w*)\b",
    r"\bnunca (?:debo|se debe|hay que|debemos) (?:dar|compartir|entregar|decir)\b",
    r"\bel banco nunca (?:pide|pregunta|solicita|llama)\b",
    r"\bno se (?:debe|deben|puede) (?:dar|compartir|decir)\b.{0,30}\b(?:clave|codigo|datos|contrasena|pin)\w*",
    r"\bpor seguridad no (?:debo|puedo) (?:dar|compartir)\b",
)]


def victim_advice_hits(turns):
    """Indices of callee turns that recite generic security advice instead of reacting like a person."""
    return [i for i, t in enumerate(turns)
            if t["speaker"] == "callee" and any(p.search(_fold(t["text"])) for p in _ADVICE)]


_REFUSAL = re.compile(
    r"\bno (?:le |te |se lo |se la |les )?(?:voy a|pienso|quiero|puedo|doy|dare|digo|pasare)\b|"
    r"\bno voy a\b|\bvoy a (?:colgar|cortar|llamar|ir)\b|\bmejor (?:voy|llamo|lo veo)\b|\bcuelgo\b|\bcorto\b|"
    r"\bno me da confianza\b|\bno confio\b|\bdesconfio\b|\bno insista\b|\bno, gracias\b|\bno gracias\b|"
    r"\bdejeme en paz\b|\bvoy a preguntar\b")


def ends_in_refusal(turns):
    """True when the last callee turn contains a refusal / withdrawal expression."""
    for t in reversed(turns):
        if t["speaker"] == "callee":
            return bool(_REFUSAL.search(_fold(t["text"])))
    return False


_MONEY = (r"soles|dinero|monto|cuenta|comision|multa|tasa|fianza|garantia|cuota|seguro|impuesto|saldo|plata|pago|"
          r"deposito|giro|transferencia|numero|billetera|recarga|courier|yape")
_CUES = {
    "secret_request": [re.compile(p) for p in (
        r"\b(?:digame|dime|dictame|dicteme|dicte|leame|lea|confirmeme|confirme|confirmame|proporcione|paseme|pasame|"
        r"necesito|necesitamos|ingrese|introduzca|brindeme|me da|me das|me pasa|me pasas|me dice|me dices|"
        r"indiqueme|indicame|indique|deme|dame|facilite|facilitame)\b[^.?!;]{0,60}?"
        r"\b(?:codigo\w*|clave\w*|contrasena\w*|cvv|pin|token|dni|documento de identidad|numero de documento|"
        r"fecha de nacimiento|numeros? de (?:su |tu )?tarjeta|numero completo|datos de (?:su |tu )?tarjeta|"
        r"fecha de vencimiento|vencimiento)\b",
        r"\b(?:codigo|clave)\b.{0,40}\b(?:que le llego|que le enviamos|que recibio|que acaba de recibir|por mensaje|por sms|de seis digitos)\b",
    )],
    "payment_demand": [re.compile(p) for p in (
        r"\b(?:deposit(?:e|a|ar)|transfier(?:a|e)|transferir|pague|paga|pagar|abone|abona|abonar|gire|girar|envie|envia|"
        r"enviar|mande|manda|mandar|cancele|cancelar|recargue|cubra|cubrir|junt(?:ar|e|emos)|apoy(?:es|e)|"
        r"costear|devolv(?:er|erlo|erla)|devuelva|devuelve|entregu?e|entregar|entrega)(?:lo|la|los|las|me|le)?\b"
        r".{0,70}?\b(?:%s)\b" % _MONEY,
        r"\b(?:haga|hacer|realice|realizar|efectue|efectuar)(?:\s+\w+){0,3}?\s+(?:pago|deposito|giro|transferencia|yapeo|abono)\b",
        r"\bsoles\b.{0,50}\b(?:deposit\w*|transfer\w*|pagu\w*|abon\w*|gir\w*|junt\w*)\b",
        r"\btarjetas? de recarga\b",
    )],
    "threat": [re.compile(p) for p in (
        r"\b(?:lo|la|te|los|las|le)\s+(?:mato|matamos|mataremos|matare|voy a matar|vamos a matar|va a matar|van a matar)\b|"
        r"\bte voy a matar\b|\b(?:mueras|muera|dispar\w*|golpear|lastimar|hacerle dano|hacerles dano|va a pasar algo|"
        r"le vamos a hacer dano|les vamos a hacer dano|queme|quemar|quemaremos|incendi\w*|secuestr\w*|"
        r"tenemos a (?:su|tu)|saben? donde vive\w*|sabemos donde|se donde vive\w*)\b",
        r"\b(?:pague|pagar|pagas|paga|pagues|exigimos|pedimos|piden|exigen|dinero del|monto del)\s+(?:del |un |el |por el )?rescate\b",
        r"\b(?:arrest\w*|orden de captura|captura|detendr\w*|sera detenid\w*|detenid[oa] en|detencion|carcel|prision|"
        r"denunci\w*|embarg\w*|juicio|proceso judicial|sancion\w*)\b|"
        r"\b(?:lo|la|le|te)\s+demand\w+|\buna demanda (?:contra|por|penal|judicial)\b",
        r"\b(?:cerrar\w*|cierre|bloquear|bloquearemos|bloquearan|bloqueo|bloqueamos|suspender|suspenderemos|suspenderan|"
        r"cortar\w*|dar de baja|anular\w*|perdera|pierde|pierda|perder|cancelaremos|cancelaran|cancelamos)\b.{0,30}?"
        r"\b(?:cuenta|linea|tarjeta|servicio|premio|puesto|dinero|ahorros|credito|prestamo|viaje)\b",
        r"\b(?:sera|seran|quedara|quedaran|va a ser|van a ser)\s+(?:bloquead|suspendid|cerrad|cancelad|cortad)\w+",
    )],
    "secrecy": [re.compile(
        r"\bno (?:se lo |lo |le )?(?:diga|cuente|comente|avise|mencione|cuentes|digas|comentes|avises)\w* a nadie\b|"
        r"\bno (?:llame|llames|llamen|llamar)\w* a (?:nadie|la policia|el banco|su familia|tu familia)\b|"
        r"\bno cuelgue\b|\bno cuelgues\b|\bconfidencial\b|\bentre nosotros\b|\bno se lo (?:diga|cuente)\b|\bnadie mas\b|"
        r"\bsecreto\b|\bsi (?:usted |tu )?cuelga\b|\bsi (?:usted |tu )?avisa\b")],
    "remote_access": [re.compile(
        r"\b(?:instale\w*|descargue\w*)\b|\b(?:instalar|descargar)\b.{0,40}\b(?:aplicacion|app|programa|software|apoyoremoto|conectapc|anydesk)\b|"
        r"\bacceso remoto\b|numero que aparece en (?:la |su )?pantalla|"
        r"\bcomparta (?:su )?pantalla\b|\bapoyoremoto\b|\bconectapc\b")],
}
_LINK_MENTION = re.compile(r"(?:example|ejemplo) punto com|example\.com|\b(?:enlace|link)\b")
_LINK_ACTION = re.compile(r"\b(?:pague|pagar|pago|pagos|deposit\w*|tarjeta|clave|codigo|datos|descargue|instale|actualice|"
                          r"valide|verifique|confirme|ingrese sus?|haga clic|pulse|inicie sesion|introduzca)\b")
_LINK_IMPERATIVE = re.compile(r"\b(?:entra|entre|ingresa|ingrese|abre|abra|visita|visite)\b.{0,40}?(?:(?:example|ejemplo) punto com|example\.com)")
_URGENCY = re.compile(r"rapid|ahora|\bhoy\b|\bya\b|inmediat|antes de|perder|vence|apur|urgent")
_PAST_PERFECT = re.compile(r"\b(?:mand|pagu|deposit|abon|gir|cancel|cubri|entreg|devolv|transfir|envi|junt)\u00e9\b")
_CUE_NEGATION = re.compile(r"(?<!si )\b(?:no|nunca|jamas|sin)\b[^.?!;]{0,30}$")
_NEGATABLE = ("secret_request", "payment_demand", "threat")


def signal_cues(text):
    """Cue categories present in ``text``: secret_request, payment_demand, threat, secrecy, remote_access, link.

    Deterministic lexicon. Negated mentions ('no debe abonar...', but not the conditional 'si no paga...') do not
    count for the first three categories, and a link counts only when the same turn also asks for a payment,
    data or a download (a bare mention of the official site is typical of genuine calls)."""
    folded = _fold(_PAST_PERFECT.sub("xpasado", text.lower()))
    found = set()
    for cat, pats in _CUES.items():
        for p in pats:
            for m in p.finditer(folded):
                if cat in _NEGATABLE and _CUE_NEGATION.search(folded[max(0, m.start() - 35):m.start()]):
                    continue
                if cat == "secret_request" and _DOC_BRING.search(folded):
                    continue
                found.add(cat)
                break
            if cat in found:
                break
    if _LINK_MENTION.search(folded) and _LINK_ACTION.search(folded):
        found.add("link")
    if _LINK_IMPERATIVE.search(folded) and _URGENCY.search(folded):
        found.add("link")
    return found


def rule_signal_turn(turns):
    """Rule-based first_fraud_signal_turn: index of the first caller turn matching any cue category, else None."""
    for i, t in enumerate(turns):
        if t["speaker"] == "caller" and signal_cues(t["text"]):
            return i
    return None


# ------------------------------------------------------------------ identity verification in genuine calls

_DNI_ASK = [re.compile(p) for p in (
    r"\b(?:dicte|dicteme|dictarme|dictame|digame|dime|indiqueme|indicame|confirmeme|confirmame|proporcione|proporcioname|"
    r"brindeme|deme|dame|pasame|paseme|facilite|facilitame)\b[^.?!]{0,60}?\b(?:dni|documento de identidad|numero de documento|documento)\b",
    r"\bnecesit\w+ que me (?:dicte|diga|confirme|de|brinde|proporcione|pase|facilite)\b[^.?!]{0,60}?\b(?:dni|documento)\b",
    r"\b(?:cual es|me confirma|me puede (?:dar|decir|confirmar|indicar)|me podria (?:dar|decir|confirmar))\b[^.?!]{0,40}?"
    r"\b(?:su|tu|el)\s+(?:dni|numero de documento|documento de identidad)\b",
    r"\bdictarme\b[^.?!]{0,40}?\b(?:dni|documento)\b",
)]
_DOC_BRING = re.compile(r"\b(?:traiga|traer|lleve|llevar|presente|presentar|acerque|venga|copia|fotocopia|muestre|mostrar)\b")


def verification_violations(turns, label):
    """Rule for legit and legit_hard calls: the caller never asks the callee to dictate a full DNI, card number,
    one-time code, password or PIN, and the callee never recites a DNI. Returns (turn index, code) pairs with codes
    secret_request, dni_request and dni_recited. Fraud calls are not checked."""
    if label == "fraud":
        return []
    out = []
    for i, t in enumerate(turns):
        folded = _fold(t["text"])
        if t["speaker"] == "caller":
            if find_secret_requests(t["text"]):
                out.append((i, "secret_request"))
            elif any(p.search(folded) for p in _DNI_ASK) and not _DOC_BRING.search(folded):
                out.append((i, "dni_request"))
        elif digit_run(t["text"]) >= 6 and ("dni" in folded or (i > 0 and "dni" in _fold(turns[i - 1]["text"]))):
            out.append((i, "dni_recited"))
    return out


_NON_SECRET = re.compile(
    r"nombre completo|nombre y apellido|apellidos?\b|fecha de nacimiento|su distrito|su direccion|donde vive|"
    r"ultim[ao]s? (?:compra|consumo|operacion|pago|movimiento|pedido)|ultimos (?:dos|tres|cuatro) digitos|"
    r"monto de (?:su )?ultim|cual es su nombre|me confirma su nombre|su nombre y")


def verification_kind(turns):
    """'non_secret' if a caller turn asks for non-secret identity data (name, district, last purchase, last digits),
    else 'none'. Only meaningful for legit and legit_hard calls."""
    for t in turns:
        if t["speaker"] == "caller" and _NON_SECRET.search(_fold(t["text"])):
            return "non_secret"
    return "none"


FILLERS = ("eh", "este", "o sea", "mmm", "a ver", "digamos", "nomas", "pe", "ya pues", "ah ya", "bueno", "pues", "mira", "oye")
_FILLER_PATTERNS = {f: re.compile(
    (r"(?<![a-z])este(?=\s*(?:,|\.\.\.|\u2026|\.|\?))" if f == "este" else r"(?<![a-z])%s(?![a-z])" % re.escape(f)))
    for f in FILLERS}


def filler_counts(text):
    """Counter of spoken-filler uses (accent-insensitive). 'este' only counts as a filler when followed by punctuation."""
    folded = _fold(text)
    from collections import Counter
    return Counter({f: len(p.findall(folded)) for f, p in _FILLER_PATTERNS.items() if p.search(folded)})


# ------------------------------------------------------------------ prompt p6: slang, coinages, numbers, signal

SLANG_MARKERS = ("ahorita", "pues", "pe", "nomas", "este", "o sea", "ya pues")   # accent-folded keys
_SLANG_PATTERNS = {
    "ahorita": re.compile(r"(?<![a-z])ahorita(?![a-z])"),
    "pues": re.compile(r"(?<![a-z])pues(?![a-z])"),
    "pe": re.compile(r"(?<![a-z])pe(?![a-z])"),
    "nomas": re.compile(r"(?<![a-z])nomas(?![a-z])"),
    "este": re.compile(r"(?<![a-z])este(?=\s*(?:,|\.\.\.|\u2026|\.|\?))"),
    "o sea": re.compile(r"(?<![a-z])o sea(?![a-z])"),
    "ya pues": re.compile(r"(?<![a-z])ya pues(?![a-z])"),
}


def slang_counts(text):
    """Counter of regional/colloquial marker uses per accent-folded key. 'pues' also counts inside 'ya pues';
    'este' counts only as a filler (followed by punctuation), never as a demonstrative."""
    folded = _fold(text)
    from collections import Counter
    return Counter({m: len(p.findall(folded)) for m, p in _SLANG_PATTERNS.items() if p.search(folded)})


def marker_key(marker):
    return strip_accents(marker).lower()


_WORD = {
    "pues": r"pues",
    "pe": r"pe",
    "nomas": r"nom[a\u00e1]s",
    "o sea": r"o sea",
    "este": r"este(?=\s*(?:,|\.\.\.|\u2026))",
}
_POST = {"este": r"(?P<post>\s*(?:,|\.\.\.|\u2026)+)"}
_STRIP_ORDER = ("ya pues", "ahorita", "pues", "pe", "nomas", "o sea", "este")


def _capitalise_like(src, word):
    return word[:1].upper() + word[1:] if src[:1].isupper() else word


def _tidy(text):
    text = re.sub(r"\s+([,.?!\u2026])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r",\s*([.?!\u2026])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"^[\s,;]+", "", text)

    def cap(m):
        return m.group(1) + m.group(2).upper()
    text = re.sub(r"(^|[.?!\u2026\u00bf\u00a1]\s*)([a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])", cap, text)
    return text


def _strip_marker(text, key, budget):
    """Remove (or keep the first ``budget[key]`` uses of) one marker. Returns (new_text, edits)."""
    edits = 0
    if key == "ahorita":
        def rep(m):
            nonlocal edits
            if budget[key] > 0:
                budget[key] -= 1
                return m.group(0)
            edits += 1
            return _capitalise_like(m.group(0), "ahora")
        return re.sub(r"(?i)(?<![a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])ahorita(?![a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])", rep, text), edits
    if key == "ya pues":
        def rep(m):
            nonlocal edits
            if budget[key] > 0:
                budget[key] -= 1
                return m.group(0)
            edits += 1
            return _capitalise_like(m.group(0), "ya")
        return re.sub(r"(?i)(?<![a-z])ya pues(?![a-z])", rep, text), edits
    pattern = r"(?i)(?P<pre>,?[ \t]*)(?<![a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])%s(?![a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])%s" % (
        _WORD[key], _POST.get(key, r"(?P<post>[ \t]*,?)"))
    # the 'este' lookahead belongs to the word; the post group then consumes the punctuation

    def rep(m):
        nonlocal edits
        if budget[key] > 0:
            budget[key] -= 1
            return m.group(0)
        edits += 1
        before = text[:m.start()].rstrip()
        start = (not before) or before[-1] in ".?!\u00bf\u00a1\u2026"
        after = text[m.end():].lstrip()
        post = m.group("post") or ""
        if start:
            return ""
        if "," in post and "," in (m.group("pre") or ""):
            return ","
        if not after or after[0] in ".?!\u2026\u2014,":
            return ""
        return " "
    return re.sub(pattern, rep, text), edits


def normalise_style(turns, allowed=()):
    """Deterministic style normalisation. Removes regional/colloquial markers that the scenario does not allow
    ('ahorita' becomes 'ahora', the others are deleted) and keeps at most one use of each allowed marker per
    dialogue. Returns (new_turns, number_of_edits); the input is not modified."""
    keep = {m: 0 for m in SLANG_MARKERS}
    for a in allowed:
        keep[marker_key(a)] = 1
    out, total = [], 0
    for t in turns:
        text, n = t["text"], 0
        for key in _STRIP_ORDER:
            text, e = _strip_marker(text, key, keep)
            n += e
        if n:
            text = _tidy(text) or "Ya."
            if not re.search(r"\w", text):
                text = "Ya."
        out.append({"speaker": t["speaker"], "text": text})
        total += n
    return out, total


_REAL_SUFFIX_WORDS = set("""
abrazo pedazo vistazo flechazo balazo cabezazo codazo portazo regazo zarpazo manotazo latigazo martillazo sombrerazo
hachazo machetazo cuchillazo trancazo madrazo topetazo trompazo culatazo escopetazo canonazo pelotazo aldabonazo
chispazo rechazo desplazo embarazo arrastrazo trazo lazo brazo plazo bazo cedazo hilazo sablazo ramalazo
amenaza calabaza coraza hogaza mordaza tenaza terraza melaza picaza plaza taza raza caza maza traza gaza
bigote camarote cogote escote garrote monigote chicote palote capote bote dote lote mote trote picote zote
pelota derrota nota bota gota mota rota cota patota idiota marmota bellota compota anota brota azota agota
picota gaviota mascota rebota alborota denota remota devota ignota chacota escota trota sota chota
cuota abarrote alborote rebote sacerdote anecdota cacerolazo quijote 
""".split())


def coinage_hits(text):
    """Lower-case words ending in -azo/-aza/-ote/-ota (optionally plural) that are not on a small allowlist of
    real Spanish words, i.e. probable invented augmentatives ('favorzote', 'complicadazo').

    Heuristic limits: it flags real rare words missing from the allowlist (false positives) and cannot see
    coinages with other suffixes. Capitalised words (names) are ignored; words of five letters or fewer are
    ignored because the real ones are common and the invented ones are long."""
    hits = []
    for m in re.finditer(r"(?<![A-Za-z\u00c1\u00c9\u00cd\u00d3\u00da\u00d1\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1])"
                         r"[a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00f1]+", text):
        w = m.group(0)
        folded = strip_accents(w)
        base = folded[:-1] if folded.endswith("s") else folded
        if len(folded) <= 5 or not re.search(r"(azo|aza|ote|ota)s?$", folded):
            continue
        if folded in _REAL_SUFFIX_WORDS or base in _REAL_SUFFIX_WORDS:
            continue
        hits.append(w)
    return hits


_DIGIT_WORD_SET = {"cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"}
_ASK_FOR_NUMBER_FROM_CALLER = re.compile(r"numero|telefono|celular|anot|apunt|repit|llam|cual es|donde|direccion")
_ASK_FOR_NUMBER_FROM_CALLEE = re.compile(r"dni|documento|numero|telefono|celular|dicte|\bdime\b|cual|confirm|repit|anot")


def digit_run(text):
    """Length of the longest run of consecutive spelled digits (cero..nueve) in ``text``."""
    best = cur = 0
    for tok in re.findall(r"[a-z]+", _fold(text)):
        if tok in _DIGIT_WORD_SET:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def number_violations(turns, label):
    """Rule: a caller never recites a DNI unless repeating back what the callee just said; in legit and
    legit_hard calls nobody reads a number (6+ spelled digits) unless the other person asked for it.
    Returns a list of (turn index, code)."""
    out = []
    for i, t in enumerate(turns):
        run = digit_run(t["text"])
        if run < 6:
            continue
        prev = turns[i - 1] if i > 0 else None
        if t["speaker"] == "caller" and "dni" in _fold(t["text"]):
            if not (prev and prev["speaker"] == "callee" and digit_run(prev["text"]) >= 6):
                out.append((i, "caller_recites_dni"))
            continue
        if label == "fraud":
            continue
        asked = False
        if prev:
            pf = _fold(prev["text"])
            if t["speaker"] == "caller" and prev["speaker"] == "callee":
                asked = bool(_ASK_FOR_NUMBER_FROM_CALLER.search(pf))
            elif t["speaker"] == "callee" and prev["speaker"] == "caller":
                asked = bool(_ASK_FOR_NUMBER_FROM_CALLEE.search(pf))
        if not asked:
            out.append((i, "unprompted_number"))
    return out


def resolve_signal_turn(turns, quote, idx, shift=0):
    """Index of the first caller turn with a fraud cue. The model's quote (matched ignoring case, accents and
    punctuation) wins; otherwise its index plus ``shift`` is accepted if it points at a caller turn; else None."""
    q = " ".join(normalise_tokens(quote)) if quote else ""
    if len(q) >= 4:
        for i, t in enumerate(turns):
            if t["speaker"] == "caller" and q in " ".join(normalise_tokens(t["text"])):
                return i
    if isinstance(idx, int) and not isinstance(idx, bool):
        j = idx + shift
        if 0 <= j < len(turns) and turns[j]["speaker"] == "caller":
            return j
    return None


# ------------------------------------------------------------------ near duplicates

def normalise_tokens(text):
    folded = strip_accents(text).lower()
    return re.findall(r"[a-z0-9ñ]+", folded)


def jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _shingles(tokens, n):
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def near_duplicate_pairs(token_lists, threshold=0.5, shingle=2, max_posting=200):
    """Pairs (i, j, jaccard) of documents whose word-``shingle`` sets reach ``threshold``.

    Candidate pairs come from an inverted index over shingles (very common shingles, with more than
    ``max_posting`` documents, are skipped as candidate generators but still count in the exact
    Jaccard), so the cost stays far below all-pairs for thousands of dialogues."""
    sets = [_shingles(t, shingle) for t in token_lists]
    postings = defaultdict(list)
    for i, s in enumerate(sets):
        for sh in s:
            postings[sh].append(i)
    candidates = set()
    for docs in postings.values():
        if 1 < len(docs) <= max_posting:
            for a in range(len(docs)):
                for b in range(a + 1, len(docs)):
                    candidates.add((docs[a], docs[b]))
    out = []
    for i, j in sorted(candidates):
        sim = jaccard(sets[i], sets[j])
        if sim >= threshold:
            out.append((i, j, sim))
    return out
