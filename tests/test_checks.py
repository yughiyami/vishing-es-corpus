import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from corpus import checks, sampling  # noqa: E402
from fixtures import make_record  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))


class RealEntityTests(unittest.TestCase):
    def test_flags_known_names_case_and_accent_insensitive(self):
        for text in ("Le llamo del BCP", "del banco interbank", "de Telefónica", "de TELEFONICA",
                     "su cuenta de Yape", "la SUNAT le informa", "con Scotiabank", "por Plin"):
            self.assertTrue(checks.find_real_entities(text), text)

    def test_does_not_flag_fictional_names(self):
        for text in ("Banco Mirador del Sur", "Kuskapay", "Hablanet Perú Móvil",
                     "Servicio Nacional de Recaudación Regional"):
            self.assertEqual(checks.find_real_entities(text), [], text)

    def test_acronyms_are_case_sensitive(self):
        self.assertEqual(checks.find_real_entities("ups, se me cayó"), [])
        self.assertTrue(checks.find_real_entities("paquete de UPS"))

    def test_ambiguous_common_words(self):
        self.assertEqual(checks.find_real_entities("Claro, dígame"), [])
        self.assertEqual(checks.find_real_entities("pues claro que sí"), [])
        self.assertEqual(checks.find_real_entities("Sí. Claro que sí"), [])
        self.assertTrue(checks.find_real_entities("su línea de Claro"))
        self.assertEqual(checks.find_real_entities("voy en el metro"), [])

    def test_adjective_telefonica_is_not_the_company(self):
        self.assertEqual(checks.find_real_entities("la línea telefónica está caída"), [])
        self.assertEqual(checks.find_real_entities("por vía telefónica"), [])
        self.assertTrue(checks.find_real_entities("Telefónica le informa"))
        self.assertTrue(checks.find_real_entities("de TELEFÓNICA"))

    def test_word_boundaries(self):
        self.assertEqual(checks.find_real_entities("el bcpx no existe"), [])

    def test_remote_app_brands_are_flagged(self):
        self.assertTrue(checks.find_real_entities("instale AnyDesk ahora"))


class TextRuleTests(unittest.TestCase):
    def test_stage_directions(self):
        self.assertTrue(checks.has_stage_directions("Hola (suspira) buenas"))
        self.assertTrue(checks.has_stage_directions("Hola [pausa]"))
        self.assertTrue(checks.has_stage_directions("*tose* sí"))
        self.assertFalse(checks.has_stage_directions("Hola, buenas tardes, ¿cómo está?"))

    def test_control_characters(self):
        self.assertTrue(checks.has_control_chars("\x10Al3? buenas"))
        self.assertTrue(checks.has_control_chars("hola\x00"))
        self.assertFalse(checks.has_control_chars("¿Aló? Sí, señora.\n"))

    def test_digits(self):
        self.assertTrue(checks.has_digits("son 500 soles"))
        self.assertFalse(checks.has_digits("son quinientos soles"))

    def test_foreign_links(self):
        self.assertEqual(checks.find_foreign_links("entre a example.com/abc123"), [])
        self.assertEqual(checks.find_foreign_links("entre a example punto com barra pago"), [])
        self.assertEqual(checks.find_foreign_links("entre a ejemplo punto com barra pago"), [])
        self.assertTrue(checks.find_foreign_links("entre a bancofalso.com/pago"))
        self.assertTrue(checks.find_foreign_links("entre a mibanco punto com"))
        self.assertTrue(checks.find_foreign_links("visite www.algo.pe"))
        self.assertEqual(checks.find_foreign_links("nos vemos en la plaza. Sí."), [])

    def test_secret_request_heuristic(self):
        self.assertTrue(checks.find_secret_requests("Dígame el código que le llegó por mensaje"))
        self.assertTrue(checks.find_secret_requests("Necesito su clave de internet"))
        self.assertTrue(checks.find_secret_requests("léame el número de su tarjeta"))
        self.assertEqual(checks.find_secret_requests("Nunca le vamos a pedir su clave ni el código"), [])
        self.assertEqual(checks.find_secret_requests("El código de seguimiento termina en cuatro"), [])
        self.assertEqual(checks.find_secret_requests("Necesito que me diga el código de seguimiento"), [])

    def test_official_channel_detection(self):
        self.assertTrue(checks.has_official_channel("llame al número que está detrás de su tarjeta"))
        self.assertTrue(checks.has_official_channel("puede verificarlo en la página oficial"))
        self.assertFalse(checks.has_official_channel("Hola, ¿cómo estás?"))


class WordBudgetTests(unittest.TestCase):
    def test_word_count_and_duration(self):
        turns = [{"speaker": "caller", "text": "uno dos tres"}, {"speaker": "callee", "text": "cuatro cinco"}]
        self.assertEqual(checks.count_words(turns), 5)
        self.assertAlmostEqual(checks.estimate_seconds(150, 150), 60.0)

    def test_budget_status(self):
        self.assertEqual(checks.word_budget_status(100, "short", TAX), "ok")
        self.assertEqual(checks.word_budget_status(60, "short", TAX), "ok")      # inside tolerance
        self.assertEqual(checks.word_budget_status(30, "short", TAX), "under")
        self.assertEqual(checks.word_budget_status(400, "short", TAX), "over")
        self.assertEqual(checks.word_budget_status(250, "medium", TAX), "ok")

    def test_hard_budget_bounds(self):
        self.assertTrue(checks.word_budget_hard_ok(60, "short", TAX))
        self.assertFalse(checks.word_budget_hard_ok(10, "short", TAX))
        self.assertFalse(checks.word_budget_hard_ok(900, "short", TAX))


class RecordSemanticsTests(unittest.TestCase):
    def codes(self, rec, tax=TAX):
        return {i.split(":")[0] for i in checks.check_record_semantics(rec, tax)}

    def test_clean_records_pass(self):
        self.assertEqual(checks.check_record_semantics(make_record("fraud"), None), [])
        self.assertEqual(checks.check_record_semantics(make_record("legit"), None), [])

    def test_signal_turn_must_exist_and_be_caller(self):
        self.assertIn("signal_turn_range", self.codes(make_record("fraud", first_fraud_signal_turn_model=99)))
        self.assertIn("signal_turn_speaker", self.codes(make_record("fraud", first_fraud_signal_turn_model=0)))

    def test_real_entity_flagged(self):
        rec = make_record("fraud")
        rec["turns"][1]["text"] = "Le habla Carlos del BCP."
        self.assertIn("real_entity", self.codes(rec))

    def test_control_chars_flagged_in_record(self):
        rec = make_record("fraud")
        rec["turns"][2]["text"] = "\x10Qué dice"
        rec["word_count"] = sum(len(t["text"].split()) for t in rec["turns"])
        self.assertIn("control_chars", self.codes(rec))

    def test_stage_direction_and_digits(self):
        rec = make_record("fraud")
        rec["turns"][2]["text"] = "(suspira) tengo 500 soles"
        c = self.codes(rec)
        self.assertIn("stage_directions", c)
        self.assertIn("digits_in_text", c)

    def test_single_speaker(self):
        rec = make_record("fraud", turns=[("caller", "uno dos"), ("caller", "tres cuatro"),
                                           ("caller", "cinco seis"), ("caller", "siete ocho")],
                          first_fraud_signal_turn_model=1)
        self.assertIn("single_speaker", self.codes(rec))

    def test_fraud_type_must_equal_domain(self):
        self.assertIn("fraud_type_domain", self.codes(make_record("fraud", domain="job_offer")))

    def test_word_count_must_match_turns(self):
        self.assertIn("word_count", self.codes(make_record("fraud", word_count=999)))

    def test_legit_secret_request_flagged(self):
        rec = make_record("legit_hard")
        rec["turns"][3]["text"] = "Dígame el código que le llegó por mensaje."
        self.assertIn("secret_request_in_legit", self.codes(rec))

    def test_fraud_does_not_trigger_secret_rule(self):
        self.assertNotIn("secret_request_in_legit", self.codes(make_record("fraud")))


class NearDuplicateTests(unittest.TestCase):
    def test_tokens_are_normalised(self):
        self.assertEqual(checks.normalise_tokens("¡Hola, Señora!  Qué tal?"), ["hola", "senora", "que", "tal"])

    def test_jaccard(self):
        self.assertEqual(checks.jaccard({"a", "b"}, {"a", "b"}), 1.0)
        self.assertEqual(checks.jaccard({"a"}, {"b"}), 0.0)
        self.assertAlmostEqual(checks.jaccard({"a", "b"}, {"b", "c"}), 1 / 3)
        self.assertEqual(checks.jaccard(set(), set()), 0.0)

    def test_pairs_found_above_threshold_only(self):
        base = "buenas tardes le habla carlos del area de seguridad necesito que me lea el codigo".split()
        near = base + ["por", "favor"]
        other = "hola tia soy lucia te aviso que el sabado paso a visitarte con pan y queso".split()
        pairs = checks.near_duplicate_pairs([base, near, other], threshold=0.5, shingle=2)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1)])
        self.assertGreater(pairs[0][2], 0.5)

    def test_identical_texts_have_similarity_one(self):
        toks = "uno dos tres cuatro cinco seis".split()
        pairs = checks.near_duplicate_pairs([toks, list(toks)], threshold=0.9)
        self.assertEqual(pairs[0][2], 1.0)

    def test_short_docs_do_not_crash(self):
        self.assertEqual(checks.near_duplicate_pairs([["a"], ["a"]], threshold=0.5, shingle=2), [])


def T(*pairs):
    return [{"speaker": sp, "text": tx} for sp, tx in pairs]


class AlternationTests(unittest.TestCase):
    def test_clean_alternation(self):
        self.assertEqual(checks.alternation_violations(T(("callee", "a"), ("caller", "b"), ("callee", "c"))), [])

    def test_same_speaker_twice_is_a_violation(self):
        v = checks.alternation_violations(T(("callee", "a"), ("caller", "b"), ("caller", "c"), ("callee", "d")))
        self.assertEqual(v, [2])

    def test_marked_interruption_allows_continuation(self):
        for dash in ("\u2014", "-", "\u2013"):
            turns = T(("caller", "le llamo para\u2026 " + dash), ("caller", "decirle algo"), ("callee", "ya"))
            self.assertEqual(checks.alternation_violations(turns), [], dash)


class DisclaimerTests(unittest.TestCase):
    def test_detects_disclaimers(self):
        for text in ("Nunca le vamos a pedir su clave por teléfono.",
                     "El banco jamás solicita códigos ni contraseñas.",
                     "No le vamos a pedir ningún código, ¿ya?",
                     "No comparta su clave con nadie.",
                     "Recuerde que nunca pedimos datos de su tarjeta."):
            self.assertTrue(checks.has_disclaimer(text), text)

    def test_ignores_normal_lines(self):
        for text in ("Le recuerdo que su cuota vence el viernes.",
                     "Puede pagar en la agencia o en la aplicación.",
                     "No se preocupe, señora."):
            self.assertFalse(checks.has_disclaimer(text), text)


class VictimAdviceTests(unittest.TestCase):
    def test_flags_recited_security_advice_by_callee_only(self):
        turns = T(("caller", "Dígame el código"), ("callee", "Mi nieto me dice que nunca debo dar códigos a nadie."),
                  ("caller", "El banco nunca pide eso, señora, pero igual"))
        self.assertEqual(checks.victim_advice_hits(turns), [1])

    def test_plain_refusal_is_not_advice(self):
        self.assertEqual(checks.victim_advice_hits(T(("callee", "No, no le voy a dar nada, déjeme en paz."))), [])


class RefusalEndingTests(unittest.TestCase):
    def test_refusal_endings(self):
        for text in ("No le voy a dar nada, voy a colgar.", "Mejor voy a ir a la agencia a preguntar.",
                     "No me da confianza, adiós.", "Desconfío, voy a llamar al banco."):
            self.assertTrue(checks.ends_in_refusal(T(("caller", "x"), ("callee", text))), text)

    def test_compliant_ending_is_not_refusal(self):
        self.assertFalse(checks.ends_in_refusal(T(("caller", "x"), ("callee", "Ya, anote: uno dos tres cuatro cinco seis."))))

    def test_only_last_callee_turn_counts(self):
        turns = T(("callee", "No le voy a dar nada"), ("caller", "dígame"), ("callee", "ya, está bien, anote"), ("caller", "gracias"))
        self.assertFalse(checks.ends_in_refusal(turns))


class RuleSignalTests(unittest.TestCase):
    def test_first_matching_caller_turn(self):
        turns = T(("callee", "¿Aló?"),
                  ("caller", "Buenas tardes, le llamo del banco para saludarle."),
                  ("callee", "Ah, buenas."),
                  ("caller", "Necesito que me dicte el código que le llegó por mensaje."),
                  ("callee", "ya"),
                  ("caller", "Deposite doscientos soles hoy."))
        self.assertEqual(checks.rule_signal_turn(turns), 3)

    def test_callee_turns_never_count(self):
        turns = T(("callee", "Le doy mi clave y mi código"), ("caller", "Gracias por su tiempo"))
        self.assertIsNone(checks.rule_signal_turn(turns))

    def test_each_cue_category(self):
        cases = {
            "secret_request": "Por favor dígame su clave de internet.",
            "payment_demand": "Tiene que depositar trescientos soles en la cuenta.",
            "threat": "Si no, le vamos a bloquear la línea hoy.",
            "secrecy": "No se lo cuente a nadie y no cuelgue.",
            "remote_access": "Instale la aplicación y dígame el número que aparece en la pantalla.",
            "link": "Entre al enlace example punto com barra pago.",
        }
        for cat, text in cases.items():
            self.assertIn(cat, checks.signal_cues(text), (cat, checks.signal_cues(text)))

    def test_innocent_greeting_has_no_cue(self):
        self.assertEqual(checks.signal_cues("Buenos días, le habla Carlos del área de atención al cliente."), set())
        self.assertIsNone(checks.rule_signal_turn(T(("caller", "Hola, ¿cómo está?"), ("callee", "bien"))))


class FillerTests(unittest.TestCase):
    def test_counts_distinct_fillers(self):
        c = checks.filler_counts("Eh, este... o sea, mmm, bueno pues, a ver, este, nomás. Este mes no.")
        for f in ("eh", "este", "o sea", "mmm", "bueno", "pues", "a ver", "nomas"):
            self.assertGreaterEqual(c[f], 1, f)
        self.assertEqual(c["este"], 2)

    def test_no_false_hits_inside_words(self):
        c = checks.filler_counts("Estero, ehhh, pesos, mirada")
        self.assertEqual(sum(c.values()), 0)


if __name__ == "__main__":
    unittest.main()
