"""Tests for the prompt-p6 style controls (written before the implementation)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from corpus import checks  # noqa: E402


def T(*pairs):
    return [{"speaker": sp, "text": tx} for sp, tx in pairs]


class SlangCountTests(unittest.TestCase):
    def test_counts_the_seven_markers(self):
        c = checks.slang_counts("Ahorita voy, pues. Ya pues, o sea, nomás un rato, pe. Este... bueno. Nomás así.")
        self.assertEqual(c["ahorita"], 1)
        self.assertEqual(c["pues"], 2)           # 'pues' alone and inside 'ya pues'
        self.assertEqual(c["ya pues"], 1)
        self.assertEqual(c["o sea"], 1)
        self.assertEqual(c["nomas"], 2)
        self.assertEqual(c["pe"], 1)
        self.assertEqual(c["este"], 1)

    def test_no_false_hits(self):
        c = checks.slang_counts("Este mes pago el seguro. Una pequeña pelea, un peso, aunque ahora no puedo.")
        self.assertEqual(sum(c.values()), 0)

    def test_accent_insensitive(self):
        self.assertEqual(checks.slang_counts("nomás")["nomas"], 1)
        self.assertEqual(checks.slang_counts("NOMAS")["nomas"], 1)


class NormaliseStyleTests(unittest.TestCase):
    def run_one(self, text, allowed=()):
        out, edits = checks.normalise_style(T(("caller", text)), allowed)
        return out[0]["text"], edits

    def test_ahorita_becomes_ahora(self):
        self.assertEqual(self.run_one("Ahorita mismo lo veo, ahorita.")[0], "Ahora mismo lo veo, ahora.")

    def test_pues_removed_in_common_positions(self):
        self.assertEqual(self.run_one("No sé, pues.")[0], "No sé.")
        self.assertEqual(self.run_one("Pues, dígame.")[0], "Dígame.")
        self.assertEqual(self.run_one("Le digo pues que sí.")[0], "Le digo que sí.")

    def test_ya_pues_becomes_ya(self):
        self.assertEqual(self.run_one("Ya pues, anote.")[0], "Ya, anote.")

    def test_pe_nomas_o_sea_este_removed(self):
        self.assertEqual(self.run_one("Está bien, pe.")[0], "Está bien.")
        self.assertEqual(self.run_one("Un ratito nomás.")[0], "Un ratito.")
        self.assertEqual(self.run_one("Es, o sea, urgente.")[0], "Es, urgente.")
        self.assertEqual(self.run_one("Este... no sé qué decir.")[0], "No sé qué decir.")

    def test_non_filler_este_is_untouched(self):
        self.assertEqual(self.run_one("Este mes pago.")[0], "Este mes pago.")

    def test_allowed_markers_keep_one_occurrence(self):
        text, edits = self.run_one("Ahorita voy. Ahorita llego. Ahorita termino.", allowed=("ahorita",))
        self.assertEqual(text.lower().count("ahorita"), 1)
        self.assertTrue(text.startswith("Ahorita voy."))
        self.assertGreaterEqual(edits, 2)

    def test_edits_are_counted_and_input_not_mutated(self):
        turns = T(("caller", "Pues sí, pe."), ("callee", "Ya, nomás."))
        before = [dict(t) for t in turns]
        out, edits = checks.normalise_style(turns, ())
        self.assertEqual(turns, before)
        self.assertGreaterEqual(edits, 3)
        self.assertEqual(sum(checks.slang_counts(t["text"]).values() or [0]) if False else 0, 0)
        for t in out:
            self.assertEqual(sum(checks.slang_counts(t["text"]).values()), 0, t["text"])

    def test_empty_turn_after_cleaning_keeps_something(self):
        out, _ = checks.normalise_style(T(("callee", "Pues.")), ())
        self.assertTrue(out[0]["text"].strip())

    def test_clean_text_is_unchanged(self):
        out, edits = checks.normalise_style(T(("caller", "Buenas tardes, ¿hablo con el señor Ramírez?")), ())
        self.assertEqual((out[0]["text"], edits), ("Buenas tardes, ¿hablo con el señor Ramírez?", 0))


class CoinageTests(unittest.TestCase):
    def test_flags_invented_augmentatives(self):
        for word in ("favorzote", "complicadazo", "problemota", "carrazo", "casota"):
            self.assertEqual(checks.coinage_hits("Es un %s total" % word), [word], word)

    def test_real_words_are_allowed(self):
        for text in ("Un abrazo y un pedazo de pastel", "Tiene un plazo de tres días", "La nota de la pelota",
                     "En la plaza compré una taza", "Una gota de agua", "El lote y el bote", "Mi derrota fue un golpe"):
            self.assertEqual(checks.coinage_hits(text), [], text)

    def test_common_real_words_seen_in_the_pilot_are_allowed(self):
        for text in ("Las cuotas mensuales", "Una bodega de abarrotes", "Qué anécdota", "El sacerdote llegó"):
            self.assertEqual(checks.coinage_hits(text), [], text)

    def test_plural_and_capitalised_names(self):
        self.assertEqual(checks.coinage_hits("Los abrazos y las notas"), [])
        self.assertEqual(checks.coinage_hits("Habla Cota desde la Plaza"), [])      # capitalised = name
        self.assertEqual(checks.coinage_hits("Dos favorzotes"), ["favorzotes"])


class NumberRuleTests(unittest.TestCase):
    NUM = "nueve cero cero cero cuatro ocho uno cinco dos"

    def test_digit_run_length(self):
        self.assertEqual(checks.digit_run("anote nueve cero cero cero cuatro"), 5)
        self.assertEqual(checks.digit_run("nada de números"), 0)
        self.assertEqual(checks.digit_run("uno dos y luego tres cuatro cinco"), 3)

    def test_caller_reciting_own_dni_is_flagged(self):
        turns = T(("callee", "Sí, dígame."), ("caller", "Soy el asesor, DNI cero cero cero cero cuatro ocho uno cero."))
        self.assertEqual(checks.number_violations(turns, "fraud"), [(1, "caller_recites_dni")])

    def test_caller_repeating_back_the_callee_dni_is_fine(self):
        turns = T(("callee", "Mi DNI es cero cero cero cero cuatro ocho uno cero."),
                  ("caller", "Perfecto, su DNI cero cero cero cero cuatro ocho uno cero, gracias."))
        self.assertEqual(checks.number_violations(turns, "fraud"), [])

    def test_legit_phone_number_needs_a_request(self):
        turns = T(("callee", "¿Aló?"), ("caller", "Llámeme al " + self.NUM))
        self.assertEqual(checks.number_violations(turns, "legit"), [(1, "unprompted_number")])
        turns = T(("callee", "¿Me da un número para llamar?"), ("caller", "Claro, anote: " + self.NUM))
        self.assertEqual(checks.number_violations(turns, "legit_hard"), [])

    def test_legit_callee_reciting_dni_needs_a_request(self):
        turns = T(("caller", "Hola, buenas."), ("callee", "Mi DNI es " + self.NUM))
        self.assertEqual(checks.number_violations(turns, "legit_hard"), [(1, "unprompted_number")])
        turns = T(("caller", "¿Me confirma su DNI?"), ("callee", "Sí, es " + self.NUM))
        self.assertEqual(checks.number_violations(turns, "legit_hard"), [])

    def test_fraud_phone_numbers_are_not_restricted(self):
        turns = T(("callee", "¿Aló?"), ("caller", "Deposite al " + self.NUM))
        self.assertEqual(checks.number_violations(turns, "fraud"), [])


class ReassuranceTests(unittest.TestCase):
    def test_extended_disclaimer_wording(self):
        for text in ("Pero no le estoy pidiendo ningún depósito ni datos raros.",
                     "No le estamos pidiendo su clave.", "No le pido nada de eso.",
                     "No le pedimos ningún dato.", "No necesito que me dé su código."):
            self.assertTrue(checks.has_disclaimer(text), text)

    def test_normal_business_wording_is_not_a_disclaimer(self):
        for text in ("Le pido que venga con su documento.", "Necesito que me confirme su nombre completo.",
                     "Le pedimos disculpas por la demora."):
            self.assertFalse(checks.has_disclaimer(text), text)


class MergeSameSpeakerTests(unittest.TestCase):
    def test_consecutive_turns_of_one_speaker_are_joined(self):
        turns = T(("callee", "¿Aló?"), ("caller", "Buenas tardes."), ("caller", "Le llamo del banco."), ("callee", "Dígame."))
        out, merges = checks.merge_same_speaker(turns)
        self.assertEqual(merges, 1)
        self.assertEqual([t["speaker"] for t in out], ["callee", "caller", "callee"])
        self.assertEqual(out[1]["text"], "Buenas tardes. Le llamo del banco.")

    def test_marked_interruptions_are_kept_apart(self):
        turns = T(("caller", "Le llamo para \u2014"), ("caller", "decirle algo."), ("callee", "Ya."))
        out, merges = checks.merge_same_speaker(turns)
        self.assertEqual((merges, len(out)), (0, 3))

    def test_alternating_input_and_input_immutability(self):
        turns = T(("callee", "a"), ("caller", "b"), ("caller", "c"), ("caller", "d"))
        before = [dict(t) for t in turns]
        out, merges = checks.merge_same_speaker(turns)
        self.assertEqual(turns, before)
        self.assertEqual((merges, len(out)), (2, 2))
        self.assertEqual(out[1]["text"], "b c d")


class ResolveSignalTests(unittest.TestCase):
    TURNS = T(("callee", "¿Aló?"), ("caller", "Buenas, le llamo del área de seguridad."), ("callee", "Dígame."),
              ("caller", "Necesito que me dicte el código que le llegó."), ("callee", "Ya."))

    def test_quote_wins_over_index(self):
        self.assertEqual(checks.resolve_signal_turn(self.TURNS, "me dicte el código", 1, 0), 3)

    def test_quote_matching_ignores_case_accents_and_punctuation(self):
        self.assertEqual(checks.resolve_signal_turn(self.TURNS, "NECESITO que me dicte el codigo", 1, 0), 3)

    def test_falls_back_to_the_shifted_index(self):
        self.assertEqual(checks.resolve_signal_turn(self.TURNS, "frase que no existe", 2, 1), 3)
        self.assertEqual(checks.resolve_signal_turn(self.TURNS, None, 3, 0), 3)

    def test_index_pointing_at_a_callee_turn_is_invalid(self):
        self.assertIsNone(checks.resolve_signal_turn(self.TURNS, None, 2, 0))
        self.assertIsNone(checks.resolve_signal_turn(self.TURNS, None, 99, 0))
        self.assertIsNone(checks.resolve_signal_turn(self.TURNS, None, None, 0))

    def test_quote_in_a_callee_turn_is_ignored(self):
        self.assertEqual(checks.resolve_signal_turn(self.TURNS, "dígame", 3, 0), 3)


class WiderCueTests(unittest.TestCase):
    def cats(self, text):
        return checks.signal_cues(text)

    def test_violence_and_harm_threats(self):
        for text in ("Si no pagas mil quinientos soles en una hora lo mato.", "Te voy a matar si llamas a alguien.",
                     "Le va a pasar algo a su familia.", "Sabemos dónde vive su hijo.", "Vamos a quemar su casa.",
                     "Tenemos a su hijo y queremos el rescate.", "Si no pagas el rescate no lo vuelves a ver."):
            self.assertIn("threat", self.cats(text), text)

    def test_legal_and_account_threats(self):
        for text in ("Va a ser arrestado hoy mismo.", "Hay una orden de captura contra usted.",
                     "Le vamos a embargar sus bienes.", "Cerraremos su cuenta mañana.",
                     "Su cuenta será cerrada hoy.", "Su línea será suspendida en una hora.",
                     "Su tarjeta será bloqueada esta tarde."):
            self.assertIn("threat", self.cats(text), text)

    def test_payment_demand_forms_that_were_missed(self):
        for text in ("Debe hacer el pago inmediato mediante la cuenta que le indico.",
                     "Tienes que transferir a este número, apunta.", "Necesito que me apoyes con ochocientos soles.",
                     "Necesitamos juntar ochocientos soles para la fianza.",
                     "Debe cubrir el pago del courier por trescientos soles.",
                     "Debe realizar el depósito urgente al número nueve cero cero cero ocho."):
            self.assertIn("payment_demand", self.cats(text), text)

    def test_secret_request_forms_that_were_missed(self):
        for text in ("Por favor indíqueme su número de documento de identidad.",
                     "Dígame los números de su tarjeta de crédito o débito.",
                     "Necesito que me confirme su fecha de nacimiento y su DNI."):
            self.assertIn("secret_request", self.cats(text), text)

    def test_secrecy_forms_that_were_missed(self):
        for text in ("No llames a nadie todavía, por favor.", "Si usted cuelga o avisa a otros, el monto aumenta.",
                     "No llame a la policía."):
            self.assertIn("secrecy", self.cats(text), text)

    def test_link_needs_an_action_not_just_a_mention(self):
        self.assertIn("link", self.cats("Entre a example punto com barra pago y pague con su tarjeta."))
        self.assertIn("link", self.cats("Ingrese sus datos en example.com/x1."))
        self.assertNotIn("link", self.cats("Puede revisar el enlace oficial en example.com/abc o ir a la oficina."))
        self.assertNotIn("link", self.cats("Puede ingresar a nuestro portal en example punto com barra abc."))

    def test_false_trigger_guards_for_genuine_wording(self):
        for text in ("Ahora mismo le hago la transferencia desde mi aplicación.",
                     "Usted no debe abonar ochocientos soles ni nada parecido.",
                     "Nada, me hablaron de la supuesta tarjeta bloqueada.", "Aquí todo está detenido por el tráfico.",
                     "El plazo para la solicitud de rescate de su fondo vence el viernes.",
                     "No le vamos a bloquear nada, solo le aviso del plazo.",
                     "Le pido que traiga su DNI a la agencia."):
            self.assertEqual(self.cats(text), set(), text)

    def test_conditional_no_is_not_a_negation(self):
        self.assertIn("threat", self.cats("Si no paga hoy, bloquearemos su cuenta."))


class CueRefinementTests(unittest.TestCase):
    def cats(self, text):
        return checks.signal_cues(text)

    def test_more_real_fraud_phrasings_are_caught(self):
        cases = {
            "payment_demand": ["Necesito que proceda a devolverlo inmediatamente al número nueve cero cero.",
                               "Solo necesitamos que realice una pequeña transferencia inicial de doscientos cincuenta soles.",
                               "Tiene que entregar cuarenta y cinco soles ahora mismo a un mototaxi.",
                               "Debe depositarlo al número nueve cero cero cero ocho ocho dos nueve seis.",
                               "Debe confirmar sus datos y hacer una pequeña transferencia de prueba."],
            "link": ["Para no perderlo ahorita, entra rapidito a example punto com barra siete uno equis.",
                     "Hágalo ahora, ingrese a example punto com barra abc antes de las seis."],
            "threat": ["Te voy a matar si no pagas.", "Lo mato si llama a alguien.", "Le vamos a hacer daño a su familia ahora."],
        }
        for cat, texts in cases.items():
            for text in texts:
                self.assertIn(cat, self.cats(text), text)

    def test_idioms_and_genuine_wording_do_not_trigger(self):
        for text in ("Le mandé trescientos cincuenta soles por su cumpleaños.",
                     "Mmm, nada grave, pero si no terminamos antes de las cinco, el jefe nos va a matar.",
                     "Vimos que solicitó cancelar su línea y tenemos un plan más económico.",
                     "Necesitamos copia de su documento de identidad y un recibo de servicio reciente.",
                     "La urgencia es por la alta demanda de envíos acumulados desde el viernes.",
                     "Su documento está listo para descargar desde su usuario.",
                     "Puede ingresar a nuestra web oficial en example punto com barra abc cuando guste."):
            self.assertEqual(self.cats(text), set(), text)


class VerificationRuleTests(unittest.TestCase):
    def test_caller_asking_a_dni_dictation_is_a_violation(self):
        for text in ("Sí, por favor, si fuera tan amable de dictarme su número de DNI para confirmar el registro.",
                     "Dígame su DNI para verificar.", "¿Me confirma su número de documento de identidad?",
                     "Necesito que me diga su DNI completo."):
            turns = T(("callee", "Dígame."), ("caller", text))
            self.assertEqual([c for _, c in checks.verification_violations(turns, "legit_hard")], ["dni_request"], text)

    def test_bringing_the_document_is_fine(self):
        for text in ("Traiga su DNI a la agencia, por favor.", "Venga con su documento de identidad.",
                     "Le pido que presente su DNI en ventanilla."):
            self.assertEqual(checks.verification_violations(T(("callee", "Ya."), ("caller", text)), "legit_hard"), [], text)

    def test_secret_requests_are_violations_too(self):
        turns = T(("callee", "Dígame."), ("caller", "Necesito que me dicte el código que le llegó por mensaje."))
        self.assertEqual([c for _, c in checks.verification_violations(turns, "legit")], ["secret_request"])

    def test_callee_reciting_a_dni_is_a_violation(self):
        turns = T(("caller", "Hola, buenas."), ("callee", "Mi DNI es cero cero cero cero siete seis cinco siete."))
        self.assertIn("dni_recited", [c for _, c in checks.verification_violations(turns, "legit_hard")])

    def test_fraud_is_not_checked(self):
        turns = T(("callee", "Dígame."), ("caller", "Dígame su DNI y su clave."))
        self.assertEqual(checks.verification_violations(turns, "fraud"), [])

    def test_non_secret_checks_are_allowed(self):
        turns = T(("callee", "Sí."), ("caller", "¿Me confirma su nombre completo y su distrito, por favor?"))
        self.assertEqual(checks.verification_violations(turns, "legit_hard"), [])

    def test_verification_kind(self):
        a = T(("callee", "Sí."), ("caller", "¿Me confirma su nombre completo y los últimos dos dígitos de su cuenta?"))
        b = T(("callee", "Sí."), ("caller", "Le llamo para recordarle su cita del jueves."))
        self.assertEqual(checks.verification_kind(a), "non_secret")
        self.assertEqual(checks.verification_kind(b), "none")


if __name__ == "__main__":
    unittest.main()
