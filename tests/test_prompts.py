import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from corpus import prompts, sampling  # noqa: E402

TAX = sampling.load_taxonomy(os.path.join(ROOT, "taxonomy.yaml"))
MIX = {"fraud": 8, "legit": 8, "legit_hard": 8}
SCEN = sampling.sample_scenarios(TAX, seed=4, count=24, mix=MIX)


def by_label(label):
    return next(s for s in SCEN if s["label"] == label)


class PromptTests(unittest.TestCase):
    def test_deterministic(self):
        s = by_label("fraud")
        self.assertEqual(prompts.build_prompt(s, TAX), prompts.build_prompt(s, TAX))

    def test_system_prompt_states_defensive_use_and_fictionality(self):
        system, _ = prompts.build_prompt(by_label("fraud"), TAX)
        low = system.lower()
        self.assertIn("defensive", low)
        self.assertIn("fictional", low)
        self.assertIn("example.com", low)

    def test_user_prompt_contains_scenario_entities_and_length(self):
        for label in ("fraud", "legit", "legit_hard"):
            s = by_label(label)
            _, user = prompts.build_prompt(s, TAX)
            self.assertIn(s["scenario_text"], user)
            self.assertIn(s["entities"]["caller_name"], user)
            self.assertIn(s["entities"]["link"].replace("https://", ""), user)
            lo, hi = TAX["length_bands"][s["length_band"]]["words"]
            self.assertIn("%d" % lo, user)
            self.assertIn("%d" % hi, user)

    def test_phone_numbers_are_given_in_spoken_digit_words(self):
        s = by_label("fraud")
        _, user = prompts.build_prompt(s, TAX)
        spoken = prompts.spell_digits(s["entities"]["caller_phone"])
        self.assertIn(spoken, user)
        self.assertNotIn(s["entities"]["caller_phone"], user)

    def test_spell_digits(self):
        self.assertEqual(prompts.spell_digits("9001"), "nueve cero cero uno")

    def test_amount_is_spoken(self):
        s = by_label("fraud")
        _, user = prompts.build_prompt(s, TAX)
        self.assertIn(prompts.amount_in_words(s["entities"]["amount_soles"]), user)
        self.assertNotRegex(user, r"\b%d soles" % s["entities"]["amount_soles"])

    def test_amount_in_words(self):
        self.assertEqual(prompts.amount_in_words(45), "cuarenta y cinco soles")
        self.assertEqual(prompts.amount_in_words(1500), "mil quinientos soles")
        self.assertEqual(prompts.amount_in_words(5000), "cinco mil soles")
        self.assertEqual(prompts.amount_in_words(120), "ciento veinte soles")
        self.assertEqual(prompts.amount_in_words(800), "ochocientos soles")
        self.assertEqual(prompts.amount_in_words(3000), "tres mil soles")
        self.assertEqual(prompts.amount_in_words(200), "doscientos soles")
        self.assertEqual(prompts.amount_in_words(100), "cien soles")

    def test_fraud_prompt_requires_signal_turn_and_lists_tactics(self):
        s = by_label("fraud")
        _, user = prompts.build_prompt(s, TAX)
        self.assertIn("first_fraud_signal_turn", user)
        for tactic in s["tactics"]:
            self.assertIn(tactic, user)

    def test_legit_prompt_requires_null_signal(self):
        _, user = prompts.build_prompt(by_label("legit"), TAX)
        self.assertIn("null", user)
        self.assertNotIn("tactics to use", user.lower())

    def test_legit_hard_prompt_has_the_hard_constraints(self):
        _, user = prompts.build_prompt(by_label("legit_hard"), TAX)
        low = user.lower()
        self.assertIn("official channel", low)
        self.assertIn("must never ask", low)

    def test_realism_rules_present(self):
        _, user = prompts.build_prompt(by_label("fraud"), TAX)
        low = user.lower()
        for needle in ("stage direction", "spelled out", "hesitation", "interrupt"):
            self.assertIn(needle, low)

    def test_prompt_has_no_api_key_like_content(self):
        _, user = prompts.build_prompt(by_label("fraud"), TAX)
        self.assertNotIn("AIza", user)

    def test_target_word_count_is_requested(self):
        s = by_label("fraud")
        _, user = prompts.build_prompt(s, TAX)
        self.assertIn("about %d words" % s["target_words"], user)
        self.assertIn("do not stop early", user.lower())

    def test_fraud_victim_behaviours_are_spelled_out(self):
        base = by_label("fraud")
        want = {"compliant": "actually gives", "hesitant": "wavers", "resistant": "argues",
                "hangs_up": "abruptly"}
        for behaviour, needle in want.items():
            _, user = prompts.build_prompt(dict(base, victim_behavior=behaviour), TAX)
            self.assertIn(needle, user.lower(), behaviour)
        _, user = prompts.build_prompt(dict(base, victim_behavior="compliant"), TAX)
        self.assertIn("scammer succeeding", user.lower())

    def test_victim_must_not_recite_security_advice(self):
        _, user = prompts.build_prompt(by_label("fraud"), TAX)
        self.assertIn("must not recite", user.lower())

    def test_legit_hard_disclaimer_switch(self):
        base = by_label("legit_hard")
        _, off = prompts.build_prompt(dict(base, allow_disclaimer=False), TAX)
        _, on = prompts.build_prompt(dict(base, allow_disclaimer=True), TAX)
        self.assertIn("must not say that the company never asks", off.lower())
        self.assertNotIn("must not say that the company never asks", on.lower())
        self.assertIn("at most one", on.lower())

    def test_legit_hard_is_genuinely_ambiguous(self):
        _, user = prompts.build_prompt(by_label("legit_hard"), TAX)
        low = user.lower()
        for needle in ("real deadline", "non-secret", "call back", "ambiguous"):
            self.assertIn(needle, low)

    def test_naturalness_and_alternation_rules(self):
        _, user = prompts.build_prompt(by_label("legit"), TAX)
        low = user.lower()
        for needle in ("mishear", "background", "alternate", "only where a speaker would naturally"):
            self.assertIn(needle, low)

    def test_noise_and_mishearing_only_when_the_scene_asks(self):
        _, user = prompts.build_prompt(by_label("legit"), TAX)
        low = user.lower()
        self.assertIn("unless the scene detail asks", low)
        self.assertIn("bulla de carros", low)        # named as a stock phrase to avoid
        self.assertNotIn("at least one mishearing", low)

    def test_only_the_story_institutions_are_named(self):
        for label in ("fraud", "legit", "legit_hard"):
            s = by_label(label)
            _, user = prompts.build_prompt(s, TAX)
            if s["entities"]["org_name"]:
                self.assertIn(s["entities"]["org_name"], user)
            self.assertIn(s["entities"]["other_orgs"]["bank"], user)
            for kind in ("courier", "school", "clinic", "lender", "employer", "investment"):
                name = s["entities"]["other_orgs"][kind]
                if name != s["entities"]["org_name"]:
                    self.assertNotIn(name, user, kind)
            self.assertIn("exactly one institution", user.lower())
            self.assertIn("speak generically", user)

    def test_fixed_opening_is_given_as_turn_zero(self):
        for first in ("callee", "caller"):
            s = dict(by_label("fraud"), first_speaker=first, opening={"speaker": first, "text": "¿Bueno?"})
            _, user = prompts.build_prompt(s, TAX)
            self.assertIn('turn 0 [%s]: "¿Bueno?"' % first, user)
            self.assertIn("do not write it", user.lower())
            other = "caller" if first == "callee" else "callee"
            self.assertIn("next turn, which is by the %s" % other, user)

    def test_signal_quote_is_requested_for_fraud_only(self):
        _, fraud = prompts.build_prompt(by_label("fraud"), TAX)
        _, legit = prompts.build_prompt(by_label("legit"), TAX)
        self.assertIn("first_fraud_signal_quote", fraud)
        self.assertIn("exact words", fraud.lower())
        self.assertIn("first_fraud_signal_quote", legit)        # present in the output schema line, always null
        self.assertIn("null", legit)

    def test_slang_plain_vs_light(self):
        base = by_label("legit")
        _, plain = prompts.build_prompt(dict(base, slang_markers=[]), TAX)
        _, light = prompts.build_prompt(dict(base, slang_markers=["ahorita", "nomás"]), TAX)
        self.assertIn("plain, standard peruvian spanish", plain.lower())
        self.assertIn("do not use any of", plain.lower())
        self.assertIn("at most once", light.lower())
        self.assertIn("ahorita", light)
        self.assertIn("nomás", light)

    def test_no_invented_augmentatives_and_number_rules(self):
        _, user = prompts.build_prompt(by_label("legit_hard"), TAX)
        low = user.lower()
        self.assertIn("-azo", low)
        self.assertIn("never says their own dni", low)
        self.assertIn("unless the other person asks", low)

    def test_plot_device_text_for_fraud(self):
        base = by_label("fraud")
        for device, spec in TAX["plot_devices"].items():
            _, user = prompts.build_prompt(dict(base, plot_device=device), TAX)
            self.assertIn(spec["text"], user, device)
        _, legit = prompts.build_prompt(by_label("legit"), TAX)
        self.assertNotIn("Plot device", legit)

    def test_genuine_calls_do_not_read_numbers_unprompted(self):
        for label in ("legit", "legit_hard"):
            _, user = prompts.build_prompt(by_label(label), TAX)
            self.assertIn("only if the callee explicitly asks", user)
        _, hard = prompts.build_prompt(by_label("legit_hard"), TAX)
        self.assertIn("without reading a number aloud", hard)

    def test_characters_are_written_directly_and_length_gives_a_turn_count(self):
        s = by_label("legit")
        _, user = prompts.build_prompt(s, TAX)
        low = user.lower()
        self.assertIn("never as \\u escapes", low)
        self.assertIn("html entities", low)
        self.assertIn("roughly %d turns" % max(6, round(s["target_words"] / 18.0)), user)

    def test_identity_checks_use_non_secret_data_in_genuine_calls(self):
        for label in ("legit", "legit_hard"):
            s = by_label(label)
            _, user = prompts.build_prompt(s, TAX)
            low = user.lower()
            self.assertIn("never asks the callee to dictate a full dni", low)
            self.assertIn("non-secret data", low)
            self.assertIn("verify through the official channel", low)
            self.assertNotIn(prompts.spell_digits(s["entities"]["callee_dni"]), user)
        _, fraud = prompts.build_prompt(by_label("fraud"), TAX)
        self.assertNotIn("never asks the callee to dictate a full dni", fraud.lower())

    def test_prompt_version_constant(self):
        self.assertRegex(prompts.PROMPT_VERSION, r"^p\d+")


if __name__ == "__main__":
    unittest.main()
