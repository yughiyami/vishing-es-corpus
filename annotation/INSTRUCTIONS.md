# Rater instructions (blind annotation)

You get a CSV with 100 short phone-call transcripts (Peruvian Spanish, synthetic). Work alone, on your own
copy, and do not look at any other file in this repository. Speakers: LLAMANTE places the call, CONTESTA
answers. Turns are numbered from 0.

Fill the empty columns:

- `realism_1_5`: how much it sounds like a real recorded phone call in Peru (1 = clearly written/artificial,
  3 = acceptable but stiff, 5 = could be real). Judge naturalness of speech, not the topic.
- `perceived_label`: `fraud` if the caller is trying to deceive the other person to get money, secrets or
  access; `legit` if the call is genuine; `unsure` only if you really cannot decide. Genuine calls that sound
  alarming (deadlines, fees, identity checks) are `legit`.
- `perceived_first_fraud_turn`: only when you answered `fraud`: the number of the first LLAMANTE turn where
  you would already be suspicious or where the fraudulent request starts. Leave empty otherwise.
- `comments`: anything odd (brand names that look real, broken sentences, impossible facts).

Do not discuss items with the other rater before both files are finished. Save as UTF-8 CSV.
