# Question-generation prompt

The 100-item bank in `data/question_bank.json` was generated with Claude Opus 5 from the prompt below, sent as one message. The model returned the bank as one JSON array with the keyed answer at index 0. Presentation order was randomised afterwards (`scripts/build_data.py`, seed in `config.yaml`).

---

Construct 100 multiple-choice items assessing knowledge of uncertainty quantification in machine learning, with particular emphasis on applications to medical imaging.

**Source constraint.** Items must be derived from the primary methodological literature rather than from any tutorial, course, or secondary teaching material. Ground the items in the claims made by the following works: Gal and Ghahramani (Monte Carlo dropout, 2016); Lakshminarayanan et al. (deep ensembles, 2017); Blundell et al. (weight uncertainty in neural networks, 2015); Kendall and Gal (aleatoric and epistemic uncertainty, 2017); Sensoy et al. (evidential deep learning, 2018); Guo et al. (calibration of modern neural networks, 2017); Angelopoulos and Bates (conformal prediction, introductory treatment); Vovk et al. (algorithmic learning in a random world); Hendrycks and Gimpel (out-of-distribution detection baseline, 2017); Ovadia et al. (predictive uncertainty under dataset shift, 2019); and Geifman and El-Yaniv (selective prediction).

**Composition.** Produce four categories of 25 items each:

- recall (identifiers R01–R25): definitions, mechanisms, and the operation of specific methods.
- conceptual (C01–C25): items requiring the integration of two or more ideas, or an explanation of why a described behavior arises.
- counterintuitive (X01–X25): items for which a common intuition yields an incorrect answer. That incorrect intuition must be represented among the distractors.
- applied (A01–A25): items concerning clinical deployment, including threshold selection, abstention policies, external validation, acquisition shift, inference-time compute constraints, and communication of uncertainty to clinicians.

**Item construction requirements:**

- Each item shall present exactly four options, of which exactly one is unambiguously correct.
- Distractors must be individually defensible as incorrect for an identifiable reason: a documented misconception, a conflated adjacent concept, or a true statement that does not answer the question posed. Implausible or filler options are not acceptable.
- Option lengths within an item must fall within approximately ±15% of one another. Where balancing is required, expand the distractors rather than abbreviating the correct option, so that option length carries no signal as to which option is correct.
- Options must not be distinguishable by surface features. Avoid hedging qualifiers, absolute quantifiers confined to incorrect options, and grammatical disagreement with the stem.
- Each item must be self-contained, with no reference to figures, other items, or preceding options.
- No two items may assess the same fact. The bank should achieve substantive coverage across the cited literature.
- Stems should comprise one or two sentences and pose a specific question. Avoid generic constructions such as "Which of the following is true?"
- Where the subject matter permits, situate the item in a concrete imaging context, including chest radiography, computed tomography, magnetic resonance imaging, or histopathology, in preference to abstract phrasing.

**Output specification.** Return a single JSON array and no other content. Each element must contain a question identifier, category, stem, four options, and the index of the correct answer. The correct option must occupy index 0 and the answer field must equal 0 for every item, with presentation order randomized downstream.

**Verification.** Before returning the bank, confirm for each item that exactly one option is correct, that the remaining three are defensibly incorrect, and that the four option lengths fall within the stated tolerance. Report the number of items for which the correct option is the longest of the four; under adequate length balancing this figure should approximate 25.

**Output length.** The complete bank of 100 items must be returned in a single response. Placeholders, abbreviated items, and truncated output are not acceptable.
