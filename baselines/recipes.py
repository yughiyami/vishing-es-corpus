"""Detection recipes R0-R4 (fraud vs not-fraud). Every recipe is fitted on TRAIN, tuned on DEV only.

    R0  majority class of train
    R1  transparent keyword rule: top-k fraud log-odds unigrams from train; score = number of distinct lexicon
        terms present; k and the alarm threshold chosen on dev
    R2  TF-IDF word 1-2-grams + logistic regression (C chosen on dev)
    R3  TF-IDF character 3-5-grams (char_wb) + linear SVM (C chosen on dev)
    R4  frozen multilingual sentence embeddings (mean of per-turn vectors) + logistic regression; only when an
        embedder is supplied (see ``find_local_snapshot`` / ``load_sentence_embedder``; nothing is downloaded)

Documents are lists of ``(speaker, tokens)`` turns (see ``baselines.views``). The alarm threshold of every
recipe is the F1-optimal dev threshold (``metrics.best_threshold``). scikit-learn and numpy are imported lazily:
R0 and R1 are pure standard library.
"""

import math
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines import metrics, views  # noqa: E402

RECIPE_NAMES = ("R0", "R1", "R2", "R3", "R4")
RECIPE_TITLES = {
    "R0": "majority class",
    "R1": "keyword rule (train log-odds lexicon)",
    "R2": "TF-IDF word 1-2gram + logistic regression",
    "R3": "TF-IDF char 3-5gram + linear SVM",
    "R4": "frozen multilingual embeddings + logistic regression",
}
R1_GRID_K = (5, 10, 20, 40, 80)
R1_MIN_DF = 5
R2_GRID_C = (0.1, 1.0, 10.0, 100.0)
R3_GRID_C = (0.01, 0.1, 1.0, 10.0)
R4_GRID_C = (0.01, 0.1, 1.0, 10.0)
DEFAULT_EMBEDDING_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ------------------------------------------------------------------ pure helpers

def top_log_odds_terms(docs_tokens, y, k, min_df=R1_MIN_DF, alpha=1.0):
    """Top-``k`` unigrams most indicative of the positive class, by smoothed document-level log-odds

        log((df_pos + a) / (N_pos + 2a)) - log((df_neg + a) / (N_neg + 2a))

    Only terms present in at least ``min_df`` documents and with positive log-odds are kept. Returns
    [(term, log_odds)] sorted by (-log_odds, term)."""
    n_pos = sum(1 for v in y if v)
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return []
    df_pos, df_neg = {}, {}
    for toks, v in zip(docs_tokens, y):
        target = df_pos if v else df_neg
        for t in set(toks):
            target[t] = target.get(t, 0) + 1
    scored = []
    for t in set(df_pos) | set(df_neg):
        dp, dn = df_pos.get(t, 0), df_neg.get(t, 0)
        if dp + dn < min_df:
            continue
        lo = math.log((dp + alpha) / (n_pos + 2 * alpha)) - math.log((dn + alpha) / (n_neg + 2 * alpha))
        if lo > 0:
            scored.append((t, lo))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:k]


def select_best(candidates):
    """Candidate with the best dev F1, then dev AUROC (None is worst), then the earliest grid position."""
    return max(candidates, key=lambda c: (c["dev_f1"], c["dev_auroc"] if c["dev_auroc"] is not None else -1.0,
                                          -c["order"]))


def _flat_tokens(doc):
    return [w for _s, toks in doc for w in toks]


class KeywordRule:
    def __init__(self, lexicon):
        self.lexicon = list(lexicon)
        self._set = set(self.lexicon)

    def score(self, doc):
        return float(len(self._set & set(_flat_tokens(doc))))


class FittedRecipe:
    def __init__(self, name, score_fn, threshold, info):
        self.name, self._score_fn, self.threshold, self.info = name, score_fn, float(threshold), info

    def score(self, docs):
        return [float(s) for s in self._score_fn(docs)]

    def predict(self, docs):
        return [1 if s >= self.threshold else 0 for s in self.score(docs)]


# ------------------------------------------------------------------ embeddings

class TurnEmbedder:
    """Mean of per-turn sentence vectors, with a per-text cache (``embed_fn``: list[str] -> vectors)."""

    def __init__(self, embed_fn):
        self._fn = embed_fn
        self._cache = {}
        self._dim = None

    def _ensure(self, texts):
        import numpy as np
        todo = sorted({t for t in texts if t and t not in self._cache})
        if todo:
            vecs = np.asarray(self._fn(todo), dtype="float32")
            self._dim = vecs.shape[1]
            for t, v in zip(todo, vecs):
                self._cache[t] = v
        if self._dim is None:
            self._dim = np.asarray(self._fn(["."]), dtype="float32").shape[1]

    def matrix(self, docs):
        import numpy as np
        texts = [" ".join(toks) for doc in docs for _s, toks in doc]
        self._ensure(texts)
        out = np.zeros((len(docs), self._dim), dtype="float32")
        for i, doc in enumerate(docs):
            vs = [self._cache[" ".join(t)] for _s, t in doc if t]
            if vs:
                out[i] = np.mean(vs, axis=0)
        return out


def find_local_snapshot(hub_dir, repo_id):
    """Path of a complete cached snapshot of ``repo_id`` under a Hugging Face hub cache, or None. No network."""
    base = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"), "snapshots")
    if not os.path.isdir(base):
        return None
    for name in sorted(os.listdir(base), reverse=True):
        path = os.path.join(base, name)
        files = set(os.listdir(path)) if os.path.isdir(path) else set()
        if {"config.json", "modules.json"} <= files and ({"model.safetensors", "pytorch_model.bin"} & files):
            return path
    return None


def load_sentence_embedder(model_dir, batch_size=64, threads=4):
    """embed_fn(list[str]) -> ndarray using a LOCAL sentence-transformers directory (offline mode forced)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(max(1, int(threads)))
    model = SentenceTransformer(model_dir, device="cpu")

    def embed(texts):
        return model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False)
    embed.model_name = os.path.basename(os.path.dirname(os.path.dirname(model_dir.rstrip("/\\"))))
    return embed


# ------------------------------------------------------------------ fitting

def _candidate(order, params, dev_scores, y_dev):
    thr, f1 = metrics.best_threshold(y_dev, dev_scores)
    return {"order": order, "params": params, "dev_f1": f1, "dev_auroc": metrics.auroc(y_dev, dev_scores), "thr": thr}


def _fit_r0(train_docs, y_train, dev_docs, y_dev):
    pos = sum(1 for v in y_train if v)
    majority_fraud = pos > len(y_train) - pos
    thr = 0.0 if majority_fraud else 1.0
    info = {"title": RECIPE_TITLES["R0"], "majority_class": "fraud" if majority_fraud else "not_fraud",
            "train_fraud_share": pos / float(len(y_train)) if y_train else 0.0}
    return FittedRecipe("R0", lambda docs: [0.0] * len(docs), thr, info)


def _fit_r1(train_docs, y_train, dev_docs, y_dev):
    train_tokens = [_flat_tokens(d) for d in train_docs]
    ranked = top_log_odds_terms(train_tokens, y_train, max(R1_GRID_K))
    cands = []
    for order, k in enumerate(R1_GRID_K):
        rule = KeywordRule([t for t, _lo in ranked[:k]])
        c = _candidate(order, {"k": k}, [rule.score(d) for d in dev_docs], y_dev)
        c["rule"] = rule
        cands.append(c)
    best = select_best(cands)
    rule = best["rule"]
    info = {"title": RECIPE_TITLES["R1"], "k": best["params"]["k"], "min_df": R1_MIN_DF, "lexicon": rule.lexicon,
            "lexicon_log_odds": [round(lo, 4) for _t, lo in ranked[:best["params"]["k"]]],
            "alarm_min_terms": best["thr"], "dev_f1": best["dev_f1"], "features": "binary lexicon hits"}
    return FittedRecipe("R1", lambda docs: [rule.score(d) for d in docs], best["thr"], info)


def _sk_fit(name, train_docs, y_train, dev_docs, y_dev, seed, vec_factory, model_factory, grid, title, features):
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401  (import check)
    vec = vec_factory()
    x_train = vec.fit_transform([views.doc_text(d) for d in train_docs])
    x_dev = vec.transform([views.doc_text(d) for d in dev_docs])
    cands = []
    for order, c_val in enumerate(grid):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = model_factory(c_val, seed).fit(x_train, y_train)
        cand = _candidate(order, {"C": c_val}, list(model.decision_function(x_dev)), y_dev)
        cand["model"] = model
        cands.append(cand)
    best = select_best(cands)
    model = best["model"]

    def score(docs):
        return model.decision_function(vec.transform([views.doc_text(d) for d in docs]))

    info = {"title": title, "C": best["params"]["C"], "dev_f1": best["dev_f1"], "features": features,
            "n_features": int(x_train.shape[1])}
    return FittedRecipe(name, score, best["thr"], info)


def _fit_r2(train_docs, y_train, dev_docs, y_dev, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    return _sk_fit("R2", train_docs, y_train, dev_docs, y_dev, seed,
                   lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False,
                                           token_pattern=r"\S+"),
                   lambda c, s: LogisticRegression(C=c, max_iter=3000, random_state=s),
                   R2_GRID_C, RECIPE_TITLES["R2"], "tfidf word 1-2gram")


def _fit_r3(train_docs, y_train, dev_docs, y_dev, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    return _sk_fit("R3", train_docs, y_train, dev_docs, y_dev, seed,
                   lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                           lowercase=False, max_features=300000),
                   lambda c, s: LinearSVC(C=c, random_state=s, max_iter=10000),
                   R3_GRID_C, RECIPE_TITLES["R3"], "tfidf char_wb 3-5gram")


def _fit_r4(train_docs, y_train, dev_docs, y_dev, seed, embedder):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x_train, x_dev = embedder.matrix(train_docs), embedder.matrix(dev_docs)
    scaler = StandardScaler().fit(x_train)
    z_train, z_dev = scaler.transform(x_train), scaler.transform(x_dev)
    cands = []
    for order, c_val in enumerate(R4_GRID_C):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LogisticRegression(C=c_val, max_iter=3000, random_state=seed).fit(z_train, y_train)
        cand = _candidate(order, {"C": c_val}, list(model.decision_function(z_dev)), y_dev)
        cand["model"] = model
        cands.append(cand)
    best = select_best(cands)
    model = best["model"]

    def score(docs):
        return model.decision_function(scaler.transform(embedder.matrix(docs)))

    info = {"title": RECIPE_TITLES["R4"], "C": best["params"]["C"], "dev_f1": best["dev_f1"],
            "features": "frozen sentence embeddings (mean of turn vectors)", "dim": int(x_train.shape[1])}
    return FittedRecipe("R4", score, best["thr"], info)


def fit_recipe(name, train_docs, y_train, dev_docs, y_dev, seed=13, embedder=None):
    """Fit recipe ``name`` on (train_docs, y_train); hyper-parameters and the alarm threshold come from
    (dev_docs, y_dev) only. y are 1 (fraud) / 0 (not fraud)."""
    if name == "R0":
        return _fit_r0(train_docs, y_train, dev_docs, y_dev)
    if name == "R1":
        return _fit_r1(train_docs, y_train, dev_docs, y_dev)
    if name == "R2":
        return _fit_r2(train_docs, y_train, dev_docs, y_dev, seed)
    if name == "R3":
        return _fit_r3(train_docs, y_train, dev_docs, y_dev, seed)
    if name == "R4":
        if embedder is None:
            raise ValueError("R4 needs a TurnEmbedder")
        return _fit_r4(train_docs, y_train, dev_docs, y_dev, seed, embedder)
    raise ValueError("unknown recipe %r" % (name,))
