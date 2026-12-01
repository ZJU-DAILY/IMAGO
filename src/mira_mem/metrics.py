"""Mem-Gallery F1 and sentence BLEU-1, matching upstream a93959e1e978."""
from collections import Counter
import re
import string
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

_STEMMER = PorterStemmer()


def normalize_answer(value):
    value = str(value).lower()
    value = re.sub(r"(?<=\d)\.(?=\d)", "DOTPLACEHOLDER", value)
    value = value.replace("_", "UNDERSCOREPLACEHOLDER")
    value = re.sub(r"\b(a|an|the|and)\b", " ", value)
    value = "".join(ch if ch not in string.punctuation else " " for ch in value)
    value = value.replace("DOTPLACEHOLDER", ".").replace("UNDERSCOREPLACEHOLDER", "_")
    return " ".join(value.split())


def score_answer(prediction, reference):
    predicted, expected = normalize_answer(prediction).split(), normalize_answer(reference).split()
    p_stems, r_stems = [_STEMMER.stem(w) for w in predicted], [_STEMMER.stem(w) for w in expected]
    overlap = sum((Counter(p_stems) & Counter(r_stems)).values())
    f1 = 2 * overlap / (len(p_stems) + len(r_stems)) if overlap else 0.0
    bleu = sentence_bleu([expected], predicted, weights=(1, 0, 0, 0),
                         smoothing_function=SmoothingFunction().method1) if predicted and expected else 0.0
    return {"f1": float(f1), "bleu1": float(bleu)}


def aggregate(rows):
    from collections import defaultdict
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    def averages(group):
        return {"count": len(group), "f1": sum(x["f1"] for x in group) / len(group),
                "bleu1": sum(x["bleu1"] for x in group) / len(group),
                "errors": sum(x.get("status") != "ok" for x in group)}
    return {"overall": averages(rows), "by_category": {k: averages(v) for k, v in sorted(by_category.items())}}

