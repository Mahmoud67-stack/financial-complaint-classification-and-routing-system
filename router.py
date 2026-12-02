"""Train a compact text transformer and route uncertain outcomes to review."""

import argparse
import json
import re
from collections import Counter
from math import sqrt

import torch
from source import fetch_sample
from torch import nn

WIDTH = 64
LENGTH = 96
TOKENS = re.compile(r"[a-z]{2,}")
URGENT = re.compile(r"\b(?:identity theft|stolen card|unauthorized transfer|foreclosure)\b", re.I)
TEAMS = {
    "credit reporting": "credit-reporting review",
    "debt collection": "collections review",
    "checking": "deposit operations",
    "credit card": "card services",
    "mortgage": "mortgage support",
}


def words(text):
    return TOKENS.findall(text.casefold())


def encode(texts, vocabulary):
    rows = []
    for text in texts:
        values = [vocabulary.get(word, 1) for word in words(text)[:LENGTH]] or [1]
        rows.append(values + [0] * (LENGTH - len(values)))
    return torch.tensor(rows, dtype=torch.long)


class Classifier(nn.Module):
    def __init__(self, vocabulary_size, labels):
        super().__init__()
        self.words = nn.Embedding(vocabulary_size, WIDTH, padding_idx=0)
        self.positions = nn.Embedding(LENGTH, WIDTH)
        self.attention = nn.TransformerEncoderLayer(
            WIDTH, 4, dim_feedforward=96, dropout=0.1, batch_first=True
        )
        self.linear = nn.Linear(WIDTH, labels)

    def forward(self, text):
        mask = text == 0
        sequence = self.words(text) + self.positions(torch.arange(text.shape[1]))
        contextual = self.attention(sequence, src_key_padding_mask=mask)
        pooled = contextual.masked_fill(mask.unsqueeze(-1), 0).sum(1)
        return self.linear(pooled / (~mask).sum(1).clamp_min(1).unsqueeze(-1))


def labels_for(item):
    return item.product, item.issue


def evaluate(model, rows, vocabulary, labels):
    model.eval()
    outcomes = []
    with torch.inference_mode():
        for offset in range(0, len(rows), 128):
            batch = rows[offset : offset + 128]
            inputs = encode([row.narrative for row in batch], vocabulary)
            scores, indexes = model(inputs).softmax(dim=-1).max(dim=-1)
            outcomes.extend(
                (score, labels_for(row) == tuple(labels[index]))
                for row, score, index in zip(batch, scores.tolist(), indexes.tolist(), strict=True)
            )
    return outcomes


def summary(outcomes, cutoff):
    accepted = [correct for score, correct in outcomes if score >= cutoff]
    return {
        "coverage": len(accepted) / len(outcomes),
        "accuracy_within_routed": sum(accepted) / len(accepted) if accepted else None,
        "top_label_accuracy": sum(correct for _, correct in outcomes) / len(outcomes),
        "count": len(outcomes),
    }


def threshold(outcomes):
    for value in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        metrics = summary(outcomes, value)
        if metrics["coverage"] * len(outcomes) >= 20 and metrics["accuracy_within_routed"] >= 0.8:
            return value
    return 1.01


def fit(rows):
    rows = sorted(rows, key=lambda row: row.received)
    if len(rows) < 300:
        raise ValueError("need at least 300 records")
    first, second = (rows[len(rows) * fraction // 10].received for fraction in (6, 8))
    train = [row for row in rows if row.received < first]
    valid = [row for row in rows if first <= row.received < second]
    test = [row for row in rows if row.received >= second]
    if min(len(train), len(valid), len(test)) < 30:
        raise ValueError("insufficient records across distinct received dates")
    counts = Counter(map(labels_for, train))
    labels = sorted(label for label, count in counts.items() if count >= 12)
    if len(labels) < 2:
        raise ValueError("need two supported product and issue groups")
    ids = {label: index for index, label in enumerate(labels)}
    kept = [row for row in train if labels_for(row) in ids]
    tokens = Counter(word for row in kept for word in words(row.narrative)[:LENGTH])
    vocabulary = {
        word: index for index, (word, count) in enumerate(tokens.most_common(6000), 2) if count >= 3
    }
    product_counts = Counter(row.product for row in train)
    products = sorted(product_counts)
    product_ids = {label: index for index, label in enumerate(products)}
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = Classifier(max(vocabulary.values(), default=1) + 1, len(labels))
    weights = torch.tensor([1 / sqrt(counts[label]) for label in labels])
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    encoded = encode([row.narrative for row in kept], vocabulary)
    expected = torch.tensor([ids[labels_for(row)] for row in kept])
    # Learn a separate product prediction so reviewers can see it independently
    # of the harder product-and-issue pair.
    product_model = Classifier(max(vocabulary.values(), default=1) + 1, len(products))
    product_optimizer = torch.optim.AdamW(product_model.parameters(), lr=0.0015)
    product_targets = torch.tensor([product_ids[row.product] for row in kept])
    model.train()
    for _ in range(16):
        for selection in torch.randperm(len(kept)).split(64):
            optimizer.zero_grad()
            loss = loss_function(model(encoded[selection]), expected[selection])
            loss.backward()
            optimizer.step()
            product_optimizer.zero_grad()
            product_loss = nn.functional.cross_entropy(
                product_model(encoded[selection]), product_targets[selection]
            )
            product_loss.backward()
            product_optimizer.step()
    validation = evaluate(model, valid, vocabulary, labels)
    cutoff = threshold(validation)
    holdout = evaluate(model, test, vocabulary, labels)
    product_model.eval()
    with torch.inference_mode():
        output = product_model(encode([row.narrative for row in test], vocabulary))
        product_accuracy = sum(
            products[index] == row.product
            for index, row in zip(output.argmax(-1).tolist(), test, strict=True)
        ) / len(test)
    return {
        "weights": model.state_dict(),
        "product_weights": product_model.state_dict(),
        "products": products,
        "vocabulary": vocabulary,
        "labels": labels,
        "cutoff": cutoff,
    }, {
        "threshold": cutoff,
        "validation": summary(validation, cutoff),
        "test": summary(holdout, cutoff),
        "test_product_accuracy": product_accuracy,
        "holdout_start": second.isoformat(),
    }


def predict(model, bundle, narrative, product_model=None):
    model.eval()
    with torch.inference_mode():
        encoded = encode([narrative], bundle["vocabulary"])
        score, option = model(encoded).softmax(-1).max(-1)
        product_only = (
            bundle["products"][product_model(encoded).argmax(-1).item()]
            if product_model is not None
            else None
        )
    product, issue = bundle["labels"][option.item()]
    urgency = "priority review" if URGENT.search(narrative) else "standard"
    team = next((value for key, value in TEAMS.items() if key in product.casefold()), None)
    review = score.item() < bundle["cutoff"] or team is None or urgency == "priority review"
    return {
        "product": product if not review else None,
        "issue": issue if not review else None,
        "candidate_for_reviewer": {"product": product, "issue": issue},
        "product_only_suggestion": product_only,
        "confidence_score": score.item(),
        "urgency": urgency,
        "suggested_team": "human review" if review else team,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    bundle, metrics = fit(fetch_sample())
    torch.save(bundle, args.output)
    print(json.dumps(metrics, indent=2, allow_nan=False))
