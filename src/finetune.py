"""Fine-tune a small pre-trained transformer for text classification (CPU-friendly)."""
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_model(labels, model_name=DEFAULT_MODEL):
    """Load the pre-trained model with a fresh classification head for our labels."""
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    return model, tokenizer


def _batches(n, batch_size, shuffle, seed):
    """Yield index groups; shuffled each epoch so the model sees varied batches."""
    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


@torch.inference_mode()
def predict(model, tokenizer, texts, batch_size=64, max_length=64):
    """Return (predicted labels, confidence of each prediction)."""
    model.eval()
    texts = list(texts)
    preds, confs = [], []
    for idx in _batches(len(texts), batch_size, False, 0):
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        conf, pred = model(**enc).logits.softmax(-1).max(-1)
        preds += [model.config.id2label[int(p)] for p in pred]
        confs += conf.tolist()
    return preds, confs


def train(model, tokenizer, texts, labels, epochs=3, batch_size=32, lr=1e-4,
          max_length=64, max_steps=None, seed=0, val_texts=None, val_labels=None,
          log_every=50):
    """Fine-tune the model in place. Returns seconds spent training.

    max_steps stops early, which is used for a short timed test run.
    """
    torch.manual_seed(seed)
    texts = list(texts)
    y = torch.tensor([model.config.label2id[label] for label in labels])
    steps_per_epoch = math.ceil(len(texts) / batch_size)
    total = max_steps or steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    step, start = 0, time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for idx in _batches(len(texts), batch_size, True, seed + epoch):
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
            loss = model(**enc, labels=y[torch.as_tensor(idx)]).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % log_every == 0:
                print(f"step {step}/{total} | loss {loss.item():.3f} | "
                      f"{time.perf_counter() - start:.0f}s")
            if max_steps is not None and step >= max_steps:
                return time.perf_counter() - start
        if val_texts is not None:
            val_preds, _ = predict(model, tokenizer, val_texts, max_length=max_length)
            acc = np.mean(np.array(val_preds) == np.array(list(val_labels)))
            print(f"epoch {epoch + 1}: validation accuracy {acc:.3f}")
    return time.perf_counter() - start


def save(model, tokenizer, path):
    """Save a trained model so it can be reloaded without retraining."""
    Path(path).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)