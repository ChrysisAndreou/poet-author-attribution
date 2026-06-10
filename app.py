"""Gradio application for the four-model poet-attribution ensemble."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ensemble import select_prediction, weighted_average


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIDENCE_THRESHOLD = 0.50

MODEL_REPOSITORIES = {
    "chrysis": "Mohamad-pn/poet-chrysis",
    "mohamad": "Mohamad-pn/poet-mohammad",
    "christian": "Mohamad-pn/poet-christian",
    "christopher": "Mohamad-pn/poet-christopher",
}

ENSEMBLE_WEIGHTS = {
    "chrysis": 0.30,
    "mohamad": 0.40,
    "christian": 0.20,
    "christopher": 0.10,
}


@dataclass
class Runtime:
    models: dict[str, Any]
    tokenizers: dict[str, Any]
    labels: dict[int, str]


@lru_cache(maxsize=1)
def load_runtime() -> Runtime:
    """Download the public model artifacts and initialize the ensemble."""
    label_path = hf_hub_download(
        repo_id=MODEL_REPOSITORIES["chrysis"],
        filename="label_classes.npy",
    )
    classes = np.load(label_path, allow_pickle=True)
    labels = {index: str(label) for index, label in enumerate(classes)}
    num_labels = len(classes)

    tokenizers = {
        name: AutoTokenizer.from_pretrained(repository)
        for name, repository in MODEL_REPOSITORIES.items()
    }

    base_chrysis = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/deberta-v3-large",
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )

    models = {
        "chrysis": PeftModel.from_pretrained(
            base_chrysis,
            MODEL_REPOSITORIES["chrysis"],
        ),
        "mohamad": AutoModelForSequenceClassification.from_pretrained(
            MODEL_REPOSITORIES["mohamad"],
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        ),
        "christian": AutoModelForSequenceClassification.from_pretrained(
            MODEL_REPOSITORIES["christian"],
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        ),
        "christopher": AutoModelForSequenceClassification.from_pretrained(
            MODEL_REPOSITORIES["christopher"],
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        ),
    }

    for model in models.values():
        model.to(DEVICE).eval()

    return Runtime(models=models, tokenizers=tokenizers, labels=labels)


def model_probabilities(text: str, model: Any, tokenizer: Any) -> np.ndarray:
    """Average class probabilities across overlapping token windows."""
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=512,
        stride=256,
        return_overflowing_tokens=True,
        padding=True,
        return_tensors="pt",
    )
    inputs.pop("overflow_to_sample_mapping", None)
    inputs = {name: value.to(DEVICE) for name, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        chunk_probabilities = F.softmax(outputs.logits, dim=-1).cpu().numpy()

    return np.mean(chunk_probabilities, axis=0)


def predict_poet(text: str) -> tuple[str, float, str]:
    """Run all models and return the ensemble and per-model predictions."""
    if len(text.strip()) < 20:
        return "Text is too short. Provide at least 20 characters.", 0.0, ""

    runtime = load_runtime()
    probabilities = {
        name: model_probabilities(
            text,
            runtime.models[name],
            runtime.tokenizers[name],
        )
        for name in MODEL_REPOSITORIES
    }

    ensemble = weighted_average(probabilities, ENSEMBLE_WEIGHTS)
    author, confidence, accepted = select_prediction(
        ensemble,
        runtime.labels,
        CONFIDENCE_THRESHOLD,
    )

    details = []
    for name, values in probabilities.items():
        index = int(np.argmax(values))
        details.append(
            f"{name.title():12} {runtime.labels[index]:30} ({np.max(values):.1%})"
        )

    result = f"Predicted poet: {author}" if accepted else f"Low confidence; closest match: {author}"
    return result, confidence, "\n".join(details)


demo = gr.Interface(
    fn=predict_poet,
    inputs=gr.Textbox(
        lines=10,
        label="Poem text",
        placeholder="Paste at least a few lines of poetry...",
    ),
    outputs=[
        gr.Textbox(label="Ensemble result"),
        gr.Number(label="Confidence"),
        gr.Textbox(label="Individual model predictions", lines=6),
    ],
    title="Transformer Poet Attribution",
    description=(
        "Weighted ensemble of four transformer classifiers trained to identify "
        "42 classical poets. Scores below 50% are reported as low confidence."
    ),
    examples=[
        [
            "I wandered lonely as a cloud\n"
            "That floats on high o'er vales and hills,\n"
            "When all at once I saw a crowd,\n"
            "A host, of golden daffodils;"
        ],
        [
            "She walks in beauty, like the night\n"
            "Of cloudless climes and starry skies;\n"
            "And all that's best of dark and bright\n"
            "Meet in her aspect and her eyes;"
        ],
    ],
)


if __name__ == "__main__":
    demo.launch()
