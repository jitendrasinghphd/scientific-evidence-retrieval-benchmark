"""Optional local inference. Use an empty cache to download verified ONNX files."""
import hashlib
from pathlib import Path
import sys
import urllib.request

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer
from verify import tasks, LABELS

FILES = {
    "tokenizer.json": "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335",
    "onnx/encoder_model_quantized.onnx": "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90",
    "onnx/decoder_model_quantized.onnx": "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216"
}


def fetch(cache):
    cache.mkdir(exist_ok=True)
    paths = []
    for source, digest in FILES.items():
        path = cache / Path(source).name
        if not path.exists():
            urllib.request.urlretrieve("https://huggingface.co/Xenova/flan-t5-small/resolve/main/"+source, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different checkpoint detected: {source}")
        paths.append(str(path))
    return paths


def run(cache):
    tok, enc, dec = fetch(cache)
    tokenizer = Tokenizer.from_file(tok)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    encoder, decoder = [ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
                        for path in (enc, dec)]

    choices = [tokenizer.encode(label).ids for label in LABELS]
    assert all(len(ids)==2 and ids[1]==1 for ids in choices)

    def answer(prompt):
        ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
        mask = np.ones_like(ids)
        hidden = encoder.run(None, {"input_ids":ids, "attention_mask":mask})[0]
        generated = [0]
        for _ in range(8):
            logits = decoder.run(["logits"], {"input_ids":np.array([generated], dtype=np.int64),
                                 "encoder_hidden_states":hidden, "encoder_attention_mask":mask})[0]
            if len(generated) == 1:
                constrained = LABELS[int(logits[0,-1,[item[0] for item in choices]].argmax())]
            token = int(logits[0,-1].argmax())
            if token == 1:
                break
            generated.append(token)
        return tokenizer.decode(generated[1:]), constrained

    answers = {}
    records = []
    for row in tasks():
        prompt = row["prompt"]
        if prompt not in answers:
            answers[prompt] = answer(prompt)
        response, constrained = answers[prompt]
        records.append(dict(**row, response=response, constrained=constrained))
    pd.DataFrame(records).to_csv("responses.csv", index=False)
    print(len(answers), "distinct prompts")


if __name__ == "__main__":
    run(Path(sys.argv[1] if len(sys.argv)>1 else "flan-cache"))
