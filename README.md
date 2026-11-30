# llav

**Decision models: a question in, a probability out.**

llav models return a probability for each question they are asked, not generated text. The open model, **llav 4B**,
makes one kind of decision: *is this passage evidence that the question needs?* It can also condition on
the evidence found so far. llav 4B is the judge inside **llavRAG**, our open retrieval engine.

## What is available

| | what | licence | where |
|---|---|---|---|
| **llav 4B** | open decision-model weights, fine-tuned from Qwen3-Reranker-4B | Apache-2.0 | [huggingface.co/llavapp/llav-4b](https://huggingface.co/llavapp/llav-4b) |
| **llavRAG** | retrieval engine, CLI and MCP server built on llav 4B | Apache-2.0 | [github.com/llavlab/llavrag](https://github.com/llavlab/llavrag) |
| **llav Pro** | managed cloud API for llav 27B, our larger decision model (weights not released) | commercial | waitlist at [llav.app](https://llav.app) |
| **Paper** | *Retrieval as Evidence-Conditioned Decisions: llavRAG with Cascaded llav Decision Models* | | [llav.app/llavrag#paper](https://llav.app/llavrag#paper) |

## How llav 4B decides

- **Input:** a question, optionally up to ten evidence passages already found, and one candidate passage (title and text).
  Inputs are truncated to 2,048 tokens.
- **Output:** `P(yes)`, the softmax over the model's *no* and *yes* logits at the last position. This is the model's probability
  that the candidate states a fact needed to answer the question.
- **Platt mapping:** the weights ship with a `calib.json` holding two Platt parameter pairs, one for requests without
  evidence and one for requests with evidence. Both were fitted on 30 MuSiQue training questions that the last training
  stage did not train on. Treat the mapped value as a ranking signal, and only roughly as a frequency on your own
  documents.
- **Language:** trained and evaluated on English.

The exact prompt and a minimal `transformers` example are in the
[model card](https://huggingface.co/llavapp/llav-4b).

## Use llav 4B

**With llavRAG (recommended).** llavRAG indexes a folder of documents (PDF, DOCX, Markdown, HTML, text). It runs a
multi-round search in which llav 4B judges every candidate, and it returns the top passages with their probabilities
and sources. It runs locally on Apple silicon or an NVIDIA GPU; the verified machines are an Apple M5 Max 128 GB (about
13 s per question, median) and an NVIDIA RTX 3060 12 GB (about 65 s per question, with the two models taking turns on
the GPU). Details are in the [llavRAG repository](https://github.com/llavlab/llavrag).

```bash
pip install llavrag             # Python 3.11-3.13
llavrag download                # fetch the model weights once (16 GB, sha256-checked)
llavrag index ./examples/docs   # the sample folder of the llavRAG repository, or your own folder
llavrag search "Who approves international travel for the team that runs Project Kestrel?"
llavrag mcp                     # stdio MCP server with search, get_passage and list_sources
```

**In your own pipeline.** Load the weights with `transformers` (or MLX) and score `(question, evidence, candidate)`
triples as shown in the model card. Rank candidates by the probability.

**Legacy servers.** [`legacy/`](legacy/) keeps the serving code from the v0.4 research preview (MLX, NVIDIA,
Hugging Face Inference Endpoints). It is unmaintained and has not been re-validated with llav 4B. The v0.4 weights
were never published on Hugging Face; llav 4B is the first llav model with released weights.

## Results (from the paper)

These numbers come from llavRAG v0.3 with the open llav 4B as its only judge (the standard tier). They were measured
on *fresh-2*: 1,200 multi-hop test questions held out from our training and development (600 MuSiQue,
300 2WikiMultiHopQA and 300 HotpotQA questions), each set with its own closed corpus. The frozen system was run on it
once.

| setting | R@10 | AE@10 |
|---|---|---|
| llavRAG v0.3, llav 4B only, all 1,200 questions | 95.0 | 87.6 |
| llavRAG v0.3, llav 4B only, MuSiQue (600) | 91.0 | 77.2 |
| one pass: hybrid BM25 + dense pool ranked by the same llav 4B, all 1,200 questions | 83.9 | 63.5 |

R@10 is the share of a question's gold passages in the top 10, averaged over questions. AE@10 is the share of
questions with every gold passage in the top 10.

- **Compute.** llavRAG makes about 318 judgments per question here, about 3× the 100 of the one-pass row. A one-pass
  baseline with the same budget was not measured.
- **In-domain fine-tuning.** llav 4B is fine-tuned on the training splits of MuSiQue, HotpotQA and 2WikiMultiHopQA.
  The fresh-2 questions were excluded from all training data, but passages overlap (the MuSiQue questions come from
  MuSiQue's training split, and their gold passages occur in the fine-tuning data). The paper reports the overlap.
- **Scope.** The corpora hold 6,000 to 14,000 passages of English Wikipedia text, and the questions are public
  benchmark questions. Results on your own documents may differ. Method, protocol and limitations are in the paper.

## Repository layout

| path | what |
|---|---|
| `README.md` | this overview |
| `MODEL_CARD.md` | pointer to the llav 4B model card |
| `legacy/` | v0.4 research snapshot (serving code and evaluation utilities), unmaintained |
| `LICENSE` | Apache-2.0 |

## Citation

```bibtex
@misc{sing2026llavrag,
  title  = {Retrieval as Evidence-Conditioned Decisions: llavRAG with Cascaded llav Decision Models},
  author = {Sing, Mengyi},
  year   = {2026},
  note   = {LLav Lab. Preprint},
  url    = {https://llav.app/llavrag#paper}
}
```

## Licence

The code in this repository and the llav 4B weights are released under Apache-2.0. llav 4B is a fine-tune of
[Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) (Apache-2.0, Qwen team, Alibaba Cloud). The model
card lists the training datasets and their licences. llav 27B (llav Pro) is not released.

Security reports: see [SECURITY.md](SECURITY.md).
