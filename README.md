<p align="center">
  <picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/banner-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="docs/assets/banner-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" alt="llav by LLav Lab: decision models. A question in, a probability out. Software acts when it is confident and asks a person when it is not." width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-D43A12?style=flat-square" alt="License: Apache-2.0"></a>
  <a href="https://huggingface.co/llavapp/llav-4b"><img src="https://img.shields.io/badge/weights-llav%204B-141311?style=flat-square" alt="Weights: llav 4B on Hugging Face"></a>
  <a href="https://github.com/llavlab/llavrag"><img src="https://img.shields.io/badge/runs%20in-llavRAG-141311?style=flat-square" alt="Runs in llavRAG"></a>
  <a href="https://llav.app/llavrag#paper"><img src="https://img.shields.io/badge/paper-llavRAG%20v0.3-141311?style=flat-square" alt="Paper: llavRAG v0.3"></a>
</p>

<p align="center"><b>Decision models: a question in, a probability out.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="https://huggingface.co/llavapp/llav-4b">Weights</a> ·
  <a href="https://llav.app/llavrag#paper">Paper</a> ·
  <a href="https://llav.app">llav.app</a>
</p>

llav models return a probability for each question they are asked, not generated text, so software acts only when it
is confident. The open model, **llav 4B**, makes one kind of decision: *is this passage evidence that the question
needs?* It can also condition on the evidence found so far. llav 4B is the judge inside
[**llavRAG**](https://github.com/llavlab/llavrag), our open retrieval engine.

## Why llav

Most AI models answer with text. Software that has to act needs something else: a decision, and how sure the model
is. A llav model reads a situation and returns decisions, not prose, with a probability for each question. A program
can act on its own when the probability is high, ask a person when it is not, and keep every decision for review.

- **One probability per question.** `P(yes)` is read from the model's *no* and *yes* logits; nothing is generated, so
  there is no free text to parse.
- **Evidence-aware.** llav 4B can see the evidence found so far when it judges a new candidate. This is what lets
  llavRAG follow the evidence across rounds instead of ranking a single search.
- **Open weights.** llav 4B is released under Apache-2.0, fine-tuned from Qwen3-Reranker-4B, and runs on your own
  machine (MLX on Apple Silicon, PyTorch elsewhere).
- **Measured in the open.** The paper reports the method, the held-out test set, the training-data overlap and the
  limitations.

## What is available

| | what | licence | where |
|---|---|---|---|
| **llav 4B** | open decision-model weights, fine-tuned from Qwen3-Reranker-4B | Apache-2.0 | [huggingface.co/llavapp/llav-4b](https://huggingface.co/llavapp/llav-4b) |
| **llavRAG** | retrieval engine, CLI, Python API, MCP server and Agent Skill built on llav 4B | Apache-2.0 | [github.com/llavlab/llavrag](https://github.com/llavlab/llavrag) |
| **llav Pro** | our flagship decision model (managed API, waitlist) | | [llav.app](https://llav.app) |
| **Paper** | *llavRAG: Evidence-Conditioned Multi-Hop Retrieval with an Open 4B Decision Model* | | [llav.app/llavrag#paper](https://llav.app/llavrag#paper) |

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-llav-decides-dark.svg">
    <img src="docs/assets/how-llav-decides.svg" alt="How llav 4B decides: the question, the evidence found so far (optional, up to 10 passages) and one candidate passage go into llav 4B; out comes p = P(yes), the softmax of the no / yes logits at the last position, mapped with the Platt parameters in calib.json." width="720">
  </picture>
</p>

- **Input:** a question, optionally up to ten evidence passages already found, and one candidate passage (title and
  text). Inputs are truncated to 2,048 tokens.
- **Output:** `P(yes)`, the softmax over the model's *no* and *yes* logits at the last position. This is the model's
  probability that the candidate states a fact needed to answer the question.
- **Platt mapping:** the weights ship with a `calib.json` holding two Platt parameter pairs, one for requests without
  evidence and one for requests with evidence. Both were fitted on 30 MuSiQue training questions that the last
  training stage did not train on. Treat the mapped value as a ranking signal, and only roughly as a frequency on your
  own documents.
- **Language:** trained and evaluated on English.

The exact prompt and a minimal `transformers` example are in the
[model card](https://huggingface.co/llavapp/llav-4b).

## Results

These numbers come from the paper: llavRAG v0.3 with the open llav 4B as its only judge (the standard tier). They were
measured on *fresh-2*: 1,200 multi-hop test questions held out from our training and development (600 MuSiQue,
300 2WikiMultiHopQA and 300 HotpotQA questions), each set with its own closed corpus. The frozen system was run on it
once.

| setting | R@10 | AE@10 |
|---|---|---|
| llavRAG v0.3, llav 4B only, all 1,200 questions | 95.0 | 87.6 |
| llavRAG v0.3, llav 4B only, MuSiQue (600) | 91.0 | 77.2 |
| one pass: hybrid BM25 + dense pool ranked by the same llav 4B, all 1,200 questions | 83.9 | 63.5 |

R@10 is the share of a question's gold passages in the top 10, averaged over questions. AE@10 is the share of
questions with every gold passage in the top 10.

- **In-domain fine-tuning.** llav 4B is fine-tuned on the training splits of MuSiQue, HotpotQA and 2WikiMultiHopQA.
  The fresh-2 questions were excluded from all training data, but passages overlap (the MuSiQue questions come from
  MuSiQue's training split, and their gold passages occur in the fine-tuning data). The paper reports the overlap.
- **Compute.** llavRAG makes about 318 judgments per question here (per-dataset means 296-337, at most 390), about 3×
  the 100 of the one-pass row. With the same budget spent on one pass over a deeper hybrid pool, R@10 reaches 79.4
  on MuSiQue-f2 and 79.3 on 2WikiMultiHopQA-f2; the same loop with the untuned base Qwen3-Reranker-4B as judge
  reaches 77.3 on MuSiQue-f2 (paper, Table 9). Other off-the-shelf rerankers were not compared.
- **Scope.** The corpora hold 6,000 to 14,000 passages of English Wikipedia text, and the questions are public
  benchmark questions. Results on your own documents may differ. Method, protocol and limitations are in the paper.

## Part of the lla ecosystem

llav is the decision layer of the **lla ecosystem** from [LLav Lab](https://github.com/llavlab). llachat is the entry
point; llav, llavRAG and llav-memory are the open building blocks we are building it on, and each is usable on its
own.

| | what it is | status |
|---|---|---|
| **llav** | Decision models (this repository). They return decisions with a probability for each question, so software acts only when it is confident. | llav 4B: open weights, Apache-2.0. llav Pro, our flagship decision model (managed API, waitlist) |
| [**llavRAG**](https://github.com/llavlab/llavrag) | Open-source evidence retrieval. It follows the evidence over rounds, with each passage judged by llav with a probability you can audit, on your own machine. | open source, Apache-2.0 |
| **llav-memory** | Open-source long-term memory for agents. It remembers each user, updates and forgets, truly deletes on request, and runs locally. | Coming soon in December |
| **llachat** | The personal agent we are building on llav, llavRAG and llav-memory. | invite-only test, [llachat.com](https://llachat.com) |

## Quick start

The quickest way to use llav 4B is llavRAG. It indexes a folder of documents (PDF, DOCX, Markdown, HTML, text), runs a
multi-round search in which llav 4B judges every candidate, and returns the top passages with their probabilities and
sources.

```bash
uv tool install --python 3.12 llavrag
llavrag download                # fetch the model weights once (16 GB, sha256-checked)
llavrag index ./examples/docs   # the sample folder of the llavRAG repository, or your own folder
llavrag search "Who approves international travel for the team that runs Project Kestrel?"
```

`llavrag download` fetches llav 4B (pinned to one commit of
[huggingface.co/llavapp/llav-4b](https://huggingface.co/llavapp/llav-4b)) and the Qwen3-Embedding-4B embedder, and
checks every file's sha256.

## Usage

- **Command line, MCP server, Python API, Agent Skill.** All four come with llavRAG: `llavrag search` (with
  `--json --log-states` for every judgment and the state it was made under), `llavrag mcp` (a stdio MCP server with
  `search`, `get_passage` and `list_sources`), `from llavrag import Searcher`, and the `llavrag` Agent Skill for
  Claude Code and other agents that read Agent Skills. See the
  [llavRAG README](https://github.com/llavlab/llavrag#usage).
- **In your own pipeline.** Load the weights with `transformers` (or MLX) and score `(question, evidence, candidate)`
  triples as shown in the [model card](https://huggingface.co/llavapp/llav-4b). Rank candidates by the probability. In
  llavRAG, any callable `backend(state, questions) -> {question_id: probability}` can serve as the judge.
- **Legacy servers.** [`legacy/`](legacy/) keeps the serving code from the v0.4 research preview (MLX, NVIDIA,
  Hugging Face Inference Endpoints). It is unmaintained and has not been re-validated with llav 4B. The v0.4 weights
  were never published on Hugging Face; llav 4B is the first llav model with released weights.

## Hardware and speed

llav 4B is a 4B model, about 8 GB in fp16; llavRAG loads it next to a 4B embedder (16 GB of downloads in total). The
machines verified with llavRAG 0.3:

| hardware | backend and placement | search time per question |
|---|---|---|
| Apple M5 Max, 128 GB unified memory | MLX; llav 4B and the embedder both on the GPU (fp16) | about 13 s, median (12.9 s, p90 16.7 s): idle machine, cold caches, one question at a time, MuSiQue dev questions 0-49 with an 11,656-passage corpus, measured with the reference implementation of the llavRAG core, not the package itself |
| NVIDIA RTX 3060 12 GB (Linux under WSL2) | CUDA; llav 4B on the GPU (fp16), the embedder swapped onto the GPU for each query batch | about 65 s, median (64.9 s on 13 MuSiQue dev questions), most of it spent reloading the two models for the swap |

Each llavRAG question costs a few hundred llav 4B judgments, and the judge takes about 97% of search time. Details,
placement options and every measurement: [llavRAG, Hardware and speed](https://github.com/llavlab/llavrag#hardware-and-speed).

## Security

Please report vulnerabilities privately, not in a public issue: through GitHub's private vulnerability reporting
(the **Security** tab, then **Report a vulnerability**) or by email to llachat.co@gmail.com. Details:
[SECURITY.md](SECURITY.md). Reports about llavRAG belong in
[its repository](https://github.com/llavlab/llavrag/security).

llav 4B runs on your own machine. With llavRAG, nothing leaves it except the one-time model download, unless you point
llavRAG at a judge endpoint of your own.

## Limitations

- **One evaluated decision.** llav 4B is evaluated on one decision: whether a passage is evidence for a question.
  Other kinds of decisions are not evaluated, and decisions about people need qualified human review (see the
  model card's out-of-scope uses).
- **In-domain fine-tuning.** The results above are on public multi-hop benchmarks whose training splits llav 4B was
  fine-tuned on (test questions excluded, passages overlapping). Results on documents unlike Wikipedia may be lower.
- **Language.** Trained and evaluated on English.
- **Probabilities.** Read `p` as a strong ranking signal and only roughly as a frequency on your own documents.
- **Legacy code.** `legacy/` is unmaintained and has not been re-validated with llav 4B; llavRAG is the tested path.

## Repository layout

| path | what |
|---|---|
| `README.md` | this overview |
| `MODEL_CARD.md` | pointer to the llav 4B model card |
| `legacy/` | v0.4 research snapshot (serving code and evaluation utilities), unmaintained |
| `docs/assets/` | README images |
| `SECURITY.md`, `CONTRIBUTING.md` | how to report a vulnerability, how to contribute |
| `LICENSE` | Apache-2.0 |

## Citation

```bibtex
@misc{sing2026llavrag,
  title  = {llavRAG: Evidence-Conditioned Multi-Hop Retrieval with an Open 4B Decision Model},
  author = {Sing, Mengyi},
  year   = {2026},
  note   = {LLav Lab. Preprint v0.3.1},
  doi    = {10.5281/zenodo.24687037},
  url    = {https://doi.org/10.5281/zenodo.24687037}
}
```

## License

The code in this repository and the llav 4B weights are released under Apache-2.0. llav 4B is a fine-tune of
[Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) (Apache-2.0, Qwen team, Alibaba Cloud). The model
card lists the training datasets and their licences. The weights of llav Pro, our flagship decision model, are not
released.

## Contact

- Questions about llav 4B: [GitHub issues](https://github.com/llavlab/llav/issues) or the
  [model page](https://huggingface.co/llavapp/llav-4b)
- llavRAG install, indexing, search, MCP: [llavRAG issues](https://github.com/llavlab/llavrag/issues)
- Security reports: [SECURITY.md](SECURITY.md) (private, please)
- Everything else: [llachat.co@gmail.com](mailto:llachat.co@gmail.com) · [llav.app](https://llav.app)

<p align="center"><sub><b>LLav Lab</b> · <a href="https://llav.app">llav.app</a> · <a href="https://github.com/llavlab">github.com/llavlab</a> · <a href="https://huggingface.co/llavapp">huggingface.co/llavapp</a></sub></p>
