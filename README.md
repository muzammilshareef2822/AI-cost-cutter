# Cutting LLM costs on a narrow task: a small fine-tuned model vs GPT-6 on Banking77

Many companies pay a large language model (LLM) per request to do narrow, repetitive jobs like
sorting customer messages into categories. This project measures whether a small model, trained on
the company's own labeled examples, can do that job better, faster and cheaper.

## Headline result

> On 500 Banking77 test messages, a 22-million-parameter model fine-tuned in 26 minutes on a laptop
> CPU reached **91.0% accuracy**, significantly above **GPT-6.2 Sol (85.0%, p = 0.0002)** and
> **GPT-6 Luna (83.0%, p < 0.0001)**, with **no API cost** and a **7 ms median response time**
> (vs about 0.9 s for the LLMs).

## Results (same 500 test messages)

| Model | Accuracy | Macro-F1 | API cost per 1,000 messages | Median latency |
|---|---|---|---|---|
| **Fine-tuned MiniLM-L6 (22M parameters)** | **91.0%** | **0.901** | **$0** | **7.3 ms** |
| TF-IDF + logistic regression baseline | 87.2% | 0.861 | $0 | 1.0 ms |
| GPT-6.2 Sol (zero-shot) | 85.0% | 0.820 | $1.086 | 919 ms |
| GPT-6 Luna (zero-shot) | 83.0% | 0.799 | $0.073 | 981 ms |

- On the full 3,080-message test set, the fine-tuned model scored **90.7%** vs **85.7%** for the baseline (p = 1.6 × 10⁻¹⁶).
- Significance: McNemar's exact test on paired predictions (the same messages for every model).
- LLM costs are calculated from the token counts each API call reported, at OpenAI standard-tier prices (December 2026).
- Latency is per message, one at a time. Small models ran on a laptop CPU; LLM times include the network round trip.

## Where the LLM cost comes from

- Each LLM request used about **448 input tokens**, and about **400** of them were the list of 77 category names, re-sent on every call. That list is roughly three-quarters of each GPT-6.2 Sol request's cost.
- GPT-6 Luna also used about **30 hidden reasoning tokens** per call, billed as output.
- A fine-tuned model learns the categories once, so it needs no instructions per request.

## Running cost and energy

| Measure | Value |
|---|---|
| Throughput | 203 messages/second (laptop CPU, batches of 64) |
| Energy | ≈ 0.039 Wh per 1,000 messages (CodeCarbon estimate) |
| Reference server | AWS c7i.large (2 vCPU), ≈ $65/month on-demand (December 2026) |
| Break-even vs GPT-6.2 Sol | ≈ 60,000 messages/month |
| Break-even vs GPT-6 Luna | ≈ 890,000 messages/month |

Below the break-even volume, paying per API call is cheaper than running a server.

## Tested and not recommended here: confidence-based LLM fallback

Sending the small model's low-confidence messages (11 to 26% of traffic) to an LLM gave **no significant
accuracy gain** (best: 91.6%, p = 0.61). On those hard messages, the LLMs were only about 63 to 68%
accurate, roughly the same as the small model. Many appear to be genuinely ambiguous. For low-confidence
cases, asking the customer a clarifying question or routing to a human is likely the better fallback.

## When this approach pays off, and when it doesn't

**Pays off:** narrow, repetitive classification; labeled examples are available; volume above the
break-even point; low latency or keeping data in-house matters.

**Doesn't pay off:** low volume (API calls are cheaper); open-ended tasks; no labeled data; categories
that are both rare and overlapping. For example, `virtual_card_not_working` stayed weak (recall 0.20),
because it had few training examples and its wording overlaps another category.

## Limitations

- The LLMs were zero-shot: they received category names only, with no example messages. Few-shot prompts might improve their accuracy, at a higher token cost.
- The flagship tier (GPT-6.2 Astra) was not tested.
- Banking77 is a public benchmark with a balanced test set; real traffic must be measured on its own data.
- The 500-message comparison has about ±3 percentage points of sampling uncertainty.
- Energy is an estimate (CodeCarbon on a Windows laptop, not a power meter). Server capacity was not benchmarked on the c7i.large. Prices change and were checked in December 2026.

## Method

1. **Data:** Banking77, 10,003 training and 3,080 test customer messages across 77 categories.
2. **Baseline:** TF-IDF (words and two-word phrases) with logistic regression.
3. **LLMs:** OpenAI Responses API; instructions plus the 77 category names; answers not matching a category counted as wrong. Every answer, token count, cost and latency is saved in `results/`.
4. **Fine-tuning:** `sentence-transformers/all-MiniLM-L6-v2` with a new 77-way classification head. 5 epochs, learning rate 1e-4 with linear decay, batch size 32, max length 64. 10% stratified validation split for all decisions; the test set was used once.
5. **Fallback:** simulated from saved predictions. Confidence thresholds were fixed using validation data before looking at test results, and every threshold tested is reported.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` in order (01 to 07). The data downloads automatically.
Notebook 03 makes paid API calls (about $0.60 for both 500-message runs): copy `.env.example` to `.env`
and add your `OPENAI_API_KEY`. Every other notebook is free.

## Repository structure

```
src/        reusable modules: data loading, evaluation, baseline, LLM client, fine-tuning
notebooks/  one notebook per step (01 explore to 07 measure)
results/    every measured number behind this README
```

## Credits

- Dataset: Banking77, from Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders" (PolyAI), licensed CC BY 4.0.
- Base model: `sentence-transformers/all-MiniLM-L6-v2`.

## Author

Mohammed Muzammil Shareef. Interested in what this approach could do for your own LLM workload? 
[LinkedIn](https://www.linkedin.com/in/muzammil-shareef)
[Gmail - muzamm2822@gmail.com]
