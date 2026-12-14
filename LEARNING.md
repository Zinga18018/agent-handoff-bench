# Learn evals and fine-tuning by rebuilding one project

Use one problem throughout: a research assistant reads a small document set and either answers with a source or says the evidence is missing. No framework, paid API, or GPU is needed for the first three sessions. Work in a branch and keep the reference implementation closed until after your first attempt.

## What an eval actually does

1. **Write a case.** Ask, “What is the refund deadline?” Attach a reference answer and the document ID that supports it. For a question the corpus cannot answer, label the expected action “abstain.”
2. **Run the system and keep the trace.** Save the retrieved document IDs, draft, verifier decision, final answer, and number of stage calls. You need these to tell a retrieval miss from a generation mistake.
3. **Grade outside the system.** A separate grader uses the case label; the verifier inside the system never sees it. For structured outputs, start with code checks such as exact value, expected cited document, and correct abstention. For open-ended claims, use a grounded rubric and check judge agreement with human labels before trusting the score.
4. **Compare paired results.** Run both versions on the same cases. Count false answers on unanswerable cases and correct, supported answers on answerable ones. Add latency or calls so a more expensive system has to earn its complexity. Inspect cases that flipped in each direction before interpreting the average.

An agent that always abstains can have zero unsupported answers and still be useless. Track both sides. A citation can be real and still fail to support the claim; don't equate the presence of a citation with correctness.

## Four focused sessions

| Session | Build it yourself | Done when |
| --- | --- | --- |
| 1. Score one output | Write 10 labeled examples, including missing evidence and a misleading near-match. Implement the scorer before looking at the reference. | A right answer, a wrong answer with a real citation, and an abstention get different grades. |
| 2. Add one handoff | Build retrieval + answering first. Add a verifier, with at most one retry or an abstention. | One trace shows which stage failed. Compare baseline, verifier only, and retry on identical cases. |
| 3. Freeze the comparison | Split by topic or source document, not random near-duplicate rows. Develop on one partition; reserve unseen cases written by someone else or independently sampled for final evaluation. | A command saves per-case results and fails on a meaningful regression. Add a small API or UI only after this works. |
| 4. Fine-tune a narrow behavior | Pick a behavior the baseline genuinely gets wrong, such as returning valid answer-or-abstain JSON. Collect approved examples only in the training partition. Train a LoRA adapter on a small instruction model when compute is available. | Compare base prompt, improved prompt, and improved prompt plus adapter with the same retrieved context and decoding settings, on the same locked cases. Report what improved and what regressed. |

**What fine-tuning does:** supervised fine-tuning (SFT) teaches a model to imitate example inputs and target outputs. LoRA trains a small set of adapter weights rather than updating the whole base model. It changes behavior; retrieval supplies facts. If the correct evidence never made it to the model, fix that before spending time on fine-tuning.

Keep train, dev, and test separate. Use train to fit, dev to choose settings, and test once to report. A checked-in demo test is reproducible, not blind; don't use it as your only evidence of generalization. Keep one run log with dataset revision, model and adapter, prompt revision, decoding settings, scores, and two failures. Start with one experiment in a 45-minute block: 10 minutes reproducing, 25 minutes implementing, and 10 minutes reading failure traces. Avoid cloud setup, orchestration frameworks, and GPUs until there's a real measurement you can't get without them.

References: [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices), [TRL supervised fine-tuning](https://huggingface.co/docs/trl/en/sft_trainer), and [PEFT integration in TRL](https://huggingface.co/docs/trl/main/peft_integration).
