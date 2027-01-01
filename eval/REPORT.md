# Margin accuracy report

1 January 2027. Personal project.

Margin found the right passage for 23 of 24 questions, and declined all 6 questions its documents don't cover. With a small free model writing the answers, 19 of 24 were fully correct.

| Measure | Result |
|---|---|
| Right passage in the 4 sent to the model | 23 / 24 |
| Right passage ranked first | 15 / 24 |
| Answer fully correct (read by hand) | 19 / 24 |
| Said "I don't know" when the documents don't say | 6 / 6 |
| Correct answers that cite the right passage | 16 / 19 |

## How it was tested

- **Documents:** 15 files, about 57,000 words: 14 pages of the 18F / TTS staff handbook and the NIST AI Risk Management Framework PDF.
- **Questions:** 30, fixed before the first scored run. 24 have an answer in the documents and 6 do not.
- **Search score:** a question passes when a retrieved chunk contains the exact sentence holding the answer.
- **Answer score:** the script checks for key facts, then every answer was read against the key. The script alone gave 21 / 24. Reading lowered it to 19, because two answers held the right fact but ended with a wrong conclusion.
- **Model:** Llama 3.2 3B through Ollama, on a 2-core CPU, about 27 seconds an answer. Claude and OpenAI models were not tested.

## What went wrong

| Question | Problem | Cause |
|---|---|---|
| Annual leave after 7 years | Quoted 6 hours, concluded 8 | Model |
| Advanced sick leave, permanent staff | Said no limit was given; it is 240 hours | Model |
| Disabled veteran leave | Left out the 104 hours | Model |
| Benefits enrolment deadline | Gave 60 days, then contradicted it | Model |
| NIST review year | Said it didn't know | Search: the sentence was split, and the full passage ranked 11th |

In four of the five, the right passage was in front of the model. A stronger model is the first thing to try.

## Settings compared (search only)

| Settings | Right passage found |
|---|---|
| **800 characters, top 4 (default)** | **23 / 24** |
| 800 characters, top 6 or top 8 | 23 / 24 |
| 500 characters, top 6 | 21 / 24 |
| 1,200 characters, top 4 | 21 / 24 |
| 800 characters, top 4, all-mpnet-base-v2 | 22 / 24 |

With 24 questions, a gap of one or two is within noise. The defaults stay because nothing beat them.

## Limits

- 30 questions is a small test, and one author wrote both the questions and the key.
- Scanned files, large tables and other languages were not tested.
- Results on other documents will differ, so test on the real ones.

## Run it again

```bash
cd eval
python run_eval.py              # search only, no API key
python run_eval.py --answers    # also writes answers with the model in backend/.env
```

Each run overwrites `results.json`, including the hand-checked scores in it. Use `--out` to keep them.

## Sources

- [18F handbook](https://github.com/18F/handbook), commit `c220f93`, CC0 / US public domain
- [NIST AI 100-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf), US government publication
