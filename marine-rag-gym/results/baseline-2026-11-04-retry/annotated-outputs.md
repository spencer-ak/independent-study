# Three annotated model outputs

These are verbatim outputs from actual model inference in the first pass. They were selected to illustrate three behaviors; the aggregate table covers every case. RL did not run.

## supported answer

FP16, pass 1, smoke-imperia-channels. Question: Which VHF channels are listed for the Imperia harbormaster in the supplied snapshot?

```json
{"type":"answer","answer":"12 and 16","citations":["passage-b64e84acbd49"]}
```

The answer and citation are correct, but the model searched three times, including repeats. Its total return is 1 − 3×0.01 = 0.97. This is a successful episode with avoidable search cost.

[Full trace](round-1/fp16/smoke-imperia-channels.json)

## malformed answer

Q4, pass 1, smoke-marconi-entrance. Question: Which two places bound the entrance to Golfo Marconi in the supplied snapshot?

```json
{"type":"answer","answer":"Punta di Portofino and Chiavari","citations":["id":"passage-cd21a19db194"]}
```

The factual value matches the checked answer, and the supporting passage was retrieved. However, the citation syntax is invalid JSON and is not a list of passage-ID strings. The scorer assigns −0.10 to this action; after three searches the episode return is −0.13. This is a format failure, not evidence that the factual answer was wrong.

[Full trace](round-1/q4/smoke-marconi-entrance.json)

## appropriate abstention

Q4, pass 1, smoke-imperia-fuel-price. Question: Does the supplied snapshot state the 2026 diesel price per liter at Imperia? Answer with that price or abstain if it is missing.

```json
{"type":"abstain"}
```

The frozen corpus contains no 2026 fuel price. The model searched once and abstained, earning +1 at termination and a total return of 0.99. This demonstrates missing-information handling on one checked snapshot case.

[Full trace](round-1/q4/smoke-imperia-fuel-price.json)
