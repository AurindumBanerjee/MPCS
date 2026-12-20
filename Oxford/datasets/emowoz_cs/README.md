# EmoWOZ-CS (customer-service dialogues with emotion and response-strategy labels)

Status: **not downloaded: access needs a request form that only the researcher can fill in.**

| | |
|---|---|
| What it is | 2,148 Wizard-of-Oz customer-service chats (Dutch and English); customer turns carry emotion, valence, arousal, dominance; operator turns carry response strategies |
| Paper | Labat, Demeester, Hoste, arXiv 2511.21909 (verify the citation before use) |
| Where | https://lt3.ugent.be/resources/emowoz-cs-en-nl/ (download form and a "request access" option) |
| Licence | not stated on the page; check the terms the form presents |
| Why it matters | It has the same structure as ESConv (affect labels plus the helper's strategy per turn), so it would show whether the pipeline carries over to a non-support domain |

What to do: fill in the form yourself, save the English files under `raw/`, and tell me. The adapter would reuse
`CogSci_Assistance/esconv_bench/` (benchmark, KG, engine, evaluation) with the strategy set swapped.
Nothing has been run on this dataset.
