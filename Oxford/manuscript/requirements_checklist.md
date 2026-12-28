# Oxford Intersections: AI in Society, AI & Relationships unit: requirements and status

Source of the call: the message forwarded by the user (Rose Guingrich, section editor, 13 Nov 2026). Checked on 24 Dec 2026 against the
call page, https://philevents.org/event/show/156129.

## From the call (confirmed)

| Item | Requirement | Status |
|:---|:---|:---|
| Abstract | 500 words | `abstract.md`, 500 words with title, generated from result files: **ready for your review** |
| CV | required with the abstract | **yours to supply**; see `cv_notes.md` |
| Where | airelationshipscfp@gmail.com | send from your own account; nothing has been sent |
| Deadline | 31 December 2026 (time zone not stated in the message) | 10 days from 21 Dec; aim to send by 28 Dec |
| If accepted | 5,000-8,000 words, peer reviewed; final manuscript due 30 March 2027 | draft is ~4,100 words; budget in `manuscript_draft.md` |
| Fit | wellbeing, social robots, eldercare, friendship/romance ethics, regulation and design; any discipline, PhD students welcome | the draft touches wellbeing, companion robots (HRI CUES), eldercare context, design and regulation |

## Also on the call page

- **Manuscripts must be original and not published or under consideration elsewhere.** The CogSci 2027 paper must therefore be a
  different paper (Psych-101 model fit), not this one.
- Acceptance notices: 15 January 2027.
- Unit editors: Henry Shevlin and Rose Guingrich; general editor: Philipp Hacker.

## Not stated on the call page: ask the editors or check OUP's author guidelines

- File format of the abstract, title and keyword requirements, co-author rules, reference style, whether references count toward
  the article length, the deadline's time zone, and the policy on declaring AI assistance.

## Things only you can do or decide

1. Author list, affiliations, ORCID, corresponding author, and the CV (do not let a model write your CV facts).
2. Whether to name this work as a position/empirical paper; the call also welcomes non-philosophy submissions.
3. Whether to push the repository (nothing has been pushed) and which parts to make public. ESConv and LoCoMo are CC BY-NC
   4.0 and the NRC lexicon is non-commercial; the shared data files are listed in `Oxford/datasets/README.md`.
4. Ethics: the planned supporter study (Section 8) needs approval from your institution's ethics board before any data collection.
5. Dataset access that needs a person: EmoWOZ-CS form (https://lt3.ugent.be/resources/emowoz-cs-en-nl/) and the data-use
   agreement for the "Illusions of Intimacy" Reddit companion chats (contact the paper's authors).
6. Decide whether `oxford_abstract.md` (older version) and `oxford_abstract_v2_draft.md` should be replaced by `abstract.md`.
   The old drafts overstate the speed result; see "Corrections" below.

## Corrections you should know about

- Earlier abstract drafts said graph indexing is "about six times faster". That holds against an exhaustive dense scan (ESConv)
  only, and `abstract.md` no longer claims it. The speed question is now whether the router can avoid the query encoder: the
  hand-set MPCS rule cannot; a learned router does modestly on LongMemEval (replicated on 320 new questions) and negligibly on LoCoMo.
- The ESConv test split was touched once before a leak fix; see Section 5 of the draft.

## Before submission: checks

- [ ] Re-run `python Oxford/build_report.py`, `python Oxford/manuscript/build_abstract.py`, `python Oxford/manuscript/check_numbers.py`.
- [ ] Resolve the citations still open in `references_to_verify.md`.
- [x] Supporter-approval caveat checked: the ESConv paper does not say whether supporters saw the ratings, so the caveat stays.
- [ ] Read Sections 5.4 (threshold direction) and 5.5 (INTIMA probe): they are the claims most open to challenge.
- [ ] Confirm word counts: abstract at most 500; full article 5,000-8,000.
- [ ] Add a declaration on AI assistance if the publisher requires one.
