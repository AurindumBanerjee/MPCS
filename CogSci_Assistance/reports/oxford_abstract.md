# Submission Abstract — *Oxford Intersections: AI in Society* (AI & Relationships Unit)

**Venue**: *Oxford Intersections: AI in Society* — AI & Relationships Unit (Oxford University Press)  
**Editors**: Rose Guingrich & Henry Shevlin  
**Submission**: 500-word abstract + CV to `airelationshipscfp@gmail.com` (Deadline: 31 December 2026; full manuscript 5,000–8,000 words due 30 March 2027)

---

## Title
**Supporting the Supporter: Inspectable Memory, Adaptive Caution and Over-Reliance in AI-Assisted Emotional Support**

## Abstract (419 words; limit: 500)

As conversational AI enters emotional support and care, much attention goes to systems that talk to people directly and decide for themselves what to do. We study a different role: a **support tool** for the human who is giving support, such as a peer supporter, counsellor or carer. The problem is not to replace that person's judgment but to inform it. Faced with a new moment in an ongoing relationship, they need to recall comparable past moments, see which responses were followed by good or poor outcomes, notice warning signs, and know when the evidence is too thin to suggest anything.

We present the **Malleable Perceptual-Cognitive System (MPCS)** as such a tool. It describes each turn using whatever is available (affective cues, conversational context, interaction phase), retrieves similar past episodes with their outcomes, offers candidate response stances with the evidence behind each, raises a flag through simple safety rules, and falls back to its least committal suggestion, listening, when no option clears a confidence threshold. That threshold adapts to feedback. The person decides.

We build the evidence base from two public corpora. **ESConv** supplies supported conversations in which each seeker rated the change in their emotion and the supporter's empathy and relevance. **WildChat-1M** supplies histories of returning users, with whether they sent another turn as a weak engagement signal.

A support tool that learns from feedback raises a relational risk: sustained positive feedback might make it ever more forthcoming, and the supporter ever more reliant on it. We tested the first half of this. Replaying 500 ESConv conversations (7,793 user turns) and 203 WildChat users (13,499 turns), we found no support for it. Compared with a fixed threshold, the adaptive one ended higher for 626 of 703 histories and lower for none, and on WildChat the tool withheld a confident suggestion on 7.3% of turns rather than 0% (95% bootstrap CI 5.5–9.4). The direction follows from the update rule itself, which raises the threshold after any above-neutral outcome, and neither corpus records a below-neutral one. The safety rules fired on only 3 WildChat turns.

These are tests of the tool's behaviour, not of its helpfulness: we have not studied supporters using it, and so cannot say whether its suggestions or precedents improve their decisions or how far they would rely on them. We discuss what a support tool in intimate settings owes its users: evidence they can inspect, silence it can explain, and feedback signals able to record that a suggestion was unwanted, which engagement logs do not supply.
