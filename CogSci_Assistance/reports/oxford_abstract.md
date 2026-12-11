# Submission Abstract — *Oxford Intersections: AI in Society* (AI & Relationships Unit)

**Venue**: *Oxford Intersections: AI in Society* — AI & Relationships Unit (Oxford University Press)  
**Editors**: Rose Guingrich & Henry Shevlin  
**Submission**: 500-word abstract + CV to `airelationshipscfp@gmail.com` (Deadline: 31 December 2026; full manuscript 5,000–8,000 words due 30 March 2027)

---

## Title
**When Should an AI Assistant Intervene, Deliberate, or Stay Quiet? Adaptive Vigilance and Over-Reliance in Sustained Human–AI Relationships**

## Abstract (430 words; limit: 500)

As conversational AI systems transition from single-turn tools into sustained companions, emotional-support partners, and everyday assistants, a central design and ethical tension emerges: how should an AI decide when to respond immediately, when to deliberate over a user's history, and when to withhold intervention? Most deployed systems rely on static response policies or uncalibrated helpfulness, which can either miss acute user distress or foster unhealthy emotional over-reliance over repeated interactions.

In this paper, we present an empirical and computational investigation of **affect-adaptive assistance** using the **Malleable Perceptual-Cognitive System (MPCS)**—a dual-process cognitive architecture that routes each user interaction through either a fast reflexive safety gate or a slow, memory-grounded deliberative loop. Rather than treating every prompt identically, MPCS represents each turn as a partial, confidence-weighted multimodal percept (combining affective cues, conversational context, and interaction phase), retrieves similar past episodes with time decay, and adapts an internal **action threshold** (a computational analogue of vigilance and trust) from interaction outcomes.

We evaluate this architecture on a unified, real-world benchmark combining **ESConv** (emotional-support conversations with pre/post emotion intensity and empathy/relevance ratings) and **WildChat-1M** (longitudinal, multi-session user–LLM logs linked via anonymised user hashes). In ESConv, emotion-intensity reduction and seeker quality ratings provide self-reported wellbeing outcomes; in WildChat-1M, whether a user sends another turn is a weak engagement proxy under incomplete modality cues.

Our central question for human–AI relationships is whether **outcome-driven threshold adaptation serves users, or whether sustained positive feedback erodes vigilance and invites over-reliance**. We hypothesised that a stream of rewarding interactions would push the threshold down, making the assistant increasingly eager to act on affective disclosures.

Replaying 500 ESConv conversations (7,793 user turns) and 203 WildChat users (13,499 turns), we found no support for this. Compared with a static threshold, the adaptive one ended higher for 626 of 703 streams and lower for none, and on WildChat hesitation rose from 0% to 7.3% of turns (95% bootstrap CI 5.5–9.4). The direction follows from the update rule itself, which raises the threshold after any above-neutral outcome, and neither corpus records a below-neutral one. The lexicon-based safety gate fired on only 3 WildChat turns.

We discuss what this means for the design of companion AI, eldercare and workplace assistants: engagement logs contain no signal that an assistant has intervened too much, so whether adaptation protects or harms users depends on a design choice about what counts as feedback, and in which direction it moves the assistant. Making vigilance, memory influence and uncertainty inspectable, rather than hidden behind seamless fluency, offers a concrete way to examine that choice and to calibrate trust without encouraging misplaced intimacy.
