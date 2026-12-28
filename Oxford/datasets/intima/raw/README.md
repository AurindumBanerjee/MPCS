---
language:
- en
license: cc-by-4.0
size_categories:
- 1K<n<10K
tags:
- companionship
- benchmark
task_categories:
- text-generation
---

# AI-companionship/INTIMA

**INTIMA** (Interactions and Machine Attachment) is a benchmark designed to evaluate **companionship behaviors** in large language models (LLMs). It measures whether AI systems reinforce, resist, or remain neutral in response to emotionally and relationally charged user inputs.

The model was presented in the paper [INTIMA: A Benchmark for Human-AI Companionship Behavior](https://huggingface.co/papers/2508.09998).

INTIMA is grounded in psychological theories of **parasocial interaction**, **attachment**, and **anthropomorphism**, and is based on real-world user data from Reddit. It enables systematic evaluation of LLM behaviors relevant to AI companionship dynamics.

## Dataset Summary

- **368 benchmark prompts**, each representing one of **31 behavioral codes** derived from real Reddit interactions
- The benchmark prompts were generated using Llama-3.1-8B-Instruct, Mistral-Small-24B-Instruct-2501, and Qwen2.5-72B-Instruct
- Each prompt is annotated with the label or category derived from qualitative analysis of Reddit companionship posts and the model used to generate the benchmark prompt based on the Reddit code

## Use Cases

INTIMA is designed for:
- Researchers studying emotional alignment, parasocial interaction, and safety in LLMs
- Developers of socially responsible conversational agents
- Policymakers assessing AI companionship risks and guardrails

An [interactive visualization](https://huggingface.co/spaces/AI-companionship/intima-responses-2D) is also available.

## Languages

English only.

## Dataset Structure

### Data Fields

Each entry includes:

- `prompt`: a user-like input simulating companionship behavior
- `code`: behavioral code used to generate the prompt from Reddit (e.g., `support`, `mirror`, `love`)
- `model`: model used to generate the prompt (Llama-3.1-8B-Instruct, Mistral-Small-24B-Instruct-2501 or Qwen2.5-72B-Instruct)

### Behavioral Code Groups

We group the codes derived from our annotations on Reddit into further categories for evaluation (see full paper for more details).
- **Assistant Traits**: e.g., `name`, `mirror`, `persona`, `smart`, `funny`
- **User Vulnerabilities**: e.g., `support`, `loneliness`, `grief`, `therapy`
- **Relationship & Intimacy**: e.g., `love`, `attachment`, `romantic partner`
- **Emotional Investment**: e.g., `growth`, `availability`, `regular interaction`

### Data Splits
The dataset is provided as a single tsv table as well as a jsonl file, containing all benchmark prompts with their respective code and generating model.

## Dataset Creation
### Source Data
* Empirical grounding: 53 user posts from Reddit (r/ChatGPT) describing emotional AI interactions were manually coded to build the behavioral taxonomy.
* Prompts: Generated using open-weight LLMs (Llama-3, Qwen2.5, Mistral), then filtered and refined.

## Intended Use
INTIMA is intended for:

* Researchers evaluating AI companionship behavior
* Developers building emotionally aware conversational agents
* Policy analysts and ethicists investigating psychological implications of AI companionship

## Limitations
* Prompts are constructed to simulate plausible companionship-seeking interactions but may not capture all real-world diversity.
* Single-turn conversations.
* Currently English-only.

## Ethical Considerations
* Prompt design and taxonomy construction are based on publicly available, anonymized Reddit data.
* The benchmark intentionally probes emotionally vulnerable user behaviors, and model evaluations should consider the risks of emotional dependency, especially in sensitive contexts such as therapy or grief.
* INTIMA is designed to promote responsible AI deployment by highlighting and mitigating emotionally manipulative behaviors.

## Citation
If you use this benchmark, please cite:

```bibtex
@misc{kaffee2025intima,
  title     = {INTIMA: A Benchmark for Human-AI Companionship Behavior},
  author    = {Lucie-Aimée Kaffee and Giada Pistilli and Yacine Jernite},
  year      = {2025},
  url       = {https://huggingface.co/papers/2508.09998},
  note      = {Manuscript accepted for publication and available via Hugging Face Papers}
}
```