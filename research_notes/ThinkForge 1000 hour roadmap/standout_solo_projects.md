# Solo / very-low-budget ML projects that earned recognition, and what made them stand out (state as of 13 Dec 2026)

Verification labels used on every finding:
- **[P]** = I fetched the primary page (repo README, author's post, official program/venue page) and the claim is on it.
- **[S]** = claim comes from a search-result summary or a secondary source (news, wiki, aggregator); not checked against the primary page.
- **[C]** = sources conflict; both values given.
- Anything I could not source is in the Gaps list of that section and marked UNVERIFIED. Nothing in Gaps should be reported as fact.

Star counts are snapshots taken on 13 Dec 2026 from the GitHub page unless stated.

---

## 1. Case studies: individual or small-team projects in LLM engineering, their compute cost, and why they landed

### Takeaway
The closest comparables to ThinkForge (TinyZero, nano-aha-moment, GRPO-Zero, Tina, Open-RS) all landed on one of two hooks: a headline cost number tied to a recognisable result ("< $30", "$9", "$42"), or radical minimalism (single file, no `transformers`/vLLM dependency). The "minimal GRPO trainer on Countdown" niche is already occupied three times over, and most of these projects came from PhD students or lab groups, not unaffiliated individuals.

### Cited Findings

**A. The GRPO / "R1-Zero on a budget" lineage (direct comparables)**

- **TinyZero** — [P] 13.3k stars, 1.6k forks. Authors in the citation block: Jiayi Pan, Junjie Zhang, Xingyao Wang, Lifan Yuan, Hao Peng, Alane Suhr. Described as "a reproduction of DeepSeek R1 Zero in countdown and multiplication tasks." Built on veRL ("We built upon veRL"). Cost hook: "experience the Aha moment yourself for < $30" (no cost breakdown given). Models: Qwen2.5-0.5B and 3B; the README reports a negative result for 0.5B ("we know it fails to learn reasoning"). No benchmark numbers, only qualitative claims plus a linked W&B log. Status: "This repo is no longer actively maintained." — [TinyZero README](https://github.com/Jiayi-Pan/TinyZero)
- TinyZero timing and author status — [S] Announced in an X thread by Jiayi Pan dated 24 Jan 2025 (days after DeepSeek R1). Press coverage describes Pan as a Berkeley PhD student who led the work; Pan also said validating on general reasoning would cost well over $30. Covered by Tom's Hardware, AOL, Futurism, BGR and others. — [thread archive](https://threadreaderapp.com/thread/1882839370505621655); [AOL](https://www.aol.com/news/deepseek-ai-replicated-just-30-122932284.html); [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/ai-research-team-claims-to-reproduce-deepseek-core-technologies-for-usd30-relatively-small-r1-zero-model-has-remarkable-problem-solving-abilities)
- **nano-aha-moment** — [P] 651 stars, 60 forks, 98 commits. Authors: Amirhossein Kazemnejad, Milad Aghajohari, Alessandro Sordoni, Aaron Courville, Siva Reddy (McGill-NLP org; individual roles not stated on the page). Tagline: "Single File, Single GPU, From Scratch, Efficient, Full Parameter Tuning library for 'RL for LLMs'"; "No RL Library". "Inspired by TinyZero and Mini-R1", aiming to be "much simpler, cleaner, and faster". Hardware: "Single 80G GPU (and also multi-GPU)", 3B base model; compute from a Lambda research grant. Result: "~60% Accuracy on CountDown Task". Ships a two-part YouTube lecture and a BibTeX entry. Training time not stated. — [nano-aha-moment README](https://github.com/McGill-NLP/nano-aha-moment)
- **GRPO-Zero** (ThinkForge's upstream) — [P] 1.9k stars, 101 forks, 16 commits, 8 open issues, 2 open PRs, Apache-2.0. Owner account "policy-gradient"; no individual author named on the page. Acknowledges DeepSeekMath, DAPO, TinyZero, nano-aha-moment, Qwen2.5. Hook: depends only on `tokenizers` and `pytorch` — "No `transformers` and `vLLM` dependencies!". Compute: single A40, "a few hours to get good results", A40 quoted at "$0.44 per hour" on RunPod; 24GB option offloads optimizer to CPU. Model Qwen2.5-3B-Instruct on Countdown; reward 0.1 for format + 1 for correct answer. **The README reports no quantitative results or training curves.** — [GRPO-Zero README](https://github.com/policy-gradient/GRPO-Zero)
- GRPO-Zero star count — [C] 1.9k on GitHub (fetched) vs 1,850 on a third-party aggregator; consistent to rounding. — [GitHub](https://github.com/policy-gradient/GRPO-Zero); [ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2Fpolicy-gradient%2FGRPO-Zero)
- **Tina: Tiny Reasoning Models via LoRA** — [S] Authors Shangshang Wang, Julian Asilis, Ömer Faruk Akgül, Enes Burak Bilgin, Ollie Liu, Willie Neiswanger. arXiv 2504.15777, submitted 22 Apr 2025; appeared at ICLR 2026. LoRA during GRPO-style RL on DeepSeek-R1-Distill-Qwen-1.5B. Best model: >20% reasoning gain, 43.33% Pass@1 on AIME24 at $9 post-training + evaluation cost ("260x reduction"). All code, logs, weights and checkpoints released. — [arXiv](https://arxiv.org/abs/2504.15777); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009721)
- Tina total reproduction cost — [C] $526 (arXiv v1) vs $798 including ablations and evaluations (ICLR version). — [arXiv v1](https://arxiv.org/html/2504.15777v1); [OpenReview PDF](https://openreview.net/pdf/6ba2f88b88f5418ea38e8e2d49f60b4e0e9edee4.pdf)
- **Open-RS ("RL for Reasoning in Small LLMs: What Works and What Doesn't")** — [P] Two authors, Quy-Anh Dang and Chris Ngo (affiliations not on the arXiv page). arXiv 2503.16219, v1 20 Mar 2025, v2 20 Jan 2026; no venue listed. GRPO on DeepSeek-R1-Distill-Qwen-1.5B, ~7,000 samples, 4x A40 within 24 hours, training cost $42. AMC23 63% -> 80%; AIME24 46.7%. Reports failure modes too (instability and length constraints with prolonged training). Code/data at knoveleng/open-rs. — [arXiv 2503.16219](https://arxiv.org/abs/2503.16219)
- Student theses in the same niche — [S] A University of Groningen bachelor's thesis ("No Supervision, No Problem: Pure Reinforcement Learning Improves Mathematical Reasoning in Small Language Models") applies GRPO to four Qwen variants; a 2026 UCLA master's thesis presents a GRPO pipeline adapted to small models. Neither showed evidence of a venue or award in search results. — [Groningen thesis](https://fse.studenttheses.ub.rug.nl/36470/1/bAI2025SteringaQE.pdf); [UCLA thesis](https://escholarship.org/uc/item/5xj0h9xd)
- Critical follow-up literature exists that a new GRPO project must engage with — [S] "Understanding R1-Zero-Like Training: A Critical Perspective" (arXiv 2503.20783) and the Sea AI Lab pilot study "There May Not be Aha Moment in R1-Zero-like Training". — [arXiv 2503.20783](https://arxiv.org/html/2503.20783v2); [SAIL blog](https://sail.sea.com/blog/articles/62)

**B. Solo engineering projects that became infrastructure**

- **llama.cpp (Georgi Gerganov)** — [S, Wikipedia] Started GGML ("a C library implementing tensor algebra") late Sep 2022; previously built whisper.cpp. llama.cpp initial release 10 Mar 2023, inference in "pure C/C++ with no dependencies", designed to run on CPU. GGUF format introduced Aug 2023. "more than 109,000 stars on GitHub" as of May 2026. ggml.ai "joined Hugging Face" on 20 Feb 2026. — [Wikipedia: Llama.cpp](https://en.wikipedia.org/wiki/Llama.cpp)
- llama.cpp funding and outcome — [S] ggml.ai was founded in 2023, backed by Nat Friedman and Daniel Gross (pre-seed, June 2023); Simon Willison reports the team continues full-time on llama.cpp after joining Hugging Face. A $250k figure on Dealroom is not corroborated. — [Simon Willison, 20 Feb 2026](https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/); [Dealroom](https://app.dealroom.co/companies/ggml_ai)
- llama.cpp origin story — [S] The project began about a week after LLaMA weights leaked; the "one evening hack" framing was found only in an opinion blog, not a primary source. — [Wikipedia mirror](https://www.wikiwand.com/en/articles/Llama.cpp)
- **tinygrad (George Hotz)** — [S] Started 17 Oct 2020 as a minimal framework with readable source, initially a side project. tiny corp founded 5 Nov 2022; Hotz's own post announced a $5.1M raise in May 2023 (CB Insights lists $5M). Hotz was already a well-known founder, so this is not a "student" case. — [Hotz blog](https://geohot.github.io/blog/jekyll/update/2023/05/24/the-tiny-corp-raised-5M.html); [aiwiki](https://aiwiki.ai/wiki/tinygrad)
- **Unsloth (Daniel and Michael Han)** — [S] Two brothers; launch post "Introducing Unsloth - 30x faster AI training" dated 30 Nov 2023; grew out of their earlier HyperLearn library; started as an open-source side project for faster single-GPU fine-tuning; joined Y Combinator S24. — [YC profile](https://www.ycombinator.com/companies/unsloth-ai); [LSVP](https://lsvp.com/company/unsloth/)
- **nanochat (Andrej Karpathy)** — [P] 61.3k stars, 8.6k forks. Title: "The best ChatGPT that $100 can buy." Trains a GPT-2-capability model "for only $48 (~2 hours of 8XH100 GPU node)", "closer to ~$15" on spot. Self-described as "the simplest experimental harness for training LLMs" and "a single, cohesive, minimal, readable, hackable, maximally-forkable 'strong baseline' codebase"; goal is micro models "on budgets of < $1000 dollars". Contribution policy: "Current AI policy: disclosure" — PRs must declare parts with substantial LLM contribution. Karpathy is a famous author, so the audience effect is not transferable; the design principles are. — [nanochat README](https://github.com/karpathy/nanochat)

**C. Speed/efficiency research on tiny budgets**

- **Keller Jordan: Muon optimizer + modded-nanogpt speedrun** — [P] Blog post (no paper) introducing Muon, "an optimizer for 2D parameters of neural network hidden layers." Claims: CIFAR-10 94% speed record improved "from 3.3 to 2.6 A100-seconds"; 1.35x faster NanoGPT speedrun to 3.28 val loss; 1.5B model to GPT-2 XL HellaSwag level in 10 8xH100-hours vs 13.3 for AdamW. A collaborator "provided the majority of the necessary capital (in H100-hours)". The post argues the optimizer literature is full of methods that only beat undertuned baselines, and that evidence should be "success in a competitive training task". — [Muon post](https://kellerjordan.github.io/posts/muon/)
- Muon recognition — [S] Published Dec 2024 as a blog post rather than a paper; secondary sources say Jordan joined OpenAI around that time (no primary announcement found). A later formal paper by the Kimi/Moonshot team, "Muon is Scalable for LLM Training" (arXiv 2505.02222), scaled it to LLM pretraining; PyTorch's blog covers using Muon with DeepSpeed. — [Moonshot paper](https://arxiv.org/pdf/2505.02222); [PyTorch blog](https://pytorch.org/blog/using-muon-optimizer-with-deepspeed/); [third-party explainer](https://jaisidhsingh.github.io/blog/2026/muon/)
- modded-nanogpt — [S] Now reaches the 3.28 loss target in under 75 seconds on 8xH100; code descends from llm.c's PyTorch trainer, itself from nanoGPT; a community of record-setters formed around it. — [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt); [LessWrong write-up](https://www.lesswrong.com/posts/j3gp8tebQiFJqzBgg/how-the-nanogpt-speedrun-wr-dropped-by-20-in-3-months)

**D. Small-model research**

- **TinyStories (Ronen Eldan, Yuanzhi Li; Microsoft Research)** — [S] arXiv 2305.07759. Synthetic dataset of stories using a 3-4-year-old vocabulary, generated with GPT-3.5/4; models below 10M parameters or with one transformer block still produce fluent text; training "can typically be done in less than a day on a single GPU"; introduced GPT-4-as-grader evaluation. Covered by Quanta Magazine. Later work disputes the explanation (readability may not be the key factor). Authors were established researchers, not students. — [arXiv](https://arxiv.org/abs/2305.07759); [Quanta](https://www.quantamagazine.org/tiny-language-models-thrive-with-gpt-4-as-a-teacher-20231005/); [critique](https://arxiv.org/html/2510.13915v1)

**E. ARC Prize 2025 (individuals and tiny models winning paper awards)**

- [P] Paper Award 1st, $50k: A. Jolicoeur-Martineau, "Less is More: Recursive Reasoning with Tiny Networks" (Tiny Recursive Model, ~7M parameters, builds on the Hierarchical Reasoning Model; ~45% ARC-AGI-1, 8% ARC-AGI-2). Single listed author. — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] Paper Award 3rd, $5k: I. Liao & A. Gu, "ARC-AGI Without Pretraining" (CompressARC: ~76K parameters, no pretraining or dataset, ~20% on ARC-AGI-1 eval, about 20 minutes per puzzle on one RTX 4070). — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] Kaggle track: 4th ("Lonnie", 6.67%, built on the 2024 first-place baseline) and 5th (G. Barbadillo, 6.53%) each won $5k and appear to be individuals; top three were teams (NVARC 24.03%, $25k). Runner-up paper prizes of $2.5k went to, among others, J. Berman and E. Pang (single names listed). — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] Organisers state "all ARC Prize 2025 winning solutions and papers are open-source" and highlight that the networks "are extremely small for their relative ARC-AGI performance". 1,455 teams, 15,154 entries. — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis); [technical report](https://arxiv.org/abs/2601.10904)

### Inferences
- Common features across the cases that landed: (1) a one-line, checkable claim with a number (cost, seconds, parameters, dependency count); (2) timing within days-weeks of a wave of interest (TinyZero came out within about a week of R1; llama.cpp about a week after the LLaMA leak); (3) reproducibility by a stranger in an afternoon; (4) a teaching artefact attached (nano-aha-moment's lectures, Karpathy's READMEs); (5) negative results stated plainly (TinyZero 0.5B fails; Open-RS instability).
- The specific opening GRPO-Zero leaves: it has 1.9k stars but publishes **no quantitative results**. A fork that adds measured curves, seeds, baselines and cost-per-result fills a real gap in the upstream; a fork that is "another minimal GRPO trainer" does not.
- "Minimal Countdown GRPO trainer" is saturated (TinyZero 13.3k, GRPO-Zero 1.9k, nano-aha-moment 651 stars). Star counts fall steeply with arrival order, which suggests novelty of the hook matters more than code quality.
- Affiliation matters: TinyZero, nano-aha-moment, Tina and TinyStories came from PhD students or research groups; the truly unaffiliated solo successes here (llama.cpp, Unsloth, Muon) were efficiency engineering with benchmarks, not new science.
- A $50-150 budget is realistic for this niche: GRPO-Zero's default is a few hours on a $0.44/h A40 (roughly $1-3 per run), Open-RS trained for $42, Tina's best model cost $9. The constraint is the number of seeds and ablations, not a single run (Tina's full ablation suite cost $526-798).

### Gaps
- UNVERIFIED: time invested for any of these projects. No source gave hours.
- UNVERIFIED: identity of the GRPO-Zero author, and whether GRPO-Zero led to any job, paper or citation outcome for them.
- UNVERIFIED: Jiayi Pan's later outcomes attributable to TinyZero; Keller Jordan's OpenAI hire rests on secondary sources only.
- No reliable sources found on ExLlamaV2 (turboderp), MLX community ports, minGPT-style reimplementations, llm.c, or tinygrad's early compute cost; searches returned nothing usable.
- No documented Kaggle solo winner with a small-compute LLM solution and a resulting job outcome was found; the 2025 LLM/reasoning competitions surfaced were won by NVIDIA teams.
- No independent-interpretability case study (e.g. a MATS scholar's solo project with costs and outcome) was verified in this pass.
- The "$30" TinyZero figure and "$42"/"$9" figures are authors' own claims; no independent audit found.

---

## 2. Which contribution types get recognised when compute is small, and any evidence ranking them

### Takeaway
No survey ranking contribution types was found. The evidence is individual statements: a hiring manager says insightful blog posts and non-trivial open-source contributions are rare among candidates; a DeepMind team lead says completed end-to-end projects shared publicly are the best signal; and ARC Prize/MLRC organisers explicitly reward small models, open source, and negative results.

### Cited Findings
- [P] Nathan Lambert (Interconnects, 11 Dec 2026, adapted from a NeurIPS 2026 "New in ML" workshop talk): there are "remarkably few job candidates who have written more than 2 blog posts I find insightful" or with real, non-trivial contributions to open-source ML libraries. — [Interconnects](https://interconnects.ai/p/advice-for-new-people-in-ml)
- [P] Lambert: "Open source contributions get you exposure to relevant people," but "they are not a cheat code." "Good work doesn't give you the right to being noticed, but it gives you drastically better odds." "Getting noticed is random and has very large error bars." — [Interconnects](https://interconnects.ai/p/advice-for-new-people-in-ml)
- [P] Neel Nanda (Google DeepMind mech-interp lead): "A track record of completing end-to-end projects is the best signal." "public research output is your best credential"; "It's very clear and concrete proof that you are competent, can execute on research and do interesting things." — [How To Become A Mechanistic Interpretability Researcher](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda on engineering: "One of the most common reasons we don't hire seemingly promising researchers onto my team is because they lack sufficiently strong engineering skills." Candidates should "provide compelling, hard-to-fake evidence of your skills." — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Keller Jordan on why benchmarked speed results are credible: the optimizer literature has many methods that beat only poorly tuned baselines; new methods should show "success in a competitive training task." — [Muon post](https://kellerjordan.github.io/posts/muon/)
- [P] MLRC 2026 (NeurIPS track): "negative results and partial failures to reproduce are as valuable as confirmations". Eligible types: reproductions/replications of specific claims, generalizability studies, meta-reproducibility studies, methods and tools for reproducibility, AI-assisted reproducibility, reproducibility of AI systems and agents. — [NeurIPS blog, 4 May 2026](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/)
- [P] ARC Prize organisers single out tiny networks (7M and 76K parameters) and require open source for prizes. — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] Karpathy positions nanochat as a "strong baseline" harness for micro models "on budgets of < $1000", i.e. an invitation for small-budget improvements measured against a fixed baseline. — [nanochat README](https://github.com/karpathy/nanochat)

### Inferences
- An evidence-based ordering for this reader, from the cases in section 1 (my ranking, not a sourced one): (a) measured efficiency/cost results against a known baseline (Muon, Unsloth, llama.cpp, Tina, Open-RS); (b) rigorous small-scale reproduction with ablations and honest negatives, routed to TMLR/MLRC; (c) minimal, teachable reimplementation with a lecture or write-up (nano-aha-moment), which is now crowded for GRPO; (d) tooling others adopt, which needs sustained maintenance; (e) a new benchmark or environment, which is only valuable if others use it.
- For graduate admissions specifically, the transferable signal is "hard-to-fake evidence": a finished artefact with numbers, a write-up a professor can skim in two minutes, and ideally a third-party validation (merged PR, accepted workshop/TMLR paper, citation by another repo).
- Two or more genuinely insightful write-ups already puts a candidate in a small minority, per Lambert's statement; this is cheap relative to 1,000 hours.

### Gaps
- No survey, dataset or admissions-committee statement ranking contribution types was found. The ranking above is inference.
- No statement from US CS PhD admissions faculty on how they weigh solo open-source projects versus publications was collected in this pass.
- Lambert's and Nanda's statements concern industry/research hiring, not MS/PhD admissions; transfer to admissions is assumed, not sourced.

---

## 3. What well-known researchers advise independent or student researchers to do with limited compute

### Takeaway
The verified advice converges on: learn the minimum, start small projects fast, time-box in 1-2 week sprints, be sceptical of your own positive results, and write up publicly. Only Nanda and Lambert were verified from primary pages; Karpathy is second-hand; Schulman, Olah, Howard, Rush and Beyer could not be verified.

### Cited Findings
- [P] Nanda, structure: "Learn the minimum viable basics, then do research." "Move on after a month. Don't expect to feel 'done'". "You want to do a series of ~1-5 day mini-projects, for maybe 2-4 weeks." "Work in 1-2 week sprints, post-mortem after each, pivot to another project unless it's going great". "If you've learned nothing in 2 hours, pivot to another approach." — [Alignment Forum](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda, rigour: "The default state of the world is that your research is false, because doing research is hard." "A common mistake is to grasp at straws to find a 'positive' result". "Generally, most true results are not exciting, but a fair amount of false results are." "A common mistake is for people to try to show a technique works by demonstrating it gets 'decent' results". — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda, compute: "you don't need too much compute"; "You can start with Google Colab to get started fast, but it'll be very constraining to use long-term."; the guide's summary calls mech interp learnable alone "with short feedback loops and modest compute". — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda, publishing bar: "people generally overestimate the bar for arxiv or workshop papers"; "Generally, your research will not matter if no one reads it." — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda, outreach: "Reach out to researchers who'll have time, not the most famous"; "email first authors of papers, not fancy last authors."; "Don't email someone you've never interacted with before asking if they want to kind of officially mentor you"; "Assume the reader will stop reading at any moment, so put your most critical and impressive information first." — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Nanda on PhDs: "The key thing that matters is mentorship, being in an environment where you are working with a better researcher"; "A common mistake is optimising for the most prestigious and famous supervisor"; "For a PhD, try to speak to your potential supervisor's students in a private setting." He also notes the opportunity cost of a PhD is "immense". — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Lambert: "You need to learn obsessively, in a narrow niche to start." "Learning is more important early in a career than having a ton of outputs." "Cold emailing as a skill is rarely taught and is very underutilized." "I get hundreds of emails a week and get very few high effort, human written emails." "AI agents are changing the calculus of getting noticed."; this "is decreasing the viability of the cold email, but I think it's far from dead." — [Interconnects](https://interconnects.ai/p/advice-for-new-people-in-ml)
- [P] Lambert, timelines: "It tends to take months of independent study to know enough..." to send a good research email, make a meaningful open-source contribution or write a good blog post; "it may still take 6-12 months to get noticed and get an opportunity."; "Expect to have to keep trying well longer than you expected." — [Interconnects](https://interconnects.ai/p/advice-for-new-people-in-ml)
- [S] Karpathy (2020 tweet, quoted via secondary blogs; original not retrieved): "iteratively take on concrete projects and accomplish them depth-wise, learning on demand (i.e. don't learn bottom up breadth wise)"; teach/summarise what you learn in your own words; compare yourself only to your past self. — [secondary quote](https://moloxiao.github.io/posts/2025-07-08-how-to-become-an-expert-in-any-field); [Karpathy fave-tweets page](https://karpathy.ai/tweets.html)

### Inferences
- Nanda's sprint structure and Lambert's 6-12 month "time to get noticed" imply a 1,000-hour plan should produce its first public result within the first 100-150 hours, not at hour 900.
- Lambert's "narrow niche" advice supports staying inside RL-for-small-LLMs rather than broadening ThinkForge into a general framework.
- AI-written cold emails and AI-written code are now discounted by gatekeepers (Lambert's inbox comment; nanochat's disclosure rule; ICLR blogposts' human-writing rule in section 6). Hand-written, specific, results-first communication is the differentiator.

### Gaps
- UNVERIFIED: John Schulman's "An Opinionated Guide to ML Research" (joschu.net) could not be fetched (connection reset three times; archive.org blocked). Do not quote it from these notes.
- UNVERIFIED: no sourced advice was retrieved from Chris Olah, Jeremy Howard, Sasha Rush or Lucas Beyer; one search for Beyer returned nothing relevant.
- Karpathy's quote is from secondary reposts; wording should be checked against the original X post.
- Nanda's advice is written for mechanistic interpretability; its application to RL-training engineering is by analogy.

---

## 4. How students have converted such projects into outcomes (paths and documented timelines)

### Takeaway
The documented paths are: blog post or repo -> arXiv/ICLR paper (Tina: about 12 months from arXiv to ICLR 2026), blog-only result -> adoption and follow-up papers by others (Muon), course-based reproduction -> TMLR -> MLRC at NeurIPS, and side project -> company (Unsloth, llama.cpp). I found no documented case of an individual student turning a small GRPO fork into a PhD admission or lab invitation.

### Cited Findings
- [S] Preprint to top venue: Tina was posted on arXiv 22 Apr 2025 and appears as an ICLR 2026 poster. — [arXiv](https://arxiv.org/abs/2504.15777); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10009721)
- [P] Preprint that stayed a preprint: Open-RS (two authors, $42) has two arXiv versions ten months apart (Mar 2025, Jan 2026) and no venue listed. — [arXiv 2503.16219](https://arxiv.org/abs/2503.16219)
- [P/S] Blog-only route: Muon was released as a blog post in Dec 2024 without a paper; another group later published "Muon is Scalable for LLM Training", and Muon is covered on the PyTorch blog. — [Muon post](https://kellerjordan.github.io/posts/muon/); [arXiv 2505.02222](https://arxiv.org/pdf/2505.02222); [PyTorch blog](https://pytorch.org/blog/using-muon-optimizer-with-deepspeed/)
- [P] Reproducibility route: MLRC papers "must first be accepted at TMLR within the eligibility window", then pass a light MLRC review; accepted papers are presented in person at NeurIPS. The challenge has run eight editions since ICLR 2018, emphasises early-career researchers, and courses such as FACT AI at the University of Amsterdam built curricula around it. — [NeurIPS blog](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/)
- [P] Mentored-program route: Nanda says of MATS-style programs, "often people totally new to mech interp can publish a top conference paper in a few months"; in MATS "you typically do a full-time, several month program where you write a paper" with "weekly check-ins with a more experienced researcher." — [Alignment Forum](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Recommender route: "Having a mentor who can vouch for your skill is very helpful". — [same post](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [S] Side project to company: Unsloth launched 30 Nov 2023 and joined YC S24 (about 6-8 months); ggml.ai received backing in June 2023, about three months after llama.cpp's 10 Mar 2023 release, and joined Hugging Face in Feb 2026. — [YC](https://www.ycombinator.com/companies/unsloth-ai); [Wikipedia](https://en.wikipedia.org/wiki/Llama.cpp); [Simon Willison](https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/)
- [P] Competition route: ARC Prize paper awards paid $50k/$20k/$5k plus $2.5k runner-up prizes, several to one- or two-author papers. — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] Upstream-contribution route is open for this reader's exact stack: GRPO-Zero has 8 open issues and 2 open PRs; nanochat accepts PRs under an AI-disclosure policy. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero); [nanochat](https://github.com/karpathy/nanochat)

### Inferences
- For a Fall 2027 applicant, application deadlines (typically Dec 2026-Jan 2027) are essentially now; anything built in 2027 can only influence admissions through post-submission updates, interviews, visit days, and conversations with prospective advisors, or a later cycle. This should be confirmed against the reader's actual programme deadlines.
- The lowest-variance conversion path for a solo student is TMLR (rolling submission, correctness-based review) with an optional MLRC nomination, because it does not depend on virality or an advisor.
- A merged PR into GRPO-Zero or a cited results table adopted upstream would be third-party validation of the same work at near-zero extra cost.
- Open-RS shows that a good cheap result does not automatically become a venue paper; a submission plan has to be part of the scope.

### Gaps
- No documented example with a timeline of a student's solo low-compute project leading directly to a US PhD/MS admission, a cold-email-to-professor success, or a lab invitation was found. This is a real evidence gap, not an oversight in the notes.
- No acceptance statistics for MLRC or for TMLR reproducibility submissions were found.
- Whether Open-RS, the Groningen thesis or the UCLA thesis led to venues or offers is unknown.

---

## 5. Common failure modes of ambitious solo projects and how to scope 1,000 hours

### Takeaway
The verified failure modes are over-reading before building, attachment to a badly chosen first project, grasping for positive results against weak baselines, and treating the write-up as an afterthought. The recommended remedy is short sprints with an explicit continue-or-pivot decision and a public write-up at each stage.

### Cited Findings
- [P] Over-preparation: beginners "spend months reading as many papers as they can get their hands on before writing code". — [Nanda](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Project selection: "People often get hung up on finding the 'best' project." "Don't get too attached to your first project. It was probably badly chosen!" — [Nanda](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] No baseline / self-deception: "A common mistake is for people to try to show a technique works by demonstrating it gets 'decent' results"; "A common mistake is to grasp at straws to find a 'positive' result". — [Nanda](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Undertuned baselines as a field-wide failure: Jordan describes many optimizers that beat AdamW only against poorly tuned baselines and proposes competitive, well-tuned tasks as the fix. — [Muon post](https://kellerjordan.github.io/posts/muon/)
- [P] No write-up: "They treat it like an annoying afterthought and do all the fun bits like running experiments"; "You will overestimate how clear things are to the reader". — [Nanda](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Scoping remedy: "At the end of each sprint, reflect and make a deliberate decision: continue, or pivot?"; 1-2 week sprints with post-mortems. — [Nanda](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [P] Abandonment is normal even for hits: TinyZero (13.3k stars) states "This repo is no longer actively maintained"; GRPO-Zero has only 16 commits. — [TinyZero](https://github.com/Jiayi-Pan/TinyZero); [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- [P] Missing evidence in a popular repo: GRPO-Zero's README gives no quantitative results; TinyZero gives only qualitative claims. — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero); [TinyZero](https://github.com/Jiayi-Pan/TinyZero)
- [P] Slow payoff: "it may still take 6-12 months to get noticed and get an opportunity." — [Lambert](https://interconnects.ai/p/advice-for-new-people-in-ml)
- [S] Cost blow-up from ablations: Tina's headline run is $9 but reproducing all experiments costs $526 (v1) or $798 (ICLR version). — [arXiv v1](https://arxiv.org/html/2504.15777v1); [OpenReview](https://openreview.net/pdf/6ba2f88b88f5418ea38e8e2d49f60b4e0e9edee4.pdf)

### Inferences
- A defensible 1,000-hour shape (my proposal, built from the above): about 100-150 h to reproduce GRPO-Zero's Countdown result with seeds, curves and cost accounting and publish it (the upstream lacks this); about 300-400 h on one narrow, measurable stretch (e.g. cost-to-accuracy, memory, or throughput on a 24 GB or smaller GPU, or a careful ablation of a claim from the critical R1-Zero literature); about 150-200 h on the write-up and a TMLR-style paper; the rest reserved for one pivot and for upstream PRs.
- With $50-150, at roughly $0.44/h for an A40 the budget buys about 110-340 GPU-hours, i.e. tens of few-hour runs. That supports 3-5 seeds on a handful of conditions, not a Tina-scale ablation grid; the experimental design must be fixed before spending.
- Scope creep risk specific to a "from-scratch trainer": adding features (new algorithms, multi-GPU, new tasks) produces no evidence. Each sprint should end in a number and a paragraph, not a feature.

### Gaps
- No quantitative data (e.g. share of solo ML repos abandoned, or median time to first result) was found; failure modes are from practitioner advice.
- No source specifically about scoping a 1,000-hour solo project was found; the hour allocation above is inference.
- Schulman's guide, which addresses problem selection and switching problems too often, could not be fetched (UNVERIFIED, not quoted).

---

## 6. Venues and opportunities in 2027 open to an individual with small-compute work

### Takeaway
Confirmed and still actionable: MATS Summer 2027 applications open 17 Dec 2026 (programme 1 Jun-20 Aug); ICML 2027 workshops are 5-6 Aug 2027; TMLR is rolling and is the gateway to MLRC. Already closed: ICLR 2027 main track and the ICLR 2027 blogposts track (deadline early Dec 2026). MLRC 2027, NeurIPS 2027 and specific 2027 workshop calls are not yet published.

### Cited Findings
- [P] **MATS Summer 2027**: "MATS Summer 2027 applications open December 17th." "The Summer cohort will take place from June 1st to August 20th." Benefits listed: "$19.2k stipend and $24k compute"; "Travel covered and J1 visa covered if needed". Seven tracks: Empirical, Theory, Strategy & Forecasting, Policy & Governance, Systems Security, Founding & Field-Building, Biosecurity. Deadline, eligibility rules and acceptance rate are not on the page. — [MATS apply page](https://matsprogram.org/apply)
- [P/S] MATS Winter 2027 is closed (Stage 1 "closed September 6th"; programme 19 Jan-10 Apr 2027, Berkeley and London). — [MATS apply page](https://matsprogram.org/apply); [EA Forum announcement](https://forum.effectivealtruism.org/posts/Cb8Py9osCsZeuCetn/mats-winter-2027-applications-are-now-open)
- [P] Other programmes named by Nanda: full-time/in-person MATS, Pivotal, LASR, PIBBSS; part-time/remote SPAR, MARS, described as "generally lower quality than MATS, but often still worth applying to depending on the mentor". Funding pointer: "Open Philanthropy's Early Career Funding." — [Alignment Forum](https://www.alignmentforum.org/posts/jP9KDyMkchuv6tHwm/how-to-become-a-mechanistic-interpretability-researcher)
- [S] SPAR: the Spring 2026 round closed 14 Jan 2026 with rolling mentor review; the site banner showed Fall 2026 mentor applications due 22 July. No 2027 mentee dates found. — [SPAR site](https://sparai.org/advice); [EA Forum](https://forum.effectivealtruism.org/posts/AHzW8H3k575Scpm5D/spar-spring-2026-130-research-projects-now-accepting)
- [P] **ICLR 2027 Blogposts track**: submission deadline "December 7th, 2026 23:59 AOE" (passed); notification 1 Mar 2027; camera-ready 15 Mar 2027. Accepts posts on work "published at a top-tier venue": reviews of past work, new intuitions, shortcomings, and discussion of issues "such as reproducibility". "There is a cap of two submissions per person." "we expect all text to be written primarily by humans (grammar editing is fine)". Accepted posts may be presented as posters. — [ICLR 2027 Call for Blog Posts](https://iclr.cc/Conferences/2027/CallForBlogPosts)
- [C] ICLR 2027 blogposts deadline: 7 Dec 2026 on the fetched page vs 1 Dec 2026 in a search summary; both are past. — [call page](https://iclr.cc/Conferences/2027/CallForBlogPosts)
- [C] ICLR 2027 main-track deadline: abstract 18 Sep / paper 25 Sep 2026 per the official dates page summary vs abstract 11 Sep / paper 16 Sep per another summary; both past. Conference dates and location "to be announced"; third-party sites disagree (San Francisco, Seattle, Toronto) and are unreliable. — [ICLR 2027 dates](https://www.iclr.cc/Conferences/2027/Dates); [ICLR 2027 CFP](https://iclr.cc/Conferences/2027/CallForPapers)
- [S] ICLR 2027 has a Call for Workshops and workshop guidelines page; accepted workshop list and their paper deadlines were not retrieved. — [ICLR workshop guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines)
- [S] **ICML 2027**: Expo 31 Jul, tutorials 1 Aug, main conference 2-4 Aug, workshops 5-6 Aug 2027. Location not on the official dates page (third-party sites say Rio de Janeiro; unconfirmed). A 22 Jan 2027 paper deadline is reported by third parties only. — [ICML 2027 dates](https://icml.cc/Conferences/2027/Dates)
- [S] **NeurIPS 2027**: no official dates or city; one third-party source says Europe. — [NeurIPS future meetings](https://neurips.cc/Conferences/FutureMeetings)
- [P] **MLRC / TMLR**: MLRC 2026 was an official NeurIPS track; eligibility window opened 20 Jun 2025, soft expression-of-interest deadline 4 Jun 2026, hard deadline for TMLR decisions 30 Sep 2026, notifications 7 Oct 2026, presented at NeurIPS 2026 in Sydney (6-13 Dec 2026). Three entry paths: expression of interest, self-nomination after TMLR acceptance, Area Chair nomination. No 2027 information published. — [NeurIPS blog](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/); [NeurIPS 2026 call](https://neurips.cc/Conferences/2026/CallForReproducibility)
- [P] **ARC Prize**: the 2025 page's banner says ARC Prize 2026 has finished; the ARC-AGI-2 Grand Prize was still unclaimed after 2025; no 2027 information on the page. — [ARC Prize 2025 results](https://arcprize.org/blog/arc-prize-2025-results-analysis)
- [P] **Open baselines inviting small-budget contributions**: nanochat targets micro models "on budgets of < $1000 dollars" and accepts PRs with AI-use disclosure; the modded-nanogpt speedrun accepts record attempts via PRs (maintainer reported inactive, updates tracked through the open PR list [S]). — [nanochat](https://github.com/karpathy/nanochat); [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

### Inferences
- If MLRC 2027 repeats the 2026 pattern (unconfirmed), a TMLR reproducibility paper would need a TMLR decision by roughly end of September 2027, which implies submitting to TMLR by about late spring 2027 to leave time for review. That would be compatible with a 1,000-hour project started now.
- ICML 2027 workshops (5-6 Aug 2027) are the first major-conference workshop slot a project started in Dec 2026 can realistically hit; workshop paper deadlines usually fall some weeks to a few months before the workshop, but no 2027 workshop list is published yet.
- The ICLR blogposts track is closed for 2027 but its criteria (critical, human-written review of a published top-venue paper) match a careful GRPO reproduction; it is a candidate for the ICLR 2028 cycle (around Dec 2027, unconfirmed).
- MATS Summer 2027 (opens 17 Dec 2026; 1 Jun-20 Aug) falls before a Fall 2027 programme start and offers J-1 sponsorship and a compute budget; an F-1 applicant should check visa-status interactions independently. MATS is AI-safety focused, so a pure RL-efficiency project would need a safety-relevant angle.

### Gaps
- MATS Summer 2027 application deadline, eligibility for current international students, and acceptance rate: not published on the page fetched.
- SPAR, MARS, LASR, Pivotal and PIBBSS 2027 dates: not found.
- Accepted workshop lists and deadlines for ICLR/ICML/NeurIPS 2027 (efficient ML, reproducibility, mechanistic interpretability): not found; ICLR 2027 dates and location are still "to be announced" on the official page.
- MLRC 2027: no call or dates; the timeline inference above is extrapolation from 2026.
- TMLR's current review turnaround and any reproducibility certification details: not retrieved.
- Open-source fellowships open to students in 2027 (e.g. GSoC ML organisations, lab residencies): not researched in this pass.
- ARC Prize 2026 outcomes and any 2027 competition: not retrieved.
