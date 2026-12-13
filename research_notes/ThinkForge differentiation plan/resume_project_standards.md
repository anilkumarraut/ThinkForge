# What makes an ML project built on an open-source fork a credible resume / CS MS-PhD application item (as of Dec 2026)

Research date: 2026-12-13. Verification labels used below:
- **[fetched]** = I opened the page itself and the claim comes from that page.
- **[search summary]** = the claim comes from a search-result summary of the page; the page itself was not opened. Treat wording as approximate.
- **[unverified]** = could not be confirmed from a primary source.

Short quotes are verbatim from the fetch output; longer passages are paraphrased.

---

## 1. What professors and admissions readers look for in applicant research/projects; how they view reproductions, ablations, and extensions vs. novel systems

### Takeaway
Faculty consistently say research experience and letters dominate PhD admissions, and that what they read for is a specific, first-person account of the applicant's own role, decisions, and evaluation, not novelty of the system. No faculty source I found addresses reproductions or forks directly; the closest formal statement is TMLR's reviewing standard, which says novelty is not required but a re-run with no generalizable insight is not enough.

### Cited Findings

Research experience and what counts as it
- Adrian Sampson (Cornell CS faculty), on statements: "Remember, your past research experience is probably the most important factor readers will be looking for." [fetched] — [Sampson, grad statement advice](https://www.cs.cornell.edu/~asampson/blog/gradstatement.html)
- Sampson asks for "A specific description of your role in the project," says "Be specific about your concrete work, which will help potential advisors understand," and warns "The passive voice obscures your role in the project." He also flags vague claims of "success" that do not show what the result was. [fetched] — [Sampson](https://www.cs.cornell.edu/~asampson/blog/gradstatement.html)
- Jonathan Aldrich (CMU) wants the statement to show a sample problem: explain the problem and why it matters, that it was hard, briefly compare to earlier efforts, then outline the solution and how it was checked. Doing this in a short essay "is a very good sign for research." A well-framed question explains "why it is important, why it is hard, and why it is open." [fetched] — [Aldrich, SOP advice for CMU](https://www.cs.cmu.edu/~aldrich/essay-advice.html)
- University of Michigan Robotics faculty survey (2024): Yulun Tian looks for whether "the applicant has published papers or worked on substantive projects" and asks "does the applicant take ownership of the projects"; Patricia Alves-Oliveira wants applicants to "describe projects they led or were a central part of, detail how their role in the project contributed to its fruition"; Yanran Ding values "the ability to showcase technical skills through specific details" above a perfect GPA; Anouck Girard looks for evidence the applicant "is working towards intellectual independence." [fetched] — [UMich Robotics, what faculty look for](https://robotics.umich.edu/news/2024/what-are-specific-faculty-looking-for-in-phd-applications)
- Alexandra DeLucia (JHU CS PhD student who served on an admissions subcommittee, 2025 post): "research experience is the greatest indication to a Reviewer that you are capable of performing research"; "Your contribution should be clear"; "you shouldn't waste space detailing contributions that were not yours"; for projects, "highlight any experimentation, testing, and evaluation you did." [fetched] — [DeLucia, How to Apply to a PhD in CS](https://www.cs.jhu.edu/~aadelucia/blog/2025/apply-phd)
- DeLucia, for applicants without research experience: "Draw from experiences where you had ambiguity in a project and had to figure out what to do," because "PhDs are very self-driven and an advisor wants to make sure you can be successful with limited direction." On the CV: "Be explicit about whether the paper is a pre-print or workshop paper." [fetched] — [DeLucia](https://www.cs.jhu.edu/~aadelucia/blog/2025/apply-phd)
- UCSD CSE faculty describe "research" broadly, as evidence of the ability to make progress on large, open-ended problems and projects. [search summary] — [UCSD CS PhD information sessions](https://swanson.ucsd.edu/category/cs-phd-information-sessions/)
- University of Colorado Boulder CS accepts coursework or industry experience in place of research for applicants who lacked access to research opportunities. [search summary] — [CU Boulder, How to Apply (PhD)](https://www.colorado.edu/cs/admissions/graduate-admissions/how-apply/how-applyphd)

Relative weight of factors (ML-specific)
- Tim Dettmers' 2018 ML PhD guide ranks recommendation letters first and research experience second, with research experience measured by "publications, first-authorship, and prestige of conference." Open source is listed only as an indirect factor (evidence of being "Good at math or engineering"), which helps mainly when exceptional. On industry work: "Just a good job and no research experience will not help you." [fetched, first 100k characters of the page only] — [Dettmers, ML PhD Applications](https://timdettmers.com/2018/11/26/phd-applications/)
- Same guide, in the comment replies: independent research "looks okay if it works," but a letter from an experienced researcher is more impressive. On the CV: "Just list what you have done" rather than rewording it creatively. [fetched; these are comment-thread replies, weaker than the article body] — [Dettmers](https://timdettmers.com/2018/11/26/phd-applications/)

How reproductions and extensions are judged (formal reviewing standard, not admissions)
- TMLR acceptance criteria: "novelty of the studied method is not a necessary criterion for acceptance in TMLR." The page gives as an acceptable example "a proper reproducibility report that systematically studies the robustness or generalizability of a published method," and says a class report that re-runs experiments without surfacing generalizable insights may not meet the bar. [fetched] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- The NeurIPS 2026 reproducibility track lists as in scope both rigorous confirmation of prior results and generalizability work, described as "novel insights and extensions beyond the original paper"; positive confirmations, partial replications, and failures to reproduce are all welcome. [fetched] — [NeurIPS 2026 Call for Reproducibility Papers](https://neurips.cc/Conferences/2026/CallForReproducibility)

### Inferences
- An extension of GRPO-Zero is judged on the same axis faculty describe for any project: can the applicant state a question, say why it is non-obvious, show what they personally decided and built, and show how they checked it. The fork origin is not the problem; an unclear personal contribution is.
- The TMLR line between "systematically studies robustness or generalizability" and "class report that re-runs experiments" is the most concrete available definition of the difference between a credible extension and a clone. A project that only re-runs the Countdown task on Qwen2.5-3B sits on the wrong side of it.
- Per Dettmers' ranking, an independent, unsupervised project is a second-tier signal for PhD admissions: it cannot substitute for a research letter. Its realistic value is (a) concrete material for the SOP, (b) something a letter writer or prospective advisor can inspect, and (c) for MS admissions, evidence of technical depth.
- Most advice found is PhD-focused. MS admissions weight coursework and GPA more, so a well-documented project is supporting evidence there rather than a deciding factor (inference; no MS-specific source was opened).

### Gaps
- No faculty or admissions page was found that discusses forks, reproductions, or ablation studies by name. The claim that committees "view extensions favorably" is an inference from the general criteria above, not a quoted position.
- Mor Harchol-Balter's CMU "Applying to Ph.D. Programs in CS" PDF downloaded but could not be text-extracted, so it is not cited. The MIT EECS "what faculty members are looking for" page returned HTTP 404.
- Official CMU, Stanford, Berkeley, and UW admissions FAQ pages were not opened. A Stanford "general advice for CS PhD applicants" PDF surfaced in search but was not read.
- Several sources are old (Dettmers 2018) or from one field (UMich Robotics). None is specific to the Fall 2027 cycle.

---

## 2. What ML hiring managers and recruiters say distinguishes a real project from a tutorial clone or renamed fork; red flags

### Takeaway
Practitioner sources agree that the test is whether the builder made and can defend their own decisions; tutorial-following on stock tasks, missing documentation, and code that cannot be run are the recurring red flags. This evidence is weaker than the admissions evidence: it is career-blog opinion, mostly read through search summaries, and I found no named hiring manager discussing renamed forks specifically.

### Cited Findings
- Emil Wallner (ML practitioner; thread dated 17 Oct 2019) recommends reproducing the most relevant existing project from scratch, even if it takes months, then improving a direction that already looks promising. He warns against "idea intoxication," where newcomers convince themselves a common gut idea is novel and ship me-too work. [fetched via Thread Reader] — [Wallner thread](https://threadreaderapp.com/thread/1184723538810413056.html)
- Wallner on presentation: most viewers spend under 40 seconds on a project, so it needs an immediate visible result (GUI, strong visual output, video walkthrough, or explainer image), public documentation ("Documenting and sharing projects online creates discomfort. Do it anyway."), and easy setup such as a Colab or pip install. [fetched via Thread Reader] — [Wallner thread](https://threadreaderapp.com/thread/1184723538810413056.html)
- Tutorial-cloned projects (MNIST classifiers, Titanic models, chatbot wrappers) are described as failing screening; reviewers have seen so many Titanic classifiers that one will not stand out unless it changes something. [search summary] — [Statology, What Titanic, Iris, and House Prices Say About Your Portfolio](https://www.statology.org/what-titanic-iris-and-house-prices-say-about-your-portfolio/); [Precision AI Academy, building portfolio 2026](https://precisionaiacademy.com/blog/building-portfolio-2026)
- The stated difference: a tutorial walks through steps someone else defined, while a portfolio project shows the builder made choices and can explain why. Reviewers ask what approaches failed. [search summary] — [Statology](https://www.statology.org/what-titanic-iris-and-house-prices-say-about-your-portfolio/)
- Reviewers expect a README covering problem framing, metrics, and run instructions; one stated test is whether someone can clone the repo, install dependencies, and run the code. [search summary] — [DEV Community, portfolio projects that are not toy notebooks](https://dev.to/iwtlp/data-science-portfolio-projects-that-are-not-toy-notebooks-1742)
- Data leakage between training and test sets is called a major red flag because it invalidates the results. [search summary] — [Zen van Riel, Top AI Portfolio Mistakes](https://zenvanriel.com/ai-engineer-blog/top-ai-portfolio-mistakes-engineers-make/)
- Re-implementing a research paper is recommended as a portfolio item, with the author admitting they could not get it fully correct but learned from the attempt. [search summary; page returned HTTP 403 on fetch] — [Towards Data Science, The ML Projects Employers Want to See](https://towardsdatascience.com/the-machine-learning-projects-employers-want-to-see/)
- GitHub displays the upstream repository below a fork's name, so the fork relationship is visible to anyone who opens the repo. [fetched] — [GitHub Docs, About forks](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/about-forks)

### Inferences
- Because GitHub shows "forked from" and the diff against upstream is one click away, a reviewer can measure exactly how much of the repo is the applicant's. Describing a fork as "built from scratch" is therefore both dishonest and trivially detectable. The upstream README itself uses "from scratch" language ([GRPO-Zero repo](https://github.com/policy-gradient/GRPO-Zero)), so that phrase must not carry over into the applicant's description of their own work.
- The practical red flags for this specific project: the applicant's commits are small relative to the inherited 1,200 lines; the only experiment is the upstream default (Countdown, Qwen2.5-3B); the README is the upstream README lightly edited; no results the upstream did not already show.
- The interview form of the "can you explain your choices" test for an RL fork is predictable: why this reward design, why this baseline, what happened across seeds, what failed. A project that has written answers to these is on the "real" side.

### Gaps
- No primary statement from a named ML hiring manager or recruiter about renamed forks was found. The sources above are career blogs and coaching sites with commercial incentives; only the Wallner thread and GitHub docs were read directly.
- Well-known practitioner sources that may address this (Chip Huyen, Eugene Yan, Andrej Karpathy, Workera) were not searched or opened.
- No hiring data (callback rates for portfolio types) was found; everything here is opinion.

---

## 3. Attribution norms and legal requirements for extending Apache-2.0 code; academic-integrity expectations for describing derived work

### Takeaway
Apache-2.0 allows modifying and redistributing the code, including under a new name and in a new repo, provided the license copy and existing notices are kept and modified files carry a notice that they were changed. Admissions advice separately asks applicants to state only their own contribution, but I found no admissions-office policy text on misrepresenting derived work.

### Cited Findings

License requirements
- Apache-2.0 Section 4(a): "You must give any other recipients of the Work or Derivative Works a copy of this License." [fetched] — [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Section 4(b): "You must cause any modified files to carry prominent notices stating that You changed the files." [search summary quoting the license text; consistent with the fetched paraphrase] — [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Section 4(c) requires retaining existing copyright, patent, trademark, and attribution notices from the source. Section 4(d) applies if the Work includes a NOTICE file: derivative works must include a readable copy of its attribution notices, and the NOTICE contents "are for informational purposes only and do not modify the License." [fetched paraphrase plus search summary quote] — [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Section 4 also lets you add your own copyright statement to your modifications and license them under additional or different terms, as long as your use of the original still complies with the License. [fetched paraphrase] — [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Section 6: the license "does not grant permission to use the trade names, trademarks, service marks, or product names of the Licensor," "except as required for reasonable and customary use in describing the origin of the Work." [fetched] — [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- ASF FAQ on distributing modified code: "Absolutely -- subject to the terms of the Apache license, of course," and "the original code is still covered by the Apache license and you must comply with its terms." [fetched] — [ASF Licensing FAQ](https://www.apache.org/foundation/license-faq)
- ASF FAQ: you are not required to release changes ("No. You can keep your changes a secret if you like."). You "may distribute the result under a different license, but you need to acknowledge the use of the Foundation's software." (That sentence is written about ASF software.) [fetched] — [ASF Licensing FAQ](https://www.apache.org/foundation/license-faq)
- ASF FAQ on applying the license to your own work: "Include a copy of the Apache License, typically in a file called LICENSE, in your work," and "consider also including a NOTICE file." [fetched] — [ASF Licensing FAQ](https://www.apache.org/foundation/license-faq)

The upstream repo
- policy-gradient/GRPO-Zero shows Apache-2.0 with a LICENSE file; no NOTICE file appears in the visible file list. Files: grpo.py, train.py, qwen2_model.py, optimizer.py, tokenizer.py, countdown_task.py, data_types.py, two config YAMLs, pyproject.toml, uv.lock. About 1.9k stars, 101 forks, 16 commits. [fetched; the file list may be truncated by the page] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- The upstream README acknowledges its own sources: DeepSeekMath, DAPO, TinyZero, nano-aha-moment, and Qwen2.5. Default config targets a single 48 GB A40 for a few hours; a 24 GB config offloads the optimizer to CPU. [fetched] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

Fork vs. new repo
- A GitHub fork stays connected to its upstream, shares Git data with the fork network, and shows the upstream below its name. The GitHub fork docs page does not discuss licensing, detaching a fork, or contribution-graph behavior. [fetched] — [GitHub Docs, About forks](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/about-forks)

Describing derived work in applications
- Admissions-side advice is to state only your own contribution: "you shouldn't waste space detailing contributions that were not yours" — [DeLucia](https://www.cs.jhu.edu/~aadelucia/blog/2025/apply-phd); "A specific description of your role in the project" — [Sampson](https://www.cs.cornell.edu/~asampson/blog/gradstatement.html); the CV should "Just list what you have done" — [Dettmers](https://timdettmers.com/2018/11/26/phd-applications/). [all fetched]
- UMich Robotics advises applicants to be specific about their individual contribution (methods and tools used, decisions made) and not to simply summarize a paper abstract or project description. [search summary] — [UMich Robotics, academic and personal statements](https://robotics.umich.edu/academics/graduate/admissions/academic-and-personal-statements/)
- The ICLR 2027 blogposts track states text should be written primarily by humans, lists AI-generated text as a reviewer rubric item, and says posts may be desk-rejected for it. [fetched] — [ICLR 2027 Call for Blog Posts](https://iclr.cc/Conferences/2027/CallForBlogPosts)

### Inferences
- Minimum compliant setup for this project (inference from the license text, not legal advice): keep the upstream LICENSE file unchanged; keep any existing copyright or attribution lines; add a short header or changelog entry in each modified file saying it was changed and by whom; add your own copyright line only for your additions. Since upstream appears to have no NOTICE file, 4(d) is not triggered, but adding a NOTICE or README "Attribution" section naming policy-gradient/GRPO-Zero and the commit forked from is the customary way to do it and costs nothing.
- Fork vs. new repo is a presentation choice, not a legal one: both are permitted. Keeping the GitHub fork relationship is the most transparent option and makes the applicant's diff auditable; a new repo is defensible only if the README states the origin as prominently as the fork banner would. Renaming is allowed, and Section 6 permits naming GRPO-Zero to describe origin.
- A per-file or per-module table in the README ("inherited unchanged / modified / new") is the direct answer to both the 4(b) "state changes" requirement and the admissions "what did you personally do" question.
- Honest wording pattern for a resume or SOP follows from these: name the base ("extended the open-source GRPO-Zero implementation"), then list only the applicant's additions and findings. Avoid "built," "implemented GRPO from scratch," or line counts that include inherited code.
- If AI coding assistants are used heavily, the same principle applies: the applicant should be able to explain every design decision in an interview, and venues such as the ICLR blog track police AI-written prose explicitly.

### Gaps
- No university admissions policy text on misrepresentation or application fraud was retrieved; the search returned nothing specific. Most applications include a certification that the content is true and the applicant's own, but I did not open one to cite. [unverified]
- GitHub's licensing docs and guidance on detaching or duplicating a fork were not opened. Whether commits in a fork count toward the contribution graph is not covered on the page read. [unverified]
- Section 4(b)-(d) wording comes from a paraphrase and a search-quoted excerpt rather than a full verbatim fetch; read the license text directly before finalizing headers.
- Whether upstream source files carry per-file copyright headers was not checked (individual files were not opened).
- This is not legal advice; no lawyer-authored source was consulted.

---

## 4. Small-compute ML contributions that earn recognition; 2026-2027 venues and deadlines

### Takeaway
The clearest peer-reviewed route for a small-compute reproduction-plus-extension is TMLR (rolling, novelty not required), which since 2026 feeds an official NeurIPS reproducibility track; both the MLRC 2026 window and the ICLR 2027 blogposts deadline have already closed as of 13 Dec 2026. No 2027 MLRC call has been published, and no review venue can return a decision in time to matter for applications already due in December 2026-January 2027.

### Cited Findings

TMLR and the NeurIPS reproducibility track (MLRC)
- MLRC 2026 ran as an official NeurIPS 2026 track. Submissions must first be accepted to TMLR (as is or with minor revisions); accepted papers appear in TMLR, not NeurIPS proceedings, and are presented at NeurIPS similarly to the Journal-to-Conference track. [fetched] — [NeurIPS 2026 Call for Reproducibility Papers](https://neurips.cc/Conferences/2026/CallForReproducibility)
- MLRC 2026 eligibility window: submitted to TMLR between 20 June 2025 and 30 September 2026 (23:59 AoE). Existing TMLR papers with a Reproducibility Certification were also welcome. Papers may concern work published at top ML venues from 2025 onward. [fetched] — [NeurIPS 2026 Call for Reproducibility Papers](https://neurips.cc/Conferences/2026/CallForReproducibility)
- MLRC 2026 other dates: intent-to-submit soft deadline 4 June 2026; hard deadline for the TMLR acceptance decision 30 September 2026; notifications 7 October 2026. [search summary] — [NeurIPS blog, MLRC 2026 announcement](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/)
- 16 papers were accepted to MLRC 2026, all first accepted at TMLR; poster session 10 December 2026 in Sydney. Titles include "[Re] FairDICE: A Fair Tradeoff in Multi-objective Offline RL," "Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models," "Revisiting RegressionMSR: A Reproducibility Study," and two separate reproductions of the bilinear-MLP interpretability paper. The post gives no submission count, no awards, and no statement about 2027. [fetched] — [NeurIPS blog, MLRC 2026 accepted papers](https://blog.neurips.cc/2026/11/04/mlrc-2026-announcing-the-accepted-papers/)
- No MLRC 2027 call for papers was found. [search summary; absence of evidence] — [NeurIPS 2026 Call for Reproducibility Papers](https://neurips.cc/Conferences/2026/CallForReproducibility)
- TMLR accepts on two questions: whether claims are supported by accurate and convincing evidence (called "the most important criterion") and whether some audience would be interested. Significance is handled by certifications such as "Featured" and "Outstanding," not by the accept decision. [fetched] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- TMLR has a Reproducibility Certification for papers whose primary purpose is reproducing other published work; submissions are anonymized, on OpenReview, in the TMLR LaTeX template. [search summary] — [TMLR editorial policies](https://jmlr.org/tmlr/editorial-policies.html)

ICLR blogposts track
- ICLR 2027 blogposts track: posts must cover a recent subject "published at a top-tier venue" (ICLR, ICML, NeurIPS, and others); goals include summarizing past work and its shortcomings, novel perspectives on existing concepts, and reproducibility. Authors must declare conflicts and may not use posts to advertise their own lab's publications. Limit of two submissions per person; Markdown or HTML via OpenReview; accepted posts can be presented as posters. Notification 1 March 2027; camera-ready merge 15 March 2027. [fetched] — [ICLR 2027 Call for Blog Posts](https://iclr.cc/Conferences/2027/CallForBlogPosts)
- Submission deadline conflict: my fetch of the call page returned 7 December 2026 (23:59 AoE), while a search summary of the same page returned 1 December 2026 and said 7 December 2025 was the previous year's date. Either way the deadline has passed. — [ICLR 2027 Call for Blog Posts](https://iclr.cc/Conferences/2027/CallForBlogPosts); prior year: [ICLR 2026 Call for Blog Posts](https://iclr.cc/Conferences/2026/CallForBlogPosts)

ReScience C
- ReScience C is a platinum open-access, peer-reviewed journal that encourages explicit replication of already published computational research; it is unlikely to consider a second replication of work already replicated. MLRC reports from 2021 and 2022 were published there (the 2022 set as a special issue, ReScience C 9(2), 2023). [search summary] — [About ReScience C](https://resciencec.theoj.org/about); [MLRC 2022 special issue record](https://zenodo.org/records/8200058)

### Inferences
- Timing for a Fall 2027 applicant: most US CS PhD/MS deadlines fall in December 2026-January 2027, so no venue listed here can produce an acceptance before submission. What is achievable now is a public repo, a written report (PDF or arXiv-style), and a blog post, described accurately as unpublished. A TMLR submission could be listed as "under review" later or used in updates, interviews, and a possible later cycle.
- GRPO-Zero is a code repository, not a paper. A TMLR-style reproducibility study would need to target published claims, for example from the DeepSeek-R1 / GRPO literature or a paper analyzing GRPO, and the MLRC 2026 scope was restricted to work published from 2025 onward. If MLRC 2027 keeps the 2026 structure, the path would be a TMLR submission in the first half of 2027, but that structure and those dates are assumptions. [unverified]
- The MLRC 2026 accepted titles show the genre that succeeds: "Revisiting X," "A Critical Analysis of X," "Reproduction, Robustness, and Generalization." That framing (test whether a claim holds beyond the original setting) fits a small budget better than proposing a new method.
- Two accepted MLRC 2026 papers reproduce the same original paper, so duplication of target is not disqualifying at TMLR/MLRC, unlike ReScience C's stated preference.

### Gaps
- 2027 dates: no MLRC 2027 call, no ICLR 2028 blogposts call, and no 2027 workshop deadlines were found. ICML/NeurIPS 2027 workshop calls typically appear in spring-summer; none were checked. [unverified]
- arXiv tech reports: arXiv endorsement requirements for first-time cs.LG submitters were not researched. [unverified]
- No source was found quantifying how admissions readers weigh a TMLR paper, workshop paper, or blog post relative to each other.
- TMLR turnaround time and current fees or page rules were not checked. ReScience C's current activity level and review speed were not verified.
- The NeurIPS call page was only partially read (first 100k of 330k characters).

---

## 5. What makes project evidence convincing

### Takeaway
The best-sourced standard is statistical: RL results from one run are not credible, and the field's own guidance is multiple seeds with interval estimates. For the other evidence types (git history, W&B logs, tests, demos) I found practitioner opinion on documentation and runnability but no authoritative source naming them individually.

### Cited Findings
- Henderson et al., "Deep Reinforcement Learning That Matters" (AAAI 2018): reproducing deep RL results is seldom straightforward; random seeds and environment properties are intrinsic sources of variability; the paper's experiments use five seeded trials and report mean and standard error, and the authors argue for significance testing. [search summary] — [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/11694)
- Agarwal et al., "Deep RL at the Edge of the Statistical Precipice" (NeurIPS 2021 outstanding paper): point estimates from a handful of runs hide real uncertainty; the paper treats 3-10 runs per task as the practical regime and recommends stratified bootstrap confidence intervals, interquartile mean, and performance profiles, with the open-source `rliable` library. [search summary] — [arXiv 2108.13264](https://arxiv.org/abs/2108.13264); [Google AI blog on RLiable](https://ai.googleblog.com/2021/11/rliable-towards-reliable-evaluation.html)
- TMLR's primary criterion is whether claims are supported by accurate and convincing evidence. [fetched] — [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)
- Negative and partial results are explicitly in scope for the NeurIPS 2026 reproducibility track (confirmations, partial replications, and failures to reproduce). [fetched] — [NeurIPS 2026 Call for Reproducibility Papers](https://neurips.cc/Conferences/2026/CallForReproducibility)
- Admissions side: "highlight any experimentation, testing, and evaluation you did" and "highlight presentations and reports that you were responsible for." [fetched] — [DeLucia](https://www.cs.jhu.edu/~aadelucia/blog/2025/apply-phd)
- Aldrich asks applicants to say how the solution was checked and how it compares to earlier efforts. [fetched] — [Aldrich](https://www.cs.cmu.edu/~aldrich/essay-advice.html)
- Practitioner side: README with problem framing, metrics, and run instructions; clone-install-run as a test [search summary] — [DEV Community](https://dev.to/iwtlp/data-science-portfolio-projects-that-are-not-toy-notebooks-1742); an immediate visual result and one-click setup [fetched] — [Wallner thread](https://threadreaderapp.com/thread/1184723538810413056.html)
- Compute baseline: upstream's default run is a few hours on one 48 GB A40, with a 24 GB fallback config. [fetched] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

### Inferences
- With a $50-150 budget and runs of a few hours each, seeds are the binding constraint. The design that fits is one narrow question, a baseline and one or two variants, at least 3 seeds each (the low end of the range Agarwal et al. discuss), and bootstrap confidence intervals. More conditions with one seed each would be weaker evidence than fewer conditions with several. Shorter runs or a smaller model to afford more seeds is a legitimate trade if stated. GPU rental prices were not researched, so the run count the budget buys is not computed here.
- Evidence items ranked by how directly sources support them: (1) multiple seeds with intervals and a stated baseline; (2) a written report that states question, method, results, and limitations; (3) honest negative or partial results; (4) reproducible run instructions and pinned configs; (5) a quick visual (learning curves) at the top of the README. Clean git history, public W&B/TensorBoard logs, and unit tests are reasonable supports for auditability but are my inference, not sourced claims.
- Git history matters specifically for a fork: commits dated and authored by the applicant, on top of a clearly identified upstream commit, are what let a reader verify the contribution table.
- Reproducing the upstream baseline first, and reporting whether the number matches, is itself evidence and guards against attributing an inherited behavior or a bug to the applicant's change.

### Gaps
- No authoritative source was found that names clean git history, W&B/TensorBoard logs, unit tests, or demos as things admissions readers or ML hiring managers check. Whether admissions readers open GitHub links at all is unverified; the JHU post does not mention code links.
- The Henderson and Agarwal findings come from search summaries of the abstracts; the specific "3-10 runs" phrasing and recommendations should be checked against the papers before quoting.
- The NeurIPS/Pineau ML Reproducibility Checklist was not retrieved.
- No source addresses seed-count norms specifically for LLM RL fine-tuning (GRPO), where single-run reporting is common. [unverified]

---

## 6. Examples of well-regarded student projects that were explicit extensions or reproductions, and how they were framed

### Takeaway
The best-documented examples are course-based student reproductions: University of Amsterdam master's students produced 9 of 23 accepted MLRC 2021 papers and 21 of 43 in 2022, published in ReScience C under titles that name the original work. I found no sourced examples of actual resume bullets for such projects.

### Cited Findings
- In the UvA FACT-AI master's course (about 150 students a year), groups re-implement algorithms from top-venue papers and are encouraged to submit to the ML Reproducibility Challenge. [search summary] — [Reproducibility as a Mechanism for Teaching Fairness (arXiv 2111.00826)](https://arxiv.org/pdf/2111.00826v4.pdf)
- Of 23 papers accepted to MLRC 2021, 9 came from FACT-AI student teams and were published in ReScience C. [search summary] — [arXiv 2111.00826](https://arxiv.org/pdf/2111.00826v4.pdf)
- Of 43 papers accepted to MLRC 2022, 21 were from UvA students, including two Outstanding Paper Awards and the Best Paper Award. [search summary] — [UvA Informatics Institute news](https://ivi.uva.nl/content/news/2022/06/successful-fact-ai-course-leads-to-student-awards.html)
- MLRC 2026 accepted titles show the naming convention: "[Re] <original title>," "Reproducibility study of '<original title>'," "Revisiting <method>: ...," and titles that add the extension, e.g. "Auditing Closed-Loop Learning in Recurrent Neural Networks: Reproduction, Robustness, and Generalization" and "Stable Continuous-Time Consistency Distillation: An Empirical Study with a Multistep Extension." [fetched] — [NeurIPS blog, MLRC 2026 accepted papers](https://blog.neurips.cc/2026/11/04/mlrc-2026-announcing-the-accepted-papers/)
- GRPO-Zero is itself an example of a well-received derivative project: about 1.9k stars, and a README that credits DeepSeekMath, DAPO, TinyZero, nano-aha-moment, and Qwen2.5. [fetched] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- Wallner recommends Stanford CS224n and CS231n student projects and old NeurIPS papers as sources of directions to reproduce and then improve. [fetched] — [Wallner thread](https://threadreaderapp.com/thread/1184723538810413056.html)

### Inferences
- The recognized framing puts the base work in the title and the applicant's addition after the colon. Applied here, the honest pattern is "<Project name>: <the question studied> (extends GRPO-Zero)" rather than a new brand name that hides the origin.
- Resume bullet patterns consistent with the cited advice (my construction, not sourced examples; bracketed parts must be filled with real results only):
  - "Extended the open-source GRPO-Zero trainer (Apache-2.0, ~1.2k lines) with [specific addition]; [N] of [M] modules new or modified, listed in the README."
  - "Reproduced the upstream Countdown baseline on Qwen2.5-3B, then ran a [K]-seed ablation of [factor]; report [metric] with bootstrap 95% confidence intervals."
  - "Found [result, including a negative one]; wrote a [N]-page report and released configs, logs, and code."
- What these bullets do: name the base and its license, quantify the applicant's share, state the experimental design, and report a finding. What to avoid: "implemented GRPO from scratch," star counts of the upstream repo, or metrics inherited from upstream's default run.
- The UvA numbers show that reproduction work by master's students, done in weeks with course-level compute, regularly clears peer review. They do not show how admissions committees valued those papers.

### Gaps
- No real resume bullets or SOP excerpts from admitted students describing fork-based or reproduction projects were found; the bullet patterns above are constructed.
- No evidence was found linking a reproduction paper or extension project to a specific admissions outcome.
- Individual UvA student paper titles and the compute they used were not retrieved.
- No example was found of a GRPO-Zero fork (among its 101 forks) that gained independent recognition; forks were not surveyed, so what extensions already exist, and therefore what would be redundant, is unknown.
