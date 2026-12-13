# Free or very cheap GPU compute for an individual US student (F-1), state as of December 2026

Research date: 2026-12-13. Verification labels used on every line:

- **[P, 12-13]** = read from the provider's own page on 2026-12-13 (via an automated page fetch that summarises the page; numbers should still be re-read by a human before spending money).
- **[P-snippet]** = provider's own page, but seen only as a search-result snippet, not a full page read.
- **[3P, date]** = third-party page (blog, aggregator, forum); date is the date that source claims.
- **[UNVERIFIED]** = could not be confirmed from any source in this session.
- **[COMPUTED]** = my arithmetic from cited figures.

Pages that could NOT be read because they render client-side or need sign-in: Kaggle notebook docs, Colab signup/pricing page, Vast.ai live price table. Everything about those three rests on third-party reports and is flagged.

---

## 1. Free notebook tiers (Kaggle, Colab, Lightning, Paperspace, Studio Lab, Modal, HF ZeroGPU)

### Takeaway
The only free tiers that can carry real fine-tuning in late 2026 are Kaggle (about 30 GPU-h/week by user report, 12 h sessions, unattended commits), Modal ($30/month recurring credit, confirmed on its pricing page) and Lightning AI (free plan confirmed, credit amount not confirmed). SageMaker Studio Lab is closed to new customers, HF ZeroGPU is an inference-demo product with a 5 min/day free quota, and Colab free is interactive-only with unpublished limits.

### Cited Findings

**Kaggle Notebooks**
- Kaggle's docs page returned only its title to an automated fetch; nothing below is first-hand. [UNVERIFIED first-hand] — [Kaggle docs](https://www.kaggle.com/docs/notebooks)
- Session limit: 12 h for CPU and GPU sessions, 9 h for TPU sessions, per a review that says it read Kaggle's notebook documentation on 21 Sep 2026. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits). Two other third-party pages give 9 h for GPU sessions, so the GPU cap is disputed across secondary sources. [3P] — [search summary incl. aicreditmart](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/)
- Weekly GPU quota: Kaggle's docs do not publish a number; it is shown in account settings and varies. "Around 30 hours/week" is user-reported, not a Kaggle statement. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- Colab Pro / Pro+ subscribers who link accounts get 15 / 30 extra Kaggle GPU hours per week; Kaggle says it may change or end this. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- GPU types: T4 and P100-class per the same review. One search-result source claimed the P100 option was retired on 15 Sep 2026 leaving "GPU T4 x2"; other sources still list P100. Conflict unresolved. [3P, conflicting] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [aiagentskit.com](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Quota is counted by session wall-clock time, not GPU utilisation, so an idle GPU notebook burns quota. [3P] — [aiagentskit.com](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Quota reset day is reported inconsistently (Saturday 00:00 UTC vs Sunday 00:00 UTC vs Friday evening US Eastern). [3P, conflicting] — [aicreditmart](https://aicreditmart.com/ai-credits-providers/kaggle-free-gpu-tpu-30-hours-week-access-guide-2026/); [resourify](https://resourify.com/resources/kaggle)

**Google Colab (free)**
- "Colab does not publish these limits, in part because they can vary over time." Free notebooks "can run for at most 12 hours" depending on availability and usage patterns; "Runtimes will time out if you are idle." GPU types "vary over time" and are not named. [P, 12-13] — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Free tier is commonly a T4 16 GB; that is a user report, Google does not name the GPU. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

**Colab paid (Pay As You Go / Pro / Pro+)**
- The official pricing page could not be read (sign-in wall). [UNVERIFIED first-hand] — [Colab signup](https://colab.research.google.com/signup)
- Compute units cost $10 per 100 units ($0.10/unit), no bulk discount; burn rates in a table dated 2026-03-10: T4 1.19 units/h (~$0.12/h), L4 1.71 units/h (~$0.17/h), A100 40 GB 5.40 units/h (~$0.54/h). [3P, 2026-03-10] — [Chris McCormick](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/). An older DEV article gives much higher rates (T4 1.96, A100 15 units/h); treat as stale. [3P, older] — [dev.to](https://dev.to/rushichaudhari/is-google-colab-pro-really-worth-it-5531)
- "Colab Pro+ supports continuous code execution for up to 24 hours if you have sufficient compute units." Paid users whose unit balance is exhausted "revert to the free-of-charge tier policies and restrictions." [P, 12-13] — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab Pro for Education subscriptions are "no longer available for new signups" per Google's FAQ as quoted by a third party; existing holders keep it until their year ends. [3P quoting P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

**Lightning AI Studio (free plan)**
- Free plan is $0, aimed at students and hobbyists; no credit card required; a phone number is requested for abuse prevention. [P, 12-13] — [lightning.ai/pricing](https://lightning.ai/pricing)
- Free limits on the pricing page: up to 2 concurrent GPUs, one GPU per Studio; T4, L4 and L40S sessions unlimited in length; A100/H100/H200 limited to 4 h sessions; one free CPU Studio that runs 24/7 but must be restarted every 4 h; 50 GB persistent storage. [P, 12-13] — [lightning.ai/pricing](https://lightning.ai/pricing)
- List rates: T4 16 GB $0.55/h, L4 24 GB $0.79/h, L40S 48 GB $3.54/h, A100 40 GB $2.19/h. Academic Pro plan $20/month with 100 annual credits. [P, 12-13] — [lightning.ai/pricing](https://lightning.ai/pricing)
- The free credit amount was NOT stated in the page text returned. Third-party reports conflict: 15 credits/month (~22 T4 hours) as of Feb 2026 [3P, 2026-02] — [aicreditmart](https://aicreditmart.com/ai-credits-providers/lightning-ai-free-plan-22-gpu-hours-month-guide-2026/); changed on 21 Sep 2026 to a one-time grant of up to 30 credits (5 on registration, 25 for adding a card) expiring after 12 months [3P, 2026-09-21] — [usagepricing.com](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-09-21-gpu-rate-card-reprice); trimmed again in Nov 2026 to "50 free GPU hours" and 50 GB storage [3P, 2026-11-16] — [usagepricing.com](https://www.usagepricing.com/blueprint/activity/lightning-ai-2026-11-16-free-plan-gpu-hours-storage-cut)
- Lightning's billing FAQ says free credit grants, eligibility and expiry may change at any time. [P-snippet] — [Lightning billing FAQ](https://lightning.ai/docs/platform/overview/faq/billing.md)

**Paperspace Gradient (now DigitalOcean)**
- DigitalOcean's Notebooks docs still describe a free GPU plan with a limit of 1 concurrent running notebook; tutorial page last verified by vendor 22 Jan 2026. [P-snippet] — [DigitalOcean Paperspace docs](https://docs.digitalocean.com/products/paperspace/notebooks/details/features)
- Free plan: Quadro M4000 (8 GB) machine, 5 GB storage, auto-shutdown after at most 6 hours; vendor page last verified 13 Jul 2026; the reviewer did not test whether free capacity is actually obtainable. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)

**Amazon SageMaker Studio Lab**
- "Amazon SageMaker Studio Lab is no longer open to new customers. Existing customers can continue to use the service as normal." No new features planned. [P, 12-13] — [AWS docs](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-overview.html)
- For existing accounts only: GPU "up to 4 hours at a time with a limit of 4 hours in a 24-hour period"; 15 GB storage, 16 GB RAM; no limit increases; the browser can be closed while a job runs; phone verification required; capacity not guaranteed. GPU model is not named on the page. [P, 12-13] — [AWS docs](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-overview.html)

**Modal**
- Starter plan: $0 base, **$30/month free compute credits**, 3 seats, 10 concurrent GPUs, 5 deployed crons, 1-day log retention. [P, 12-13] — [modal.com/pricing](https://modal.com/pricing)
- Per-second GPU prices: T4 $0.000150, L4 $0.000206, A10 $0.000275, L40S $0.000553, A100 40 GB $0.000608, A100 80 GB $0.000747, H100 $0.001192. [P, 12-13] — [modal.com/pricing](https://modal.com/pricing)
- Hourly equivalents: T4 $0.54, L4 $0.74, A10 $0.99, L40S $1.99, A100-40 $2.19, H100 $4.29 (GPU only; CPU and RAM are billed separately). [COMPUTED]
- Credits reset monthly and do not roll over. [3P citing Modal docs] — [dupple.com](https://dupple.com/learn/modal-pricing)
- Region pinning is priced at 1.15-1.75x base. [P, 12-13] — [modal.com/pricing](https://modal.com/pricing)

**Hugging Face ZeroGPU / Spaces**
- ZeroGPU hardware: half an RTX Pro 6000 Blackwell (48 GB, "large") or full (96 GB, "xlarge", 2x quota cost). [P, 12-13] — [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)
- Daily GPU quota: unauthenticated 2 min, free account 5 min, PRO 40 min (extendable at $1 per 10 min). Default function duration 60 s. Gradio SDK only; `torch.compile` unsupported. [P, 12-13] — [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)
- Free personal accounts (verified email, older than 30 days) can host up to 2 ZeroGPU Spaces; PRO up to 10. [P, 12-13] — [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)

### Inferences
- $30/month of Modal credit buys roughly 55 h of T4, 40 h of L4, 30 h of A10 or 15 h of L40S per month before CPU/RAM charges, recurring; over a 6-month project that is worth more than the whole $50-150 cash budget. [COMPUTED from Modal prices]
- Modal is the only confirmed free source where unattended jobs are the native mode (functions run detached, no browser). Kaggle's "Save & Run All" commit mode is the other unattended option but I could not confirm its current limits first-hand.
- ZeroGPU is unusable for training: minutes per day and a per-call duration cap.
- Paperspace's free M4000 (8 GB) is too small for the target workload even if obtainable.
- Storage persistence ranking from confirmed data: Lightning 50 GB persistent; Studio Lab 15 GB persistent (closed to new users); Paperspace 5 GB; Colab none without Drive; Kaggle and Modal not confirmed in this session.

### Gaps
- Kaggle: current weekly quota, GPU session cap (12 h vs 9 h), whether P100 still exists, `/kaggle/working` size, phone-verification requirement and commit-mode limits. Must be read while signed in at kaggle.com.
- Colab Pro / Pro+ subscription prices and monthly unit grants in Dec 2026: official page unreadable. Any figure (commonly quoted $9.99 / 100 units and $49.99 / 500 units) is unverified here.
- Lightning's actual free credit grant in Dec 2026 (monthly 15 vs one-time 30 vs "50 GPU hours").
- Modal Starter: whether a payment card is required to receive the $30, and volume storage pricing.
- No source found for whether any of these free tiers restrict F-1 / non-citizen users; none of the pages read mention citizenship. Phone verification (Lightning, Studio Lab, reportedly Kaggle) needs a supported phone number.

---

## 2. Student and cloud credit programs (GitHub pack, Azure, GCP, AWS, Oracle)

### Takeaway
Hyperscaler student and trial credits are close to useless for GPUs: GCP's trial explicitly excludes GPUs, Azure for Students cannot get quota increases, and the GitHub pack no longer lists DigitalOcean and contains no GPU cloud. Treat these as CPU/storage money only.

### Cited Findings
- GitHub Student Developer Pack offers page lists: Azure ($100 credit + 25+ services, age 18+), Heroku ($13/month for 24 months), Camber (40 compute hours, 50 GB storage, 50 agent messages per month while enrolled), Deepnote Team plan (2 vCPU / 5 GB machines), MongoDB $50, Codespaces. **No DigitalOcean and no GPU cloud offer appears.** [P, 12-13] — [GitHub pack offers](https://education.github.com/pack/offers)
- A second reading of the same pack describes Camber's student plan as including 5 GPU hours. [3P, 2026-09-21] — [gpuperhour.com](https://gpuperhour.com/blog/free-cloud-gpus-and-credits). Camber's GPU type and limits were not checked.
- DigitalOcean's own page still describes a $100/1-year student credit; this conflicts with the pack page above. [P-snippet vs P] — [DigitalOcean](https://www.digitalocean.com/github-students)
- Azure: "Free subscriptions including Azure Free Account and Azure for Students aren't eligible for limit or quota increases"; student subscriptions are capped at a few vCPUs so GPU VMs cannot be created; fix is upgrading to Pay-As-You-Go and then requesting quota, which is not guaranteed. These are Microsoft Q&A answers, not policy docs. [3P on vendor forum, various dates] — [Microsoft Q&A](https://learn.microsoft.com/en-us/answers/questions/1352279/using-gpu-compute-resources-in-a-student-account); [Microsoft Q&A](https://learn.microsoft.com/en-us/answers/questions/2157302/clarification-on-gpu-access-after-upgrading-azure)
- Azure for Students sign-up uses student verification rather than a card. [3P on vendor forum] — [Microsoft Q&A](https://learn.microsoft.com/en-us/answers/questions/5815601/github-student-plan)
- Google Cloud: $300 trial over 90 days; "GPUs and TPUs are not included in the Free Tier offer"; trial accounts cannot request quota changes; must upgrade to paid, then request GPU quota. [P-snippet] — [Google Cloud free docs](https://docs.cloud.google.com/free); [3P, 2026-09-21](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
- GCP users report the trial being useless for GPU work and GPU quota stuck at 0. [3P forum] — [Google dev forum](https://discuss.google.dev/t/300-free-trial-is-useless-without-gpu-quota-my-trial-period-is-wasting-away/290091)
- AWS: new accounts get up to $200 in credits ($100 at sign-up, up to $100 more for exploring services); the Free plan ends at 6 months or when credits run out, and restricts some services. [P-snippet] — [AWS Free Tier announcement](https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan)
- Oracle: $300 trial credit valid up to 30 days; resources are reclaimed unless the account is upgraded; Always Free tier is capacity-limited. [P-snippet] — [Oracle Free Tier FAQ](https://www.oracle.com/cloud/free/faq/)

### Inferences
- The realistic value of the GitHub pack for this project is non-GPU (Codespaces, Copilot, storage). Camber is the only pack item that may include GPU hours and needs a direct check.
- Any hyperscaler route requires a paid, card-backed account plus a GPU quota request that can take days and can be denied, which is a poor fit for a $50-150 budget.

### Gaps
- Could not confirm whether AWS free-plan accounts have a non-zero G-instance vCPU quota or whether the $200 credit applies to GPU instances.
- AWS Educate and AWS Cloud Credits for Research: not researched in this session; no findings.
- Google Cloud education credits (faculty-requested course coupons) and whether they permit GPUs: not researched.
- Whether Oracle trial credits can launch GPU shapes: no source found.
- Whether upgraded GCP accounts can spend leftover trial credit on GPUs: unconfirmed forum claims only.
- International-student effect: no program page read states a citizenship rule; card and phone requirements are the practical barrier. Not verified per program.

---

## 3. Research compute grants (ACCESS, NAIRR, Modal academic, HF, Lambda, TRC, Chameleon, CloudLab)

### Takeaway
NSF ACCESS Explore is the strongest option if the student is a graduate student: location-based eligibility (not citizenship), abstract plus CV plus advisor letter, about two weeks to process, up to 400,000 credits. Undergraduates cannot be PI anywhere checked (ACCESS, Chameleon, Modal academic) and need a faculty member to hold the allocation and add them.

### Cited Findings

**NSF ACCESS**
- "All U.S.-based graduate students, including NSF Graduate Student Fellows and honorable mentions" may be PI for Explore or Discover; non-fellows need an advisor as co-PI and a signed letter on institutional letterhead. [P, 12-13] — [ACCESS allocations policy](https://allocations.access-ci.org/allocations-policy)
- "Undergraduate students and high school students are ineligible to be PI of an allocation request." A qualified advisor must be PI. [P, 12-13] — [ACCESS allocations policy](https://allocations.access-ci.org/allocations-policy)
- "Persons based outside of the U.S. are not eligible to request or lead ACCESS-allocated projects." The rule is about location and affiliation, not citizenship. [P, 12-13] — [ACCESS allocations policy](https://allocations.access-ci.org/allocations-policy)
- Credit limits: Explore 400,000; Discover 1,500,000; Accelerate 3,000,000; Maximize in resource units. Explore needs an overview and CV; Discover a 1-page proposal; Accelerate 3 pages with panel review. Requests accepted anytime (Maximize every 6 months). Half the credits released on approval, the rest after a brief progress report. Duration 12 months or the supporting grant's length. [P, 12-13] — [ACCESS project types](https://allocations.access-ci.org/project-types)
- "Our goal is to review and process Explore and Discover requests within two weeks of submission." Accelerate typically within 30 days. [P, 12-13] — [ACCESS allocations policy](https://allocations.access-ci.org/allocations-policy)

**NAIRR Pilot**
- Eligible: US-based researchers and educators at US institutions; "graduate students need a support letter from a faculty advisor"; institutional email required (Gmail not considered). [P, 12-13] — [NAIRR Pilot allocations](https://nairrpilot.org/opportunities/allocations)
- Research Resources call: online form plus three-page PDF; results must be open/publishable; 12-month projects; updates at 1 and 6 months and a final report; reviewed monthly, requests in by the 15th typically decided by the end of the following month. Site navigation also lists Start-Up Project and Educational Resources calls (not read). [P, 12-13] — [NAIRR Pilot allocations](https://nairrpilot.org/opportunities/allocations)
- Third-party sites give conflicting 2026 deadlines (15 Dec 2026 vs 2 Oct 2026) and report a move to a permanent NAIRR operations centre from 1 Sep 2026; none of this is confirmed on an official page. [3P, conflicting] — [grantedai.com](https://grantedai.com/blog/nsf-nairr-operations-center-award-2616251-35-million-sdsc-tacc-september-1-2026-900-teams-monthly-allocation-cycle-strategy)

**Modal academic credits**
- For graduate students, postdocs and professors in academic labs working toward submissions to select conferences; **undergraduates not currently eligible**; "up to $20k" (the pricing page says up to $10k); a payment method is required; no stated review time, contact them if nothing within a week; credits expire once conference results are final. [P, 12-13] — [modal.com/academics](https://modal.com/academics); [modal.com/pricing](https://modal.com/pricing)

**Hugging Face community GPU grants**
- Applied for by opening an "Apply for community grant" discussion on the Space (personal / academic / company project). Staff say grants typically go to paper implementations or novel creative Spaces, are temporary, and may be removed for low usage. Evidence is from discussion threads, not a policy page. [3P threads on vendor site] — [example thread](https://huggingface.co/spaces/BramVanroy/text-to-amr/discussions/2); [example thread](https://huggingface.co/spaces/Voicemod/Text-to-Sing/discussions/7)

**TPU Research Cloud**
- Offers free access to a cluster of 1,000+ Cloud TPUs via an "Express interest" form; requires sharing results publicly and giving feedback. The page does not say whether applications are currently processed or how long approval takes. [P, 12-13] — [TRC](https://sites.research.google/trc/about/)

**Chameleon Cloud**
- "Students of any kind are not eligible for PI status." International researchers are encouraged to join a US PI's project. Startup allocation 20,000 SUs for 6 months, rechargeable/renewable; requests typically processed within one business day. GPU leases limited to 7 days; A100/H100 bare metal costs 4 SUs/hour per server. [P, 12-13] — [Chameleon FAQ](https://chameleoncloud.org/learn/frequently-asked-questions/)

**Lambda**
- Lambda's pricing page mentions no research grant or academic program. [P, 12-13] — [lambda.com/pricing](https://lambda.com/pricing)

### Inferences
- A 20,000 SU Chameleon startup allocation equals about 5,000 hours of a single A100/H100 node at 4 SUs/hour. [COMPUTED from Chameleon FAQ]. It requires a faculty PI and is meant for computer-systems research; fit for LLM fine-tuning depends on how the PI frames the project.
- F-1 status by itself does not block ACCESS or NAIRR: both rules are written around being US-based at a US institution. This is my reading of the policy text, not an explicit statement about visa holders.
- Fastest grant-style paths by stated turnaround: Chameleon (one business day, via faculty PI), ACCESS Explore (about two weeks), NAIRR (roughly 4-10 weeks depending on submission date).
- An HF community grant gives hardware to a Space (a demo), which is a poor match for long training runs.

### Gaps
- How many GPU hours 400,000 ACCESS credits buy on specific systems (exchange rates per resource): not looked up.
- NAIRR typical award sizes, the Start-Up call details, and whether the pilot call is still open in Dec 2026.
- Lambda research grants, Nvidia academic grant program, Google academic research credits, CloudLab eligibility: not researched or no source found in this session.
- TRC current status and approval time.
- Whether Modal academic credits are open to international students (page silent).

---

## 4. University resources

### Takeaway
No university-specific source was consulted, so nothing here is cited; this is general guidance only and should be checked against the student's own campus research-computing pages.

### Cited Findings
- Several universities publish their own "how to get ACCESS" pages and act as the on-ramp for national allocations, e.g. Columbia, Michigan and Iowa. [P-snippet] — [Columbia CUIT](https://www.cuit.columbia.edu/national-hpc-access); [Michigan CAEN](https://caen.engin.umich.edu/rc/nsf-access/); [Iowa ITS](https://its.uiowa.edu/node/2236)
- ACCESS and Chameleon both require a faculty member as PI or co-PI/advisor for student use (see section 3). [P, 12-13] — [ACCESS policy](https://allocations.access-ci.org/allocations-policy); [Chameleon FAQ](https://chameleoncloud.org/learn/frequently-asked-questions/)

### Inferences
- Things worth asking a campus research-computing office or advisor (not sourced): whether the campus cluster has a free/"general access" GPU partition and who can sponsor an account; walltime limits and whether jobs are preemptible; whether the campus has ACCESS campus champions who can grant small trial allocations; whether a course or lab already holds an ACCESS/NAIRR/cloud allocation the student can be added to; whether the department has unused cloud education credits.
- A faculty sponsor is the single dependency that unlocks ACCESS (for undergraduates), Chameleon, NAIRR and most campus clusters.

### Gaps
- The student's university and level (undergraduate vs graduate) are unknown; campus cluster policies were not researched.
- No source consulted on typical campus cluster GPU types, queue times or sponsorship rules.

---

## 5. Cheapest paid rentals for 24 GB and 48 GB cards

### Takeaway
RunPod Community Cloud is the cheapest option with prices confirmed on a provider page today: 24 GB from $0.16/h (A5000) and 48 GB from $0.33/h (A6000). Vast.ai may be cheaper but its live prices could not be read; Lambda and AWS/GCP cost 2-6x more per hour for equivalent memory.

### Cited Findings

**RunPod** [P, 12-13] — [runpod.io/pricing](https://www.runpod.io/pricing)

| GPU | VRAM | Community $/h | Secure $/h |
|---|---|---|---|
| RTX A5000 | 24 GB | 0.16 | 0.27 |
| RTX 3090 | 24 GB | 0.22 | 0.50 |
| RTX 4090 | 24 GB | 0.34 | 0.89 |
| L4 | 24 GB | 0.44 | 0.69 |
| RTX 5090 | 32 GB | 0.69 | 1.39 |
| RTX A6000 | 48 GB | 0.33 | 0.69 |
| A40 | 48 GB | 0.35 | 0.59 |
| L40 | 48 GB | 0.69 | 0.82 |
| RTX 6000 Ada | 48 GB | 0.74 | 1.09 |
| L40S | 48 GB | 0.79 | 1.09 |

- Community figures came from the page's structured data rather than the visible table; re-check in the console. Billing is per second; the page says RunPod sells on-demand pods and no spot tier. Storage: volume $0.10/GB/month running and $0.20/GB/month when the pod is stopped; container disk $0.10/GB/month; network volume $0.07/GB/month under 1 TB. [P, 12-13] — [runpod.io/pricing](https://www.runpod.io/pricing)
- A separate search snippet showed a different RunPod Secure 4090 price ($0.69/h) and an A6000 at $0.53/h, so listed prices differ between RunPod pages or dates. [P-snippet, conflicting] — [RunPod 4090 page](https://www.runpod.io/gpu-models/rtx-4090)

**Vast.ai**
- Pricing page showed no live numbers to the fetch. Tiers: on-demand (per-second, no interruptions), interruptible ("50%+ cheaper", "may be reclaimed"), reserved. Prices are set by supply and demand across hosts. [P, 12-13] — [vast.ai/pricing](https://vast.ai/pricing)
- Third-party snapshots: RTX 4090 cheapest $0.20/h with median $0.48/h; another gives a $0.13/h floor; A6000 about $0.43/h (Nov 2026). Hosts change prices and go offline during the day, and an on-demand label does not guarantee the host stays up. [3P, mid/late 2026] — [hackceleration](https://hackceleration.com/labs/cheap/gpu-cloud); [thundercompute](https://www.thundercompute.com/blog/nvidia-rtx-a6000-pricing)

**Lambda** [P, 12-13] — [lambda.com/pricing](https://lambda.com/pricing)
- Quadro RTX 6000 24 GB $0.69/h; A10 24 GB $1.29/h; A6000 48 GB $1.09/h; A100 40 GB $1.99/h; H100 PCIe $3.79/h. No spot tier and no storage price shown on the page.

**Hyperstack / Thunder Compute / market medians**
- A6000: Hyperstack $0.50/h, Thunder Compute $0.35/h (cheapest tracked), median $0.75/h across 15 providers as of 1 Dec 2026. [3P, 2026-11/12] — [getdeploying](https://getdeploying.com/gpus/nvidia-a6000); [thundercompute](https://www.thundercompute.com/blog/nvidia-rtx-a6000-pricing)
- RTX 4090 market median $0.47/h. [3P, undated] — [beam.cloud](https://www.beam.cloud/blog/nvidia-rtx-4090-pricing)

**AWS**
- On-demand US East: g4dn.xlarge (T4) ~$0.53/h, g6.xlarge (L4 24 GB) ~$0.805/h, g5.xlarge (A10G 24 GB) ~$1.006/h, g6e.xlarge (L40S 48 GB) $1.86/h. [3P, 2026-10] — [opslyft](https://www.opslyft.com/blog/aws-gpu-pricing)
- Spot snapshots (undated): g6.xlarge ~$0.347/h in us-east-1 and ~$0.167/h in us-east-2; g6e.xlarge ~$0.867/h in us-east-1 with disruption rated above 20%; g5.xlarge ~$0.648/h in us-east-2. [3P, undated] — [DoiT g6.xlarge](https://www.doit.com/compute/spot/us-east-1/g6.xlarge); [DoiT g6e.xlarge](https://compute.doit.com/spot/us-east-1/g6e.xlarge)

**Google Cloud**
- g2-standard-4 with one L4: $0.7068/h on-demand. Spot prices can change up to once every 30 days and are 60-91% below on-demand for most types. [P-snippet] — [GCP accelerator pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized); [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing)

### Inferences
- What $100 buys at confirmed RunPod Community rates, GPU only: ~625 h of A5000 24 GB, ~450 h of RTX 3090, ~290 h of RTX 4090, ~300 h of A6000 48 GB. [COMPUTED]. Storage is extra: a 50 GB volume costs about $5/month while running and $10/month while stopped.
- RunPod Community and Vast.ai run on third-party hosts; treat them as interruptible in practice and checkpoint to a network volume or to Hugging Face Hub.
- AWS/GCP spot is not competitive here: g6 spot (~$0.17-0.35/h) costs as much as or more than a RunPod 3090/4090, has interruption risk, and needs GPU quota that new accounts usually lack (section 2).
- Per dollar, a 48 GB A6000 at $0.33/h is nearly the same price as a 24 GB 4090 at $0.34/h; the A6000 is slower but removes memory pressure for 3B full fine-tuning experiments.

### Gaps
- Vast.ai actual Dec 2026 prices for 3090/4090/A6000 and its storage/bandwidth charges.
- TensorDock: no pricing found.
- GCP Spot L4/T4 exact price; AWS spot prices are undated snapshots.
- RunPod Community Cloud interruption frequency: no data found.
- Minimum deposit / payment methods at RunPod and Vast.ai, and whether a US card is needed: not checked.

---

## 6. Can T4 16 GB / P100 16 GB / L4 24 GB run the workload?

### Takeaway
Community reports support GRPO-style RL fine-tuning of 0.5B-1.5B models on a 16 GB T4, but slowly (one report: ~13 h/epoch for a 0.5B model). No source was found confirming a 3B model with QLoRA under RL on a T4; that must be tested.

### Cited Findings
- A user reports running GRPO training of Qwen2.5-0.5B-Instruct on a free Colab T4 after trainer optimisations, at ~13 hours/epoch. [3P community] — [willccbb GRPO gist comments](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb)
- The author of a Qwen-0.5B GRPO model card built the notebook for an A100 and says a free T4 should be feasible for very small models with code changes. [3P community] — [emre/Qwen-0.5B-GRPO](https://huggingface.co/emre/Qwen-0.5B-GRPO)
- Unsloth claims its GRPO implementation uses 80% less VRAM than Hugging Face + FlashAttention2 and reproduces the R1-Zero "aha moment" with Qwen2.5 1.5B in about 7 GB VRAM; says GRPO works with LoRA/QLoRA; recommends models of at least 1.5B because smaller ones may not generate thinking tokens correctly. [3P vendor blog] — [Unsloth](https://unsloth.ai/blog/r1-reasoning)
- Results at 0.5B are inconsistent across users (near 0% vs 40%+ accuracy on the same setup). [3P community] — [willccbb GRPO gist comments](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb)

### Inferences
- The Unsloth figure is for a library-optimised path, not plain PyTorch; a hand-written PyTorch GRPO loop will use more memory, so the 7 GB number is a lower bound, not a plan.
- RL fine-tuning is dominated by generation (rollouts), so a T4's speed, not its memory, is the binding limit for 0.5B-1.5B models. At ~30 Kaggle hours/week (user-reported), a 13 h epoch means about two epochs per week.
- A 3B model in 4-bit with LoRA should fit in 16 GB for supervised fine-tuning based on parameter arithmetic (3B params at 4 bits is about 1.5-2 GB of weights plus activations), but RL rollouts with several samples per prompt and long completions multiply activation memory. This is my estimate, not a sourced result; run a short peak-memory test first.
- An L4 24 GB (Colab paid ~1.71 units/h, Lightning, Modal $0.74/h) or a rented 24 GB card at $0.16-0.34/h gives more headroom for the 3B case than any free 16 GB card.
- P100 has no modern mixed-precision acceleration compared with T4 and may be gone from Kaggle (section 1); do not plan around it.

### Gaps
- No report found for 3B + QLoRA + GRPO/RL on T4 or L4 with measured peak memory.
- No report found for full (non-LoRA) fine-tuning of 0.5B-1.5B models on 16 GB under RL.
- No throughput numbers (tokens/s) for T4 vs L4 vs 3090/4090 on this workload.
- Whether Kaggle's dual T4 can be used effectively from plain PyTorch (needs DDP or manual device placement) was not researched.

---

## 7. Terms-of-service restrictions and idle timeouts

### Takeaway
Colab's free tier bans exactly the workflow a long unattended job wants (SSH, remote control, bypassing the notebook UI) unless the account has a positive compute-unit balance, and bans multi-account quota evasion outright. Kaggle's rules could not be read first-hand.

### Cited Findings
- Colab disallows on all managed runtimes: file hosting/media serving, torrents, connecting to remote proxies, cryptocurrency mining, denial-of-service, password cracking, "using multiple accounts to work around access or resource usage restrictions", creating deepfakes, and using containerization to circumvent anti-abuse policies. [P, 12-13] — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- On free runtimes without a positive compute-unit balance, these may be terminated without warning: "remote control such as SSH shells, remote desktops", "bypassing the notebook UI to interact primarily via a web UI", "chess training", "running distributed computing workers". [P, 12-13] — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab free runtimes time out when idle and run at most 12 h; limits are unpublished and fluctuate. Pro+ allows continuous execution up to 24 h given enough units. [P, 12-13] — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Kaggle quota is charged on wall-clock session time, so idle sessions consume it. [3P] — [aiagentskit.com](https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/)
- Studio Lab (existing users): hard stop at 4 h GPU per 24 h, no extensions. [P, 12-13] — [AWS docs](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-overview.html)
- Lightning free: A100/H100/H200 sessions capped at 4 h; free CPU Studio needs a restart every 4 h; phone verification. [P, 12-13] — [lightning.ai/pricing](https://lightning.ai/pricing)
- HF ZeroGPU: free accounts 5 GPU-minutes/day. [P, 12-13] — [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)
- NAIRR requires open, publishable results and progress reports; TRC requires public sharing of results. [P, 12-13] — [NAIRR](https://nairrpilot.org/opportunities/allocations); [TRC](https://sites.research.google/trc/about/)

### Inferences
- Creating several Kaggle or Colab accounts to stack quota is an explicit violation on Colab and risks account loss; do not build a plan on it.
- "Chess training" being on Colab's restricted list suggests self-play / RL-style long jobs draw scrutiny on the free tier; a small paid unit balance removes that restricted-list exposure according to the FAQ wording.
- Every free tier needs checkpoint-and-resume every few hours as a baseline design assumption.

### Gaps
- Kaggle terms (multi-account rule, phone verification, internet access, commit-mode limits) not read first-hand.
- Lightning and Modal acceptable-use terms not read.
- RunPod / Vast.ai terms on KYC or country restrictions not read.
