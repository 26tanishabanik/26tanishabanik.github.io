---
layout: post
title: "Two Heads That Keep Learning Are Better Than One."
subtitle: "A swappable-backbone architecture that makes calibrated decisions, writes free-form answers, and continually learns new domains from 150 examples without forgetting across Qwen3, Llama, and a 35B hybrid MoE."
description: "How a two-tier continual memory inside a shared backbone lets one language model improve both calibrated decisions and written answers without forgetting, unlearn losslessly, and transfer across model families."
date: 2026-12-04
author: Tanisha Banik
---

I began with the idea that a language model that writes should also be able to decide, without a second model.

Many products built on a language model need both. A support assistant writes replies, but it also has to decide whether a request qualifies under an eligibility rule or needs a person. A procurement helper summarizes quotes, but it also has to pick the winning vendor. Teams usually split those jobs across a separate classifier and a language model or pay for another full prompt and small models asked that way often flip their answer when the options are reordered.

So I set out to build a decision engine that sits beside a frozen model's generation head, using the same model for both jobs. While testing it across different models, I noticed that the same engine made noticeably better decisions as the model underneath got stronger which made me turn towards backbone swapping as a second design goal. Once a single swappable backbone was feeding both heads, a harder question followed: how do you teach it new domain rules so that both choosing and generating improves, without forgetting old skills and without losing what you taught it when you swap to a newer model?

This blog is about the full system that came out of those questions: a shared swappable backbone, two calibrated heads, a two-tier continual memory that learns from about 150 examples per task with zero forgetting and what happened when I swapped from Qwen3-1.7B to Llama-3.2-1B-Instruct and then to the latest 35B hybrid MoE [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## The short version

- **One shared backbone drives two heads.** A Decision Head picks from a list of options and gives a calibrated confidence score. A Generation Head writes the answer directly from the same weights.
- **Updates inside the backbone improve both jobs at once.** On Llama-3.2-1B-Instruct, the combined two-tier engine raised choice accuracy from **34.5% to 57.3%** and written-answer accuracy from **26.4% to 67.3%**, using 150 training examples per task. On Qwen3-1.7B, choices rose from **43.1% to 60.0%** and written answers from **34.0% to 61.2%**.
- **Forgetting dropped to almost zero across three sequential tasks, and untouched general tasks held steady.** Standard LoRA adapters merged one after another into the same weights lost nearly 20 points on the first task and 6.3 points on general questions. With wide null-space updates and gated modular skills, earlier tasks barely moved and the linear router cleanly separated the three distinct task formats without triggering on untouched general prompts.
- **Confidence became much better calibrated, though cautious.** Calibration error fell from **15.6% to 6.9%** on Llama and from **7.8% to 5.4%** on Qwen3. Only a small share of decisions crossed 90% confidence, and when the engine was that sure, it was almost always right.
- **Compact state (12.8 MB on top of the base model), reversible removal, and cross-family replay.** Removing a learned domain rebuilds the running weights without it and leaves accuracy on the remaining tasks unchanged. The portable 200-example kits replayed cleanly from Qwen3-1.7B onto Llama-3.2-1B-Instruct, and layer auto-discovery worked on the first try on the latest 114 GB hybrid MoE Qwen4-35B-A3B, merging the eligibility update so it wrote cleaner, direct answers without hurting general tasks.

## The whole architecture in one picture

Before diving into how each piece was discovered, it helps to see the final system in one view.

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-full-architecture.png" alt="Architecture diagram showing a prompt entering a shared swappable backbone (base weights plus Tier-1 wide null-space merged skills, plus a router that activates ~4 MB Tier-2 plug-in skills when matched), feeding both a Decision Head (picks the best option with calibrated confidence) and a Generation Head (writes the answer from the same weights), backed by portable 200-example lesson kits." />
  <figcaption>Both heads read the exact same upgraded backbone. A new domain either merges safely into the shared weights (Tier 1) or stays as a 4 MB plug-in activated by a linear router (Tier 2). Portable 200-example kits let you swap the backbone anytime.</figcaption>
</figure>

Every incoming prompt enters the same shared backbone. When options are given, the **Decision Head** picks the best choice and attaches a calibrated confidence score. When the prompt is open-ended, the **Generation Head** writes the answer directly from those same weights.

Because both heads rely on the same backbone, a single small update to the backbone teaches the model to **choose** better and **write** better at the same time.

## Why fixing the choice head alone got me only halfway

My first instinct was to leave the model's weights completely frozen, much like [my previous blog](https://26tanishabanik.github.io/blog/platos-key-loading-20-percent-of-an-80b-model/) worked purely from frozen internal states. If the weights never change, the model cannot forget anything it has already learned and knows. When a model answers a multiple-choice question, it outputs a score for each option and picks the highest one. Instead of retraining the model, I attached a tiny [linear probe](https://arxiv.org/abs/1610.01644) on top of the frozen backbone: it reads the model's internal state and adjusts those option scores before the final pick, and I only kept a probe if it improved accuracy on a small validation set kept aside for checking updates.

On Qwen3-8B, this external probe helped on questions that always use the same fixed choices, like `Yes` or `No`, because it can learn which internal patterns point to each label (and the check kept it from hurting other tasks). It stayed completely flat on questions where the choices are brand new every time, like picking between three different vendor names, because a fixed external probe has no permanent label slot to adjust.

Next, I tested a stronger version of that same external probe on Llama-3.2-1B-Instruct. Instead of reading halfway through the model, the probe read the final layer right before the model picks an option and adjusted its scores from there. That raised Llama's multiple-choice accuracy from **33.5% to 49.9%** with zero forgetting.

Its written answers did not improve at all (0.0 points).

The reason is simple: an external probe on option scores only runs when you hand the model a list of choices to rank. Take the list away and ask it to write the answer on its own, and that probe is never even called. The model is still running on its original, unchanged weights. To make **both** choosing and writing better, the new knowledge has to reflect in the shared backbone itself.

## Three tasks, two heads, and a forgetting problem

To see whether one update inside the backbone could improve both choosing and writing without forgetting, I taught the model three distinct kinds of tasks in sequence: a binary policy-rule task (`Yes` or `No`), a multi-step ranking task where the option names change on every question, and causal reasoning from [Corr2Cause](https://arxiv.org/abs/2306.05836) (`entailment`, `contradiction`, or `neutral`). Each task used 150 training examples, 50 validation examples to verify updates, and separate held-out test questions, alongside two untouched sets of general questions from public datasets to check for forgetting.

On every test question, I checked both heads: the Decision Head picked from the option list (tested in both orders so option position cannot bias the answer), while the Generation Head had to write the answer directly with no options shown.

Before using gradients, I tried one more weight-space shortcut inspired by Divergent Labs' [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint): a zero-gradient, closed-form [Woodbury](https://en.wikipedia.org/wiki/Woodbury_matrix_identity) null-space weight edit on the feed-forward layers. On Llama-1B it lifted choice accuracy from **33.5% to 43.4%**, but written answers barely budged (**+2.3 points**).

Next I trained standard [rank-8 LoRA adapters](https://arxiv.org/abs/2106.09685) on layers 50–90% deep, optimizing choice cross-entropy and written-answer likelihood together, and merged each domain into the model before moving to the next. Written-answer accuracy shot up from **26.4% to 69.8%**.

Then I went back and re-tested the first task. Its choice accuracy had collapsed by **19.6 points** from where it sat right after learning it, average forgetting across the first two tasks hit **11.2 points**, and accuracy on the untouched general questions dropped **6.3 points**. Teaching three tasks in sequence was easy; keeping the old knowledge intact was the real problem.

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-method-progression.png" alt="Horizontal bar chart on Llama-3.2-1B-Instruct comparing choice accuracy, written-answer accuracy, and side effects across eight runs: fresh checkpoint (34.5% / 26.4%), final-layer linear probe (49.9% / 26.3%, zero written gain), closed-form weight edit (43.4% / 28.5%), standard merged LoRA (48.1% / 69.8% with 11.2 forgetting and -6.3 general), 8-dim frozen null-space (39.5% / 44.5%), wide null-space merged (53.8% / 65.8% with 0.0 forgetting and +1.3 general), modular adapters with router (53.7% / 66.1% with 0.0 forgetting and 0% FPR), and the combined 2-tier engine (57.3% / 67.3%, best choice, +0.7 general, 0% FPR)." />
  <figcaption>Every step on the same Llama-3.2-1B-Instruct benchmark. Linear probes leave writing untouched, standard LoRA forgets badly, and combining wide null-space merging with modular routing outperforms every standalone method.</figcaption>
</figure>

## Why protecting 30% of directions leaves 70% open for learning

The standard way to stop weight updates from interfering with old behavior is null-space projection, an idea explored in model editing work like [AlphaEdit](https://arxiv.org/abs/2410.02355). You run general prompts along with examples from any tasks the model has already learned—through the model, record the input covariance `C_old` at each target layer, and force the new weight update `ΔW` to produce near-zero output on those earlier inputs (`ΔW · x_old ≈ 0`).

My first try at this failed badly, for two simple reasons. First, I squeezed the adapter into just eight tiny directions that older prompts barely used, leaving it almost no room to learn because the new tasks are still English text. Second, my safety check shared one small forgetting allowance across all three tasks combined: the first two tasks used it up, so by the time the third task arrived, its update was blocked completely.

Then I looked at how much space older prompts actually need. Just as a behavior like refusal can be isolated to a single direction in a model ([Arditi and colleagues, 2024](https://arxiv.org/abs/2406.11717)), almost all of the activity from earlier prompts lives inside roughly a third of each layer's directions.

So I flipped the rule. Instead of locking almost everything and starving the adapter, I protected only that busy third of each layer, which still guards nearly all of the model's old behavior, and left the remaining two thirds open for the adapter to train freely. I also ran the forgetting check fresh on each new task and blocked any update that made choices worse.

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-subspace-geometry.png" alt="Two-panel figure. Left panel shows the cumulative variance curve across 2,048 principal directions: the top ~30% of dimensions capture 95% of old-prompt energy, leaving ~70% of dimensions open with under 5% leak, contrasted with the tiny 8-dim frozen tail slice. Right panel compares 8 frozen tail dims vs wide null-space on Llama-1B: choice rises from 39.5% to 53.8%, written answer from 44.5% to 65.8%, and forgetting drops from 1.0% to 0.0%." />
  <figcaption>Protecting the compact top-95% variance subspace leaves roughly two thirds of each layer open to learn, eliminating the plasticity collapse of the 8-dim version while keeping forgetting at zero.</figcaption>
</figure>

The jump was immediate. On Llama-1B, this single merged wide null-space backbone (`lora_null_wide`, with **zero router overhead**) jumped from **39.5% to 53.8%** on choices and **44.5% to 65.8%** on written answers. Average forgetting across the first two domains dropped and untouched general tasks held steady on either Llama-1B or Qwen3-1.7B.

## Why one task still needed a plug-in skill—and how both tiers fit together

Merged updates handled the first and third tasks cleanly, but the multi-step ranking task ran into a clear limit.

Comparing numbers and breaking ties leans heavily on the same core abilities the protected directions are keeping safe. On Qwen3-1.7B, merged updates stayed at **35.2%** on written answers for that ranking task, while keeping the update as a separate plug-in adapter raised it to **56.4%** (and lifted choice accuracy from **39.6% to 46.0%**).

To use separate plug-in adapters without asking the user which task a question belongs to, I added a small router that reads the incoming prompt and activates an adapter only when it matches. Across both Qwen3-1.7B and Llama-3.2-1B-Instruct, it separated the three distinct tasks reliably without misfiring on unrelated general prompts, though closely overlapping tasks would be a harder test.

Putting both paths behind one automatic check gave me a two-tier memory:

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-backbone-update-paths.png" alt="Simple flowchart showing how a new task is added: try a merged update first, also try a separate plug-in if the first is weak, verify on the validation set, and either merge into the backbone, keep as a routed plug-in, or reject both." />
  <figcaption>Each new task tries merging into the shared weights first. If that falls short, the engine compares it against a separate plug-in and keeps whichever passes the check best—or rejects both.</figcaption>
</figure>

Whenever a task passes the check, its examples are added to the protection set for future updates, and its validation examples are used to calibrate the Decision Head's confidence.

## Running the full loop: Qwen3, unlearning, and swapping to Llama

Next, I tested the complete system from start to finish without manually picking merged versus separate updates, and without telling the engine which task any test question belonged to.

I started on Qwen3-1.7B and taught it all three tasks one after another. The engine chose to merge all three updates into the shared weights, raising choice accuracy from **43.1% to 60.0%** and written-answer accuracy from **34.0% to 61.2%**.

Before swapping models, I tested saving, reloading, and removing a learned skill. Saving the learned state (without duplicating the base model) and reloading it reproduced the exact same decision probabilities on every prompt I checked. Removing the second task rebuilt the running weights cleanly from the base model and the other two updates, leaving accuracy on the first task (**82.4%**) and the third task (**58.4%**) unchanged.

Then I unloaded Qwen3, loaded a fresh **Llama-3.2-1B-Instruct**, and replayed the exact same 200-example lesson kits saved from Qwen3. On Llama, the engine chose a mixed setup on its own, keeping the first two tasks as separate plug-ins and merging the causal reasoning task. That combined setup raised Llama from **34.5% to 57.3%** on choices and **26.4% to 67.3%** on written answers, beating every standalone method I had tried earlier.

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-backbone-results.png" alt="Bar chart comparing fresh checkpoints vs after three updates: Qwen3-1.7B choice rises from 43.1% to 60.0% and written answer from 34.0% to 61.2%; Llama-3.2-1B-Instruct choice rises from 34.5% to 57.3% and written answer from 26.4% to 67.3%." />
  <figcaption>Headline averages across all three tasks on both models, evaluated without passing task labels at answer time.</figcaption>
</figure>

Breaking the averages down by task shows where the gains came from:

<figure>
  <img src="{{ site.baseurl }}/assets/img/continual-per-domain.png" alt="Per-task before-and-after bar charts for Qwen3-1.7B and Llama-3.2-1B-Instruct covering the policy-rule task, ranking task, causal reasoning, and untouched general controls. Causal written answers jump from 0% to 58-59% on both models, Llama policy-rule writing jumps from 43% to 93%, and untouched general tasks hold steady on both models." />
  <figcaption>Per-task breakdown across both heads. Causal written answers jumped from 0% to 58–59% on both models, Llama's first-task writing reached 93%, and untouched general accuracy held steady on both backbones.</figcaption>
</figure>

On untouched general questions, both models held steady within noise: Qwen3 stayed around **58–59%** on general choices and **19%** on general short answers, and Llama stayed around **46%** on general choices and **15–16%** on general short answers, with the router staying off on general prompts.

Confidence calibration held up as well. Calibration error fell from **7.8% to 5.4%** on Qwen3 and from **15.6% to 6.9%** on Llama. Few decisions reached 90% confidence or higher, and when the engine was that sure, it was almost always right on both models.

## Swapping onto a 35B hybrid MoE

Qwen3-1.7B and Llama-1B are both standard dense text models. To check whether the engine carries over to newer architectures without custom glue code, I added automatic layer discovery and plugged in the newly released [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), a 114 GB multimodal model that mixes linear attention, sparse attention, and 256 routed experts with a shared expert.

The engine found its target layers on the first try. On the first task, it merged an update cleanly so the model wrote cleaner, direct answers without hurting general tasks. On the second task, the fresh 35B model was already strong (**84%** on test choices), so the safety check rightly left it alone instead of risking a regression. Without fused linear-attention kernels installed, the run hit my time cap before finishing the third task (`Corr2Cause`).

## Limits and what is still open

- **Small models stay cautious.** Only **4–5%** of decisions on the 1B–1.7B models crossed 90% confidence (compared with roughly a fifth on Qwen4-35B), because small models genuinely remain uncertain on hard multi-step rules.
- **Scale and speed still need testing.** I tested three distinct sequential tasks; adding dozens of closely related domains will put heavier pressure on both the router and the protected space. And replaying large hybrid models like Qwen4-35B quickly requires installing their fast GPU attention kernels instead of falling back to slow default PyTorch code.

That is the architecture I wanted from the start: one swappable backbone that decides and writes in agreement, learns new tasks without forgetting old ones, tells you honestly when it is guessing, and carries its lessons to whatever model comes next.
