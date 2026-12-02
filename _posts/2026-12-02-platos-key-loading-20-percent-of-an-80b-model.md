---
layout: post
title: "A 1.7B Found the 20% of the 80B That Mattered."
subtitle: "Using Plato’s Key, a 1.7B model picks 20% of Qwen3-Next-80B (~9.9 GB) and beats Qwen3-8B across five benchmarks with zero training."
description: "Using Plato’s Key, a 1.7B model picks 20% of Qwen3-Next-80B (~9.9 GB) and beats Qwen3-8B across five benchmarks with zero training."
date: 2026-12-02
author: Tanisha Banik
---

I was looking at what LLMs I could possibly run on my 16 GB Mac. Choosing a smaller model was one way to make the weights fit. I wanted to see if I could keep the larger model and load less of it at a time. If I asked it to write a Python function, how much of the checkpoint would it actually need?

I started with Python and history because they gave me two very different kinds of text to test. I picked Gemma-3-1B because it was small enough for a quick first test and Gemma Scope 2 already had a pretrained transcoder for it. That let me compare picking weights from Gemma’s own neurons with picking features from the transcoder. I used examples from each topic to make one selection for Python and one for history. Then I tried each set on new examples from both topics. I expected the Python set to be better at Python. I was more curious about how different the sets would turn out to be.

At the tightest budget on the 1B, some Python completions got stuck repeating the same bit of code. I ran the comparison again on Gemma-3-4B. More than a third of the neurons in the combined set showed up on both lists. I got more separation with a [Gemma Scope 2 transcoder](https://huggingface.co/google/gemma-scope-2), which gave me a different set of features to choose from. The lists had much less in common. At the same parameter budget, the original neuron selection was still better at predicting the next token in new Python code. I was looking for a small set of weights that still did the job. Overlap only told me part of that.

## What changed when the model already had experts

In Gemma, every token passes through the same feed-forward network in each layer. Alongside the Gemma run, I wanted to see how the same test would go on a model whose feed-forward layers were already split into smaller networks. I picked Qwen3-30B-A3B because each layer has 128 of these networks, called experts, and its router picks just eight for each token. I could watch which experts the router used on Python and history, then see what happened when it could only choose from one of those lists.

I kept a quarter of the routed experts available in each layer. The two lists shared about 6% of their combined set. When I gave Qwen the start of a function to reverse a linked list, it finished the function with the Python experts. With the history experts, the same prompt got a full stop. That was one sample. Across the held-out Python text, the model was also much better at predicting the next token with the Python list than with the history list.

<figure>
  <img src="{{ site.baseurl }}/assets/img/platos-key-topic-overlap.png" alt="The Python and history lists overlap by 32.8% for Gemma-3-1B neurons and 5.9% for its transcoder features, 36.8% for Gemma-3-4B neurons and 6.2% for its transcoder features, and 5.8% for Qwen3-30B routed experts." />
  <figcaption>Overlap is the share of the combined Python and history selection that appears in both. On both Gemma sizes I used a quarter of the original feed-forward parameters. On Qwen I used a quarter of the routed experts in each layer.</figcaption>
</figure>

It was easy to pick a list for a linked-list function. Then I added a prompt that asked for a Python function to print a timeline of Napoleon’s defeat at Waterloo. Which list would I give that one? The big model’s routers already make that choice as each token goes through. If I wanted to use their choices to decide what to load, I’d need them before I even ran the model.

## Could a smaller model read the prompt first?

I could keep the routers in memory. They’re small. The catch is what they need to make a choice. As each token moves through the model, each layer represents it with a list of numbers. Those numbers are the router’s input. I could get a list of numbers from a smaller model reading the same prompt. Could I turn those numbers into something the big model’s router could use?

Maybe the two models represented parts of the same text in similar ways. That’s an idea from the [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987). I ran the same short texts through Qwen3-1.7B-Base and Qwen3-30B and paired layers at roughly the same depth. At each pair of layers, I could line up the numbers the two models produced for the same token. I used those examples to fit a rotation-and-scale map from the small model’s numbers to the ones the larger model’s router expects. I adapted the alignment method Hazy Research used to transfer factual representations between models in [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

For a new prompt, the small model goes first. I think of it as a scout. I take its vectors, apply the maps and pass the results to the big model’s routers. Each router scores the experts token by token. In the Waterloo prompt, it scores the words about the battle and the start of the function the same way. I add up the routing weights across all the tokens, so the list for each layer can include experts picked for both parts of the prompt. I take the top of each list, and the big model can route to those experts when it finally runs.

<figure>
  <img src="{{ site.baseurl }}/assets/img/platos-key-expert-selection.png" alt="A 1.7B scout reads the prompt. A fitted map transforms its states for each large-model layer, the frozen routers score the experts, and a mask limits which routed experts the large model can use." />
  <figcaption>The scout uses the larger model’s routers to make a list. The larger model still decides which experts to use for each token from the ones on that list.</figcaption>
</figure>

I expected a more flexible map to give the router better inputs. I compared that rotation-and-scale map with ridge regression, which can stretch different directions by different amounts. In the first test on Qwen3-30B-A3B-Base, I let the scout write a short continuation for both versions. The expert lists from ridge captured a little more of the full model’s routing weight. Then I checked the thing I actually wanted the 30B to do. With the ridge picks, its perplexity on held-out history text was more than triple what it was with the simpler map. I kept the simpler map.

I compared the scout with a fixed list of experts on the same 30B model. Both lists gave each layer 32 experts to choose from. On biology, which I’d kept out of the alignment texts, the 30B got 15 out of 100 questions right with the fixed list and 67 with the scout’s picks.

Up to that point both models were from the Qwen family. I wanted to see if I could swap the scout out for Gemma-3-1B. Gemma splits text into tokens differently, so I lined up its states with Qwen’s using short passages. For each passage I used the average state and the final token’s state from each model. With Gemma choosing the same number of experts, the 30B got 64 out of 100 history questions right, up from 26 with the fixed list. Gemma helped on computer science and biology too, where the Qwen scout was stronger.

<figure>
  <img src="{{ site.baseurl }}/assets/img/platos-key-scout-comparison.png" alt="At a 32-expert budget on Qwen3-30B, the fixed list, Gemma-3-1B scout and Qwen3-1.7B scout scored 23%, 43% and 73% on computer science, 26%, 64% and 54% on history, and 15%, 43% and 67% on biology." />
  <figcaption>Same Qwen3-30B model and 32 experts per layer in all three runs. The change was how I picked the list for each question. Biology was held out of the texts I used to fit the maps.</figcaption>
</figure>

I wanted a reference for how much the scout could improve without picking more experts. I ran the same Qwen model with all its experts and recorded which ones it used. For the reference run, I used Qwen’s recorded routing to pick a quarter of its experts, then ran the same model on the same input again.

The first reference run did worse than the scout on Python. I’d assumed the first token was a beginning-of-sequence marker and left it out of the routing counts I used to pick the experts. Qwen read the same input either way. Counting that token more than halved perplexity on held-out Python text.

Even after that fix, the 30B scored below Qwen3-8B on all three multiple-choice sets with the expert list picked from its own recorded routing. That mattered for the laptop idea. A better scout might get closer to that reference score. On a separate law test, I let the Qwen3-1.7B-Base scout pick 35% of the 30B’s routed experts. The 30B got 36 out of 100 right, compared with 31 for the 8B. I still had to explain why I’d go to all that trouble when I could run the 8B. I wanted to see what happened on a model with more routed experts to choose from.

## Giving the scout a bigger model to work with

I picked [Qwen3-Next-80B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) because it has 512 routed experts per layer, up from 128 in the 30B. Each token uses ten of those experts. I wanted to see how well a different list for each prompt would work when the model had a larger pool to draw from.

For this run I used Qwen3-1.7B as the scout and fitted new maps for the 80B. I used 90 short texts from Python, history and Wikipedia to collect matching activations from the two models. After collecting them, the fitting stage took about 34 seconds. Both models kept their original weights. For the benchmark, the scout only read the prompt. It used the mapped states to pick a list at each layer before the 80B scored the answer choices. I used the same prompts for the baselines and took the answer letter each model assigned the highest score. The questions covered computer science, history, biology, law and physics, so I could see where the selection helped and where it fell short.

I compared two ways of giving the 80B the same budget. Both made 102 of its 512 routed experts available per layer. One kept the same list for every question, based on which experts got the most routing weight on the calibration texts. The other let the scout make a new list for each prompt. Across 400 multiple-choice questions, the 80B scored **41.2%** with the fixed list and **66.2%** with the scout’s picks. The same model, questions and expert budget gave me a **25-point gain** from changing which experts were available. With a smaller budget of 15%, the same comparison went from 39.7% to 61.3%.

<figure>
  <img src="{{ site.baseurl }}/assets/img/platos-key-80b-accuracy.png" alt="Overall accuracy was 41.2% for a fixed expert list, 66.2% for the scout at the same 20% expert budget, 65.2% for the separate Qwen3-8B, and 75.5% for the unrestricted 80B." />
  <figcaption>The fixed list and the scout both make 102 routed experts available per layer. The separate 8B and unrestricted 80B give a reference for how much accuracy that leaves.</figcaption>
</figure>

With the scout’s list, the 80B was four questions ahead of the separate 8B model overall. The breakdown was more revealing. On law, the restricted 80B answered 35 out of 80 questions correctly, compared with 21 for the 8B. On physics it answered 27 correctly, compared with 37 for the 8B. Neither subject was part of the alignment set. I’d like to know whether giving the scout a little time to work through a physics problem would change its choices. In this test it had only the prompt to go on.

The unrestricted 80B got 75.5%. I repeated the reference run with the 80B, using the full model’s recorded routing to pick experts for each question. With 15% of the routed experts available, it matched that overall score. Seeing that score made me want to keep working on the selection. The prompt-only scout still had a gap to close.

All of those 80B scores came from the full checkpoint loaded in 16-bit precision (BF16) across three A100s. I applied the budget by limiting which experts the routers could choose. To work out what that might take on my 16 GB Mac, I estimated the size of the weights I’d need to load. With the weights quantized to 4-bit integers (INT4), one fifth of the routed experts plus the weights the model always needs came to about 9.9 GB. That’s for the weights alone. The scout, the cache for earlier tokens and the runtime would need memory too. The idea was to keep that smaller set in memory and leave the other experts on the Mac’s SSD.

## Reading experts early had a cost of its own

I ran a separate test alongside the 80B benchmark to see whether the scout could help when the model was free to pick any expert it wanted. I could read the likely experts early. If the model asked for one the scout had missed, it would wait for the read and keep going. Would guessing ahead actually save it any time?

To compare cache policies, I needed a record of which experts the model used as it wrote an answer. I used Qwen3-30B-A3B-Base because I could run the full model on one 80 GB A100. I recorded its expert requests for 24 prompts across six topic groups, with up to 96 generated tokens per prompt. Then I replayed those requests under each policy. The baseline was least recently used (LRU). It read an expert on demand and made room by evicting the one it had gone longest without using. The scout policy still handled misses, but it also read some experts ahead of time. I also tried keeping the same list of experts in memory for every prompt. I used measurements from my Mac’s SSD to inform the bandwidth assumptions and estimated throughput from the replay.

With room for about a third of the routed experts per layer, reading ahead got more cache hits than plain LRU. It also more than doubled estimated throughput compared with keeping the same experts in memory for every prompt, from 3.8 to 10.5 tokens per second.

<figure>
  <img src="{{ site.baseurl }}/assets/img/platos-key-ssd-replay.png" alt="In the 30B trace replay, the fixed cache, scout prefetch and on-demand LRU ran at an estimated 3.8, 10.5 and 11.1 tokens per second and read 1,067, 370 and 319 GB, respectively." />
  <figcaption>All three policies replayed the same Qwen3-30B generations with room for 45 of 128 experts per layer. The replay estimated throughput using the SSD bandwidth assumptions.</figcaption>
</figure>

Plain LRU still came out ahead at about 11.1 estimated tokens per second. I’d been looking at the hit rate to see whether the guesses helped. The scout saved some reads when the model asked for an expert, but it read more data in advance than it saved on misses.

I started by asking how much of a model I’d need to load. The 80B test showed what it could do with one fifth of its routed experts available. How fast that setup would run on my 16 GB Mac, with the scout and disk reads in the loop, is still open.
