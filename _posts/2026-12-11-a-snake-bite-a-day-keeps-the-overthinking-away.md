---
layout: post
title: "A Snake Bite a Day Keeps the Overthinking Away"
subtitle: "Modeling LLM overthinking as an absorbing Markov chain where a backward snake can actually make a model finish faster when needed."
description: "Part 1 of a 5-part series: using Marcus du Sautoy's Snakes & Ladders Markov chain to catch LLM overthinking and transfer zero-shot onto unseen puzzles."
date: 2026-12-11
author: Tanisha Banik
---

This whole project started with a two-minute [Oxford Mathematics reel](https://www.instagram.com/reel/Dd6jsg8iqDF/) by **Marcus du Sautoy** talking about his book *Around the World in 80 Games*.

In the clip, he talks about **Snakes and Ladders**, a game I also grew up playing, although occasionally, which has ancient roots in India as a teaching tool about karma. Ladders were good actions lifting you toward Paradise; snakes were bad actions dragging you away. Since there are no player choices in Snakes and Ladders, the interesting math isn't about *playing* the game, it is about *designing* the board. Too many snakes and the game drags on forever; too many ladders and it ends too fast.

To measure a board, you put every square into a transition matrix `Q` — rows for where you are, columns for the odds of landing on every other square. From any square, the expected number of rolls left (`E`) is simply 1 roll now, plus the average expected rolls left from wherever you land next: `E = 1 + Q · E`. Subtract `Q · E` from both sides and solve for `E`, and you get `E = (I − Q)⁻¹ · 1`. When du Sautoy ran that calculation on an ancient Indian board, the answer came out to 56 rolls.

Then he tried a simple experiment: *what happens if you remove one small snake from the board?*

Naturally, you expect 56 rolls to drop. Instead, it jumped up to 77 rolls.

Looking closely at the board explained why: that specific snake sat right after a massive ladder. Getting bitten pulled you back just far enough to give you a second chance at climbing the big ladder instead of trudging all the way around. Out of curiosity, du Sautoy translated the Sanskrit label written on that helpful snake. It was **drunkenness**.

> *"Drunkenness might help you get to Paradise."*

Watching that clip, I couldn't stop thinking about reasoning LLMs.

## From Paradise to overthinking models

If you have ever watched a reasoning model solve a puzzle that has a clean shortcut, you know the exact situation I am talking about. Halfway through, the model spots the shortcut and writes down the right answer. Then, instead of stopping, it writes *"Wait, let me double-check..."* and spends the next maybe few thousand tokens talking itself out of its own answer until it runs out of context and gets the question wrong.

Inspired directly by du Sautoy's experiment, I wanted a reusable mathematical board underneath the model's reasoning that could bring shortcuts out naturally:

- A **ladder** is spotting a shortcut and committing cleanly to the answer.
- Reasoning like this is the `"Wait... let me verify..."` overthinking loop.
- A **snake** is a **second chance** catching a wandering model and pulling it back to take the shortcut, thus giving it a second chance.

There is one huge catch, though and you can feel it yourself in ten seconds below. Drag the slider for how reliably the model actually takes the ladder (p<sub>L</sub>) and toggle the snake ON and OFF.

<figure style="margin: 28px 0;">
  <iframe src="{{ site.baseurl }}/assets/demos/snl-markov-paradox.html" title="The Helpful Snake Paradox — Interactive Absorbing Markov Chain" style="width:100%; height:640px; border:0; border-radius:14px; background:#fbfaf7;" loading="lazy"></iframe>
  <figcaption>Live absorbing Markov solver running directly in your browser. When the model knows how to climb the ladder (high p<sub>L</sub>), the backward snake cuts expected turns. When the model refuses the ladder (low p<sub>L</sub>), the exact same snake traps it in a loop.</figcaption>
</figure>

Try dragging the slider down to **10%**. The exact same snake that helped at **90%** suddenly makes everything *worse* because sending the model back just makes it miss the ladder all over again.

That single flip explains half of what happened in my early experiments with Qwen3-4B. On puzzles where Qwen3-4B already knew how to climb the shortcut ladder (like letter shifts, number series, and cancellation puzzles) but just could not stop re-checking, a Snakes & Ladders board had huge leverage. On puzzles where it simply refused the shortcut (p<sub>L</sub> ≈ 0), blindly restarting it did nothing at all.

## Why "just stop when the model sounds confident" fails

Before building a full Markov board, I checked the simplest possible alternative: **confidence-based early stopping** (known as [DEER](https://arxiv.org/abs/2504.15895), which stops generation as soon as the model's candidate answer crosses 95% confidence).

It sounded reasonable. On real `Qwen3-4B` traces, it didn't work.

On cancellation puzzles (like expressions where giant numbers cancel out cleanly), bare Qwen already struggled at **53.8%** accuracy (`43 / 80`) because it kept re-checking for ~7,350 tokens on average. When I turned on 95% confidence early stopping, accuracy collapsed to **1.25%** (`1 / 80`) therefore breaking **43** answers that bare Qwen would have gotten right.

<figure>
  <img src="{{ site.baseurl }}/assets/img/snl-deer-trap-vs-board.svg" alt="Comparison on 80 held-out cancellation puzzles: DEER stops at token ~55 on an early 99%-confident wrong guess and collapses to 1.25%, bare Qwen3-4B gets 53.8% at 7,937 median tokens, and the Markov Board waits until the verified answer locks in to reach 77.5%." />
  <figcaption>Both the early reflex guess and the real solved answer sit above 95% surface confidence. A threshold stops on the first spike and collapses to 1.25%; the Markov board recognizes Square 1 as a trap and waits for the ladder top (77.5%).</figcaption>
</figure>

Why? Because in the first 50 tokens, the model often blurted out a lazy early guess (like `"0"`) with **99% surface confidence**. A naive threshold cannot tell the difference between *"confident because I just blurted out a reflex guess on Square 1"* and *"confident because I actually worked out the answer and climbed to Square 24."*

That was the real job for the Snakes & Ladders board: **tell those two states apart without cheating by counting tokens.**

## Turning a live reasoning trace into a 24-square board

Instead of looking at how many tokens Qwen had written (a position shortcut that breaks on any new puzzle length), I measured 12 position-free behavioral signals at regular checkpoints along a trace, i.e., things like whether Qwen's candidate answer had stabilized across steps, whether it had flipped away from its initial reflex guess, whether its confidence was climbing or oscillating and whether doubt markers were spiking.

We clustered those behavioral states into 24 board squares (plus Square 25, `SOLVED`), fitted the transition matrix `Q` and exact expected steps to solve `E` once on just 40 training puzzles from two domains (`series` and `cancellation`) and then froze the board.

<figure>
  <img src="{{ site.baseurl }}/assets/img/snl-trace-to-board-pipeline.svg" alt="Four-stage pipeline: raw Qwen3-4B trace to 12 position-free behavioral signals to 24 clustered board squares separating Square 1 early reflex traps from Square 24 ladder tops, into a frozen Markov board E = (I - Q)^-1 * 1." />
  <figcaption>Because the 12 signals never look at token position, the board separates a 99%-confident reflex guess on Square 1 from a verified answer at the top of the ladder — and transfers zero-shot to completely unseen puzzle types.</figcaption>
</figure>

When I first built a visual version of the board to watch Qwen play with a single game piece tracking Qwen's reasoning state as it thinks and it looked wrong: Qwen's piece was hopping backwards without a snake or sitting on the foot of a ladder without climbing it. Fixing the visualization actually sharpened my own thinking about the rules: in a real Ludo style Snakes & Ladders board, normal thinking only walks forward; stepping onto a ladder foot climbs straight up and a doubt snake has to sit *past* the ladder so sliding down puts you right behind it for another shot.

Below is the finished board replaying four real recorded `Qwen3-4B` runs. Hit **Play** (or **Step** at `0.5x` speed) and watch what happens when Qwen hits the early wrong guess in Example 3 or gets bitten by the doubt snake in Example 2 and climbs back to `SOLVED`.

<figure style="margin: 28px 0;">
  <iframe src="{{ site.baseurl }}/assets/demos/snl-board-replay.html" title="Watch Qwen3-4B Play the Snakes & Ladders Markov Board" style="width:100%; height:760px; border:0; border-radius:14px; background:#fbfaf7;" loading="lazy"></iframe>
  <figcaption>Four real recorded Qwen3-4B traces mapped onto the 24-square Markov board. Pick any example from the dropdown, adjust playback speed, and compare the bare model's outcome against the board's early commit.</figcaption>
</figure>

## The real test: dropping the board onto a puzzle it had never seen

Fitting a board on `series` and `cancellation` puzzles and doing well on more `series` and `cancellation` puzzles is nice but not proof that the representation is reusable.

So I took that exact frozen board, zero re-fitting, zero threshold tweaks and dropped it onto 120 unseen `shifts-only` string puzzles (a completely different task where bare `Qwen3-4B` times out at 8,192 tokens 3/4 of the time).

| Puzzle Set | Bare `Qwen3-4B` | Naive Confidence (`DEER`) | Frozen Markov Board | Token Change (Mean) |
| :--- | :---: | :---: | :---: | :---: |
| **`series`** *(80 held-out)* | `95.0%` (`76/80`) | `70.0%` (`23` broken wins) | **`100.0%` (`80/80`)** | `−46.8%` (`3,723 → 1,979`) |
| **`cancel`** *(80 held-out)* | `53.8%` (`43/80`) | `1.25%` (`43` broken wins) | **`77.5%` (`62/80`)** | `−33.6%` (`7,350 → 4,879`) |
| **`shifts-only`** *(120 unseen!)* | `25.0%` (`30/120`) | `66.7%` (`80/120`) | **`72.5%` (`87/120`)** | **`−53.8%` (`7,916 → 3,659`)** |

Look at that unseen **`shifts-only`** row:
- Accuracy nearly **tripled**, jumping from **25.0% → 72.5%** (`30 / 120 → 87 / 120`).
- It rescued 57 puzzles that bare Qwen had failed with zero broken wins.
- Median length dropped **56.7%** (`8,192 → 3,545` tokens), giving **6.27×** better tokens-per-win efficiency on a domain the board had never seen during fitting.

Even more revealing: across those 120 unseen puzzles, **71** times Qwen actually *found the right answer early* and then talked itself out of it until hitting the token limit. Our snake detector caught **42** of those 71 spirals in flight and on traces where the snake fired, bare Qwen solved only **9.1%**, whereas rewinding to Qwen's pre-doubt peak quadrupled accuracy to **36.4%** even before the full ladder-commit rule kicked in.

## One quiet catch

Watching Qwen's game piece climb a ladder on an unseen puzzle was genuinely fun and really interesting right up until I realised the catch.

The board worked, without ever changing the player(the model). Take the board away and Qwen still does not know how to climb a ladder on its own.

What happens if we try to teach the player itself and drop this game onto messy real math instead of clean string puzzles? That is where **Part-2** picks.
