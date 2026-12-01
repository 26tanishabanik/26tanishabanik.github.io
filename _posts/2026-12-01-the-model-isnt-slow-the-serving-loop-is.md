---
layout: post
title: "The Model Isn't Slow. The Serving Loop Is."
subtitle: "A multilingual drafter that made Sarvam-30B faster in vLLM with its original weights."
date: 2026-12-01
---

I'd been curious about speeding up inference in vLLM. There were plenty of reasoning models I could have tried in English. I wanted to ask reasoning questions in Indian languages too, so I picked Sarvam-30B.

I gave Sarvam word problems and STEM questions to see whether a speedup would carry across different kinds of reasoning. I also wanted to see what happened when it had a longer solution to write, so I picked two competition maths problems. I ran each problem in English, Hindi, Bengali and Tamil so I could change the language and keep the maths the same. Sarvam was writing quickly, and it kept going until it hit the length limit I'd set. Each run took several seconds.

I wanted to see where those seconds went. Once it had read the question, vLLM went back to Sarvam for one new token, then went back again for the next. Each pass was short. A long answer needed hundreds of them. Could I get vLLM to use one of those passes to check several tokens together?

## The first shortcut made it slower

vLLM already had a setting I could try. Its `ngram` method looks for repeated text and uses what followed it earlier as a guess. I timed the same English and Hindi reasoning prompts with the setting off and then on, using the same Sarvam checkpoint and GPU. With the setting on, throughput fell by about a quarter.

For speculation to save time, making and checking the guesses had to cost less than generating the same number of output tokens one by one. Sarvam's ordinary decode step took about three milliseconds. Each token calls on a subset of the model's experts and uses about 2.4 billion non-embedding parameters out of roughly 32 billion total. Several guesses can go to different experts, so checking them together could bring more weights into play. I wanted to know how much time that added, so I ran several independent requests in parallel as a proxy for verification. A step processing five tokens took only a little longer than one processing a single token.

Making the guesses was a different story. Even a one-layer drafter would spend most of its time scoring candidates if I gave it Sarvam's entire vocabulary. In the microbenchmark, cutting the draft vocabulary from 262,144 tokens to 32,768 made the draft computations about four times as fast.

That gave me a reason to try [EAGLE-3](https://arxiv.org/abs/2503.01840). Its drafter reads intermediate states Sarvam has already computed. I could train a single layer to turn those states into guesses and give it a short list of tokens to score. Sarvam would still check the guesses with its full vocabulary.

## A short list that works in four languages

I started by ranking tokens by how often they appeared in English responses, borrowing the approach from [FR-Spec](https://arxiv.org/abs/2502.14856). The list worked well on English. On held-out Tamil responses, roughly one token in nine was missing. Each missing token was a place where Sarvam would have to supply the token itself and end the run of accepted guesses.

I kept the list the same size and reserved space for frequent tokens in each language. Then I filled the remaining slots from the combined counts. The list covered about 98% of the tokens in held-out responses across the four languages. The drafter could keep its cheaper output layer and still make useful guesses in Hindi, Bengali and Tamil.

![Both draft vocabularies have the same size. The dots show what fraction of tokens in held-out responses each list could have proposed.]({{ site.baseurl }}/assets/img/eagle3-vocab-coverage.png)

## Making vLLM run the two models together

A token being on the list only tells you the drafter can guess it. To find out whether its guesses would save time, I had to run it alongside Sarvam. The benchmark image used Sarvam's official hotpatch to add the model implementation and registry entry to vLLM 0.15.0. EAGLE-3 was a separate problem. Its [configuration check](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/config/speculative.py#L663-L678) excluded Sarvam, and Sarvam's model class had no interface for passing the internal states to the drafter.

I packaged the EAGLE-3 work as a standard `vllm.general_plugins` entry point using [vLLM's plugin system](https://docs.vllm.ai/en/v0.15.0/design/plugin_system/#how-vllm-discovers-plugins). vLLM discovers it at startup when the package is installed, and the plugin activates when enabled. The Modal benchmarks mount the Python source and call the same registration hook directly. All the EAGLE-3 changes happen at runtime, so they needed no further edits to vLLM's source.

The plugin rebuilds Pydantic's compiled `SpeculativeConfig` validator with a check that accepts Sarvam. Its model subclass exposes the states the drafter needs through `SupportsEagle3` and keeps `BailingMoeModel`'s `torch.compile` support. It builds the model once, so each attention layer registers once in `static_forward_context`. I could then load the original checkpoint alongside the drafter with CUDA graphs enabled.

![Sarvam hands states from before layers 2, 9 and 16 to the drafter, which shares Sarvam's 2 GiB embedding table. The drafter guesses from a 32K vocabulary, and Sarvam checks the guesses with its full 262K vocabulary.]({{ site.baseurl }}/assets/img/eagle3-architecture.png)

I also wanted the models to share the token embedding table. Sarvam stored it under a different attribute name from the one vLLM looked for. The plugin exposes the same table through the `embed_tokens` property that [vLLM's embedding-sharing code](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/v1/spec_decode/eagle.py#L1145-L1196) checks. That avoided a second 2 GiB copy on the GPU.

The draft checkpoint needed one more fix. In this release, `EAGLEConfig` leaves a top-level `rope_theta` outside the `rope_parameters` the rotary code reads. The exporter puts Sarvam's base of 8,000,000 inside `rope_parameters` to prevent the drafter from silently [falling back to 10,000](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/model_executor/layers/rotary_embedding/__init__.py#L58-L60).

## The drafter worked on familiar questions

I trained the draft model using Sarvam's responses and the internal states it produced as it ran. The first version looked good on validation. When I gave it [MMLU-Pro STEM](https://huggingface.co/datasets/ai4bharat/indic-mmlu-pro) questions in vLLM, it guessed too few tokens correctly to pay for drafting. Sarvam was faster by itself.

I suspected I'd wired something up wrong. I ran the same checkpoint and prompt in the training code and in vLLM. Both saw the same weights and intermediate states, and both made the same first guess. Then I kept the live engine and checkpoint fixed and swapped the prompts. On questions like the ones it had trained on, the drafter sped up generation. On the STEM questions, the gains disappeared.

![The first drafter in the same vLLM setup on two sets of eight questions. Changing the questions changed both how often Sarvam accepted a guess and how fast it generated.]({{ site.baseurl }}/assets/img/eagle3-v1-to-v2.png)

The first training set was mostly grade-school maths and question answering. For the next version I added more science and a wider mix of instructions across the four languages. I kept the Indic-AIME and MMLU-Pro STEM questions and the held-out GSM8K-Indic examples out of training. I also reduced the size of the updates to the draft output layer, which I had initialised from Sarvam. Both changes went into the same training run. With Sarvam and the drafter on one H100, training took under half an hour.

I also found a small cost in the serving path. After scoring the shortened list, vLLM put those scores back into an array the size of the full vocabulary just to find the largest one. I added a switch to the plugin that patches `compute_logits` at startup to return a `Direct32KLogitsProxy`. It lets vLLM pick the highest score on the short list and look up the corresponding Sarvam token. I could turn the switch off to time the original path. Both paths had the same acceptance length, and the direct lookup saved **0.06–0.08 ms per step** with one request at a time. The expansion is in [vLLM's EAGLE-3 output code](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/model_executor/models/llama_eagle3.py#L313-L335).

## How much time the drafter saved

I timed Sarvam on its own and with the new drafter, using the same Sarvam weights, questions, H100 and vLLM setup. The drafter was the only model I trained.

I went back to the STEM benchmark that had exposed the first drafter's weakness. With the second drafter, generation was **17% faster** on the full test. The measured accuracy was close to the original run, with one more correct answer out of eighty. Shorter STEM runs showed a few answers changing across settings. Checking several tokens together can change the numerical result even in greedy generation, as [Thinking Machines Lab explains in its work on batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

The largest overall gain was on the [Indic-AIME competition maths prompts](https://huggingface.co/datasets/ai4bharat/indic-aime-2026). The drafter gave **1.55× the throughput** of the run with Sarvam alone. Generating the full token allowance took about three seconds per request, down from nearly five. The drafter also gave a **1.51× speedup** on held-out [GSM8K-Indic word problems](https://huggingface.co/datasets/sarvamai/gsm8k-indic). The speedups were 1.65× in English, 1.50× in Hindi, 1.46× in Bengali and 1.45× in Tamil.

![Sarvam alone and with the EAGLE-3 drafter. Each comparison ran on one H100 with CUDA graphs enabled, one request at a time. The STEM bar shows the shorter draft-depth sweep.]({{ site.baseurl }}/assets/img/eagle3-speedups.png)

## Why the fourth guess gave back some of the gain

Three guesses worked best on the competition maths runs, at **505 tokens per second**. Giving the same drafter a fourth guess let Sarvam accept slightly more tokens per pass, and throughput fell to **463 tokens per second**. The extra guess cost more time than it bought back.

I went back to the timings from before training. I subtracted the verification estimate and the cost of the benchmarked draft operations from the live four-guess step. About **1.26 ms** was left over, roughly two-fifths of the time Sarvam normally spends generating one token.

![A comparison of the live step with separate estimates for verification and drafting. The orange segment is the time those estimates leave unaccounted for.]({{ site.baseurl }}/assets/img/eagle3-wall.png)

The [vLLM draft loop](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/v1/spec_decode/eagle.py#L475-L599) shows some of the work in between guesses. Python advances the position, looks up the cache slot, prepares the attention inputs and starts the next draft pass. In this release the drafter uses [piecewise CUDA graphs](https://github.com/vllm-project/vllm/blob/v0.15.0/vllm/v1/spec_decode/eagle.py#L255-L270). The gap also includes operations such as attention and embeddings that I left out of the microbenchmark. A trace of the live run would tell me how much time each part actually takes.

The gain also depended on how many requests shared the GPU. Four concurrent requests gained throughput in my test. At eight, ordinary decoding was faster. For the long maths runs I started with, I'd use three guesses. To make a fourth worthwhile, I'd start by profiling the work vLLM does between guesses.
