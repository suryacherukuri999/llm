title: 20 questions: inference on one card
sum: Prefill and decode, the KV cache, quantization, speculative decoding, fusion: the questions that decide an interview for inference work, with short strong answers and the numbers.
words: interview questions answers llm inference one card quiz practice mock interview prepare optimise latency
---
This is the heart of the interview. Somebody who can answer these twenty questions with numbers has understood what a graphics card does while a model writes. As before: answer out loud first, then open.

> ex: The doctor and the stomach ache|A bad doctor gives the same pill to everybody. A good one first asks: where does it hurt, since when, after eating? Inference is the same. "Use quantization!" is a pill. "Which phase is slow?" is the question of a good doctor.

## The two phases
::lanes One request on the card, and what each part is waiting for
x: 0, 100 ms, 200 ms, 300 ms, 400 ms, 500 ms, 600 ms
lane Queue :: 0-1 wait:warm
lane Prefill :: 1-2 calculate:hot
lane Decode :: 2-6 fetch, fetch, fetch ... one token per step:cool
mark 2: first token
::

::ask Questions 1 to 5
1. What are prefill and decode? || Prefill reads the whole prompt in one parallel pass and ends with the first token. It is limited by calculating. Decode writes one token per pass, and each pass must fetch all weights, so it is limited by the memory speed. Most tricks help only one of the two. More: [prefill and decode](prefill-decode.html)
2. Why is decode limited by the memory and not by calculating? || For one user each weight is fetched once and used for one multiplication and one addition. In the time in which an H100 fetches one byte, it could do about 295 operations. So the calculating units wait nearly all the time. In a batch the weights are fetched once and used for all users. More: [memory-bound](memory-bound.html)
3. How fast can Llama 3.1 8B write for one user at most? || Memory speed divided by the size of the weights: on an H100 3,350 ÷ 16.06 = 209 tokens per second in BF16, twice as many in FP8, about 740 in 4 bits. More calculating power would not change this. More: [memory-bound](memory-bound.html)
4. What are TTFT and TPOT, and what makes them worse? || TTFT, time to first token, is queue plus prefill. Long prompts and a full server make it worse. TPOT, time per output token, is one decode step. Big batches, big caches and foreign prompts in between make it worse. The whole time is TTFT + (tokens − 1) × TPOT. More: [measuring](latency-measures.html)
5. Somebody sends a prompt with 100,000 tokens. What happens? || Reading takes about 8 seconds on one H100 with the 8B model, because the attention part grows with the square of the length. The cache needs 13 GB, as much as 50 normal chats. So read in pieces between the steps of the others, keep the cache for the next question, or search for the right pages first. More: [chunked prefill](chunked-prefill.html)
::

## The KV cache
::note The formula, with Llama 3.1 8B and 70B
2 × blocks × KV heads × head size × bytes || for one token of one user
2 × 32 × 8 × 128 × 2 = 131,072 bytes || 8B: 8,192 tokens are 1.07 GB, 52 such chats fit on an H100
2 × 80 × 8 × 128 × 2 = 327,680 bytes || 70B: 8,192 tokens are 2.7 GB
::

::ask Questions 6 to 10
6. What does the KV cache keep, and why is that correct? || The keys and values of all earlier tokens, in every block. They can never change, because the causal mask hides later tokens from earlier ones. The query is not kept, because only the new token asks. More: [the KV cache](kv-cache.html)
7. How large is it, and what does that limit? || 2 × blocks × KV heads × head size × bytes per number, for each token of each user. For Llama 3.1 8B that is 131 KB per token. What is left on the card after the weights is the pool for all users, so this number limits how many people a card can serve. More: [its size](kv-cache-size.html)
8. How can you make it smaller? || Fewer KV heads (GQA) or a compressed form (MLA), but that is decided when the model is built. FP8 instead of BF16 halves it with hardly any loss. A sliding window puts a limit on it. And equal beginnings are stored only once for all users. More: [a smaller cache](kv-compression.html)
9. What is the difference between MQA, GQA and MLA? || In MQA all query heads share one KV head. In GQA small groups share one: Llama 3.1 8B has 32 query heads and 8 KV heads. MLA stores one short vector per token and makes the keys and values of all heads from it. DeepSeek reports that this costs no quality. More: [MQA, GQA, MLA](mqa-gqa-mla.html)
10. What does FlashAttention change? || Not the result. It calculates the scores in small tiles that fit into the quick memory on the chip and never stores the big table. So the memory grows in a straight line instead of the square. The number of calculations stays the same. More: [FlashAttention](flash-attention.html)
::

## Fewer bits
::bars Highest speed for one user, Llama 3.1 8B on an H100 (calculated)
BF16, 16.1 GB | 209 tokens per s | 209 | hot
FP8, 8.0 GB | 417 tokens per s | 417 | warm
4 bits, 4.5 GB | 744 tokens per s | 744 | good
::

::ask Questions 11 to 14
11. What is quantization, and why does it make writing faster? || Each weight is stored as a small number, with one scale for a whole group. In 4 bits a model needs about 30% of the memory. Writing gets faster because fewer bytes must be fetched, not because calculating is cheaper. More: [quantization](quantization.html)
12. GPTQ, AWQ, SmoothQuant: one sentence each. || GPTQ rounds column by column and lets the other columns balance the error. AWQ makes the weights behind large inputs bigger before rounding, so that their error counts less. SmoothQuant moves the giants from the activations into the weights, so that both can be rounded to 8 bits. More: [GPTQ](gptq.html), [AWQ and SmoothQuant](awq-smoothquant.html)
13. Why are activations harder to round than weights? || A few channels carry outliers, values many times larger than the rest. One scale for all would press the normal values together near zero. Ways out: FP8, which can hold small and large numbers, one scale per channel, or SmoothQuant. More: [outliers](awq-smoothquant.html)
14. Which format do you choose for a server? || First FP8, if the card has units for it: half of the memory and practically no loss. If memory is short or few users want high speed, 4 bit weights with AWQ or GPTQ, or NVFP4 on the newest cards. Then test with your own hard cases. More: [how to choose](choose-compression.html)
::

## Less work for the same text
::tokens One round of speculative decoding: four guesses, three are right
row The helper guesses: The{cool}| soup{cool}| was{cool}| cold{hot}
row The big model checks: The{ok}| soup{ok}| was{ok}| burned{ok}
row New in the text: The{ok}| soup{ok}| was{ok}| burned{ok}
note: One pass of the big model, four new tokens: three good guesses and one word of its own.
::

::ask Questions 15 to 19
15. How does speculative decoding work, and does the text get worse? || A small model guesses some tokens, and the big one checks all of them in one pass. Right guesses stay, the first wrong one is replaced. Accept a guess with the chance big ÷ small, and the text has exactly the same distribution as without the helper. More: [speculative decoding](speculative-decoding.html)
16. When does it not pay? || On a full card, because then no calculating power is idle. When the guesses are often wrong, for example at a high temperature. And when the big model is itself small. In a study of 2026 it was 1.73 times faster with 1 user, but only 1.21 times with 128. More: [speculative decoding](speculative-decoding.html)
17. What are Medusa, EAGLE and MTP? || Guessers without a second full model. Medusa adds extra heads that guess the tokens after the next one. EAGLE is a small network that uses the inner vectors of the big model. MTP is such a part that the maker has trained together with the model. More: [better guessers](medusa-eagle.html)
18. What does layer fusion do? || It puts several operations into one kernel, for example the multiplications for q, k and v. The result and the number of calculations stay the same. But the data makes fewer trips to the memory and fewer programs must be started. Compilers find such places by themselves. More: [fusion](fusion.html)
19. Distillation, pruning, quantization: what is the difference? || Quantization keeps the model and stores it with fewer bits. Pruning removes weights, heads or whole blocks. Distillation trains a smaller model with the answers of a big one. If you combine them, distil first and quantize last. For little work quantization brings the most. More: [distillation](distillation.html)
::

## The question that ends most interviews
::flow Question 20: "The model is too slow. What do you do?"
First word late?:p@0,0 | Queue or long prompts:c@1,0 | More copies, prefix cache:ok@2,0
Measure first:hl@0,1
Text comes slowly?:p@0,2 | Batch, cache or weights:c@1,2 | Fewer bits, guess ahead:ok@2,2
Measure first > First word late?
Measure first > Text comes slowly?
First word late? > Queue or long prompts
Text comes slowly? > Batch, cache or weights
Queue or long prompts > More copies, prefix cache
Batch, cache or weights > Fewer bits, guess ahead
::

Say it in this order: which phase, which cause, then which tool. A list of tools without a cause sounds like the bad doctor.

!! First the phase, then the cause, then the tool. Never start with a tool.
!! Three limits explain nearly everything: calculating (prefill), memory speed (decode), memory size (number of users).
!! Each answer gets stronger with one number: 131 KB per token, 209 tokens per second, 30% of the size in 4 bits.

?? The weights have 40 GB, the memory fetches 2,000 GB per second. Highest speed for one user?
50 tokens per second.
?? TTFT is 0.4 s and TPOT is 20 ms. How long does an answer with 301 tokens take?
0.4 + 300 × 0.02 = 6.4 seconds.
?? A model has 48 blocks, 8 KV heads, head size 128 and an FP8 cache. Bytes per token?
2 × 48 × 8 × 128 × 1 = 98,304.
?? A new card has twice the calculating power and the same memory. What gets faster?
Reading prompts and full batches. The text of a single user does not.
?? Name one trick for prefill and one for decode.
Prefill: prefix caching. Decode: fewer bits or speculative decoding.
