title: Thirty words you will hear all the time
sum: The most used words about LLMs, sorted into five groups. One line each, with a picture, and a link to the lesson that explains it properly.
words: glossary vocabulary terms dictionary cheat sheet definitions token context parameter embedding attention kv cache quantization ttft tpot throughput batching hallucination rag agent
---
Every field has its own words, and in an interview they come fast. You do not have to learn this page by heart. Read it once now, and come back when a word is missing. Behind each word stands the lesson that explains it from zero.

> ex: Words of a sport|Nobody understands a football report on the first day: offside, corner, extra time. After ten words everything suddenly makes sense. It is the same here.

## Words about text
::tokens Tokens: what a model reads instead of letters and words
row Text: Transform|ers| are| great|!
ids: 12200, 409, 553, 2212, 0
::

::stack Six words about text
cols: Word | In one line
{tcp} [Token](tokens.html) | A piece of text with a number: a short word or a part of a word
{tcp} [Tokenizer](bpe.html) | The program that cuts text into tokens and puts it together again
{tcp} [Vocabulary](tokens.html) | The list of all tokens a model knows, often 100,000 to 250,000
{tcp} [Prompt](context-window.html) | Everything you give the model to read
{tcp} [System prompt](chat-templates.html) | The house rules at the top of the prompt, written by the app
{tcp} [Context window](context-window.html) | The most tokens that fit into one request, question and answer together
::

## Words about the machine
::flow Where these words sit in the machine
Token numbers:c@0,0 | Embedding:s@1,0 | Attention:hl@2,0
Logits:s@0,1 | Many blocks like this:t@1,1 | Feed-forward:s@2,1
Chances:ok@0,2
Token numbers > Embedding
Embedding > Attention
Attention > Feed-forward
Feed-forward > Logits
Logits > Chances: softmax
::

::stack Six words about the machine
cols: Word | In one line
{ip} [Parameter, weight](inside-a-model-file.html) | One learned number. "8B" means eight billion of them
{ip} [Embedding](embeddings.html) | The list of numbers that stands for the meaning of a token
{ip} [Transformer](whole-model.html) | The kind of machine inside every [LLM](what-is-an-llm.html): a stack of equal blocks
{ip} [Attention](attention-idea.html) | The part where each token looks at the tokens before it
{ip} [Logits](next-token.html) | The raw scores for every possible next token
{ip} [Softmax](softmax.html) | Turns raw scores into chances that add up to 100%
::

## Words about learning
::steps Three steps from random numbers to an assistant
Pre-training | Guess the next word of trillions of tokens | the result: a base model
Fine-tuning | Learn from good examples of questions and answers | the result: an instruct model
Reward training | Get points for good answers (RLHF, DPO, GRPO) | helpful, careful, can think
::

::stack Six words about learning
cols: Word | In one line
{app} [Loss](next-token-loss.html) | One number that says how wrong the guess was
{app} [Gradient](gradient-descent.html) | For each weight: which way to turn it, and how strongly
{app} [Fine-tuning](fine-tuning.html) | Training a finished model a bit more, on your own examples
{app} [LoRA](lora.html) | Cheap fine-tuning: only small extra tables learn, the rest stays
{app} [Distillation](distillation.html) | A small model learns from the answers of a large one
{app} [RLHF](rlhf-dpo.html) | Training with rewards for answers that people like better
::

## Words about speed
These are the ones that decide an inference interview.

::lanes One answer on a time line: TTFT and TPOT
x: 0, 100 ms, 200 ms, 300 ms, 400 ms, 500 ms
lane GPU :: 0-2 prefill: read the prompt:cool; 2-3 token 2:ok; 3-4 token 3:ok; 4-5 token 4:ok
lane You see :: 2-3 word 1; 3-4 word 2; 4-5 word 3
mark 2: TTFT = 200 ms
mark 3: one step = TPOT
::

::stack Six words about speed
cols: Word | In one line
{hot} [Prefill](prefill-decode.html) | First phase: the whole prompt is read at once
{hot} [Decode](prefill-decode.html) | Second phase: one new token per step
{hot} [KV cache](kv-cache.html) | Kept notes about all earlier tokens, so that nothing is calculated twice
{hot} [TTFT](latency-measures.html) | Time to first token: how long until something appears
{hot} [TPOT](latency-measures.html) | Time per output token: how long between two tokens
{hot} [Throughput](latency-or-throughput.html) | Tokens per second for all users together
::

## Words about running it
::batch Batching: several requests share the card. When one ends, the next one gets its place
cols: 1, 2, 3, 4, 5, 6, 7, 8
x: steps
row Place 1: Ap, A, A, A*, Dp, D, D, D
row Place 2: Bp, B, B, B, B, B, B, B*
row Place 3: Cp, C, C*, Ep, E, E, E, E
::

::stack Six words about running it
cols: Word | In one line
{eth} [Quantization](quantization.html) | Store the weights with fewer bits: smaller and quicker, a little less exact
{eth} [Batching](batching.html) | Calculate for many people in the same step
{eth} [vLLM, SGLang](serving-engines.html) | Free programs that serve a model to many people
{eth} [RAG](rag.html) | Search in your documents first, then answer with what was found
{eth} [Agent](tools-agents.html) | A model that uses tools in a loop until the job is done
{eth} [Hallucination](hallucination.html) | A wrong answer that sounds right
::

## How the words hang together
::flow One sentence with twelve of these words
A prompt:c@0,0 | Tokens:s@1,0 | Embeddings:s@2,0
KV cache:cache@0,1 | Transformer blocks:hl@1,1 | Weights:db@2,1
Next token:ok@0,2 | Softmax:s@1,2 | Logits:s@2,2
A prompt > Tokens: tokenizer
Tokens > Embeddings
Embeddings > Transformer blocks
Weights > Transformer blocks
Transformer blocks <> KV cache
Transformer blocks > Logits
Logits > Softmax
Softmax > Next token: sampling
::

> tip: How to use this page|Cover the right side of a list with your hand and say each word in your own words. If you can do that for all thirty, you can follow any conversation about LLMs.

!! Prefill is limited by calculating power, decode by memory speed. That is why they are tuned differently.
!! TTFT is what a user feels first. TPOT decides how smooth the text runs. Throughput decides what it costs.
!! The context window counts prompt and answer together, in tokens and not in words.

?? What is the difference between a token and a word?
A token is a piece from the model's own list. Short words are one token, long or rare words are several.
?? What are logits?
The raw scores the model gives to every token in its vocabulary. Softmax turns them into chances.
?? What does the KV cache keep?
For every earlier token its key and its value in every block, so that they are not calculated again.
?? Name the three measures of speed.
Time to first token, time per output token, and throughput for all users together.
?? What is the difference between fine-tuning and RAG?
Fine-tuning changes the weights. RAG leaves the model alone and puts found text into the prompt.
