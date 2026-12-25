title: 20 questions: how language models work
sum: Tokens, attention, the parts of a transformer, training, and choosing words: the questions of the first half of an interview, with short strong answers. Answer out loud first, then open.
words: interview questions answers llm transformer model basics quiz practice mock interview prepare
---
These twenty questions come up again and again in the first half of an interview. The answers are short on purpose: three or four sentences, with the technical words that people expect. Everything in them you have already learned here.

> ex: Learning to swim|You can read about swimming for a month. The first minutes in the water are still hard. Speaking answers is the water. Say each answer out loud before you open it, even if you are alone in the room.

::steps How to use this page
Read the question | the picture above it may help you
Answer out loud | at most four sentences
Open the answer | did you forget a point?
Not good? | read the lesson behind the link, and come back tomorrow
::

## Where each question lives
::arch The way through the model, with the numbers of the questions
Text | c | questions 1 and 4
Tokens and embeddings | s | question 2
RoPE | s | question 3
Attention | hl | questions 5 to 10
+ | add
Feed-forward or experts | st | questions 11 and 15
+ | add
Chances for the next token | q | question 16
Choose one | ok | questions 19 and 20
skip 4-5
skip 6-7
frame 4-7: × 32 blocks, questions 12 to 14
::

## Text becomes numbers
::ask Questions 1 to 4
1. What is a token, and why not words or letters? || A token is a frequent piece of text, a word or a part of one. With whole words the vocabulary would never be complete, and a new word could not be read. With letters the text would be about four times longer, and each step costs time. Tokens lie between the two. More: [tokens](tokens.html)
2. What is an embedding? || A learned vector for each token, for example 4,096 numbers. Technically it is one row of a table. In training, tokens that are used in a similar way get similar vectors. More: [embeddings](embeddings.html)
3. Why does a transformer need positions, and how does RoPE give them? || Attention compares tokens but does not know their order. "Dog bites man" and "man bites dog" have the same tokens. RoPE turns the query and the key by an angle that grows with the position, so their score depends on the distance between the two tokens. More: [RoPE](rope.html)
4. What limits the context window? || The positions that the model has seen in training, the memory for the KV cache, and the time to read. And long before the limit the quality falls: facts in the middle of a long text are often missed. More: [long texts](long-context.html)
::

## Attention
::matrix Who listens to whom? Each row adds up to 1 (example numbers)
[weights after softmax] heat max=0.7
cols: The, capital, of, France, is
rows: The, capital, of, France, is
1.00, :dim, :dim, :dim, :dim
0.30, 0.70, :dim, :dim, :dim
0.15, 0.55, 0.30, :dim, :dim
0.10, 0.35, 0.15, 0.40, :dim
0.05, 0.35, 0.05, 0.45, 0.10
note: Grey: hidden by the causal mask. The last row decides what comes after "is".
::

::ask Questions 5 to 10
5. Explain query, key and value. || Each token makes three vectors. The query says what the token looks for, the key says what it is about, the value is what it hands over. The score is the dot product of query and key. Softmax turns the scores into weights, and the output is the weighted sum of the values. More: [query, key, value](query-key-value.html)
6. Why do we divide the scores by the square root of d? || The dot product of two vectors with d numbers grows with √d. With large scores softmax gives nearly everything to one token, and then almost no gradient is left for learning. The division keeps the scores at the same size for each d. More: [query, key, value](query-key-value.html)
7. Why several heads? || One head can make only one mix. Several heads look for different things at the same time, for example the subject of the sentence or the word before. Each head works with a smaller part of the vector, so the total work stays about the same. More: [many heads](multi-head.html)
8. What does the causal mask do? || It sets the scores of all later tokens to minus infinity, so their weight is zero. In training the model can learn at all positions at once without seeing the solution. In inference it is the reason why the KV cache is correct. More: [the mask](causal-mask.html)
9. What does attention cost for a text with n tokens? || Every token is compared with every earlier one, so the work grows with n². With a KV cache one **new** token costs work that grows with n. The memory for the score table can be avoided with FlashAttention. More: [FlashAttention](flash-attention.html)
10. Self-attention or cross-attention, what is the difference? || In self-attention query, key and value come from the same text. In cross-attention the query comes from the text that is being written, and keys and values come from another source, for example the original sentence in a translation. More: [encoder and decoder](encoder-decoder.html)
::

## The whole model
::bars Where are the 8 billion weights of Llama 3.1 8B?
Feed-forward | 5.64 billion, 70% | 5.64 | hot
Attention | 1.34 billion, 17% | 1.34 | cool
The two tables of the vocabulary | 1.05 billion, 13% | 1.05 | cool
::

::ask Questions 11 to 15
11. What does the feed-forward part do? || It works on each token alone. It makes the vector 3.5 times wider, applies a curve such as SwiGLU, and brings it back to the old size. Most weights are here, and much of the knowledge seems to be stored here. More: [feed-forward](feed-forward.html)
12. Why residual connections and normalization? || A residual connection adds the input of each part to its output, so information and gradients pass through many blocks. The normalization keeps the numbers in a healthy size. Modern models normalize **before** each part and use RMSNorm. More: [residuals and norms](residuals-and-norms.html)
13. A model has d = 4,096 and 32 blocks. How many parameters? || In a Llama block attention has about 2.5 d² and feed-forward 10.5 d², together 13 d². Times 32 blocks that is 7 billion. The two tables with 128,256 rows add 1 billion. So about 8 billion. More: [count them](count-parameters.html)
14. Encoder only, decoder only, or both? || An encoder like BERT sees the text in both directions, good for sorting and searching. A decoder like GPT or Llama sees only the left side, so it can write. An encoder-decoder like T5 reads with one part and writes with the other. More: [encoder and decoder](encoder-decoder.html)
15. What is a mixture of experts? || The feed-forward part is replaced by many smaller ones, the experts, and a small router chooses a few of them for each token. DeepSeek-V3 has 671 billion weights but uses only 37 billion per token. So you save calculating, but not memory. More: [experts](mixture-of-experts.html)
::

## Learning
::steps From random numbers to an assistant
Pre-training | guess the next token of trillions of tokens | language and knowledge
SFT | some ten thousand good example answers | answers instead of continuing
RLHF or DPO | which of two answers is better? | helpful and polite
RL with checked tasks | right or wrong, in maths and code | longer thinking
::

::ask Questions 16 to 18
16. What is the loss of a language model? || Cross-entropy: minus the logarithm of the chance that the model gave to the right next token. A new model with 128,256 tokens starts at ln(128,256) = 11.8. The value e to the power of the loss is called perplexity: between how many tokens does the model waver? More: [the loss](next-token-loss.html)
17. What is the difference between SFT, RLHF and DPO? || SFT learns from good example answers. RLHF first trains a reward model on choices of people, and then trains the model to get a high reward, with a limit on how far it may move. DPO learns directly from the pairs of better and worse answers, without a reward model. More: [RLHF and DPO](rlhf-dpo.html)
18. How does LoRA work? || All old weights stay frozen. Beside each matrix runs a side road of two thin matrices, for example with rank 16, and only these are trained. For Llama 3.1 8B that is 0.5% of the weights, an 84 MB file. One server can hold the model once and many LoRAs. More: [LoRA](lora.html)
::

## Choosing words
::matrix The same four scores at three temperatures
[chances] heat max=1
cols: Paris, a, the, located
rows: T = 0.5, T = 1, T = 2
0.98, 0.02, 0.01, 0.00
0.81, 0.11, 0.07, 0.01
0.56, 0.21, 0.16, 0.08
::

::ask Questions 19 and 20
19. What do temperature and top-p do? || Both change how the next token is chosen, not the model. Temperature divides the scores before softmax: below 1 the best tokens get even more, above 1 the chances become more equal. Top-p keeps only the smallest group of tokens that has together for example 90%, and draws from it. More: [temperature](temperature.html)
20. What is a hallucination, and what helps against it? || A false statement that sounds right. The model writes what is likely, not what was checked. Give it the sources (RAG), let it use tools, allow "I do not know", and check each statement. Temperature 0 does not cure it. More: [hallucination](hallucination.html)
::

!! Answer in three or four sentences: what it is, why it exists, one number or one price.
!! Say the technical word **and** what it means. That shows that you did not only learn the word.
!! If the question is wide ("explain attention"), use the [two-minute plan](explain-it.html). If it is narrow, answer only this.

?? Which part of a block holds most of the weights?
The feed-forward part, about 70% in Llama 3.1 8B.
?? Which part lets tokens exchange information?
Only attention. Everything else works on each token alone.
?? What is the loss of a model that gives the right token a chance of 50%?
−ln(0.5) = 0.69.
?? You want the same answer as often as possible. Which temperature?
0, always the best token. Tiny differences can still remain.
?? RAG or fine-tuning for prices that change every day?
RAG. The prices are looked up at the time of the question.
