title: Fifteen sentences that cost you the job
sum: Wrong sentences that sound right: about the model, about speed and memory, and about the talk itself. Each one with the better sentence and the reason, so that you never say them again.
words: common mistakes interview misconceptions wrong llm inference myths gpu utilisation kv heads flashattention linear quantization faster moe memory temperature zero deterministic average latency tools before cause bluffing red flags
---
Interviewers hear the same wrong sentences every week. Most of them are half true, and that is the danger: you say them with a firm voice, and the other person makes a note. Here are fifteen of them, each with the better sentence.

> ex: The tourist guide|A guide says: "This tower is 800 years old." A guest asks: "But was it not built again after the fire?" One wrong sentence, and nobody believes the other twenty. A small and careful sentence ("the lower part is 800 years old") would have been stronger.

## About the model
::stack Five sentences and their better version
cols: People say | Say this
{plain} "It looks up the answer in its training data" | nothing is looked up. Only [weights](inside-a-model-file.html) are left, and they make some next tokens more likely
{plain} "It remembers our last chat" | the model remembers nothing. The app [sends the old text again](press-enter.html)
{plain} "One million tokens of context, so it knows my whole archive" | it [accepts](long-context.html) them. If it finds a detail in the middle must be tested
{plain} "Softmax chooses the best word" | softmax makes chances. The [sampler](temperature.html) chooses
{plain} "Temperature 0 always gives the same answer" | no dice, but [rounding](same-question.html) still depends on the other users
::

## About speed
### "The GPU is at 100%, so we need more cards"
This number only says that **some** program was running. One lonely user is enough for that:

::bars Llama 3.1 8B on an H100: what is really used? (calculated)
What the tool shows, 1 user | 100% | 100 | hot
Real calculating power, 1 user | 0.3% | 0.8 | good
Real calculating power, 64 users | 11% | 10.6 | good
::

Better: "I look at the [queue, the KV cache and TTFT](monitoring.html)."

### "A chip with more FLOP makes the text faster"
Not for one user. Writing waits for the [memory](memory-bound.html). More FLOP help with reading long prompts and with full batches.

### "Batching makes it faster for everybody"
It makes the **card** faster, and each user a bit slower:

::bars Tokens per second, Llama 3.1 8B on an H100
1 user: this user gets | 205 | 205 | good
64 users: each one gets | 102 | 102 | warm
64 users: the card writes | 6,531 | 6531 | good
::

### "Quantization is faster because small numbers are easy to calculate"
Sometimes that is true as well, but the main reason is another one: **fewer bytes must be fetched**. That is why 4 bit weights help with writing even on cards that have no units for 4 bits. More in [quantization](quantization.html).

### "FlashAttention makes attention linear"
Only the **memory** becomes linear. The number of [calculations](flash-attention.html) is still quadratic:

::curve Work and memory for longer texts (both start at 1)
x: length of the text, in thousand tokens
y: times more than for 1,000 tokens
xr: 1, 8
yr: 0, 70
xt: 1=1, 2=2, 4=4, 6=6, 8=8
yt: 0=0, 16=16, 36=36, 64=64
line calculations [hot]: 1 1, 2 4, 3 9, 4 16, 5 25, 6 36, 7 49, 8 64
line memory [good]: 1 1, 8 8
::

### "The average is 0.6 seconds, everything is fine"
If 95 people wait 0.3 seconds and five wait 6 seconds, the average is 0.585. Nobody felt this number, and five people have left. Give [p95 or p99](latency-measures.html).

## About memory and quality
### "The KV cache saves memory"
It **costs** memory and saves calculating. If you mix this up, the interviewer hears that you have learned the word, not the idea.

### "The cache has 32 heads"
::note Llama 3.1 8B: the most common mistake in the calculation
2 × 32 blocks × 32 heads × 128 × 2 = 524,288 || wrong: these are the query heads
2 × 32 blocks × 8 KV heads × 128 × 2 = 131,072 || right: num_key_value_heads in the config file
Four times too much || you would order four times as many cards
::

### "This mixture of experts has 37 billion active weights, so it needs 37 GB"
::mem DeepSeek-V3 with 8 bits per weight
unit: GB
max: 671
bar Must be loaded :: 671 all experts:hot
bar Used for one token :: 37 :ok; 634 waits:gap
::

Nobody knows which [experts](moe-serving.html) the next token will need, so all of them must be there.

### "Speculative decoding is faster but a bit worse"
The [rule of accepting](speculative-decoding.html) keeps exactly the distribution of the big model. The text is as good as before. What it can cost is throughput on a full card.

## About the talk itself
::flow Two ways to answer "the model is too slow"
Question:c@0,1
List of tools:bad@1,0 | "Which of them, and why?":bad@2,0
Which phase?:p@1,2 | Which cause?:p@2,2 | One tool, one number:ok@2,3
Question => List of tools: weak
List of tools => "Which of them, and why?"
Question +> Which phase?: strong
Which phase? > Which cause?
Which cause? +> One tool, one number
::

::steps What good candidates do differently
Ask for the numbers first | "How long are the prompts? How many people? What is the time limit?"
Think out loud | the other person can only judge what they hear
Name the price of each idea | "This saves memory, but it costs some quality. I would test it"
Say "I do not know" once | and then: "I would find out by measuring this"
Stop after two minutes | "Shall I go deeper?"
::

> warn: Do not learn numbers that get old|Prices, the newest model, the top of a ranking: these change every month. Learn the numbers that stay: bytes per weight, the formula of the cache, 86,400 seconds per day. If you name a price, add "about" and the year.

> tip: If you have said something wrong|Correct it at once: "I must correct myself. The KV cache of course costs memory, it saves compute." This makes a better impression than a perfect answer, because colleagues who notice their own mistakes are worth a lot.

!! Many wrong sentences mix up two things: work and memory, one user and the whole card, loaded and used.
!! "GPU utilisation 100%", averages and lists of tools are the three classics. Avoid them.
!! Ask for numbers first, name the price of every idea, and correct yourself openly.

?? What does the KV cache save, and what does it cost?
It saves calculating and costs memory.
?? Why does batching not make the text of one user faster?
The user shares the card. The weights are fetched once for all, but the caches of the others must be fetched too, and there is more to calculate.
?? A model has 32 query heads and 8 KV heads. Which number belongs into the cache formula?
8, the KV heads.
?? Why is the average waiting time a bad number?
A few very long waits disappear in it, and nobody really waited that long. p95 and p99 show them.
?? What is linear in FlashAttention, and what is not?
The memory is linear. The number of calculations still grows with the square of the length.
