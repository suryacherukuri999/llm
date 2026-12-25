title: Evaluation: is the model good enough?
sum: Speed is easy to measure, quality is not. Public benchmarks, your own test set, models as judges, and the small bit of statistics that protects you from fooling yourself.
words: eval benchmark mmlu gpqa humaneval swe-bench hle arena elo contamination golden dataset llm as a judge position bias verbosity bias pass@k pass^k regression test ci release gate a/b test canary offline online evaluation confidence interval
---
You make the model four times smaller, change the prompt or switch to a newer version. Everything looks fine when you try three questions. Is it still as good as before? Without a test you do not know, and your users will find out for you. Measuring quality is called **evaluation**, or short: evals.

> ex: The driving test|One lap around the block does not show that somebody can drive. A real test has a fixed list: parking, turning left, a child on the road. It is the same list for everybody, and one dangerous mistake is enough to fail. A good test for a model looks the same.

::stack Why is this harder than testing normal software?
cols: Normal program | Language model
{hot} One right result | many good answers to the same question
{hot} The same input gives the same output | [the answer can change](same-question.html) from run to run
{hot} Errors stop the program | errors sound friendly and convincing
{hot} You change one line | the prompt, the model, the server settings or the data can change it all
::

## Four levels
::steps From quick to real
Loss on fresh text | How surprised is the model? | seconds, says little
Public benchmarks | Fixed questions for everybody | compare models
Your own test set | Your tasks, your rules | the most important one
Real use | A/B test, thumbs, repeated questions | the truth
::

## Public benchmarks
::stack Names that you will hear
cols: Name | What is asked | Remark
{plain} MMLU | knowledge in 57 school and university subjects | nearly solved: over 90%
{plain} GPQA | 448 very hard science questions | experts of the field reach 65%
{plain} Humanity's Last Exam | 2,500 questions from the edge of knowledge | made to stay hard
{tcp} HumanEval | 164 small Python functions, checked with tests | solved
{tcp} SWE-bench | real bug reports from GitHub, repair the code so that the tests pass | for coding agents
{good} Arena | people see two answers without names and vote | taste, not only truth
::

Two warnings. **Saturation**: when all models reach 95%, the test shows nothing any more. **Contamination**: the questions of old tests stand on the web, so they were in the [training text](data-and-scaling.html). In February 2026 OpenAI stopped using SWE-bench Verified, a famous test for coding, because models had seen the tasks and many of the tests themselves were faulty.

::cells A test question that was in the training text shows only memory
row Fresh questions: solved:ok, wrong:hot, solved:ok, wrong:hot, solved:ok, wrong:hot
row Known from the web: solved:ok, solved:ok, solved:ok, solved:ok, solved:ok, wrong:hot
::

## Your own test set
A public benchmark does not know your customers. So collect 50 to 500 cases of your own, often called a **golden dataset**. One case has four parts:

::note One case for a shop assistant
question || "I bought shoes 40 days ago. Can I send them back?"
context || the return rules, as the assistant will see them
expected || no, only within 30 days. Offer an exchange. Do not invent an exception
labels || returns, normal difficulty, must not fail
::

::stack Where do the cases come from?
cols: Source | Good | Watch out
{good} Real questions of users | the real mix, with typing errors | remove private data
{tcp} Experts | rare and dangerous cases | expensive
{plain} Written by a model | many, quickly | too clean, too easy. Check them
{hot} Every error that a user reports | the same mistake never comes back | add it at once
::

## Who gives the marks?
::stack Three kinds of graders, from cheap to expensive
cols: Grader | Checks | Example
{good} A program | everything with a clear rule | valid [JSON](structured-output.html)? right number? tests pass?
{warm} Another model | meaning, tone, completeness | "Is the return rule stated correctly? yes or no"
{tcp} People | the hard cases, and the other graders | 50 examples per week
::

Use the first whenever you can. The second is called **LLM as a judge**. Strong models agree with people in over 80% of the comparisons, about as often as people agree with each other. But they have habits:

::stack Position bias: the same two answers, only their order was changed
cols: | First place | Second place | The judge chooses
{good} First run | answer A | answer B | the first one, A
{hot} Second run | answer B | answer A | again the first one, now B
::

Cure: ask twice, in both orders, and count only results that stay the same. More habits:

- **Long answers** look better to a judge. Tell it to ignore the length.
- **Its own style** gets better marks. Use a judge from another family.
- **Vague questions** give vague marks. Ask for yes or no on one clear point, not for "1 to 10".

And test the judge itself: let people grade 100 answers, let the judge grade the same ones, and compare. If they agree in fewer than about 85% of the cases, improve the instructions of the judge first.

## 82 or 84: is that a difference?
With 100 questions a result of 80% could also be 72% or 88% just by luck. The more questions, the smaller this **margin**:

::bars Margin around a result of 80%
50 questions | ± 11 points | 11.1 | hot
100 questions | ± 8 points | 7.8 | hot
400 questions | ± 4 points | 3.9 | warm
1,000 questions | ± 2.5 points | 2.5 | good
2,500 questions | ± 1.6 points | 1.6 | good
::

```python
from math import sqrt

def margin(right, n):                       # 95 of 100 times the truth lies inside
    p = right / n
    return 1.96 * sqrt(p * (1 - p) / n)

for right, n in [(80, 100), (320, 400), (800, 1000)]:
    print(n, f"{right / n:.0%} ± {margin(right, n):.1%}")
# 100 80% ± 7.8%   400 80% ± 3.9%   1000 80% ± 2.5%
```

So from 82 to 84 on 100 questions is noise. Better than two totals: look at the questions where **only one** of the two versions is right.

And ask each question several times. There are two ways to count, and they say different things. Take a model that solves a task in 80% of the tries:

::stack Three tries for each task
cols: Name | Meaning | Result
{good} pass@3 | at least **one** of three is right | 1 − 0.2³ = 99%
{hot} passˆ3 | **all** three are right | 0.8³ = 51%
::

For a helper that suggests code the first one is fine: you choose the best. For an agent that sends refunds only the second one counts. Nobody wants a cashier who is right half of the time.

## A gate before every release
::flow No change goes out without passing the tests
Change: prompt, model,^4 bits, new engine:c@0,0 | Run the test set, 3 times:s@1,0 | Compare with today's version:p@2,0
Give it to 5% of the users:ok@1,1 | Must-not-fail cases all right?:p@2,1
Back to work:bad@2,2
Change: prompt, model,^4 bits, new engine > Run the test set, 3 times
Run the test set, 3 times > Compare with today's version
Compare with today's version > Must-not-fail cases all right?: not worse
Must-not-fail cases all right? +> Give it to 5% of the users: yes
Must-not-fail cases all right? => Back to work: no
::

For an inference engineer this gate is important. [Quantization](quantization.html), a compressed [KV cache](kv-compression.html) or a new version of the engine should change only the speed. Test it: long calculations, long texts, code and strict formats break first.

## And then the real world
::stack Signals from real use
cols: Signal | What it tells you
{plain} Thumbs up and down | honest, but only few people click
{warm} "Answer again" or the same question in other words | the first answer was not good
{warm} The user copies the text, or accepts the code | it was useful
{good} A/B test: half of the users get the new version | the best proof, needs time and many users
::

If the test says "better" and the users say "worse", the test set does not look like real life any more. Take fresh questions into it.

> tip: Say it like this in an interview|"I build a golden set from real traffic, tagged by category, with must-pass cases. Whatever has a rule is graded by code, the rest by an LLM judge that I calibrate against human labels and run in both orders. I report confidence intervals and pass^k for agents, gate every change in CI, then roll out as a canary and watch online signals. Public benchmarks only help me to choose candidates."

## The official words
| They say | It means |
| **Elo rating** | Points from many duels, as in chess |
| **Verbosity bias** | The judge likes long answers too much |
| **Regression test** | After a change: does everything still work that worked before? |
| **Offline evaluation** | A test with a fixed set of questions, without real users |
| **BLEU, ROUGE** | Older measures: how many words are the same as in a model answer |

!! Your own test set, made from real questions, is worth more than any public benchmark.
!! With 100 questions the margin is about ± 8 points. Small differences mean nothing.
!! pass@k asks "does it work at least once?", pass^k asks "does it work every time?".

?? What is contamination?
Test questions were part of the training text. The model remembers the answers, so the score is too high.
?? What must you check before you trust a model as a judge?
That its marks agree with those of people on the same examples, and that the order of the answers does not matter.
?? Model A has 82%, model B 84%, on 100 questions. Which is better?
You cannot say. The margin is about 8 points. Use more questions or look only at the ones where they differ.
?? A task succeeds in 90% of the tries. How often do three tries all succeed?
0.9³ = 73%.
?? Why should you test quality after changing only the serving engine?
Other kernels, number formats or cache settings can change results. The change should be invisible, and a test proves it.
