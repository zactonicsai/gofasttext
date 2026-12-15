# How fastText Works: The Friendly, Step-by-Step Guide (No Advanced Math Required!)

Welcome! Whether you are brand new to programming, brand new to machine learning, or just want a crystal-clear picture of what is happening under the hood, this guide explains **everything** about **fastText** using everyday examples from **school**, the **grocery store**, **emails**, and **computer error logs**.

By the end of this guide, you will understand:
1. What fastText actually is (and why it is so fast).
2. How it learns from examples—step by step, with simple arithmetic you can do on a napkin.
3. How it turns words into numbers (**vectors**) and turns scores into percentages (**probabilities**).
4. What you need to train a great model (and common mistakes to avoid).
5. How to use fastText for **school tasks**, **grocery sorting**, **fruit freshness**, **email reading**, and **error log review**.
6. How to build, check, test, and export your own training data using our visual **HTML Dataset Builder** tool.

---

## 1. What Is fastText? (The Big Idea)

Imagine you just started a part-time job at a **grocery store**, and your manager hands you a giant cart of mixed items to put away in the right aisles:
- **Produce** (apples, bananas, spinach)
- **Dairy** (milk, cheddar cheese, yogurt)
- **Bakery** (sourdough bread, bagels, muffins)
- **Frozen** (ice cream, frozen pizza, peas)

On Day 1, you look at examples: *"Oh, milk and yogurt go in Dairy. Bagels and muffins go in Bakery."*
After seeing enough examples, even when you pick up something new—like **"oat milk"** or **"blueberry muffin"**—you immediately know which aisle it belongs in!

**fastText does the exact same thing with text.**

You show fastText a list of **labeled examples** (called **training data**). Each line has:
1. A **label** (the category/aisle), starting with `__label__`
2. The **text** (the words describing the item, email, fruit, or log message)

For example:

```text
__label__produce fresh green granny smith apples
__label__dairy gallon of cold whole milk
__label__bakery sliced whole wheat sourdough bread
__label__frozen pepperoni thin crust pizza
```

After fastText studies your examples, you can give it brand-new text it has never seen before:

> `"organic honeycrisp apples"`

And fastText will guess:

> `__label__produce` — **98% sure!**

### Two Superpowers of fastText
fastText can do two main jobs:
1. **Sentence Classification (`supervised` mode):** Put a sentence into a category (like sorting grocery items, checking if fruit is rotten, sorting school notes, or tagging error logs).
2. **Word Representations (`skipgram` / `cbow` mode):** Learn which words have similar meanings (for example, learning that `"apple"` and `"pear"` are similar, or `"timeout"` and `"unreachable"` are similar) without needing labels!

---

## 2. Everyday Examples: School & Grocery Store

Before we peek at the math, let's see what fastText training data looks like in two familiar worlds.

### Example A: Sorting School Notes & Tasks
Suppose you have a messy backpack of sticky notes and want fastText to sort them into 4 school folders: `__label__math`, `__label__science`, `__label__english`, and `__label__schedule`.

```text
__label__math solve for x in 2x plus 5 equals 15 show your work
__label__math memorize multiplication tables and fraction rules for quiz
__label__science label parts of a plant cell and mitochondria diagram
__label__science lab report measuring boiling point of salt water
__label__english write three paragraph essay about main character motivation
__label__english vocabulary flashcards for chapter four reading test
__label__schedule soccer practice moved to thursday at 4pm main field
__label__schedule bring permission slip for museum field trip by friday
```

Notice how certain clue words pop out:
- `fraction`, `quiz`, `solve` → strong clues for **math**
- `cell`, `lab`, `boiling` → strong clues for **science**
- `essay`, `paragraph`, `chapter` → strong clues for **english**
- `practice`, `friday`, `permission slip` → strong clues for **schedule**

### Example B: Grocery Store Fruit Freshness Check
Suppose shoppers or stock clerks type what a piece of fruit looks, feels, and smells like, and want to know if it is **fresh**, **overripe** (still good for smoothies or banana bread), or **rotten** (throw it away):

```text
__label__fresh bright red crisp apple smooth shiny skin clean sweet smell
__label__overripe banana covered in brown sugar freckles very soft sweet smell no mold
__label__rotten strawberries leaking wet juice with white fuzzy mold smells sour
```

This repository already includes a full 300-example fruit dataset in [fruit_rot.train](file:///Users/zach/fastText/go/examples/fruit_rot.train)!

---

## 3. How the Math Works (Middle-School Arithmetic!)

People often think AI math is impossibly complicated. For fastText, **it is really just adding, multiplying, averaging, and nudging numbers!**

Let's walk through a **complete, real example with tiny numbers** so you can verify every single step yourself.

### Step 1: Turn Every Word Into a "Scorecard" (A Vector)

Computers cannot read English letters directly—they only understand numbers. So fastText gives every word in its dictionary a short list of numbers called a **vector**.

Think of a vector like a **character stats card** in a video game (Speed, Strength, Defense), or a **grocery taste card** (Sweetness, Softness, Spoilage).

In real fastText, each word gets **50 or 100 numbers** (`-dim 50` or `-dim 100`). To make it easy to see by hand, let's pretend each word only has **2 numbers** (`-dim 2`):

| Word | Number 1 | Number 2 |
| --- | ---: | ---: |
| `crisp` | `0.8` | `-0.6` |
| `apple` | `0.2` | `0.0` |
| `fuzzy` | `-0.7` | `0.9` |
| `mold` | `-0.9` | `1.0` |

*Where do these numbers come from at the start?*
At the very beginning of training, **fastText picks tiny random numbers** (like rolling dice between `-0.02` and `+0.02`). At first, fastText knows nothing—it's guessing blindly! Through training, it adjusts those numbers until similar words have similar scorecards.

---

### Step 2: Average the Words to Make a Sentence Vector

Now suppose a customer types:

> `"crisp apple"`

How does fastText combine the two words? **It simply takes the average!**

- First column average: `(0.8 + 0.2) ÷ 2 = 1.0 ÷ 2 = 0.5`
- Second column average: `(-0.6 + 0.0) ÷ 2 = -0.6 ÷ 2 = -0.3`

So the **sentence vector** (also called the **hidden layer**) for `"crisp apple"` is:

```text
hidden = [0.5, -0.3]
```

That's it! No fancy tricks—literally adding the word scorecards together and dividing by how many words there are.

---

### Step 3: Score Each Label Using the "Grocery Receipt" Formula (Dot Product)

Each label (`__label__fresh`, `__label__rotten`) ALSO has its own scorecard of numbers (called **output weights**). Think of a label's scorecard as a **checklist of what that label likes**:

| Label | Weight 1 | Weight 2 |
| --- | ---: | ---: |
| `__label__fresh` | `2.0` | `-2.0` |
| `__label__rotten` | `-2.0` | `2.0` |

To see how well our sentence `hidden = [0.5, -0.3]` matches each label, fastText uses the **dot product**.

A **dot product** works just like a **grocery store receipt**:
> `(item 1 count × item 1 price) + (item 2 count × item 2 price)`

Let's calculate the raw score for each label:

1. **Score for `__label__fresh`:**
   ```text
   (0.5 × 2.0) + (-0.3 × -2.0)
   = 1.0 + 0.6
   = 1.6
   ```

2. **Score for `__label__rotten`:**
   ```text
   (0.5 × -2.0) + (-0.3 × 2.0)
   = -1.0 + (-0.6)
   = -1.6
   ```

Notice how `__label__fresh` got a big positive score (`+1.6`) and `__label__rotten` got a negative score (`-1.6`)!

---

### Step 4: Turn Raw Scores Into Percentages (Softmax)

Raw scores like `1.6` and `-1.6` are hard for humans to read. Is `1.6` really confident or just a little confident?

**Softmax** converts any list of raw scores into **percentages between 0% and 100%** that always add up to **100%** (1.0).

Here is the 3-step Softmax recipe:
1. Raise the special math constant `e` (about `2.718`) to the power of each score. (This makes every number positive and makes bigger scores stand out more.)
   - For `fresh`: $e^{1.6} \approx 4.95$
   - For `rotten`: $e^{-1.6} \approx 0.20$
2. Add them all together to get the total:
   - Total = $4.95 + 0.20 = 5.15$
3. Divide each one by the total to get its share (just like slicing a pizza!):
   - `fresh` probability = $4.95 \div 5.15 \approx 0.961$ → **96.1%**
   - `rotten` probability = $0.20 \div 5.15 \approx 0.039$ → **3.9%**

Check: `96.1% + 3.9% = 100.0%`!
That is the exact number `./fasttext predict-prob` prints!

---

### Step 5: Measure the Mistake (Loss)

During training, fastText knows the **right answer** (because you gave it `__label__fresh`).

To grade itself, fastText computes a **loss** (a mistake penalty):
- If the model guessed **99%** for the right label → tiny penalty (`loss ≈ 0.01`).
- If the model guessed **50%** for the right label → medium penalty (`loss ≈ 0.69`).
- If the model guessed **1%** for the right label → huge penalty (`loss ≈ 4.60`).

In math notation, the penalty is $-\ln(\text{probability of right answer})$. You don't need to memorize logarithms—just remember: **closer to 0 = better guess!** That is the `avg.loss` number you watch go down while fastText trains.

---

### Step 6: Nudge the Numbers to Do Better Next Time (Learning Rate & Gradient Update)

Now comes the magic of learning! Suppose the correct label is `fresh` (`target = 1.0`), and the model only guessed `0.60` (60%):

- **Error** = `target - guess` = `1.0 - 0.60 = +0.40` (it needs to go UP!)
- For the wrong label `rotten` (`target = 0.0`), the model guessed `0.40`:
  - **Error** = `0.0 - 0.40 = -0.40` (it needs to go DOWN!)

Next, fastText multiplies the error by the **learning rate (`-lr`)**, which is the **step size**.

Think of the learning rate like adjusting a shower handle:
- **Too huge (`-lr 5.0`):** You crank the handle all the way and bounce between freezing and boiling water (the numbers blow up!).
- **Too tiny (`-lr 0.0001`):** You barely move the handle and it takes forever to warm up.
- **Just right (`-lr 0.1` to `0.5`):** Smooth, steady steps toward the perfect temperature.

fastText uses this tiny nudge to update:
1. The **label's scorecard** (output weights), AND
2. Every **word's scorecard** (input vectors) that appeared in that sentence!

Then it moves to the next line in your file and repeats this thousands of times!

```mermaid
flowchart LR
    A["1. Read Sentence<br/>('crisp apple')"] --> B["2. Look Up Word Vectors<br/>(Scorecards)"]
    B --> C["3. Average Into<br/>Sentence Vector"]
    C --> D["4. Dot Product With<br/>Each Label"]
    D --> E["5. Softmax →<br/>Percentages (96% / 4%)"]
    E --> F["6. Compare With True Label<br/>& Compute Error"]
    F -->|"Nudge word & label numbers<br/>using Learning Rate (-lr)"| B
```

---

## 4. Three Secret Weapons That Make fastText So Smart & Fast

### Secret Weapon #1: Word N-grams (`-wordNgrams 2`)
Look at these two sentences:
1. `"banana has brown spots and mold"` → **ROTTEN**
2. `"banana has brown spots and no mold"` → **OVERRIPE**

If fastText only looks at single words (`-wordNgrams 1`), BOTH sentences contain the word `"mold"`!
When you turn on **word bigrams (`-wordNgrams 2`)**, fastText ALSO learns pairs of side-by-side words:
- `"no mold"` gets its own scorecard!
- `"white fuzz"` gets its own scorecard!
- `"connection refused"` gets its own scorecard!
- `"permission slip"` gets its own scorecard!

That way, `"no mold"` pushes strongly AWAY from `rotten` and TOWARD `fresh`/`overripe`!

### Secret Weapon #2: Character Subwords (`-minn 3 -maxn 5`)
What if a user makes a typo and types **`"strawbery"`** or **`"vinegr"`** or **`"molding"`** when your training data only had `"strawberry"`, `"vinegar"`, and `"mold"`?

With `-minn 3 -maxn 5`, fastText chops every word (wrapped in `<` and `>`) into overlapping 3-, 4-, and 5-letter puzzle pieces:

For `"moldy"` → `<moldy>`:
- 3-letter pieces: `<mo`, `mol`, `old`, `ldy`, `dy>`
- 4-letter pieces: `<mol`, `mold`, `oldy`, `ldy>`
- 5-letter pieces: `<mold`, `moldy`, `oldy>`

Because `"moldy"` shares `<mol`, `mold`, `mol`, and `old` with `"mold"`, fastText **still recognizes it immediately**, even if it has never seen `"moldy"` before!

### Secret Weapon #3: Hashing Buckets (`-bucket`)
If you track millions of word pairs and character pieces, storing a giant dictionary of every string would eat tons of memory.
Instead, fastText uses a **hash function** (like a super-fast locker number generator) that maps any phrase or character piece to a numbered locker between `0` and `bucket - 1` (for example, `50,000` lockers). That makes lookups instant and memory predictable!

---

## 5. Step-by-Step: How Training Works in Go fastText

Here is everything that happens when you run:

```bash
./fasttext supervised \
  -input examples/fruit_rot.train \
  -output result/fruit_rot \
  -epoch 30 \
  -lr 0.5 \
  -dim 50 \
  -wordNgrams 2 \
  -minn 3 -maxn 5 \
  -bucket 50000
```

| Stage | What fastText Is Doing |
| --- | --- |
| **1. Scan & Build Dictionary** | Reads `fruit_rot.train`, counts every word and every `__label__...`, drops rare words below `-minCount`, and assigns each word/label an ID number. |
| **2. Allocate Matrices** | Creates the **Input Matrix** (one row of `dim` random numbers per word + per bucket) and the **Output Matrix** (one row of `dim` zeros per label). |
| **3. Loop Through Epochs** | An **epoch** is one full read-through of the entire training file (like flipping through a stack of flashcards once). `-epoch 30` means reviewing the whole stack 30 times! |
| **4. Linear Learning Rate Decay** | Starts with learning rate `lr = 0.5` so it learns quickly at first, and gradually shrinks `lr` down toward `0.0` so the final numbers settle smoothly without bouncing around. |
| **5. Multi-Thread Speed (`-thread`)** | Splits the file across multiple CPU workers that train in parallel (using a lock-free technique called *Hogwild!*). Use `-thread 1 -seed 42` whenever you want 100% identical, repeatable results. |
| **6. Save Model Files** | Saves `fruit_rot.bin` (the complete trained model for predictions) and `fruit_rot.vec` (a text file listing every word's learned vector). |

### What Key Settings Matter Most?

| Setting | What It Controls | Friendly Starting Point |
| --- | --- | --- |
| `-input` | Path to your training file | `my_data.train` |
| `-output` | Prefix for saved `.bin` and `.vec` files | `result/my_model` |
| `-epoch` | How many times to read the whole file | `15`–`30` for small datasets (<5,000 rows); `5` for huge ones |
| `-lr` | Step size when fixing mistakes | `0.1` to `0.5` |
| `-dim` | Length of each word's scorecard | `50` or `100` |
| `-wordNgrams` | Word phrase length (`1` = single words, `2` = pairs) | `2` (great for `"no mold"`, `"not found"`, `"out of stock"`) |
| `-minn` / `-maxn` | Character chunk lengths for typo handling | `3` and `5` (or `0` and `0` to disable) |
| `-bucket` | Number of hash lockers for n-grams/subwords | `50000` for small datasets; `2000000` for large ones |
| `-loss` | How output scores are computed | `softmax` (1 label per item), `ova` (multiple labels per item), `hs` (thousands of labels) |
| `-autotune-validation` | Automatically tries settings to find the best model! | Pass your `.valid` file + `-autotune-duration 30` |

---

## 6. How fastText Generates Values (Inference & Outputs)

Once trained, your `.bin` model can generate several kinds of useful values:

1. **Top Label Predictions (`predict` / `predict-prob`)**
   - Takes any new sentence → builds its averaged hidden vector → computes dot products with every label → applies Softmax → returns the top `k` labels with probabilities from `0.0` to `1.0`.
   ```bash
   echo "banana with brown spots smells sweet no mold" | \
     ./fasttext predict-prob result/fruit_rot.bin - 3
   ```
   Output:
   ```text
   __label__overripe 0.998 __label__rotten 0.001 __label__fresh 0.001
   ```

2. **Model Report Card (`test` & `test-label`)**
   - Feeds a held-out `.test` file (examples the model NEVER saw during training!) and reports:
     - **N:** Total test examples checked.
     - **Precision (`P@1`):** Out of all times the model guessed label X, how often was it right?
     - **Recall (`R@1`):** Out of all true examples of label X, how many did the model catch?
     - **F1-Score:** The balanced blend of Precision and Recall (`1.000` = perfect!).

3. **Word Vectors (`print-word-vectors`) & Sentence Vectors (`print-sentence-vectors`)**
   - Outputs the exact list of numbers representing a word or a whole sentence—useful for search, clustering, or finding duplicate bug reports!

4. **Nearest Neighbors (`nn`) & Analogies (`analogies`)**
   - Measures the angle (**cosine similarity**) between word vectors to find the most related words in your dataset.

5. **Compressed Models (`quantize`)**
   - Uses **Product Quantization** (grouping similar tiny vector chunks into a 256-entry codebook) to shrink a `.bin` model into a tiny `.ftz` file (often 5×–20× smaller!) with almost zero loss in accuracy.

---

## 7. Real-World Uses: Logs, Emails, Grocery, School & Beyond

Because fastText can classify **thousands of lines per second** on a normal laptop CPU (no expensive GPU needed!), it shines in everyday engineering and business tasks:

### 1. Reviewing Error Logs & Server Alerts
Software servers and Kubernetes clusters spit out thousands of cryptic log lines every minute. You can train fastText to instantly tag each log line with its root cause and route it to the right team:
- `Warning FailedMount MountVolume.SetUp failed...` → `__label__VolumeMountError` (page Storage team)
- `ERROR pq FATAL too many clients already` → `__label__db_connection_error` (page Database team)
- `WARN HTTP 429 Too Many Requests` → `__label__rate_limit_throttle` (auto-backoff)
- `FATAL panic runtime error nil pointer dereference` → `__label__crash_panic` (open bug ticket)

Check out the ready-made log datasets in this repo:
- [k8s_errors.train](file:///Users/zach/fastText/go/examples/k8s_errors.train)
- [kubectl_logs.train](file:///Users/zach/fastText/go/examples/kubectl_logs.train)

### 2. Reading Emails to Determine Action Items & Routing
Suppose a busy inbox receives 500 emails a day. A fastText classifier can read the subject + body and label each email automatically:
- `__label__action_required` — *"Please sign and return the vendor contract by Thursday 5pm"*
- `__label__invoice_billing` — *"Your monthly cloud invoice #4821 is attached, balance due \$240"*
- `__label__meeting_request` — *"Can we move tomorrow's design sync to 2:30pm?"*
- `__label__bug_report` — *"Customers are seeing a 500 error on the checkout page"*
- `__label__fyi_newsletter` — *"Weekly engineering digest and upcoming holiday schedule"*
- `__label__spam_phishing` — *"URGENT verify your password now to avoid account suspension"*

> **Pro tip for multi-label emails:** Sometimes one email is BOTH `__label__invoice_billing` AND `__label__action_required`. Simply put BOTH labels on the same line and train with `-loss ova` (one-vs-all):
> ```text
> __label__invoice_billing __label__action_required please approve invoice 4821 before friday
> ```

### 3. Other Everyday Tasks
- **Grocery & Retail:** Auto-assign products to store aisles, categorize scanned receipt items into budget categories (`groceries`, `utilities`, `dining`), detect rotten vs. fresh produce descriptions.
- **School & Study:** Sort flashcards/notes by subject, tag student help-desk questions (`wifi`, `password_reset`, `printer`, `canvas_lms`), grade short rubric categories.
- **Customer Support:** Detect angry vs. happy reviews (sentiment analysis), detect the language of a message, route tickets to Billing vs. Shipping vs. Tech Support.

---

## 8. How to Build Great Training Data (The Golden Rules)

In machine learning, **better data beats fancier algorithms every single time**. Follow these simple rules:

### Rule 1: Follow the Exact fastText Line Format
Every example must be **one single line** (no line breaks inside one example!):

```text
__label__your_category the text describing the example goes here
```

- Start each label with `__label__`.
- **Never put spaces inside a label name** (use underscores: `__label__billing_issue`, NOT `__label__billing issue`).
- Clean out messy extra newlines; keep text natural and lowercase-consistent if your real inputs vary in capitalization.

### Rule 2: Balance Your Labels
If you have **200** examples of `__label__fresh` and only **5** examples of `__label__rotten`, the model gets lazy and guesses `fresh` almost every time!
- Aim for roughly equal counts per label (at least **20–50+ examples per label** for small projects, **200+** for real production tools).

### Rule 3: Include Tricky Edge Cases & Opposites
Think about what could fool a beginner:
- In fruit detection, blueberries have a **natural white waxy bloom** that looks pale, while rotten berries have **white fuzzy mold**. Include BOTH in your training data so fastText learns the difference!
- Include **negations** (`"no mold"`, `"not sour"`, `"does not smell bad"`) and turn on `-wordNgrams 2`.
- Write examples the way **real people actually type** (short phrases, casual wording, different synonyms).

### Rule 4: Always Split Into Train, Validation, and Test (Never Cheat!)
Never grade a student using the exact same questions they memorized from the study guide! Split your data into 3 separate files:
1. **Train (~70%):** The study guide fastText learns from.
2. **Validation (~15%):** Practice quiz used to tune settings (or passed to `-autotune-validation`).
3. **Test (~15%):** Final exam fastText NEVER sees until the very end (`./fasttext test`).

Keep every split **stratified** (meaning each label appears in all three files) and make sure **no duplicate line** appears in both Train and Test (that's called *data leakage*).

### Rule 5: Iterate on Mistakes
When `./fasttext test-label` shows one label has lower precision or recall:
1. Look at the examples it got wrong.
2. Ask: *"Did I give enough clear examples of this pattern?"*
3. Add 10–20 diverse new examples covering those tricky cases, retrain, and watch the score climb!

---

## 9. Using the Visual HTML Dataset Builder Tool

You don't have to build `.train` / `.valid` / `.test` files by hand in a text editor!

Open [dataset_builder.html](file:///Users/zach/fastText/go/tools/dataset_builder.html) directly in any web browser (Chrome, Safari, Firefox, Edge)—**no server or installation needed**.

### What the Tool Lets You Do
1. **Auto-Save in `localStorage`:** Everything you type is automatically saved in your browser so you never lose work when refreshing.
2. **Starter Templates:** Load ready-made datasets with one click (**Grocery Aisle Sorter**, **School Tasks & Notes**, **Fruit Rot Detector**, **Email Triage**, or **Error Log Review**) or start from scratch.
3. **Easy Data Entry & Bulk Import:** Pick a label pill, type an example, and hit **Enter**—or paste existing fastText lines in bulk.
4. **Live Data Health & Verification Checks:** Automatically warns you about:
   - Imbalanced labels
   - Too few examples per label
   - Duplicate rows
   - Invalid label names or very short text
   - Train/Test duplicate leakage
5. **Interactive In-Browser Tester:** Type any test sentence and immediately see the predicted label, confidence bar, and **which exact words & word pairs influenced the score**—plus an automatic stratified Train/Test accuracy check!
6. **One-Click Export:** Download `dataset.train`, `dataset.valid`, and `dataset.test` (stratified 70/15/15 split) and copy the exact `./fasttext supervised` & `./fasttext test` commands to run in your terminal!

---

## 10. Quick Hands-On Lab (Try It Right Now!)

Open your terminal in the `go/` directory and try the included Fruit Rot pipeline:

```bash
cd go

# 1. Train the fruit freshness classifier (shows step-by-step info)
./examples/train_fruit_rot.sh

# 2. Evaluate on unseen test data and run 14 curated edge-case examples
./examples/test_fruit_rot.sh

# 3. Try typing your own fruit descriptions interactively!
./examples/test_fruit_rot.sh --interactive
```

Or try the Kubernetes Error & `kubectl` Log pipelines:

```bash
./examples/run_k8s_examples.sh
```

And when you export your own dataset from `tools/dataset_builder.html`, train and test it in two commands:

```bash
./fasttext supervised \
  -input my_dataset.train \
  -output result/my_model \
  -epoch 25 -lr 0.5 -wordNgrams 2 -minn 3 -maxn 5 -bucket 50000 -dim 50

./fasttext test-label result/my_model.bin my_dataset.test
```

Happy building!
