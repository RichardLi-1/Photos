# Every photo, one sentence away

Photos is an experiment in private photo search. You describe a photo the way you remember it ("the menu with the coffee prices", "every other picture of that hotel room") and it finds it, **without uploading a single image, embedding or query anywhere**. The models, the index and the answers all live on your own device.

This is how it got built: choosing the model, teaching search to read dates, places and the words inside photos, training a small model of our own for "same place", fitting everything onto phones and a cheap public demo, and getting Apple Photos' own search bar to find what our model sees. The math, the numbers and the first attempts that fell short are all here.

## Choosing the eyes

Everything starts with a model that turns photos and words into the same kind of vector, so a sentence and a picture can be compared directly. We tested the candidates on two jobs: finding the same hotel room among 2,400 Hotels-50K photos, where rooms in one chain look nearly identical, and finding a photo from one of its captions in Flickr1k.

| Model | Same hotel first | Photo from its caption |
|---|---|---|
| CLIP B/32 (the first iOS model) | .165 | .667 |
| MobileCLIP2-S2 | .093 | .748 |
| Qwen3-VL-Embedding-2B | .155 | .810 |
| SigLIP2-B/16-384 | .196 | .818 |

SigLIP2 won both jobs: **82% of captions found their photo first**, against 67% for CLIP. Qwen3-VL's embedding model came close on captions but ranked rooms worse, ran at 1.6 images a second and needed about 3 GB. MobileCLIP2 was weak on rooms and carries a research-only license. DINOv3, an image-only model, scored .107 on rooms and can't take a text query at all.

Each photo becomes a list of 768 numbers, computed once at index time. Ranking 72,887 photos against a query is then a single matrix multiplication that takes a few milliseconds.

## Reading the question

An embedding knows what a beach looks like. It has no idea what 2019 looks like. On our 91-query test set, plain embedding search put the right photo first for **0% of the time-based queries**.

So a small rule-based parser reads the query first. Dates and places become hard filters, so nothing from Lisbon or 2016 can sneak in. Place names match in 29 languages, plus US states, about 250 cities and regions, and the place names already in your library. Whatever is left ("beach photos") goes to SigLIP2 as a small ensemble of prompts. Parsing takes a few milliseconds, and 41 hand-written cases keep it honest.

Words inside photos get their own vote. Apple Vision reads signs, menus and receipts at index time. Its fast mode came back mostly with garbage: 2,427 photos "had text", but only 10 were legible. Re-reading in accurate mode, at 370 ms a photo against 110 ms, left 209 photos with text, 70 of them legible, and photos found by their text went from 93% to 100% first.

The two signals meet through reciprocal rank fusion. Each photo $d$ collects a vote from its rank $r$ (counted from 0) in each list, and an exact phrase match jumps to the top:

$$
\operatorname{score}(d) = \frac{1}{k + r_{\text{SigLIP}}(d)} + \frac{0.8}{k + r_{\text{OCR}}(d)} + \frac{2}{k}\,\mathbf{1}[\text{exact phrase}] \qquad k = 60
$$

The fusion works on ranks because the two lists' raw scores live on completely different scales.

![Bar chart of how often the right photo came first, by query type, before and after the query parser](images/case-study/query-types.svg)
Plain search against search with the query parser, on the 91-query test set. Time-based queries went from 0% to 100%.

Across all 91 queries, the right photo came first **74% of the time, up from 59%**, and landed in the top 10 for 89%, up from 75%. Two rows held back. Place-plus-object queries fell from 83% to 67%, and "same room" stayed at zero. That second one needed a model of its own.

## Same room, different photo

"Every other picture of that hotel room" is the hardest query in the set. Views of one room differ a lot: the bed, the bathroom, the desk, the window. Meanwhile different rooms in the same hotel chain look almost identical. A general-purpose model rewards the second kind of similarity, so raw SigLIP2 put the same hotel first only 19.6% of the time.

We trained a small head on top of the stored vectors. It's a residual MLP, $f_\theta$, that maps each 768-number vector to a 512-number "place" vector, and places are compared by their dot product:

$$
\mathbf{z}_i = \frac{f_\theta(\mathbf{v}_i)}{\left\lVert f_\theta(\mathbf{v}_i) \right\rVert}
\qquad
\operatorname{same}(q, i) = \mathbf{z}_q \cdot \mathbf{z}_i
$$

It learns with a multi-similarity loss. In each batch of a few hotels with a few photos each, photos of the same hotel ($\mathcal{P}_i$) are pulled together and photos of other hotels that come too close ($\mathcal{N}_i$) are pushed apart, with $S$ the similarity between two place vectors:

$$
\mathcal{L}_i = \frac{1}{\alpha}\log\Big(1 + \sum_{p \in \mathcal{P}_i} e^{-\alpha (S_{ip} - \lambda)}\Big) + \frac{1}{\beta}\log\Big(1 + \sum_{n \in \mathcal{N}_i} e^{\beta (S_{in} - \lambda)}\Big)
\qquad \alpha = 2,\ \beta = 50,\ \lambda = 0.5
$$

The training set was 25.8k photos from 10k hotels, with every test hotel left out. Training takes about a minute on a laptop CPU, the weights are 6.8 MB, and because the head reads vectors that are already stored, **no library ever has to be re-indexed**.

![Dot chart of the same-place head against SigLIP2 alone on four checks](images/case-study/same-place.svg)
The head nearly doubles same-hotel-first, on the hotel benchmark and across the whole 21k library, and leaves generic scene search exactly where it was.

A query through the head takes 2.2 ms. The alternative we tried first was a vision-language reranker (Qwen3-VL-Reranker-2B) re-reading the top 30 photos: it lifted same-hotel-first from .25 to .375 on 40 queries, at **40 seconds per query**. That's similar quality at roughly 20,000 times the cost.

Most other ideas lost to the plain head. A supervised contrastive loss scored .242 mAP against .252, noise augmentation .220, patch pooling without a head .087 to .089, and 4×4 regional matching .084. Data was the lever that mattered: going from 15k to 26k training photos added .033 mAP.

The numbers come with caveats. The validation set scored every configuration between 0.42 and 0.43, so the final choice leaned partly on test numbers. The head was trained on hotel rooms only. And Hotels-50K has no license we could find, so the head stays out of the public demo.

## Asking and acting

Some requests are questions ("how many photos have a hot air balloon?"). A local vision-language model, Qwen3.5-4B in 4-bit MLX at about 3 GB, plans the search, pulls candidates, then **looks at the top 24 photos itself** on contact sheets of 12 and answers with the photos it checked. A question takes 10 to 60 seconds.

Others are commands ("clean up my duplicates", "make an album of Japan"). An agent with 15 tools handles those, and every change is a dry run first, shown as a preview. Running it needs a single-use confirm token that lasts 15 minutes and is bound to the exact photo ids. Calls are capped at 200 photos to trash and 1,000 for albums. Trash is only a flag, nothing is ever deleted from disk, the last 20 changes can be undone, and every change is audited in the same database transaction as the change itself.

Clean-up finds what you might not need. Exact duplicates match by file hash. Near-duplicates match by SigLIP2 similarity, with a looser bar for bursts:

$$
\text{near-duplicate}(i, j) \iff \cos(\mathbf{v}_i, \mathbf{v}_j) \ge
\begin{cases}
0.95 & \text{same session, within 120 s} \\
0.978 & \text{otherwise}
\end{cases}
$$

Blur is measured from edge widths, and a zero-shot check vetoes a "defect" when wording like "done on purpose" fits the photo better. On the demo library, 16 of 16 exact-duplicate groups, 19 of 24 near-duplicate groups and 5 of 5 blurry photos were correct. Memes, accidental shots and overexposed photos are still weak spots.

## Nothing leaves the device

Privacy is enforced in code on every platform. The local server binds to 127.0.0.1, runs its models offline, and rejects requests that come from another host name or another website. The Mac app runs in the App Sandbox with no network entitlement, and its build script refuses to ship if one appears. On iPhone, the photo library is read with network access switched off. The Android build strips the internet permission and fails if it ever comes back, and ML Kit's text reader is off by default because it sends usage metrics.

Visitor analytics exist only on the hosted demo, and they never include search text. One gap remains on the Mac: any program on the same machine can call the local API, which has **no auth token yet**.

## Fitting it on a phone

On iPhone, SigLIP2 runs as two Core ML models in 16-bit floats, 177 MB for images and 539 MB for text. On Android it runs as 8-bit ONNX: 97.4 MB for images, 87.2 MB for text, and a 197.6 MB token table kept outside the graph, which saves about 600 MB of RAM.

Every conversion is checked against the original model on the same inputs. The bar is the worst-case cosine similarity:

$$
\min_i \cos\!\big(\mathbf{v}_i^{\text{phone}},\ \mathbf{v}_i^{\text{reference}}\big) \ge 0.99
$$

Android's first attempt missed it. Shrinking a 12-megapixel photo with bilinear filtering reached only **0.967** against the reference, and bicubic filtering fixed it at 0.9955. The final Android parity is 0.996 for images and 0.9988 for text.

Both phone apps index in the background and back off politely. The iPhone indexer works in batches of 8 and pauses on heat, Low Power Mode, battery under 20% or low disk. The Android worker works in batches of 16, waits for a healthy battery, and catches up overnight while charging. The Mac app is native SwiftUI on the same core as the iPhone app, and its headless self-test checks that it runs sandboxed with the network blocked.

## A public demo on a small budget

The hosted demo is read-only and has no PyTorch in it: an 8-bit ONNX text model, 8-bit vectors and a precomputed index. Measured, it uses 368 MB of RAM after loading, encodes a query's text in 9.3 ms, and answers a test query in 35 ms (median).

Each shrinking step was measured before it shipped:

| Vector format | Size | Photo from its caption |
|---|---|---|
| 32-bit floats | 112.5 MB | .555 |
| 8-bit | 56.6 MB | .555 |
| PCA to 384, 8-bit | 29.8 MB | .540 |
| PCA to 256, 8-bit | 20.0 MB | .480 |

8-bit vectors halved the size for free, and PCA cost recall, so it stayed out. A 4-bit token table also failed, at a worst-case cosine of 0.946 against 0.997 for 8-bit. Pruning unused tokens took the table from 198 to 139 MB without any loss, and a compact 9 MB tokenizer file saved about 470 MB of RAM over the standard one.

The demo shows about 15,000 Creative Commons photos (YFCC100M, CC BY 2.0), and every photo carries its credit. A bundle without credits refuses to serve. Questions, uploads and anything that changes photos are switched off, and each visitor gets 60 searches and 900 thumbnails a minute. On Fly.io it costs **about a dollar a month** at 1,000 visits and about $9 at 50,000.

## Working inside 16 GB

All of this was built on a 16 GB Mac, and the Mac pushed back. Running an embedding job next to three model-loading jobs caused a kernel panic, and an uncapped MLX cache once grew to 11 GB. Swap files live on the data disk, so a nearly full disk turns memory pressure into a frozen machine.

Every heavy job now goes through a guard: a machine-wide budget of two slots (at four, swap hit 15 GB) that pauses work when swap passes 16 GB, free disk drops under 6.5 GB or free memory under 12%. A watchdog stops the newest job if swap passes 18 GB, disk drops under 5 GB or memory under 8%. The MLX cache is capped at 512 MB, and app builds refuse to start with less than 10 GB free.

## Teaching Apple Photos new words

### Apple's walled garden

People already look for photos in Apple Photos, and Photos has **no plugin point for search**: on the Mac, other apps can only add editing and print extensions. The obvious workarounds all stayed outside it, like a Share menu entry or a floating search panel.

Then we found a way in. Photos' scripting dictionary lets another app **read and write a photo's keywords**, jump to a particular photo with the command Spotlight uses, and run Photos' own search. Keywords have to be written ahead of time, so our search can't run live inside that box. But if every photo carried the right words, typing "whiteboard" or "hotel room" in Photos would bring up what our model recognized, and any of our results could jump straight to the photo with Show in Photos.

### So many words you can't miss

The brief: tag with so many possible keywords that it's impossible not to find something. The vocabulary starts from Open Images' object labels and Places365's scene names, plus hand-written lists of things people search for (selfie, boarding pass, receipt, golden hour). WordNet adds synonyms (couch also becomes sofa) and broader words (golden retriever also becomes dog, pet, animal), so a photo carries more of the words people type without lowering the bar for a match.

The library belongs to the user, so the rules came first. A ledger records every keyword we add. Titles, captions and the user's own keywords are never touched. A keyword the user deletes never comes back, one button removes everything we wrote, and the feature ships switched off, with a note that keywords sync through iCloud, where they're end-to-end encrypted only with Advanced Data Protection.

### The math behind a keyword

Each concept $c$ gets one text vector $\mathbf{t}_c$: SigLIP2's vectors $\mathbf{u}_w$ for "a photo of {word}", over the concept's name and synonyms, added up and scaled to length 1. A photo's score for a concept is a dot product, and SigLIP2's learned scale $a \approx 112.85$ and bias $b \approx -16.77$ turn it into a probability:

$$
\mathbf{t}_c = \frac{\sum_{w \in c} \mathbf{u}_w}{\left\lVert \sum_{w \in c} \mathbf{u}_w \right\rVert}
\qquad
s_{ic} = \mathbf{v}_i \cdot \mathbf{t}_c
\qquad
p_{ic} = \frac{1}{1 + e^{-(a\,s_{ic} + b)}}
$$

For one bare word these probabilities are tiny: among Flickr1k photos whose captions mention a dog, fewer than half reach $p \ge 0.001$. So the probability is only a low floor, $p_{ic} \ge 0.0005$, and the ranking uses a z-score against a fixed set of $M = 15{,}361$ reference photos, so concepts that score high on everything don't flood every photo:

$$
\mu_c = \frac{1}{M}\sum_{j=1}^{M} s_{jc}
\qquad
\sigma_c = \sqrt{\frac{1}{M}\sum_{j=1}^{M} \left(s_{jc} - \mu_c\right)^2}
\qquad
z_{ic} = \frac{s_{ic} - \mu_c}{\max(\sigma_c,\ 10^{-4})}
$$

Each photo keeps its best 60 concepts that clear both bars, plus any people word $c \in \mathcal{P}$ that clears a lower bar, then adds synonyms and broader words up to 150 keywords:

$$
\mathcal{K}_i = \operatorname{top}_{60}\big\{\, c : p_{ic} \ge 0.0005,\ z_{ic} \ge 2 \,\big\} \;\cup\; \big\{\, c \in \mathcal{P} : z_{ic} \ge 1 \,\big\}
$$

$$
W_i = \text{the first 150 of } \big(\mathcal{K}_i,\ \operatorname{syn}(\mathcal{K}_i),\ \operatorname{parents}(\mathcal{K}_i)\big)
$$

### Measuring "findable"

The test was Flickr1k: a thousand photos, each described by five people. Nouns in at least two of a photo's captions ($N_i$) are words someone would search for, and a photo is findable if any of them is in its keywords:

$$
\text{findable}_i = \mathbf{1}\!\left[\, N_i \cap \operatorname{words}(W_i) \neq \varnothing \,\right]
\qquad
\text{findability} = \frac{1}{|I|}\sum_{i \in I} \text{findable}_i
$$

The first run reached **90.9%**, short of the 95% target. Keeping more concepts per photo helped less with every step: 93.5% at $k = 40$ and 95.0% at 60. The photos still missed told us why:

![Bar chart of the caption words behind the 50 photos still missed at k = 60](images/case-study/misses.svg)
Of the 50 photos still missed at k = 60, 21 had "man" in at least two captions, 18 "men" and 10 "woman". Five of the eight most common words are people words.

People are in so many photos that "man" averages $\mu_{\text{man}} = 0.046$ across the reference set, against $0.013$ for "dog". Clearing $z \ge 2$ takes a score of about $0.085$, nearly double the average, so even photos of a man rarely got there.

![Line chart of recall and precision for the tag "man" at z-score bars from 0.5 to 2.0](images/case-study/people-words.svg)
Recall is the share of photos of men that got the tag. Precision is how often the tag was right when used. The normal bar caught only 22% of photos of men.

At a bar of $z \ge 1$ for people words, "man" was right 71% of the time and caught 72% of photos of men, and findability jumped to 97.9%.

### Then we looked at the tags

Findability only checks that the right word is somewhere in the list, so we read the top 10 tags of 12 random photos by eye. Struck-through tags are the ones later filters removed.

![A crowd outside the Temppeliaukio church in Helsinki](images/case-study/church.jpg)
Photo: [“People don’t fit in the Temppeliaukio church”](https://www.flickr.com/photos/39049383@N00/231311588/) by hsivonen, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Roman baths, a Viennese chocolate cake and a French cocktail, for a crowd outside a church.

| First pass | After the filters |
|---|---|
| ~~thermae~~ | crowd |
| crowd | beer garden |
| ~~sachertorte~~ | grotto |
| beer garden | cobblestone |
| ~~discotheque~~ | tango |
| grotto | zoo |
| cobblestone | disco |
| ~~bullring~~ | line dance |
| ~~kir~~ | premiere |
| tango | plaza |

![A street of 1940s cars in black and white](images/case-study/cars.jpg)
Photo: [“vintage cars”](https://www.flickr.com/photos/63490482@N03/13333998903/) by rich701, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). From pixels alone, car makers are guesses.

| First pass | After the filters |
|---|---|
| antique car | antique car |
| vintage car | vintage car |
| classic car | classic car |
| ~~ford motor company~~ | armored car |
| ~~buick super~~ | auto race |
| ~~lanchester motor company~~ | car dealership |
| armored car | traffic |
| ~~lincoln motor company~~ | steam car |
| auto race | traffic congestion |
| car dealership | traffic light |

Brand and maker labels went first. The first version of that filter also threw out "smart phone", because Smart is a car maker, until we fixed it. Then came **words almost nobody types**: tchoukball, gristmill, polder, sewellel. Three ranking variants (a floor under $\sigma_c$, no $\sigma_c$ at all, blending in $p_{ic}$) barely changed the tags, so we pruned the vocabulary instead, dropping single words below 2.5 on wordfreq's Zipf scale, about 300 uses per billion words:

$$
\operatorname{Zipf}(w) = \log_{10}\big(\text{uses of } w \text{ per billion words}\big)
$$

$$
\text{keep } w \text{ if } \operatorname{Zipf}(w) \ge 2.5
$$

![A brick windmill with a gallery around its middle](images/case-study/windmill.jpg)
Photo: [“Mühle in Großefehn”](https://www.flickr.com/photos/93333720@N00/2874300115/) by gerriet, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). A Belgian brewery, Edam cheese and a fries stand left with the filters. Gristmill was right, since this is a grain mill, but almost nobody types it.

| First pass | After the filters |
|---|---|
| windmill | windmill |
| ~~gristmill~~ | factory |
| ~~polder~~ | mill |
| ~~brouwerij bosteels~~ | turbine |
| ~~edam~~ | propeller |
| factory | oast house |
| mill | milling |
| turbine | barn |
| ~~friterie~~ | museum |
| propeller | open-air museum |

The vocabulary shrank from 9,266 concepts to 7,746, and **findability rose to 98.3%** with 66 keywords per photo.

![Line chart of findable photos against keywords per photo](images/case-study/findability.svg)
Each blue dot is one setting of k. Keeping more concepts flattened out around 95%. The two fixes moved the result above that curve with fewer keywords.

Accuracy lagged: about half of each photo's top 10 tags were right, against a target of 70%. Most misses were over-specific relatives (six-man football, bass banjo) or scene guesses (disco, police car).

![Kids playing in a schoolyard with a young man carrying one of them](images/case-study/kids.jpg)
Photo: [“Madagascar Teaching by Bethany Edmunds”](https://www.flickr.com/photos/44634455@N08/8113043246/) by Frontierofficial, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). After both filters, its top tags still read folk wrestling, street football, tag rugby, catch wrestling and soccer.

That's the cost of tagging for recall: if every photo should be findable, some searches will also turn up photos that don't belong.

### Wiring it to Photos

PhotoKit can't edit keywords, so the app sends Photos raw Apple events, one photo at a time. The first design batched about 50 photos through AppleScript, which has to run on the app's main thread. For each photo the app reads the current keywords, merges them with its ledger, and writes only if something changed. With $C$ the keywords in Photos now, $D$ the tagger's list, $O$ the ones the ledger says are ours and $U$ the ones the user deleted before:

$$
U' = U \cup (O \setminus C)
\qquad
D' = D \setminus U'
$$

$$
C' = \Big(C \setminus \big((O \cap C) \setminus D'\big)\Big) \cup D'
\qquad
O' = (O \cap C \cap D') \cup (D' \setminus C)
$$

One of ours that's missing from Photos was deleted by the user, so it joins $U'$ and **never comes back**. Only keywords in $O$ can ever be removed, so the user's own keywords are always kept. The app's self-test checks six cases of this rule, and all six pass.

The one test on a real library, nearly 37,000 photos, was read-only. It confirmed that Photos' scripting ID is the same ID PhotoKit uses, so no translation table is needed. Timing a batch of reads made Photos load the whole library, and swap climbed to 13.6 of 14.3 GB, so we stopped before measuring write speed.

## Accomplished

The search works end to end on a Mac. SigLIP2 was chosen on measured results, the query parser and text-in-photo voting took the test set from 59% to 74% right-first, and our own same-place head nearly doubles same-room search at 2.2 ms a query. Questions, commands with confirm and undo, and clean-up all run locally.

Privacy is enforced in code on all three platforms. SigLIP2 is converted for iPhone and Android with parity checks, and the Mac app builds and passes its headless self-test. The public demo runs in 368 MB of RAM for about a dollar a month.

For Apple Photos, everything up to the first keyword write is built: a 7,746-concept vocabulary that makes **98.3% of photos findable**, a keyword writer whose merge rule passes its tests, Show in Photos, and keyword chips on the match card in the Mac and iPhone apps.

## Currently completing

### Running the phone apps end to end

The iPhone app passes the type checker, and its full build, tests and simulator run are queued for when the Mac has 10 GB of free disk. The Android port's first build is next. Both will get their first on-device speed measurements.

### Writing the first keywords into Photos

A test library (hold Option while opening Photos) answers the remaining questions in one session: whether a sandboxed app can set keywords, how Photos matches them (whole words, prefixes, plurals, phrases), how many it accepts, how fast they write, and whether they reach an iPhone. Our 98.3% assumes whole-word matching, so this turns the simulation into a measurement.

### Raising tag accuracy toward 70%

The next moves are pruning more of Open Images' long tail and keeping only the best of near-identical siblings, so a dog that drew five breeds keeps one. A hand check of 50 photos, up from 12, will measure it.

### Smarter questions and commands

Ask's accuracy gets its first measurement, and commands move from today's rule-based planner to Apple's on-device Foundation Models, which needs a newer Xcode than the one this Mac runs.

### A licensed home for the same-place head

The head stays out of the public demo until Hotels-50K's license is clear, or until it's retrained on photos we're allowed to publish.

## What we learned

**Measure before choosing.** A two-task benchmark settled the model question in an afternoon of compute, and every later change had a number attached.

Hard filters handle what embeddings can't see. Dates went from 0% to 100% with a parser, while no amount of model tuning would have taught SigLIP2 what 2019 looks like.

A **small head on stored vectors** beat a 40-second reranker on cost by four orders of magnitude, with no re-indexing at all.

Recall is cheap and precision is the expensive part. When the output looks wrong, fix the words before the math.

On a 16 GB machine, every heavy job needs a guard. The riskiest moments came from things that looked harmless, like Photos opening a big library.
