# Every photo, one sentence away

Photos is an experiment in private photo search. You describe a photo the way you remember it ("the menu with the coffee prices", "every other picture of that hotel room") and it finds it, **without uploading a single image, embedding or query anywhere**. The models, the index and the answers all live on your own device.

This is how it got built, from choosing the model to getting Apple Photos' own search bar to find what our model sees.

## Choosing the eyes

Everything starts with a model that turns photos and words into the same kind of vector, so a sentence and a picture can be compared directly. We tested the candidates on two jobs: finding the same hotel room among 2,400 Hotels-50K photos and finding a photo from one of its captions in Flickr1k.

| Model | Same hotel first | Photo from its caption |
|---|---|---|
| CLIP B/32 (the first iOS model) | .165 | .667 |
| MobileCLIP2-S2 | .093 | .748 |
| Qwen3-VL-Embedding-2B | .155 | .810 |
| SigLIP2-B/16-384 | .196 | .818 |

SigLIP2 won both jobs: **82% of captions found their photo first**, against 67% for CLIP. Each photo becomes 768 numbers, computed once at index time, so ranking 72,887 photos against a query takes a few milliseconds.

## Reading the question

An embedding knows what a beach looks like. It has no idea what 2019 looks like. On our 91-query test set, plain embedding search put the right photo first for **0% of the time-based queries**.

So a small rule-based parser reads the query first. Dates and places become hard filters, with place names matched in 29 languages, and whatever is left ("beach photos") goes to SigLIP2. Words inside photos get their own vote. Apple Vision reads signs, menus and receipts at index time, and its fast mode came back mostly with garbage, so we re-read in accurate mode and photos found by their text went from 93% to 100% first.

The two signals meet through reciprocal rank fusion. Each photo $d$ collects a vote from its rank $r$ (counted from 0) in each list, and an exact phrase match jumps to the top:

$$
\operatorname{score}(d) = \frac{1}{k + r_{\text{SigLIP}}(d)} + \frac{0.8}{k + r_{\text{OCR}}(d)} + \frac{2}{k}\,\mathbf{1}[\text{exact phrase}] \qquad k = 60
$$

![Bar chart of how often the right photo came first, by query type, before and after the query parser](images/case-study/query-types.svg)
Plain search against search with the query parser, on the 91-query test set. Time-based queries went from 0% to 100%.

Across all 91 queries, the right photo came first **74% of the time, up from 59%**. Place-plus-object queries fell from 83% to 67%, and "same room" stayed at zero. That one needed a model of its own.

## Same room, different photo

"Every other picture of that hotel room" is the hardest query in the set. Views of one room differ a lot, while different rooms in the same hotel chain look almost identical, so raw SigLIP2 put the same hotel first only 19.6% of the time.

We trained a small head on top of the stored vectors. It's a residual MLP, $f_\theta$, that maps each 768-number vector to a 512-number "place" vector, and places are compared by their dot product:

$$
\mathbf{z}_i = \frac{f_\theta(\mathbf{v}_i)}{\left\lVert f_\theta(\mathbf{v}_i) \right\rVert}
\qquad
\operatorname{same}(q, i) = \mathbf{z}_q \cdot \mathbf{z}_i
$$

A multi-similarity loss pulls photos of the same hotel together and pushes apart photos of other hotels that come too close. Trained on 25.8k photos from 10k hotels, it takes about a minute on a laptop CPU, the weights are 6.8 MB, and because it reads vectors that are already stored, **no library ever has to be re-indexed**.

![Dot chart of the same-place head against SigLIP2 alone on four checks](images/case-study/same-place.svg)
The head nearly doubles same-hotel-first, on the hotel benchmark and across the whole 21k library, and leaves generic scene search exactly where it was.

A query through the head takes 2.2 ms. The first thing we tried was a vision-language reranker re-reading the top 30 photos, at **40 seconds per query**: similar quality at roughly 20,000 times the cost. The head was trained on hotel rooms only, and Hotels-50K has no license we could find, so it stays out of the public demo.

## Asking and acting

Questions ("how many photos have a hot air balloon?") go to a local vision-language model, Qwen3.5-4B at about 3 GB, which plans the search and **looks at the top 24 photos itself** before answering, in 10 to 60 seconds.

Commands ("clean up my duplicates") go to an agent with 15 tools. Every change is a dry run first, running it needs a single-use confirm token bound to the exact photo ids, trash is only a flag, and the last 20 changes can be undone. On the demo library, clean-up got 16 of 16 exact-duplicate groups, 19 of 24 near-duplicate groups and 5 of 5 blurry photos right.

## Nothing leaves the device

Privacy is enforced in code on every platform. The local server binds to 127.0.0.1, runs its models offline, and rejects requests from other host names or websites. The Mac app runs in the App Sandbox with **no network entitlement**, and its build script refuses to ship if one appears. On iPhone, the photo library is read with network access switched off, and the Android build fails if the internet permission ever comes back. One gap remains on the Mac: any program on the same machine can call the local API, which has no auth token yet.

## Fitting it on a phone

On iPhone, SigLIP2 runs as two Core ML models in 16-bit floats. On Android it runs as 8-bit ONNX, with a 197.6 MB token table kept outside the graph, which saves about 600 MB of RAM. Every conversion is checked against the original model on the same inputs, and the bar is the worst-case cosine similarity:

$$
\min_i \cos\!\big(\mathbf{v}_i^{\text{phone}},\ \mathbf{v}_i^{\text{reference}}\big) \ge 0.99
$$

Android's first attempt missed it. Shrinking a 12-megapixel photo with bilinear filtering reached only **0.967** against the reference, and bicubic filtering fixed it at 0.9955. Both phone apps index in the background and back off politely: the iPhone pauses on heat, low battery or low disk, and Android catches up overnight while charging.

## A public demo on a small budget

The hosted demo is read-only and has no PyTorch in it: an 8-bit ONNX text model, 8-bit vectors and a precomputed index. It uses 368 MB of RAM after loading and answers a test query in 35 ms (median). Each shrinking step was measured before it shipped. Going to 8-bit halved the vectors from 112.5 MB to 56.6 MB with no loss in caption search, and PCA cost recall, so it stayed out.

The demo shows about 15,000 Creative Commons photos, and every photo carries its credit. On Fly.io it costs **about a dollar a month** at 1,000 visits.

## Working inside 16 GB

All of this was built on a 16 GB Mac, and the Mac pushed back. Running an embedding job next to three model-loading jobs caused a kernel panic, and because swap files live on the data disk, a nearly full disk turns memory pressure into a frozen machine.

Every heavy job now goes through a guard: a machine-wide budget of **two slots** that pauses work when swap passes 16 GB, free disk drops under 6.5 GB or free memory under 12%. A watchdog stops the newest job if things get worse, and app builds refuse to start with less than 10 GB free.

## Teaching Apple Photos new words

### Apple's walled garden

People already look for photos in Apple Photos, and Photos has **no plugin point for search**. Then we found a way in: its scripting dictionary lets another app read and write a photo's keywords and jump to a particular photo. If every photo carried the right words, typing "whiteboard" or "hotel room" in Photos would bring up what our model recognized.

The vocabulary starts from Open Images' object labels and Places365's scene names, plus hand-written lists of things people search for (selfie, boarding pass, receipt). WordNet adds synonyms and broader words, so a golden retriever also becomes dog, pet and animal. The library belongs to the user, so a ledger records every keyword we add, the user's own keywords are never touched, and the feature ships switched off.

### The math behind a keyword

Each concept $c$ gets one text vector $\mathbf{t}_c$, made from SigLIP2's vectors $\mathbf{u}_w$ for "a photo of {word}" over the concept's name and synonyms. A photo's score for a concept is a dot product, and SigLIP2's learned scale $a$ and bias $b$ turn it into a probability:

$$
\mathbf{t}_c = \frac{\sum_{w \in c} \mathbf{u}_w}{\left\lVert \sum_{w \in c} \mathbf{u}_w \right\rVert}
\qquad
s_{ic} = \mathbf{v}_i \cdot \mathbf{t}_c
\qquad
p_{ic} = \frac{1}{1 + e^{-(a\,s_{ic} + b)}}
$$

For one bare word these probabilities are tiny, so the probability only sets a low floor, $p_{ic} \ge 0.0005$. The ranking uses a z-score against a fixed set of $M = 15{,}361$ reference photos, so concepts that score high on everything don't flood every photo:

$$
\mu_c = \frac{1}{M}\sum_{j=1}^{M} s_{jc}
\qquad
\sigma_c = \sqrt{\frac{1}{M}\sum_{j=1}^{M} \left(s_{jc} - \mu_c\right)^2}
\qquad
z_{ic} = \frac{s_{ic} - \mu_c}{\max(\sigma_c,\ 10^{-4})}
$$

Each photo keeps its best 60 concepts that clear both the floor and $z_{ic} \ge 2$, then adds synonyms and broader words up to 150 keywords.

### Measuring "findable"

The test was Flickr1k: a thousand photos, each described by five people. A photo counts as findable if a noun from at least two of its captions is in its keywords. The first run reached **90.9%**, short of the 95% target. Keeping more concepts per photo helped less with every step: 93.5% at $k = 40$ and 95.0% at 60. The most common words behind the photos still missed were people words like "man", "men" and "woman". People are in so many photos that "man" averages $\mu_{\text{man}} = 0.046$ across the reference set, against $0.013$ for "dog", so even photos of a man rarely cleared $z \ge 2$. With a bar of $z \ge 1$ for people words, findability jumped to 97.9%.

### Then we looked at the tags

Findability only checks that the right word is somewhere in the list, so we read the top 10 tags of 12 random photos by eye. Struck-through tags are the ones later filters removed.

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

Brand and maker labels went first. Then came **words almost nobody types**, like tchoukball, gristmill, polder and sewellel, so we dropped single words below 2.5 on wordfreq's Zipf scale. The vocabulary shrank from 9,266 concepts to 7,746, and findability rose to 98.3% with 66 keywords per photo.

![Line chart of findable photos against keywords per photo](images/case-study/findability.svg)
Each blue dot is one setting of k. Keeping more concepts flattened out around 95%. The two fixes moved the result above that curve with fewer keywords.

Accuracy lagged: about half of each photo's top 10 tags were right, against a target of 70%. That's the cost of tagging for recall: if every photo should be findable, some searches will also turn up photos that don't belong.

### Wiring it to Photos

PhotoKit can't edit keywords, so the app sends Photos raw Apple events, one photo at a time, merging with its ledger and writing only if something changed. Only keywords the ledger says are ours can ever be removed, and one of ours that the user deleted **never comes back**. The app's self-test checks six cases of this rule, and all six pass.

The one test on a real library, nearly 37,000 photos, was read-only. Timing a batch of reads made Photos load the whole library and pushed swap to 13.6 of 14.3 GB, so we stopped before measuring write speed.

## Accomplished

The search works end to end on a Mac. The query parser and text-in-photo voting took the test set from 59% to 74% right-first, our same-place head nearly doubles same-room search at 2.2 ms a query, and questions, commands and clean-up all run locally.

Privacy is enforced in code on all three platforms, SigLIP2 is converted for both phones with parity checks, and the public demo runs for about a dollar a month. For Apple Photos, everything up to the first keyword write is built: a 7,746-concept vocabulary that makes **98.3% of photos findable**, a keyword writer whose merge rule passes its tests, and Show in Photos.

## Currently completing

Next come the iPhone app's full build and test run, the Android port's first build, and the first on-device speed measurements for both.

A test Photos library will show whether a sandboxed app can set keywords, how Photos matches them, how fast they write and whether they reach an iPhone. Our 98.3% assumes whole-word matching, so this turns the simulation into a measurement. Pruning more of Open Images' long tail aims to raise tag accuracy toward 70%, and Ask's accuracy gets its first measurement.
