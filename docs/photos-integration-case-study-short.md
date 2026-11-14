# Every photo, one sentence away

Photos is an experiment in private photo search. You describe a photo the way you remember it ("the menu with the coffee prices", "every other picture of that hotel room") and it finds it, **without uploading a single image, embedding or query anywhere**. The models, the index and the answers all live on your own device.

## Choosing the eyes

Everything starts with a model that turns photos and words into the same kind of vector. Of the candidates we tested, SigLIP2 was best at both finding the same hotel room and finding a photo from its caption, with **82% of captions finding their photo first**, against 67% for CLIP.

## Reading the question

An embedding knows what a beach looks like. It has no idea what 2019 looks like, so plain search put the right photo first for 0% of time-based queries. A small rule-based parser now turns dates and places into hard filters, and words read inside photos get their own vote. The two signals meet through reciprocal rank fusion, where each photo $d$ collects a vote from its rank $r$ in each list and an exact phrase match jumps to the top:

$$
\operatorname{score}(d) = \frac{1}{k + r_{\text{SigLIP}}(d)} + \frac{0.8}{k + r_{\text{OCR}}(d)} + \frac{2}{k}\,\mathbf{1}[\text{exact phrase}] \qquad k = 60
$$

![Bar chart of how often the right photo came first, by query type, before and after the query parser](images/case-study/query-types.svg)
Plain search against search with the query parser, on the 91-query test set. Time-based queries went from 0% to 100%.

Across our 91-query test set, the right photo came first **74% of the time, up from 59%**. "Same room" stayed at zero.

## Same room, different photo

Views of one hotel room differ a lot, while rooms across a chain look almost identical, so raw SigLIP2 put the same hotel first only 19.6% of the time. We trained a small head on the stored vectors that maps each one to a "place" vector. Its weights are 6.8 MB, a query takes 2.2 ms, and **no library ever has to be re-indexed**.

![Dot chart of the same-place head against SigLIP2 alone on four checks](images/case-study/same-place.svg)
The head nearly doubles same-hotel-first, on the hotel benchmark and across the whole 21k library, and leaves generic scene search exactly where it was.

A vision-language reranker we tried first reached similar quality at roughly 20,000 times the cost. Hotels-50K, the training data, has no license we could find, so the head stays out of the public demo.

## Asking and acting

Questions like "how many photos have a hot air balloon?" go to a local vision-language model that **looks at the top 24 photos itself** before answering. Commands like "clean up my duplicates" go to an agent whose every change is a dry run first and needs a single-use confirm token. Trash is only a flag, and the last 20 changes can be undone.

## Nothing leaves the device

Privacy is enforced in code on every platform. The local server binds to 127.0.0.1 and runs its models offline, the Mac app has **no network entitlement**, the iPhone reads the photo library with network access switched off, and the Android build fails if the internet permission ever comes back. One gap remains on the Mac: the local API has no auth token yet.

## Fitting it on a phone

SigLIP2 runs on iPhone as two Core ML models and on Android as 8-bit ONNX, and every conversion has to match the original with a worst-case cosine similarity of at least 0.99. Android's first attempt, shrinking photos with bilinear filtering, reached only **0.967**, and bicubic filtering fixed it at 0.9955.

## A public demo on a small budget

The hosted demo is read-only, with an 8-bit text model, 8-bit vectors and a precomputed index. It uses 368 MB of RAM, answers a test query in 35 ms, and shows about 15,000 Creative Commons photos, each with its credit. It costs **about a dollar a month** at 1,000 visits.

## Working inside 16 GB

All of this was built on a 16 GB Mac, and the Mac pushed back: an embedding job next to three model-loading jobs caused a kernel panic. Now every heavy job goes through a guard with **two slots** machine-wide, which pauses work when swap, disk or memory run tight.

## Teaching Apple Photos new words

Apple Photos has **no plugin point for search**, but its scripting dictionary lets another app read and write a photo's keywords. If every photo carried the right words, typing "whiteboard" in Photos would bring up what our model recognized. A ledger records every keyword we add, so the user's own keywords are never touched.

Each photo's score $s_{ic}$ for a concept $c$ comes from SigLIP2, and the ranking uses a z-score against $M = 15{,}361$ reference photos, so concepts that score high on everything don't flood every photo:

$$
\mu_c = \frac{1}{M}\sum_{j=1}^{M} s_{jc}
\qquad
\sigma_c = \sqrt{\frac{1}{M}\sum_{j=1}^{M} \left(s_{jc} - \mu_c\right)^2}
\qquad
z_{ic} = \frac{s_{ic} - \mu_c}{\max(\sigma_c,\ 10^{-4})}
$$

On Flickr1k, a photo counts as findable if a noun from at least two of its five captions is in its keywords. The first run reached 90.9%, and keeping more concepts per photo (k) helped less with every step. A lower bar for people words and pruning words almost nobody types (gristmill, polder) lifted it to **98.3% with 66 keywords per photo**.

![Line chart of findable photos against keywords per photo](images/case-study/findability.svg)
Each blue dot is one setting of k. Keeping more concepts flattened out around 95%. The two fixes moved the result above that curve with fewer keywords.

Accuracy lagged: about half of each photo's top 10 tags were right, against a target of 70%.

## Accomplished

The search works end to end on a Mac, with 74% of test queries right-first, a same-place head at 2.2 ms a query, and questions, commands and clean-up all running locally. Privacy is enforced in code on all three platforms, and the public demo runs for about a dollar a month. For Apple Photos, **everything up to the first keyword write is built**, including a keyword writer whose merge rule passes its tests.

## Currently completing

Next are the phone apps' full builds and first on-device speed measurements, the first keyword writes into a test Photos library, and raising tag accuracy toward 70%.
