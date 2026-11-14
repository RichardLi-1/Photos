# Every photo, one sentence away

Photos is an experiment in private photo search. You describe a photo the way you remember it and it finds it, **without uploading a single image, embedding or query anywhere**.

## Finding the right photo

SigLIP2 won our model tests, with 82% of captions finding their photo first. A small query parser and the words read inside photos then put the right photo first **74% of the time, up from 59%**.

![Bar chart of how often the right photo came first, by query type, before and after the query parser](images/case-study/query-types.svg)
Plain search against search with the query parser, on the 91-query test set. Time-based queries went from 0% to 100%.

For "same room" searches, a small head we trained nearly doubles same-hotel-first, at 2.2 ms a query.

## Private on every platform

A local model answers questions by looking at the photos itself, and commands get a dry run, a confirm step and undo. Privacy is enforced in code on Mac, iPhone and Android, SigLIP2 is converted for both phones, and the public demo runs for **about a dollar a month**. Heavy jobs on the 16 GB Mac it was built on run behind a swap, disk and memory guard.

## Teaching Apple Photos new words

Apple Photos has no plugin point for search, but other apps can write keywords. Our keywords make **98.3% of test photos findable**, and about half of each photo's top 10 tags are right, against a target of 70%.

## Accomplished

Search, questions, commands and clean-up run locally on a Mac, and everything up to the first keyword write into Apple Photos is built.

## Currently completing

Next are the phone apps' full builds, the first keyword writes into Photos, and raising tag accuracy toward 70%.
