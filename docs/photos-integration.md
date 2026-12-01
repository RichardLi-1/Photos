# Apple Photos integration (Mac app)

**Goal:** Photos' own search bar finds almost any photo, and every result in our app can be opened in Photos.

## Decisions

### What gets tagged
- **To make almost every photo findable:** tag each photo with its top `k` = 60 concepts from a vocabulary of about 7.7k (`ml/tag_vocab.py`). The vocabulary combines Open Images labels, Places365 scenes, and hand lists of actions, events, attributes and styles.
- **To match the word people actually type:** add each concept's synonyms from its most common WordNet sense (couch → sofa). A synonym must be a common word or itself a concept.
- **To match broad searches:** add each concept's parents (golden retriever → retriever, dog, pet, animal). Stop-list abstract parents such as "entity" and "structure".
- **To keep offensive and wrong words out:** use only a word's most common WordNet sense; drop senses WordNet marks as slurs or obscene; drop Open Images labels that are brands, makers or proper names (`ford mustang`, `heineken`): from pixels they are wrong guesses more often than not.
- **To keep keywords to words people type:** drop rare single words (Zipf frequency < 2.5: tchoukball, gristmill, polder).
- **To find people:** people words (man, woman, child, people, …) appear on so many photos that they never rank in a photo's top `k`. Keep them whenever their z ≥ 1.0.
- **To raise recall without adding wrong tags:** grow the keyword list through synonyms and parents, not by lowering the score threshold.
- **To treat synonyms the same:** use one text vector per concept, the mean of "a photo of {lemma}" over its lemmas.
- **To compare scores across concepts:** z-score each concept against a fixed reference set (the 21k demo library). Results then don't depend on the size of the user's library.
- **To drop concepts that match every photo:** keep a concept only if `p ≥ floor` and `z ≥ z_min`, then cap at `max` = 150 keywords.
- **To avoid re-encoding photos:** score the stored SigLIP2 embeddings. That's one matrix multiply, a few seconds for 50k photos.

### How it talks to Photos
- **To write keywords at all:** send Photos raw Apple events (`keywords` of `media item id "<localIdentifier>"`), because PhotoKit has no keyword API. Raw events are thread-safe, unlike `NSAppleScript`, so they run off the main thread, one photo per event. Photos is launched hidden if needed and quit again afterwards.
- **To stay sandboxed:** request the `scripting-targets` entitlement for `com.apple.Photos` with the `library.read-write` and `spotlight` groups, plus `NSAppleEventsUsageDescription`.
- **To open a result in Photos:** call `spotlight media item id "<localIdentifier>"`. The button appears only on Photos-library results.

### Protecting the user's library
- **To never damage the user's data:** record every keyword we add in a ledger, `photo_keywords(asset_id, keyword, state)`. Only ever change keywords in that ledger. Never touch titles or captions.
- **To respect the user's edits:** if one of our keywords is missing from Photos, the user deleted it. Mark it `user_removed` and never re-add it.
- **To make it undoable:** a **Remove all keywords** button strips every keyword in the ledger.
- **To keep Photos responsive:**
  - run at low priority, resumably
  - pause while Photos is frontmost
  - write only when a photo's keyword set changes
- **To respect privacy:** keyword writing is off by default. The toggle notes that keywords sync via iCloud Photos and are end-to-end encrypted only with Advanced Data Protection.

### Setting it up
- **To explain before macOS asks:** a setup sheet opens on the first launch, before any permission prompt. It says that Photo Search reads only what's on this Mac, never downloads iCloud originals, and changes Photos only after a confirm.
- **To ask for one thing at a time:** the sheet has four steps. Library access (PhotoKit) comes first, then the first index with live progress, then controlling Photos (Automation, for Show in Photos and keywords), and last a few example searches.
- **To get past "Don't Allow":** each permission step reads its state live, opens the right Privacy & Security pane, and checks again when the app comes back to the front.
- **To ask about Automation at all:** macOS only answers for a running app. The sheet opens Photos hidden, asks, and quits Photos again if it was the one that opened it. Show in Photos asks the same way the first time it's used.
- **To keep keywords a choice:** the keyword switch sits on the Photos step, off, with the iCloud and Advanced Data Protection note right under it.
- **To come back later:** the sidebar's Add Photos Library…, the empty window and File → Set Up Photos Library… all reopen the sheet. Settings → Photos shows both permissions with the same fixes.
- **To leave existing setups alone:** the sheet opens by itself only once, and only when no folder or library is set up yet.

## Verify first (on a test library of about 200 photos, never the real one)
1. A sandboxed app can set `keywords`.
2. ✅ The AppleScript media item id equals `PHAsset.localIdentifier` (checked read-only on a 36k-photo library).
3. How Photos search matches keywords: prefix, plurals, multi-word phrases, and AND across keywords.
4. Limits: 150 keywords per photo, 30k distinct keywords, write speed, and search speed.
5. How cluttered Keyword Manager (⌘K) gets.
6. Keywords sync to iPhone.

Items 3–5 decide whether to add plurals, how to split phrases, and how big `MAX` and the vocabulary should be.

## Eval (`search/experiments/eval_tags.py`, offline)
The script simulates Photos keyword search using the matching rules found in step 3.
- **Findability:** at least one caption noun is a keyword on ≥ 95% of Flickr1k photos.
- **Precision:** ≥ 70% of keywords are correct when hand-checked on 50 random photos.
- **Comparison:** the 91 `eval_set.json` queries through simulated keyword search versus our semantic search.

Tune `floor`, `z_min`, `k` and `max` against these targets.

**Results (stored embeddings, `k` = 60):**
- Findability: 98.3% of Flickr1k photos have a caption noun among their keywords. They get 66 keywords per photo on average.
- Library: on the object/scene queries, keyword search finds 54% of the ground-truth photos. The ground truth is incomplete, so precision there means little.
- Precision, hand-checked: about 50% of each photo's top 10 concepts are right (12 photos), below the 70% target. Wrong ones are mostly over-specific relatives (six-man football, bass banjo) and scene guesses (disco, police car). Ranking alternatives (z with a std floor, calibrated probability, blends) did not help. This is the cost of tagging for recall.

## Files
| File | Change |
|---|---|
| `ml/tag_vocab.py` | the vocabulary: concepts, synonyms, parents, selection settings |
| `ml/convert_siglip2.py --part tags` | `siglip2_tags.json` and `.f16`: text vectors and reference stats (about 15 MB) |
| `ios/Core/Search/Tagger.swift` | scoring and selection; shares math with `ConceptExplainer` |
| `desktop/macos/Sources/Engine/PhotosScripting.swift` | Apple events to Photos: read/write keywords, reveal |
| `desktop/macos/Sources/Engine/PhotosKeywords.swift` | ledger, merge, run loop, remove all |
| `desktop/macos/Sources/UI/` | settings toggle and Show in Photos button |
| `desktop/macos/Sources/UI/PhotosSetup.swift` | the setup sheet and the live permission checks (`PhotosPermissions`) |
| `desktop/macos/Resources/` | entitlements and Info.plist |
