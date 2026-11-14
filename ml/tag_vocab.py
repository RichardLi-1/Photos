#!/usr/bin/env python3
"""Build the keyword vocabulary for Apple Photos tagging (docs/photos-integration.md) -> ml/tag_vocab.json.

Pure data, no models. Seeds = Open Images v7 trainable labels (minus proper names) + Places365 scenes + explain.py
concepts + the hand lists below. Each seed's most common WordNet noun sense, if it is a physical thing, gives:
  syn      other lemmas of that sense that are common words or seeds (couch -> sofa); offensive senses never count
  parents  hypernyms whose name is a seed or a CATEGORY (golden retriever -> retriever, dog, animal); abstract WordNet
           nodes (organism, whole, artifact…) are stop-listed, so they never become keywords
EXTRA_PARENTS adds the links WordNet lacks (dog -> pet). Seeds without a usable sense ("golden hour") keep only those.

  ml/.venv/bin/python -m pip install nltk==3.9.1 wordfreq==3.1.1
  mkdir -p ml/data && cd ml/data
  ../.venv/bin/python -c "import nltk; nltk.download('wordnet', download_dir='nltk')"
  curl -O https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv   # CC BY 4.0
  curl -O https://storage.googleapis.com/openimages/v7/oidv7-classes-trainable.txt
  cd ../.. && ml/.venv/bin/python ml/tag_vocab.py && ml/.venv/bin/python ml/convert_siglip2.py --part tags
"""
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "ml", "data")
OUT = os.path.join(ROOT, "ml", "tag_vocab.json")
VERSION = 2
COMMON = 2.5  # minimum Zipf frequency (wordfreq) of a single-word concept; dog 5.1, whiteboard 2.9, gristmill 1.7

# Selection settings shipped with the vocabulary (tuned by search/experiments/eval_tags.py --tune). Per photo, a concept
# is kept when P(match) >= floor and its z-score against the reference library >= z_min; the top k by z are kept, plus
# any `always` concept (people words: on so many photos they never rank in a photo's top k) with z >= always_z; then
# each adds its synonyms and parents, capped at max keywords.
SELECT = {"floor": 0.0005, "z_min": 2.0, "k": 60, "max": 150, "always_z": 1.0,
          "always": ["man", "woman", "boy", "girl", "child", "baby", "people", "person", "crowd", "couple", "family"]}

# What people type that WordNet or Open Images lack, or name differently.
HAND = """
selfie, group photo, portrait, landscape, cityscape, seascape, panorama, close-up, aerial view, drone shot, macro,
screenshot, receipt, document, whiteboard, handwriting, meme, quote, chart, diagram, map, ticket, boarding pass,
passport, id card, business card, invoice, menu, recipe, note, letter, sign, poster, flyer, book cover, qr code,
birthday, birthday party, birthday cake, wedding, graduation, concert, festival, parade, christmas, halloween,
thanksgiving, easter, new year, fireworks, picnic, barbecue, road trip, vacation, holiday, camping trip, hike,
sports game, match, race, marathon, protest, ceremony, conference, meeting, party, dinner, lunch, breakfast, brunch,
date night, family gathering, reunion, baby shower, prom, anniversary,
running, walking, swimming, surfing, skiing, snowboarding, skateboarding, cycling, climbing, dancing, singing,
cooking, eating, drinking, reading, writing, playing, sleeping, hugging, kissing, laughing, smiling, jumping,
fishing, hiking, camping, gardening, painting, shopping, working, studying, driving, flying, sailing, kayaking,
sunset, sunrise, golden hour, blue hour, night, dusk, dawn, daytime, twilight, midnight,
rain, snow, fog, mist, storm, lightning, rainbow, clouds, cloudy sky, blue sky, overcast, sunshine, heat, frost,
spring, summer, autumn, fall foliage, winter,
red, orange, yellow, green, blue, purple, pink, brown, black, white, gray, gold, silver, colorful, pastel, neon,
black and white, monochrome, vintage, retro, film photo, blurry, bokeh, long exposure, silhouette, reflection,
shadow, symmetry, minimal, cozy, rustic, modern, futuristic, abstract, pattern, texture,
indoor, outdoor, underwater, nature, urban, rural, countryside, downtown, suburb, neighborhood, backyard,
home, apartment, hotel, hotel room, airbnb, office, classroom, school, campus, hospital, airport, train station,
subway, bus stop, parking lot, gas station, supermarket, mall, museum, gallery, library, theater, cinema, zoo,
aquarium, theme park, amusement park, stadium, gym, spa, pool, beach, lake, river, ocean, sea, mountain, forest,
desert, island, waterfall, canyon, volcano, glacier, cave, cliff, valley, meadow, field, farm, vineyard, garden,
park, playground, street, alley, bridge, tower, skyline, skyscraper, church, temple, mosque, castle, palace, ruins,
monument, statue, fountain, market, cafe, restaurant, bar, pub, bakery, kitchen, bedroom, bathroom, living room,
dining room, balcony, terrace, rooftop, porch, staircase, hallway, lobby, elevator,
baby, toddler, kid, child, teenager, man, woman, boy, girl, couple, family, friends, crowd, people, person, face,
hand, feet, hair, beard, tattoo, makeup, costume, uniform, suit, dress, swimsuit, pajamas,
puppy, kitten, pet, dog, cat, bird, fish, horse, cow, sheep, pig, chicken, duck, goat, rabbit, hamster,
food, dessert, snack, drink, coffee, tea, wine, beer, cocktail, juice, smoothie, sushi, pizza, burger, pasta,
noodles, ramen, salad, soup, steak, sandwich, taco, burrito, dumplings, curry, rice, bread, croissant, pastry,
cake, cupcake, cookie, donut, ice cream, chocolate, fruit, vegetables, cheese, eggs, pancakes, waffles,
car, truck, bus, train, tram, bike, motorcycle, scooter, boat, ship, yacht, airplane, plane, helicopter, rocket,
phone, laptop, computer, tablet, camera, tv, headphones, keyboard, monitor, watch, glasses, sunglasses, bag,
backpack, suitcase, umbrella, wallet, keys, shoes, sneakers, boots, hat, cap, jacket, coat, scarf, gloves,
toy, lego, doll, teddy bear, balloon, gift, present, candle, flowers, bouquet, plant, houseplant, tree, christmas tree,
art, painting, drawing, sculpture, mural, graffiti, photo, picture frame, mirror, clock, lamp, chandelier,
couch, sofa, bed, table, desk, chair, shelf, bookshelf, rug, carpet, curtains, window, door, fireplace, bathtub
"""

# A few "is-a" links WordNet lacks but people search for.
EXTRA_PARENTS = {
    "dog": ["pet"], "cat": ["pet"], "puppy": ["dog", "pet"], "kitten": ["cat", "pet"], "hamster": ["pet"],
    "rabbit": ["pet"], "guinea pig": ["pet"], "parrot": ["pet"], "goldfish": ["pet"],
    "sushi": ["food", "japanese food"], "ramen": ["food", "noodles", "japanese food"], "pizza": ["food", "italian food"],
    "pasta": ["food", "italian food"], "taco": ["food", "mexican food"], "burrito": ["food", "mexican food"],
    "dumplings": ["food"], "curry": ["food"], "burger": ["food", "fast food"], "hamburger": ["food", "fast food"],
    "french fries": ["food", "fast food"], "hot dog": ["food", "fast food"],
    "birthday cake": ["cake", "birthday", "dessert"], "birthday party": ["birthday", "party"],
    "hotel room": ["hotel", "room", "bedroom"], "selfie": ["portrait", "person"], "group photo": ["people"],
    "boarding pass": ["ticket", "document", "travel"], "passport": ["document", "travel"], "receipt": ["document"],
    "invoice": ["document"], "id card": ["document"], "screenshot": ["screen"], "christmas tree": ["christmas", "tree"],
    "fireworks": ["night", "celebration"], "wedding": ["celebration", "ceremony"], "concert": ["music", "event"],
    "beach": ["sea", "vacation", "outdoor"], "mountain": ["nature", "outdoor"], "forest": ["nature", "outdoor"],
    "lake": ["water", "nature"], "river": ["water", "nature"], "ocean": ["sea", "water"], "waterfall": ["water", "nature"],
    "sunset": ["sky", "evening"], "sunrise": ["sky", "morning"], "golden hour": ["sunset"], "snow": ["winter"],
    "skiing": ["snow", "winter", "sport"], "snowboarding": ["snow", "winter", "sport"], "surfing": ["sea", "sport"],
    "cycling": ["bike", "sport"], "running": ["sport"], "swimming": ["water", "sport"], "hiking": ["nature", "outdoor"],
    "coffee": ["drink", "cafe"], "tea": ["drink"], "wine": ["drink", "alcohol"], "beer": ["drink", "alcohol"],
    "cocktail": ["drink", "alcohol"], "bike": ["bicycle"], "plane": ["airplane"], "tv": ["television"],
    "couch": ["sofa"], "kid": ["child"], "baby": ["child"], "toddler": ["child"],
}

# Category names allowed as parents even when no seed spells them exactly.
CATEGORIES = """animal, pet, mammal, bird, fish, insect, reptile, plant, flower, tree, food, dish, dessert, drink,
beverage, fruit, vegetable, vehicle, car, boat, aircraft, furniture, clothing, footwear, accessory, jewelry, toy,
tool, device, electronics, instrument, musical instrument, building, structure, room, landmark, body of water,
container, kitchenware, tableware, sport, sports equipment, weapon, art, document, sign, person, child, adult""".replace("\n", " ")

STOP_WORDS = {"thing", "object", "whole", "artifact", "entity", "physical entity", "matter", "unit", "part", "organism",
              "living thing", "causal agent", "instrumentality", "abstraction", "group", "location", "region", "area",
              "point", "line", "covering", "commodity", "material", "substance", "solid", "fluid", "liquid", "item",
              "relation", "attribute", "state", "event", "act", "activity", "content", "measure", "form", "shape",
              "creation", "product", "implement", "equipment", "system", "device", "way", "facility", "conveyance",
              "chordate", "vertebrate", "placental", "eutherian mammal", "placental mammal", "carnivore", "ungulate",
              "even-toed ungulate", "odd-toed ungulate", "herbivore", "omnivore", "vascular plant", "woody plant",
              "angiosperm", "flowering plant", "spermatophyte", "invertebrate", "arthropod", "gastropod", "structure",
              "phenomenon", "atmospheric phenomenon", "natural phenomenon", "container", "craft", "herb", "instrument",
              "produce", "ingredient", "machine", "course", "enclosure", "paper", "player", "measuring instrument",
              "vine", "shrub", "military vehicle", "home appliance", "appliance", "worker", "expert", "leader"}
OFFENSIVE_DOMAINS = {"disparagement", "ethnic_slur", "obscenity", "vulgarism", "slang"}


def norm(s: str) -> str:
    s = s.replace("_", " ").replace("’", "'").strip().lower()
    s = re.sub(r"\s*\(.*?\)\s*", " ", s)  # "mouse (computer)" -> "mouse"
    return re.sub(r"\s+", " ", s).strip()


def usable(term: str) -> bool:
    """Plain words people type: letters, spaces, hyphens, apostrophes; at most 3 words; no scientific binomials."""
    return bool(re.fullmatch(r"[a-z][a-z' \-]*[a-z]", term)) and len(term.split()) <= 3


# Brands and makers: a model guessing "ford mustang" or "heineken" from pixels is a wrong keyword more often than not.
BRANDS = set("""acura alfa aston audi bentley bmw bugatti buick cadillac chevrolet chrysler citroen citroën daewoo daihatsu
datsun dodge ferrari fiat ford gmc hummer hyundai infiniti isuzu kia lada lamborghini lancia lexus maserati maybach mazda
mclaren mercedes mitsubishi nissan oldsmobile opel peugeot plymouth pontiac porsche renault saab skoda škoda subaru suzuki
tesla toyota trabant vauxhall volkswagen volvo yamaha kawasaki ducati harley vespa lanchester studebaker packard
brouwerij guinness heineken budweiser kilkenny carlsberg samsung nokia sony nintendo xbox playstation iphone ipad macbook
google microsoft facebook instagram twitter youtube ikea nike adidas reebok gucci prada chanel vuitton rolex coca pepsi
starbucks mcdonald's kfc boeing airbus cessna""".split())
BRAND_FIRST = {"genesis", "lincoln", "jaguar", "lotus", "holden", "saturn", "mercury", "triumph", "scion"}  # also plain words
BRAND_PHRASES = ("land rover", "rolls royce", "rolls-royce", "mini cooper", "seat 600", "general motors", "murphy's")
CORPORATE = {"company", "corporation", "inc", "motors", "ltd", "brand", "s.p.a."}


def brand(label: str) -> bool:
    low = re.sub(r"\(.*?\)", "", label).lower().strip()
    words = re.split(r"[\s\-]+", low)
    return (any(w in CORPORATE or w in BRANDS for w in words) or (len(words) > 1 and words[0] in BRAND_FIRST)
            or any(p in low for p in BRAND_PHRASES))


def proper(label: str) -> bool:
    words = [w for w in re.split(r"[\s\-]+", label) if w[:1].isalpha()]
    return len(words) >= 2 and all(w[:1].isupper() for w in words) or any(ch.isdigit() for ch in label)


def seeds() -> list[str]:
    names = {}
    with open(os.path.join(DATA, "oidv7-class-descriptions.csv"), newline="") as f:
        for row in csv.DictReader(f):
            names[row["LabelName"]] = row["DisplayName"]
    trainable = [l.strip() for l in open(os.path.join(DATA, "oidv7-classes-trainable.txt")) if l.strip()]
    # Open Images mostly capitalises only the first word of common labels ("Golden retriever"); every word capitalised
    # marks a proper name ("New York City"). Its capitalisation is inconsistent ("Ford motor company"), so brands and
    # makers are also dropped by name (BRANDS): from pixels they are wrong guesses more often than not.
    out = [norm(names[m]) for m in trainable if m in names and not proper(names[m]) and not brand(names[m])]
    for line in open(os.path.join(ROOT, "search", "data", "places365", "categories_places365.txt")):
        parts = line.split()[0].strip("/").split("/")[1:]  # /b/bedroom -> [bedroom]; /a/apartment_building/outdoor -> [...]
        out.append(norm(parts[0]))
    sys.path.insert(0, os.path.join(ROOT, "search"))
    from photosearch.explain import CONCEPTS  # read-only: the "why it matched" vocabulary
    out += [norm(c) for c in CONCEPTS]
    hand = [norm(t) for t in HAND.replace("\n", " ").split(",")]
    out += hand
    # Keywords are words people type: drop rare single words (tchoukball, polder, gristmill; Zipf < COMMON). Phrases
    # are kept: their frequency estimate is inflated by their common parts, and their words still match on their own.
    from wordfreq import zipf_frequency
    rare = {t for t in out if " " not in t and t not in hand and zipf_frequency(t, "en") < COMMON}
    seen, keep = set(), []
    for t in out:
        if t and usable(t) and t not in seen and t not in rare:
            seen.add(t)
            keep.append(t)
    return keep


def build() -> dict:
    import nltk
    nltk.data.path.insert(0, os.path.join(DATA, "nltk"))
    from nltk.corpus import wordnet as wn

    terms = seeds()
    known = set(terms) | {c.strip() for c in CATEGORIES.split(",")}
    physical = wn.synset("physical_entity.n.01")

    def sense(term):
        """The most common noun sense only, and only if it is a physical thing (rarer senses carry wrong synonyms)."""
        senses = wn.synsets(term.replace(" ", "_"), pos=wn.NOUN)
        if not senses or senses[0].usage_domains() or not any(physical in p for p in senses[0].hypernym_paths()):
            return None
        return senses[0]

    def offensive(word):
        """True if any sense of the word is marked as a slur, disparagement or obscenity in WordNet."""
        return any(d.name().split(".")[0] in OFFENSIVE_DOMAINS
                   for s in wn.synsets(word.replace(" ", "_"), pos=wn.NOUN) for d in s.usage_domains())

    concepts = []
    for t in terms:
        s = sense(t)
        syn, parents = [], []
        if s is not None:
            # A synonym must be common (seen in SemCor) or itself a seed, so rare and archaic names stay out.
            syn = [norm(l.name()) for l in s.lemmas() if not l.name()[:1].isupper()]
            syn = [w for w, l in zip(syn, [l for l in s.lemmas() if not l.name()[:1].isupper()])
                   if w != t and usable(w) and (w in known or l.count() > 0) and not offensive(w)]
            for path in s.hypernym_paths():
                for h in path[:-1]:
                    for l in h.lemmas()[:1]:
                        w = norm(l.name())
                        if w in known and w not in STOP_WORDS and w != t and w not in parents:
                            parents.append(w)
        for p in EXTRA_PARENTS.get(t, []):
            if p not in parents and p != t:
                parents.append(p)
        concepts.append({"term": t, "syn": syn[:4], "parents": parents[:8]})
    return {"version": VERSION, "prompt": "a photo of {}", "concepts": concepts}


if __name__ == "__main__":
    v = build()
    json.dump(v, open(OUT, "w"), indent=0, ensure_ascii=False)
    n = len(v["concepts"])
    words = {c["term"] for c in v["concepts"]} | {w for c in v["concepts"] for w in c["syn"] + c["parents"]}
    print(f"{n} concepts, {len(words)} distinct keywords -> {os.path.relpath(OUT, ROOT)}")
    for t in ("dog", "golden retriever", "beach", "sushi", "hotel room", "sunset"):
        c = next((c for c in v["concepts"] if c["term"] == t), None)
        print(" ", c)
