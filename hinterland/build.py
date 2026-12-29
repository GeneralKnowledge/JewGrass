"""Builds hinterland/tracks.yaml: gentle medieval background music for the game Hinterland.

Each place has one key and tempo, so every piece for that place blends when the game crossfades them.
Five caption variants per place (different lead instruments), all quiet, no vocals, no drums.
Same shape as docs/album/tracks.yaml, so the Kaggle notebook renders it unchanged. Needs only PyYAML.
"""
import re
import yaml

TAIL = ("very soft dynamics, no vocals, no drums, no percussion, warm cohesive blended mix, "
        "background game music, peaceful and unobtrusive")
BANNED = re.compile(r"crackl|hiss|static|vinyl|gramophone|typewriter|tuba|pizzicato|woodblock|snare|"
                    r"comic|theatrical|circus|clean polished", re.I)

# place: (key, bpm, timesig, scene, [lead instrument phrases])
PLACES = {
    "woods": ("D minor", 66, 4, "calm forest morning, spacious natural reverb", [
        "solo wooden flute, soft sustained string ensemble pad",
        "low wooden whistle melody, soft cello and viola underneath",
        "gentle plucked harp, distant soft flute, light string pad",
        "soft plucked lute, airy flute phrases, warm low strings",
        "slow string ensemble, quiet solo flute answering",
    ]),
    "village": ("G major", 76, 3, "quiet village afternoon, intimate warm room", [
        "soft plucked lute fingerpicking, low cello drone",
        "gentle lute and soft recorder duet, light cello",
        "warm fiddle played softly and slowly, plucked lute, low drone",
        "soft plucked harp, lute accompaniment, gentle string pad",
        "lute fingerpicking, soft wooden flute, warm viola",
    ]),
    "river": ("E minor", 60, 4, "calm river at dusk, spacious natural reverb", [
        "soft string ensemble, long sustained chords, gentle viola melody",
        "slow cello melody over soft sustained strings",
        "gentle plucked harp ripples, soft string pad",
        "soft wooden flute, slow sustained strings, flowing",
        "lute arpeggios, warm sustained strings, slow harmonic movement",
    ]),
    "city": ("A minor", 72, 4, "calm old stone city at evening", [
        "soft plucked harp and lute, quiet low recorder melody, warm string pad",
        "gentle lute melody, soft viola, warm low strings",
        "soft recorder consort, low and quiet, string pad underneath",
        "plucked lute and harp, soft cello line",
        "slow fiddle melody played gently, lute accompaniment, soft strings",
    ]),
    "road": ("D major", 80, 4, "walking a quiet country road", [
        "plucked lute and soft wooden flute duet, light sustained strings",
        "gentle lute fingerpicking, soft recorder melody",
        "soft fiddle and lute, light cello drone, wandering melody",
        "plucked harp and flute, gentle strings",
        "lute and soft low whistle, warm viola pad",
    ]),
    "meadow": ("C major", 70, 3, "open sunlit fields, gentle breeze", [
        "soft plucked harp, light wooden flute melody",
        "gentle lute and recorder, soft string pad",
        "slow string ensemble, warm and airy, soft harp",
        "soft flute melody over lute arpeggios",
        "warm viola melody, plucked harp, light strings",
    ]),
    "moor": ("E minor", 62, 4, "misty moorland, wide and lonely, spacious natural reverb", [
        "low sustained strings drone, distant soft flute",
        "slow cello melody, soft string pad, sparse",
        "soft low whistle, deep string drone, slow",
        "sparse plucked harp, low strings, wide open space",
        "solo viola, soft sustained low strings",
    ]),
    "night": ("B minor", 58, 4, "quiet campfire night, stars, intimate", [
        "soft plucked lute alone, slow and tender",
        "gentle harp, soft low strings, lullaby-like",
        "quiet wooden flute over soft cello drone",
        "slow string ensemble, very hushed, sustained chords",
        "lute and soft harp, slow, sleepy",
    ]),
}
SECONDS = [180, 210, 240, 200, 225]
LYRICS = [
    "[instrumental, soft melody]\n\n[instrumental, gentle variation]\n\n[instrumental, quiet and sparse]\n\n"
    "[instrumental, soft melody returns]\n\n[instrumental, gentle ending]\n",
    "[instrumental, quiet theme]\n\n[instrumental, slow development]\n\n[instrumental, soft and sparse]\n\n"
    "[instrumental, theme again, gentle]\n\n[instrumental, soft ending]\n",
]


class Literal(str):
    pass


yaml.SafeDumper.add_representer(Literal, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|"))

tracks = []
for place, (key, bpm, ts, scene, leads) in PLACES.items():
    for i, lead in enumerate(leads, 1):
        caption = f"gentle medieval instrumental, {lead}, slow calm tempo, {scene}, {TAIL}"
        assert not BANNED.search(caption), caption
        tracks.append({
            "slug": f"hinterland-{place}-{i}", "title": f"Hinterland {place} {i}", "credit": "Hinterland",
            "status": "generate", "bpm": bpm, "key": key, "timesig": str(ts), "seconds": SECONDS[i - 1],
            "caption": caption, "lyrics": Literal(LYRICS[i % 2]),
        })
# queue: round-robin over places so every place is covered early
order = [t["slug"] for i in range(5) for t in tracks if t["slug"].endswith(f"-{i + 1}")]
doc = {"act": "Hinterland", "album": "Hinterland background music", "queue": order, "tracks": tracks}
open("tracks.yaml", "w").write(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=200))
print(len(tracks), "tracks")
