"""Round 53: fresh prompts for the confirmation stage (written Nov 30, 2026, before any round-53 generation).

Same pattern as prompts48 / prompts51 (one clear subject, a textured background behind it, same suffix). Nouns must
not appear in prompts48.DEV / CONFIRM or prompts51.TRAIN / SELECT / TEST / CONFIRM_F3; `overlap_check()` enforces it
and steer53.py refuses to run the confirmation if it fails. Seeds 701-724, case ids n01-n24.
"""
SUFFIX = ", highly detailed background"

FRESH = [
    ("a starfish on wet pebbles, a tide pool with anemones behind it", "starfish"),
    ("a lemur on a fence rail, a hay barn with stacked bales behind it", "lemur"),
    ("a porcelain figurine on a shelf, a cluttered bookshop with ladders behind it", "figurine"),
    ("a hamster on a wooden block, a pet shop with colourful cages behind it", "hamster"),
    ("a seahorse near coral, a reef with schools of fish behind it", "seahorse"),
    ("a bison standing in grass, a prairie with distant storm clouds behind it", "bison"),
    ("a kingfisher on a branch, a reed-lined river with lily pads behind it", "kingfisher"),
    ("a sloth hanging from a vine, a dense jungle with hanging mosses behind it", "sloth"),
    ("an armadillo on red soil, a scrubland with mesquite trees behind it", "armadillo"),
    ("a jellyfish lamp on a desk, a neon-lit arcade with game machines behind it", "jellyfish lamp"),
    ("a brass trumpet on a stand, a concert hall with rows of red seats behind it", "trumpet"),
    ("a vintage telephone on a side table, a hotel lobby with chandeliers behind it", "telephone"),
    ("a toy sailplane on a bathtub edge, a tiled bathroom with plants behind it", "sailplane"),
    ("a stack of macarons on a plate, a patisserie with glass display shelves behind it", "macarons"),
    ("a lighthouse model on a windowsill, a harbour with fishing boats behind it", "lighthouse model"),
    ("a leather satchel on a bench, a busy train station hall behind it", "satchel"),
    ("a bouquet of tulips in a jar, a flower market with crowded stalls behind it", "tulips"),
    ("a soccer ball on grass, a stadium with packed stands behind it", "soccer ball"),
    ("a lantern-shaped birdcage on a hook, a courtyard with climbing roses behind it", "birdcage"),
    ("a potter shaping clay, a workshop with shelves of glazed pots behind them", "potter"),
    ("a mechanic holding a wrench, a garage with tool walls and cars behind them", "mechanic"),
    ("a skier in a red jacket, a ski resort with chairlifts behind them", "skier"),
    ("a fishmonger at a counter, a seafood market with ice trays behind them", "fishmonger"),
    ("a clockmaker at a bench, a workshop hung with antique wall clocks behind them", "clockmaker"),
]


def cases():
    """[(case_id, prompt, noun, seed)]."""
    return [(f"n{i + 1:02d}", p + SUFFIX, n, 701 + i) for i, (p, n) in enumerate(FRESH)]


def overlap_check(prompts48, prompts51):
    """Return a list of (noun, clashing list) for any round-53 noun whose words overlap an earlier subject noun."""
    old = {}
    for name in ("DEV", "CONFIRM"):
        for _, n in getattr(prompts48, name):
            old[n.lower()] = f"prompts48.{name}"
    for name in ("TRAIN", "SELECT", "TEST", "CONFIRM_F3"):
        for _, n in getattr(prompts51, name):
            old[n.lower()] = f"prompts51.{name}"
    bad = []
    seen = set()
    for _, n in FRESH:
        k = n.lower()
        if k in seen:
            bad.append((n, "duplicate in prompts53"))
        seen.add(k)
        for o, src in old.items():
            if k == o or k in o.split() or o in k.split() or (" " not in o and o in k.split()):
                bad.append((n, f"{o} ({src})"))
    return bad
