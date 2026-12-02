"""Independent SAM3 colour comparisons; no requested colour is an observation."""
import math

COLORS = frozenset(('red', 'orange', 'yellow', 'green', 'blue', 'purple',
                    'brown', 'black', 'white', 'gray'))
NEUTRAL = frozenset(('black', 'white', 'gray'))


def dominant(scores, share=.45, margin=.12):
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return None
    first = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.
    return first[0] if first[1] >= share and first[1]-runner >= margin else None


def text_winner(evidence):
    if not evidence or evidence.get('source') != 'sam3_contrastive_roi':
        return None
    queried = set(evidence.get('queried_colors', ())) & COLORS
    scores = evidence.get('scores', {})
    if len(queried) < 2 or not queried <= scores.keys():
        return None
    if any(not math.isfinite(scores[c]) or not 0 <= scores[c] <= 1 for c in queried):
        return None
    color = dominant({c: scores[c] for c in queried}, .65, .18)
    if color is None or color not in evidence.get('detected_colors', ()):
        return None
    runner = max((scores[c] for c in queried if c != color), default=0.)
    return dict(color=color, confidence=scores[color], margin=scores[color]-runner)


def pixel_contradiction(scores, color, *, established=False):
    other = dominant(scores, .65, .25)
    if other is None or other == color:
        return False
    # Dark windows and white highlights can dominate a coloured car crop.
    # A new label still needs some paint pixels; prior reliable colour can
    # survive neutral dominance when independently supported by SAM3.
    if other in NEUTRAL and color not in NEUTRAL and (scores.get(color, 0.) >= .08 or established):
        return False
    return True
