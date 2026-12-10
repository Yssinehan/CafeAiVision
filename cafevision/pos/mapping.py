"""Which container the camera should see for each product sold.

The vision model knows containers (cup, bottle, glass), the register knows products.
A keyword guess covers the usual café menu; the owner corrects it in the interface.
"""
from __future__ import annotations

import re
import unicodedata

CONTAINERS = ('cup', 'bottle', 'glass', 'ignore')

# Order matters: the first family whose keyword appears wins ("café glacé" → glass
# because "glace" is checked before "cafe"; "eau" only as a whole word).
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('ignore', (
        'croissant', 'pain', 'sandwich', 'panini', 'gateau', 'cake', 'cookie', 'muffin', 'tarte',
        'salade', 'pizza', 'burger', 'crepe', 'gaufre', 'viennoiserie', 'brioche', 'omelette',
        'menu', 'formule', 'supplement', 'extra', 'sirop_sup', 'pourboire', 'tip', 'remise',
        'reduction', 'discount', 'sac', 'carte_cadeau', 'gift', 'msemen', 'baghrir', 'harcha', 'sucre',
    )),
    ('glass', (
        'glace', 'frappe', 'iced', 'smoothie', 'milkshake', 'milk_shake', 'jus', 'juice',
        'citronnade', 'limonade', 'lemonade', 'mojito', 'cocktail', 'vin', 'wine', 'spritz',
        'panache', 'pression', 'demi', 'pinte', 'sirop', 'diabolo', 'granita', 'panache',
        'avocat', 'panache', 'raibi', 'lben', 'leben', 'cold_brew', 'coldbrew', 'bubble',
    )),
    ('bottle', (
        'bouteille', 'bottle', 'coca', 'cola', 'pepsi', 'fanta', 'sprite', 'orangina', 'schweppes',
        'perrier', 'evian', 'vittel', 'badoit', 'san_pellegrino', 'pellegrino', 'oulmes', 'sidi_ali',
        'ain_saiss', 'red_bull', 'redbull', 'monster', 'ice_tea', 'icetea', 'lipton', 'soda',
        'biere', 'beer', 'heineken', 'kronenbourg', 'corona', 'flag', 'casablanca', 'cidre',
        'water', 'hawai', 'poms', 'canette', 'can',
    )),
    ('cup', (
        'cafe', 'coffee', 'espresso', 'expresso', 'express', 'ristretto', 'lungo', 'allonge',
        'americano', 'cappuccino', 'capuccino', 'latte', 'macchiato', 'noisette', 'creme',
        'cortado', 'flat_white', 'mocha', 'moka', 'chocolat', 'chocolate', 'cacao', 'the', 'tea',
        'infusion', 'tisane', 'chai', 'matcha', 'nespresso', 'nous_nous', 'nousnous', 'cafe_creme',
        'lait_chaud', 'grog', 'viennois', 'irish',
    )),
)
_WORD_ONLY = {'the', 'tea', 'eau', 'ice', 'can', 'flag', 'vin', 'demi', 'pain', 'sac', 'tip', 'menu', 'extra', 'chai', 'moka'}


def product_key(name: str) -> str:
    """Stable grouping key: lower-case, no accents, single underscores."""
    folded = unicodedata.normalize('NFKD', name or '').encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]+', '_', folded.lower()).strip('_')


def suggest_container(name: str) -> str | None:
    key = product_key(name)
    words = set(key.split('_'))
    padded = f'_{key}_'
    if 'eau' in words:  # Water is sold in bottles; "eau" is too short for substring matching.
        return 'bottle'
    for container, keywords in _RULES:
        for keyword in keywords:
            if keyword in _WORD_ONLY:
                if keyword in words:
                    return container
            elif f'_{keyword}' in padded:
                return container
    return None
