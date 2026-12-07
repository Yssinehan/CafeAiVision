"""Rapprochement exploratoire : événements vidéo versus commandes POS.

Le matching produit ≠ preuve d'encaissement. Ce moteur demande la revue humaine.
"""
from __future__ import annotations
import unicodedata
from collections import Counter

UNKNOWN = {'indetermine', 'inconnue', 'unknown', 'non_classe', ''}

def normalize(value: str) -> str:
    x = unicodedata.normalize('NFKD', (value or '').lower().strip())
    x = ''.join(c for c in x if not unicodedata.combining(c))
    x = x.replace(' ', '_').replace('-', '_')
    aliases = {'expresso': 'espresso', 'cafe': 'espresso', 'cafe_au_lait': 'cafe_au_lait',
               'the': 'the', 'the_a_la_menthe': 'the', 'jus_d_orange': 'jus',
               'orange_juice': 'jus', 'eau_minerale': 'eau', 'soda': 'soda'}
    return aliases.get(x, x)

def reconcile(events: list[dict], pos_rows: list[dict], *, window_s: float = 60):
    """Retourne (lignes de revue, résumé); horodatages relatifs à la même vidéo.

    Les events indéterminés sont toujours classés inconclusifs.
    Une commande POS peut avoir plusieurs unités. Les commandes annulées sont exclues.
    """
    if window_s < 0:
        raise ValueError('window_s doit être positif')
    slots = []
    for row in pos_rows:
        if (row.get('status') or 'paid').strip().lower() in {'cancelled', 'annule', 'refunded'}:
            continue
        qty = int(row['quantity'])
        if qty < 0 or qty > 10000:
            raise ValueError('Quantité POS hors limites')
        for _ in range(qty):
            slots.append({'timestamp_s': float(row['timestamp_s']),
                          'product': normalize(row['product']), 'taken': False})
    reconciled = []
    for event in sorted(events, key=lambda e: float(e['timestamp_s'])):
        category = normalize(event.get('beverage_type', ''))
        t = float(event['timestamp_s'])
        result = {'event_id': event['event_id'], 'timestamp_s': t,
                  'beverage_type': category, 'status': '', 'matched_pos': '',
                  'commentaire': ''}
        if category in UNKNOWN:
            result['status'] = 'inconcluant'
            result['commentaire'] = 'Type de boisson non identifiable sur la vidéo'
        else:
            choices = [(abs(t - slot['timestamp_s']), j)
                       for j, slot in enumerate(slots)
                       if not slot['taken'] and slot['product'] == category
                       and abs(t - slot['timestamp_s']) <= window_s]
            if choices:
                _, j = min(choices)
                slots[j]['taken'] = True
                result['status'] = 'rapproche'
                result['matched_pos'] = f"{slots[j]['product']} @ {slots[j]['timestamp_s']:.2f}s"
                result['commentaire'] = 'Commande correspondante, paiement non certifié'
            else:
                result['status'] = 'a_verifier'
                result['commentaire'] = 'Aucune commande correspondante dans la fenêtre (ne prouve rien)'
        reconciled.append(result)
    counts = Counter(r['status'] for r in reconciled)
    report = {'boissons_observees': len(events),
              'unites_pos': len(slots),
              'rapprochees': counts['rapproche'],
              'ecarts_a_verifier': counts['a_verifier'],
              'observations_inconclusives': counts['inconcluant'],
              'commandes_sans_observation_correspondante': sum(not s['taken'] for s in slots),
              'avertissement': ('Les écarts sont des hypothèses à examiner, pas des preuves de non-encaissement. '
                                'La classification, les heures et les règles de vente peuvent être erronées.')}
    return reconciled, report
