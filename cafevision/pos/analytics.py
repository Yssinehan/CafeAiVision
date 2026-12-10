"""Sales dashboard figures and the sales ↔ camera reconciliation.

Reconciliation reuses :func:`cafevision.reconcile.reconcile` and only compares what is
comparable: a sale counts only if the live camera was running around its time, and
only products mapped to a container (cup / bottle / glass) take part. Gaps are
hypotheses to review, never proof of an unpaid drink.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from ..reconcile import reconcile
from .mapping import suggest_container

DRINK_CONTAINERS = ('cup', 'bottle', 'glass')
_VISION_TO_CONTAINER = {'cup': 'cup', 'bottle': 'bottle', 'glass': 'glass', 'wine glass': 'glass'}


def effective_container(product_key: str, product: str, overrides: dict[str, str]) -> tuple[str | None, str]:
    """Container for a product and where the answer comes from: manual, auto or none."""
    if product_key in overrides:
        return overrides[product_key], 'manual'
    guess = suggest_container(product)
    return guess, 'auto' if guess else 'none'


def _units(quantity: float) -> int:
    return max(0, int(round(quantity)))


def sales_summary(sales: list[dict[str, Any]], *, since: float, until: float, bucket_s: int,
                  overrides: dict[str, str]) -> dict[str, Any]:
    paid = [s for s in sales if s['status'] == 'paid']
    refunded = [s for s in sales if s['status'] == 'refunded']
    revenue = sum(s['total'] or 0.0 for s in paid) - sum(abs(s['total'] or 0.0) for s in refunded)
    tickets = {(s['conn_id'], s['external_id']) for s in paid}
    currencies = Counter(s['currency'] for s in paid if s['currency'])

    products: dict[str, dict[str, Any]] = {}
    for s in paid:
        entry = products.setdefault(s['product_key'], {'product': s['product'], 'quantity': 0.0, 'revenue': 0.0})
        entry['quantity'] += s['quantity']
        entry['revenue'] += s['total'] or 0.0
    top = sorted(products.items(), key=lambda kv: (-kv[1]['quantity'], kv[1]['product']))[:8]

    buckets = max(1, int((until - since) // bucket_s))
    timeline = [{'ts': since + i * bucket_s, 'revenue': 0.0, 'tickets': 0, 'units': 0.0} for i in range(buckets)]
    seen_tickets: set[tuple[str, str]] = set()
    for s in paid:
        index = int((s['ts'] - since) // bucket_s)
        if 0 <= index < buckets:
            timeline[index]['revenue'] += s['total'] or 0.0
            timeline[index]['units'] += s['quantity']
            key = (s['conn_id'], s['external_id'])
            if key not in seen_tickets:
                seen_tickets.add(key)
                timeline[index]['tickets'] += 1

    recent: dict[tuple[str, str], dict[str, Any]] = {}
    for s in sorted(sales, key=lambda s: s['ts'], reverse=True):
        key = (s['conn_id'], s['external_id'])
        if key not in recent:
            if len(recent) >= 12:
                continue
            recent[key] = {'ticket': s['external_id'], 'ts': s['ts'], 'source': s['source'],
                           'status': s['status'], 'total': 0.0, 'items': []}
        recent[key]['total'] += s['total'] or 0.0
        recent[key]['items'].append({'product': s['product'], 'quantity': s['quantity']})

    return {
        'currency': currencies.most_common(1)[0][0] if currencies else None,
        'totals': {
            'revenue': round(revenue, 2),
            'tickets': len(tickets),
            'units': sum(s['quantity'] for s in paid),
            'average_ticket': round(revenue / len(tickets), 2) if tickets else None,
            'refunded_lines': len(refunded),
            'cancelled_lines': sum(s['status'] == 'cancelled' for s in sales),
        },
        'top_products': [
            {'product_key': key, **value,
             'container': effective_container(key, value['product'], overrides)[0]}
            for key, value in top
        ],
        'timeline': timeline,
        'recent_tickets': list(recent.values()),
    }


def reconciliation(sales: list[dict[str, Any]], observations: list[dict[str, Any]], live_minutes: set[int], *,
                   since: float, until: float, bucket_s: int, window_s: float,
                   overrides: dict[str, str]) -> dict[str, Any]:
    window_minutes = int(window_s // 60) + 1
    pos_rows: list[dict[str, Any]] = []
    sold_by_container: Counter[str] = Counter()
    covered_by_container: Counter[str] = Counter()
    outside_camera = 0
    unmapped: Counter[str] = Counter()
    unmapped_names: dict[str, str] = {}
    buckets = max(1, int((until - since) // bucket_s))
    timeline = [{'ts': since + i * bucket_s, 'sold': 0, 'seen': 0, 'camera_minutes': 0} for i in range(buckets)]

    for s in sales:
        if s['status'] != 'paid':
            continue
        container, _ = effective_container(s['product_key'], s['product'], overrides)
        units = _units(s['quantity'])
        if container is None:
            unmapped[s['product_key']] += units
            unmapped_names[s['product_key']] = s['product']
            continue
        if container not in DRINK_CONTAINERS or units == 0:
            continue
        sold_by_container[container] += units
        index = int((s['ts'] - since) // bucket_s)
        if 0 <= index < buckets:
            timeline[index]['sold'] += units
        minute = int(s['ts'] // 60)
        if any(m in live_minutes for m in range(minute - window_minutes, minute + window_minutes + 1)):
            covered_by_container[container] += units
            pos_rows.append({'timestamp_s': s['ts'], 'product': container, 'quantity': units, 'status': 'paid'})
        else:
            outside_camera += units

    events = []
    for o in observations:
        container = _VISION_TO_CONTAINER.get(o['class_name'])
        if container is None:
            continue
        events.append({'event_id': f"obs-{o['id']}", 'timestamp_s': o['ts'], 'beverage_type': container})
        index = int((o['ts'] - since) // bucket_s)
        if 0 <= index < buckets:
            timeline[index]['seen'] += 1
    for minute in live_minutes:
        index = int((minute * 60 - since) // bucket_s)
        if 0 <= index < buckets:
            timeline[index]['camera_minutes'] += 1

    rows, report = reconcile(events, pos_rows, window_s=window_s)
    matched_by_container: Counter[str] = Counter(
        r['beverage_type'] for r in rows if r['status'] == 'rapproche'
    )
    seen_by_container: Counter[str] = Counter(e['beverage_type'] for e in events)
    review = [
        {'ts': r['timestamp_s'], 'container': r['beverage_type'], 'status': r['status'], 'comment': r['commentaire']}
        for r in rows if r['status'] != 'rapproche'
    ]
    by_container = []
    for container in DRINK_CONTAINERS:
        by_container.append({
            'container': container,
            'sold': sold_by_container[container],
            'sold_covered': covered_by_container[container],
            'seen': seen_by_container[container],
            'matched': matched_by_container[container],
            'seen_without_sale': seen_by_container[container] - matched_by_container[container],
            'sales_without_seen': covered_by_container[container] - matched_by_container[container],
        })
    return {
        'window_s': window_s,
        'camera_minutes': len(live_minutes),
        'period_minutes': int((until - since) // 60),
        'totals': {
            'sold_units': sum(sold_by_container.values()),
            'sold_units_covered': report['unites_pos'],
            'seen': report['boissons_observees'],
            'matched': report['rapprochees'],
            'seen_without_sale': report['ecarts_a_verifier'],
            'sales_without_seen': report['commandes_sans_observation_correspondante'],
            'sales_outside_camera': outside_camera,
            'unmapped_units': sum(unmapped.values()),
        },
        'by_container': by_container,
        'timeline': timeline,
        'review': review[-50:],
        'unmapped': [
            {'product_key': key, 'product': unmapped_names[key], 'units': units}
            for key, units in unmapped.most_common(10)
        ],
        'warning': report['avertissement'],
    }
