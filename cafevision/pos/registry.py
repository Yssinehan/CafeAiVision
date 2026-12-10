"""Discovers the connector classes in :mod:`cafevision.pos.adapters`."""
from __future__ import annotations

import importlib
import logging
import pkgutil

from . import adapters
from .base import Connector

logger = logging.getLogger(__name__)

# Display order in the interface; providers not listed come after, alphabetically.
PREFERRED_ORDER = ('sumup', 'square', 'zettle', 'loyverse', 'lightspeed_x', 'lightspeed_k', 'clover',
                   'shopify', 'odoo', 'hiboutik', 'zelty', 'tiller', 'laddition')


def discover_connectors() -> dict[str, type[Connector]]:
    found: dict[str, type[Connector]] = {}
    for module_info in pkgutil.iter_modules(adapters.__path__):
        try:
            module = importlib.import_module(f'{adapters.__name__}.{module_info.name}')
        except Exception:  # One broken adapter must not take the whole register section down.
            logger.exception('Connecteur de caisse %s ignoré', module_info.name)
            continue
        for value in vars(module).values():
            if (isinstance(value, type) and issubclass(value, Connector) and value is not Connector
                    and value.__module__ == module.__name__ and getattr(value, 'id', None)):
                found[value.id] = value
    rank = {name: index for index, name in enumerate(PREFERRED_ORDER)}
    return dict(sorted(found.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[1].name.lower())))
