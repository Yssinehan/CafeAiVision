"""
Initialisation des dépendances IA avant la collecte des tests.

Évite les problèmes d'ordre d'importation de PyTorch
observés pendant l'exécution de pytest.
"""

import torch
from ultralytics import YOLO
