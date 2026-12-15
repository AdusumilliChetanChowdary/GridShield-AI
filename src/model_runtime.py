"""Explicit model requirements and names shared by web and CLI workflows."""
from .detector import HybridCommandDetector


def system_name(detector):
    semantic = detector.semantic
    if not semantic.available:
        return 'Rules only (no MiniLM)'
    classifier = getattr(semantic, 'classifier', None) is not None
    constraints = getattr(semantic, 'use_domain_constraints', False)
    if classifier and constraints:
        return 'MiniLM hybrid (trained classifier + domain rules)'
    name = 'MiniLM trained classifier' if classifier else ('MiniLM learned cosine prototypes' if getattr(semantic,'prototype_bank',None) is not None else 'MiniLM prototypes')
    return name + (' + domain rules' if constraints else ' without domain constraints')


def require_trained_hybrid(detector):
    semantic = detector.semantic
    if not semantic.available:
        reason = getattr(semantic, 'load_error', None) or 'MiniLM was not loaded.'
        raise RuntimeError(f'MiniLM hybrid is unavailable: {reason}')
    if getattr(semantic, 'classifier', None) is None:
        reason = getattr(semantic, 'classifier_error', None) or 'The trained intent classifier is missing.'
        raise RuntimeError(f'MiniLM loaded, but the trained classifier is unavailable: {reason}')
    if not semantic.use_domain_constraints:
        raise RuntimeError('The full MiniLM hybrid requires domain constraints.')
    return detector


def load_trained_hybrid():
    # Explicit selection takes precedence over the interactive demo environment.
    return require_trained_hybrid(HybridCommandDetector(backend='minilm'))
