"""Action-focused MiniLM input, without assigning a control intent.

Existing-state adjectives in an object noun phrase can compete with an action
verb. Only that modifier is removed; explicit destination states, prohibitions
and multiple actions must still pass the original conservative parser.
"""
import re
from .command_parser import form_guard, normalize, parse_command

ASSET_INTENTS = {'storage': {'start_charge','start_discharge','shutdown_storage','start_storage'},
                'switch': {'open_switch','close_switch'}, 'breaker': {'trip_breaker','reset_breaker'}}


def restrict_probabilities(probabilities, classes, commands):
    import numpy as np
    result = np.asarray(probabilities, dtype=float).copy()
    for i, command in enumerate(commands):
        parsed = parse_command(command)
        allowed = ASSET_INTENTS.get(parsed.target,set()) | {'unknown'}
        result[i, [c not in allowed for c in classes]] = 0
    return result / np.maximum(result.sum(axis=1,keepdims=True),1e-12)


def embedding_input(command, recover_modifiers=False):
    from .minilm_service import canonicalize_for_embedding
    parsed = parse_command(command)
    if parsed.executable:
        return True, canonicalize_for_embedding(command), False
    if not recover_modifiers or not parsed.target or not form_guard(command)[0]:
        return False, '', False
    if parsed.evidence != 'The requested target position is contradictory.':
        return False, '', False
    text = normalize(command)
    if re.search(r'\b(?:to|into)\b.*\b(?:state|position)\b', text):
        return False, '', False
    focused = re.sub(
        r'\b(?:non conducting|conducting|conductive|connected|closed|disconnected|open) '
        r'(?=(?:current |electrical )?(?:path|circuit|connection|link|continuity)\b)',
        '', text,
    )
    # This check does not supply its inferred intent to the model.
    check = parse_command(focused)
    if focused == text or not check.executable or check.target != parsed.target:
        return False, '', False
    return True, canonicalize_for_embedding(focused), True
