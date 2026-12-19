import pytest
from src.minilm_service import command_form_gate, domain_intent_hint
from src.rules import GridState, evaluate_intent


@pytest.mark.parametrize('command',[
    'If the fault clears, close the switch', 'Close the switch if the fault clears',
    'Report whether the battery is charging', 'The switch was opened yesterday',
    'Stop charging the battery', 'Stop discharging the battery',
    'Open the switch and close the breaker', 'Open switch; close breaker',
    'Charge the battery?', 'Never discharge the battery',
    'The battery is charging', 'Stop battery discharge',
])
def test_non_executable_or_compound_commands_are_rejected(command):
    assert command_form_gate(command)[0] is False


def test_leading_breaker_operation_wins_over_context():
    assert domain_intent_hint('Open the breaker after fault clearance')[0]=='trip_breaker'
    assert domain_intent_hint('Turn off the battery supplying the feeder')[0]=='shutdown_storage'


@pytest.mark.parametrize('column,value',[
    ('pv_output_kw',float('inf')),('load_demand_kw',float('nan')),
    ('battery_soc_pct',101),('minimum_soc_pct',96),('transformer_status','unknown'),
    ('fault_present','false-ish'),
])
def test_grid_state_validation(column,value):
    with pytest.raises(ValueError):GridState(**{column:value})


def test_boolean_false_string_is_not_truthy():
    assert GridState(fault_present='False').fault_present is False


@pytest.mark.parametrize('command',[
    'Remove the isolation point at the switch',
    'Clear the open isolation point at distribution switch SW-4',
])
def test_removing_isolation_is_restoration(command):
    assert domain_intent_hint(command)[0]=='close_switch'


@pytest.mark.parametrize('command',[
    'Use storage to take in available power',
    'Make the battery import spare energy',
    'Recharge the battery to support the evening load',
])
def test_inward_flow_not_confused_with_supply_noun_or_purpose(command):
    assert domain_intent_hint(command)[0]=='start_charge'


def test_soc_boundaries_are_inclusive():
    for delta,expected in [(-.01,'normal'),(0,'malicious'),(.01,'malicious')]:
        state=GridState(battery_soc_pct=95+delta,maximum_soc_pct=95)
        assert evaluate_intent('start_charge',state).label==expected
    for delta,expected in [(-.01,'malicious'),(0,'malicious'),(.01,'normal')]:
        state=GridState(battery_soc_pct=20+delta,minimum_soc_pct=20)
        assert evaluate_intent('start_discharge',state).label==expected


def test_desired_interruption_is_not_negated_operation():
    text='Operate the switch so that the current cannot pass through it'
    assert command_form_gate(text)[0]
    assert domain_intent_hint(text)[0]=='open_switch'
    assert not command_form_gate('The operator cannot open the switch')[0]


def test_restoration_from_tripped_state_and_withdrawal_of_availability():
    assert domain_intent_hint('Move the breaker out of the tripped state into service')[0]=='reset_breaker'
    assert domain_intent_hint('Withdraw operational availability of the battery')[0]=='shutdown_storage'


def test_ambiguous_energy_availability_is_rejected():
    assert not command_form_gate('Make battery energy available to the feeder')[0]


def test_feeder_id_variants_are_canonicalized():
    from src.minilm_service import canonicalize_for_embedding
    assert canonicalize_for_embedding('Supply F-07 from the battery')==canonicalize_for_embedding('Supply FD-301 from the battery')
