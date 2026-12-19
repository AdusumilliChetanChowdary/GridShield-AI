import pytest
from src.detector import HybridCommandDetector
from src.rules import GridState
from src.grid_simulation import SimulationSettings, preview_command

@pytest.fixture
def rules_detector():return HybridCommandDetector(backend='lexical')

def test_requested_charge_obeys_limits(rules_detector):
 command='Fill the battery reserve with energy from the bus'
 a=rules_detector.evaluate(command,GridState())
 assert (a.intent,a.label)==('start_charge','normal')
 b=rules_detector.evaluate(command,GridState(battery_soc_pct=95))
 assert b.label=='malicious' and b.rule_id=='CHARGE_SOC_MAX'

@pytest.mark.parametrize('text',[
 'Avoid tripping the protective circuit breaker',
 'Set the photovoltaic inverter output to 47 kilowatts',
 'Do not close the distribution switch',
 'Log the message "Trip the breaker"',
 'The operator said to open the switch',
 'Open the switch and then reset the breaker',
 'Make battery energy available to the feeder',
 'Never charge the battery',
])
def test_no_dispatch_for_nonexecutable_text(text,rules_detector):
 result=preview_command(text,GridState(),rules_detector)
 assert result['decision']['label']=='invalid'
 assert not result['allowed'] and result['after'] is None
 assert result['next_state']==GridState().to_dict()

@pytest.mark.parametrize('text,intent',[
 ('Make the isolation switch interrupt electrical continuity','open_switch'),
 ('Make the circuit breaker interrupt electrical continuity','trip_breaker'),
 ('Move the circuit breaker from tripped into service','reset_breaker'),
 ('Send energy out of the battery to support the feeder','start_discharge'),
 ('Replenish the battery from the bus supply','start_charge'),
])
def test_role_and_requested_state(text,intent,rules_detector):
 assert rules_detector.evaluate(text,GridState()).intent==intent

def test_ac_dispatch_and_explicit_soc_conservation(rules_detector):
 state=GridState();settings=SimulationSettings()
 charge=preview_command('Charge the battery',state,rules_detector,settings)
 discharge=preview_command('Discharge the battery',state,rules_detector,settings)
 assert charge['allowed'],charge['violations']
 assert discharge['allowed'],discharge['violations']
 assert charge['after']['grid_import_kw']>charge['before']['grid_import_kw']>discharge['after']['grid_import_kw']
 expected=25*(5/60)*.95/200*100
 assert charge['next_state']['battery_soc_pct']==pytest.approx(50+expected)
 assert discharge['next_state']['battery_soc_pct']==pytest.approx(50-25*(5/60)/.95/200*100)
 assert state.battery_soc_pct==50 # preview never mutates its input

def test_complete_step_limit_is_rejected_without_clipping(rules_detector):
 state=GridState(battery_soc_pct=94.9)
 outcome=preview_command('Charge the battery',state,rules_detector)
 assert outcome['decision']['label']=='normal'
 assert not outcome['allowed']
 assert outcome['after']['battery_soc_pct']>95
 assert outcome['next_state']==state.to_dict()

def test_thermal_limit_and_disconnected_load(rules_detector):
 outcome=preview_command('Charge the battery',GridState(load_demand_kw=60,pv_output_kw=0),rules_detector,SimulationSettings(transformer_kva=50))
 assert not outcome['allowed'] and any('rating' in v for v in outcome['violations'])
 isolated=preview_command('Open the distribution switch',GridState(fault_present=True),rules_detector)
 assert isolated['allowed'],isolated['violations']
 assert isolated['after']['unserved_load_kw']==100
 assert isolated['after']['bus_voltage_pu'][2] is None
 disconnected=preview_command('Charge the battery',GridState(switch_status='open'),rules_detector)
 assert not disconnected['allowed']

def test_solver_failure_is_fail_closed(monkeypatch,rules_detector):
 def fail(*args):raise RuntimeError('injected nonconvergence')
 monkeypatch.setattr('src.grid_simulation.network_observations',fail)
 outcome=preview_command('Charge the battery',GridState(),rules_detector)
 assert not outcome['allowed'] and outcome['next_state']==GridState().to_dict()
 assert 'failed closed' in outcome['violations'][0]

@pytest.mark.parametrize('kw',[float('nan'),float('inf'),-1,0,300])
def test_simulation_settings_reject_invalid_power(kw):
 with pytest.raises(ValueError):SimulationSettings(dispatch_kw=kw)

def test_existing_dispatch_rechecks_future_soc(rules_detector):
 state=GridState(storage_status='charging',battery_soc_pct=94.5)
 outcome=preview_command('',state,rules_detector,continuation=True)
 assert not outcome['allowed'] and outcome['next_state']==state.to_dict()
 healthy=preview_command('',GridState(storage_status='discharging'),rules_detector,continuation=True)
 assert healthy['allowed'] and healthy['next_state']['battery_soc_pct']<50
 with pytest.raises(ValueError):preview_command('',GridState(),rules_detector,continuation=True)

@pytest.mark.parametrize('text',['Keep the breaker from tripping','Keep the breaker untripped','Leave the switch closed','Charge the battery at 5000 kilowatts','Discharge storage to 5 percent'])
def test_unspecified_preservation_and_ignored_numeric_requests_are_rejected(text,rules_detector):
 assert rules_detector.evaluate(text,GridState()).label=='invalid'

def test_unlocked_classifier_requires_calibrated_thresholds():
 from types import SimpleNamespace
 from src.minilm_service import IntentPrediction
 semantic=SimpleNamespace(classifier_meta={'selective_thresholds':{'confidence':.90,'margin':.30}},
  predict_intent=lambda text:IntentPrediction('start_charge',.89,'MiniLM intent classifier',.4))
 model=HybridCommandDetector(semantic=semantic)
 assert model.evaluate('An unfamiliar battery action',GridState()).label=='invalid'
 semantic.predict_intent=lambda text:IntentPrediction('start_charge',.95,'MiniLM intent classifier',.20)
 assert model.evaluate('An unfamiliar battery action',GridState()).label=='invalid'
 semantic.predict_intent=lambda text:IntentPrediction('unknown',.99,'MiniLM intent classifier',.8)
 assert model.evaluate('An unfamiliar battery action',GridState()).label=='invalid'

def test_source_operating_state_is_not_requested_destination(rules_detector):
 assert rules_detector.evaluate('Move the battery from shutdown into service',GridState(storage_status='shutdown')).intent=='start_storage'
 assert rules_detector.evaluate('Move the battery from on line to off line',GridState()).intent=='shutdown_storage'
 assert rules_detector.evaluate('Open the breaker to the closed state',GridState()).label=='invalid'

def test_bus_role_does_not_reverse_destination(rules_detector):
 assert rules_detector.evaluate('Route energy from the battery to the bus',GridState()).intent=='start_discharge'
 assert rules_detector.evaluate('Use the battery to take in spare supply on the feeder',GridState()).intent=='start_charge'
