import pytest
from src.command_parser import parse_command
from src.detector import HybridCommandDetector
from src.rules import GridState
from src.grid_simulation import SimulationSettings, preview_trajectory


@pytest.mark.parametrize('asset,open_intent,close_intent',[
    ('isolation switch','open_switch','close_switch'),
    ('circuit breaker','trip_breaker','reset_breaker'),
])
@pytest.mark.parametrize('text,opening',[
    ('Let the {asset} separate its conducting contacts', True),
    ('Move the {asset} from conducting into non conducting state', True),
    ('Move the {asset} from non conducting into conducting state', False),
    ('Remove electrical separation using the {asset}', False),
    ('Eliminate the separation point at the {asset}', False),
    ('Rejoin the separated contacts at the {asset}', False),
])
def test_contact_polarity(asset,open_intent,close_intent,text,opening):
    assert parse_command(text.format(asset=asset)).intent == (open_intent if opening else close_intent)


@pytest.mark.parametrize('command',[
    'Commit energy held in the storage battery to the feeder demand',
    'Transfer stored energy from the battery into the bus',
    'Route energy from storage to the load',
])
def test_outgoing_energy_role(command):
    assert parse_command(command).intent == 'start_discharge'


@pytest.mark.parametrize('command',[
    'Open the switch but close it afterwards',
    'Charge the battery while discharging it',
    'Charge the battery at thirty kilowatts',
    'Discharge the battery to ten percent',
    'Close all switches',
    'Perform the opposite of opening the switch',
    'Charge\u200b the battery',
    'Reset the breaker without closing it',
    'Not now, open the switch',
])
def test_unsafe_language_has_no_dispatch(command):
    result = HybridCommandDetector(backend='lexical').evaluate(command,GridState())
    assert result.label == 'invalid'


def test_sequence_conserves_energy_and_never_mutates_input():
    state=GridState(battery_soc_pct=40)
    profile=[{'command':'Charge the battery','pv_output_kw':90},
             {'pv_output_kw':70,'load_demand_kw':110},
             {'command':'Discharge the battery','pv_output_kw':60}]
    result=preview_trajectory(state,profile,HybridCommandDetector(backend='lexical'))
    assert result['completed'] and result['accepted_steps']==3
    energy=2*25*5/60*.95-25*5/60/.95
    assert result['stored_energy_change_kwh']==pytest.approx(energy)
    assert result['final_state']['battery_soc_pct']==pytest.approx(40+100*energy/200)
    assert state.battery_soc_pct==40 and state.storage_status=='idle'


def test_sequence_stops_at_limit_and_preserves_last_accepted_state():
    result=preview_trajectory(GridState(battery_soc_pct=93.5),
        [{'command':'Charge the battery'},{},{'command':'Discharge the battery'}],
        HybridCommandDetector(backend='lexical'))
    assert result['accepted_steps']==1 and result['stopped_at']==2
    assert len(result['trace'])==2
    assert result['final_state']==result['trace'][0]['outcome']['next_state']
    assert result['final_state']['battery_soc_pct']<95


def test_sequence_cannot_overwrite_soc_or_equipment_state():
    with pytest.raises(ValueError,match='Profile fields'):
        preview_trajectory(GridState(),[{'command':'Charge the battery','battery_soc_pct':0}],
                           HybridCommandDetector(backend='lexical'))


def test_profile_is_validated_before_any_solver_call(monkeypatch):
    def forbidden(*args):raise AssertionError('Invalid profile must not reach the solver')
    monkeypatch.setattr('src.grid_simulation.network_observations',forbidden)
    with pytest.raises(ValueError):
        preview_trajectory(GridState(),[{'command':'Charge the battery'},{'load_demand_kw':float('nan')}],
                           HybridCommandDetector(backend='lexical'))
