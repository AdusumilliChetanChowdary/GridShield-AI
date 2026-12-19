"""Balanced steady-state AC feeder preview with explicit finite-step battery energy.

Simulation only: no hardware control, protection dynamics or fault-current model.
All prospective checks precede state mutation. Storage p>0 is charging in pandapower.
"""
from dataclasses import dataclass,asdict,replace
import math
from .rules import GridState

@dataclass(frozen=True)
class SimulationSettings:
 dispatch_kw: float=25.0
 duration_minutes: float=5.0
 battery_capacity_kwh: float=200.0
 charge_efficiency: float=.95
 discharge_efficiency: float=.95
 transformer_kva: float=250.0
 line_length_km: float=.25
 minimum_voltage_pu: float=.90
 maximum_voltage_pu: float=1.10
 def __post_init__(self):
  for k,v in asdict(self).items():
   if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError(f'{k} must be finite.')
  if not 0<self.dispatch_kw<=250:raise ValueError('Dispatch must be between 0 and 250 kW.')
  if not 0<self.duration_minutes<=60:raise ValueError('Step duration must be between 0 and 60 minutes.')
  if not 1<=self.battery_capacity_kwh<=10000:raise ValueError('Battery capacity must be 1–10000 kWh.')
  if not 0<self.charge_efficiency<=1 or not 0<self.discharge_efficiency<=1:raise ValueError('Efficiencies must be in (0,1].')
  if not 10<=self.transformer_kva<=10000 or not 0<self.line_length_km<=10:raise ValueError('Invalid feeder rating or length.')
  if not .5<=self.minimum_voltage_pu<self.maximum_voltage_pu<=1.5:raise ValueError('Invalid voltage interval.')

def network_observations(state,settings):
 import pandapower as pp
 import numpy as np
 net=pp.create_empty_network(sn_mva=1.)
 hv=pp.create_bus(net,vn_kv=20.,name='Utility bus')
 lv=pp.create_bus(net,vn_kv=.4,name='Transformer secondary')
 end=pp.create_bus(net,vn_kv=.4,name='Feeder end')
 pp.create_ext_grid(net,hv,vm_pu=1.)
 tr=pp.create_transformer_from_parameters(net,hv,lv,sn_mva=settings.transformer_kva/1000,
  vn_hv_kv=20.,vn_lv_kv=.4,vk_percent=6.,vkr_percent=1.4,pfe_kw=.5,i0_percent=.2)
 line=pp.create_line_from_parameters(net,lv,end,length_km=settings.line_length_km,
  r_ohm_per_km=.206,x_ohm_per_km=.08,c_nf_per_km=0.,max_i_ka=.4,name='LV feeder')
 pp.create_switch(net,hv,tr,et='t',closed=not state.breaker_tripped,type='CB')
 pp.create_switch(net,lv,line,et='l',closed=state.switch_status=='closed',type='LBS')
 # Power factor 0.95 lagging for load; PV/storage unity PF.
 pp.create_load(net,end,p_mw=state.load_demand_kw/1000,q_mvar=state.load_demand_kw/1000*math.tan(math.acos(.95)))
 pp.create_sgen(net,end,p_mw=state.pv_output_kw/1000,q_mvar=0.)
 battery_kw=settings.dispatch_kw if state.storage_status=='charging' else (-settings.dispatch_kw if state.storage_status=='discharging' else 0.)
 pp.create_storage(net,end,p_mw=battery_kw/1000,max_e_mwh=settings.battery_capacity_kwh/1000,
  soc_percent=state.battery_soc_pct,in_service=state.storage_status!='shutdown')
 pp.runpp(net,algorithm='nr',check_connectivity=True,max_iteration=30,numba=False)
 if not net.converged:raise RuntimeError('AC solver did not converge.')
 def finite(v):return float(v) if np.isfinite(v) else None
 voltage=[finite(v) for v in net.res_bus.vm_pu]
 energized=voltage[end] is not None
 trafo=finite(net.res_trafo.loading_percent.iloc[0]);line_loading=finite(net.res_line.loading_percent.iloc[0])
 return {'converged':True,'bus_voltage_pu':voltage,'feeder_energized':energized,
  'transformer_loading_pct':trafo,'line_loading_pct':line_loading,
  'line_current_ka':finite(net.res_line.i_ka.iloc[0]),'grid_import_kw':finite(net.res_ext_grid.p_mw.sum()*1000),
  'served_load_kw':state.load_demand_kw if energized else 0.,'unserved_load_kw':0. if energized else state.load_demand_kw,
  'storage_power_kw':battery_kw if energized and state.storage_status!='shutdown' else 0.,
  'battery_soc_pct':state.battery_soc_pct}

def preview_command(command,state,detector,settings=None,continuation=False):
 settings=settings or SimulationSettings();state=GridState.from_dict(state.to_dict())
 policy_state=state
 if continuation:
  if state.storage_status not in {'charging','discharging'}:
   raise ValueError('There is no active storage dispatch to continue.')
  command='Charge the battery' if state.storage_status=='charging' else 'Discharge the battery'
  # Continuing an established dispatch is not issuing a duplicate mode transition.
  # Recheck every applicable policy limit with the current SOC and network state.
  policy_state=replace(state,storage_status='idle')
 decision=detector.evaluate(command,policy_state)
 result={'command':command,'decision':decision.to_dict(),'allowed':False,'settings':asdict(settings),
  'before':None,'after':None,'next_state':state.to_dict(),'violations':[],
  'scope':'Balanced steady-state AC simulation; no hardware dispatch or protection transients.'}
 if decision.label!='normal':
  result['violations']=[decision.reason];return result
 try:
  result['before']=network_observations(state,settings)
  prospective=replace(state)
  status={'start_charge':'charging','start_discharge':'discharging','shutdown_storage':'shutdown','start_storage':'idle'}
  if decision.intent in status:prospective.storage_status=status[decision.intent]
  elif decision.intent=='open_switch':prospective.switch_status='open'
  elif decision.intent=='close_switch':prospective.switch_status='closed'
  elif decision.intent=='trip_breaker':prospective.breaker_tripped=True
  elif decision.intent=='reset_breaker':prospective.breaker_tripped=False
  else:raise ValueError('No simulator transition exists for the interpreted action.')
  after=network_observations(prospective,settings)
  # Explicit Euler energy accounting. Pandapower never advances SOC itself.
  power=after['storage_power_kw'];hours=settings.duration_minutes/60
  energy=power*hours*settings.charge_efficiency if power>=0 else power*hours/settings.discharge_efficiency
  prospective.battery_soc_pct=state.battery_soc_pct+100*energy/settings.battery_capacity_kwh
  after['battery_soc_pct']=prospective.battery_soc_pct;after['stored_energy_change_kwh']=energy
  issues=[]
  if (state.fault_present or state.protection_action) and decision.intent not in {'open_switch','trip_breaker','shutdown_storage'}:
   issues.append('Active fault/protection requires isolation or shutdown before operating dispatch.')
  if decision.intent in {'start_charge','start_discharge'} and not after['feeder_energized']:
   issues.append('Storage power flow requires an energized feeder.')
  if not state.minimum_soc_pct<=prospective.battery_soc_pct<=state.maximum_soc_pct:
   issues.append('The complete time step would cross a configured SOC limit.')
  for name,value in zip(['Utility bus','Transformer secondary','Feeder end'],after['bus_voltage_pu']):
   if value is not None and not settings.minimum_voltage_pu<=value<=settings.maximum_voltage_pu:
    issues.append(f'{name} voltage {value:.4f} pu is outside the configured bounds.')
  for key,name in [('transformer_loading_pct','Transformer'),('line_loading_pct','Line')]:
   if after[key] is not None and after[key]>100:issues.append(f'{name} loading exceeds its rating ({after[key]:.2f}%).')
  # Disconnected load is an observable consequence of approved protective isolation.
  if not after['feeder_energized'] and decision.intent not in {'open_switch','trip_breaker','shutdown_storage'}:
   issues.append('The requested operating state leaves the feeder de-energized.')
  # Preserve the declared transformer condition. Calculated loading stays in observations.
  result.update(after=after,violations=issues,allowed=not issues)
  if not issues:result['next_state']=GridState.from_dict(prospective.to_dict()).to_dict()
 except Exception as exc:
  result['violations']=[f'Simulation failed closed: {type(exc).__name__}: {exc}']
 return result


def inspect_equipment(state, settings=None):
 """Read-only equipment observations, distinct from configured scenario status."""
 settings = settings or SimulationSettings()
 state = GridState.from_dict(state.to_dict())
 warnings = []
 if state.fault_present: warnings.append('A fault is active; only protective isolation or storage shutdown may advance.')
 if state.protection_action: warnings.append('Protection is active; restoration and dispatch remain blocked.')
 if not state.minimum_soc_pct <= state.battery_soc_pct <= state.maximum_soc_pct:
  warnings.append('Battery SOC is outside the configured operating interval.')
 if state.transformer_status != 'normal':
  warnings.append('Scenario transformer condition: ' + state.transformer_status.replace('_',' ') + '.')
 capacity = settings.battery_capacity_kwh
 charge_room = max(0., (state.maximum_soc_pct - state.battery_soc_pct) * capacity / 100)
 discharge_room = max(0., (state.battery_soc_pct - state.minimum_soc_pct) * capacity / 100)
 result = {'state': state.to_dict(), 'settings': asdict(settings), 'observations': None,
  'error': None, 'warnings': warnings, 'stored_energy_kwh': capacity * state.battery_soc_pct / 100,
  'charge_headroom_kwh': charge_room, 'discharge_available_kwh': discharge_room,
  'minutes_to_charge_limit': charge_room / (settings.dispatch_kw * settings.charge_efficiency) * 60,
  'minutes_to_discharge_limit': discharge_room * settings.discharge_efficiency / settings.dispatch_kw * 60}
 try:
  result['observations'] = network_observations(state, settings)
  obs = result['observations']
  if not obs['feeder_energized']: warnings.append('Feeder disconnected; load is unserved and storage power is zero.')
  for key, title in [('transformer_loading_pct','Transformer'),('line_loading_pct','Line')]:
   if obs[key] is not None and obs[key] > 100: warnings.append(f'{title} calculated loading exceeds its rating.')
  if any(v is not None and not settings.minimum_voltage_pu <= v <= settings.maximum_voltage_pu for v in obs['bus_voltage_pu']):
   warnings.append('Calculated bus voltage is outside the configured interval.')
 except Exception as exc:
  result['error'] = f'{type(exc).__name__}: {exc}'
 return result


def preview_trajectory(initial_state, profile, detector, settings=None):
 """Preview sequential dispatch with exogenous PV/load/fault changes.

 SOC and equipment modes propagate only from accepted steps. A blank command
 continues an active battery dispatch. A refusal stops the trajectory at once;
 later rows are not silently skipped. The caller's state is never mutated.
 """
 settings = settings or SimulationSettings()
 state = GridState.from_dict(initial_state.to_dict())
 if not isinstance(profile, (list, tuple)) or not 1 <= len(profile) <= 288:
  raise ValueError('A profile must contain between 1 and 288 steps.')
 allowed_fields = {'command', 'pv_output_kw', 'load_demand_kw', 'fault_present',
                   'protection_action', 'dispatch_kw', 'duration_minutes'}
 validated = []
 # Validate the complete input before solving even the first operating point.
 for row in profile:
  if not isinstance(row, dict) or set(row) - allowed_fields:
   raise ValueError('Profile fields may only describe command, PV/load, fault/protection, dispatch and duration.')
  if not isinstance(row.get('command', ''), str):
   raise ValueError('Profile commands must be text.')
  if len(row.get('command', '')) > 500:
   raise ValueError('Each profile command may contain at most 500 characters.')
  changes = {k: v for k, v in row.items() if k in GridState.__dataclass_fields__}
  GridState.from_dict(dict(state.to_dict(), **changes))
  if any(isinstance(row[k], bool) for k in ('dispatch_kw','duration_minutes') if k in row):
   raise ValueError('Profile dispatch and duration must be numeric, not boolean.')
  step_settings = replace(settings, **{k: float(row[k]) for k in ('dispatch_kw','duration_minutes') if k in row})
  validated.append((row.get('command', '').strip(), changes, step_settings))
 trace = []; elapsed = 0.0; net_energy = 0.0; stopped_at = None
 for index, (command, changes, step_settings) in enumerate(validated, 1):
  proposed = GridState.from_dict(dict(state.to_dict(), **changes))
  outcome = preview_command(command, proposed, detector, step_settings, continuation=not bool(command))
  trace.append({'step': index, 'start_minutes': elapsed, 'input_state': proposed.to_dict(), 'outcome': outcome})
  if not outcome['allowed']:
   stopped_at = index
   break
  state = GridState.from_dict(outcome['next_state'])
  elapsed += step_settings.duration_minutes
  net_energy += outcome['after']['stored_energy_change_kwh']
 return {'trace': trace, 'completed': stopped_at is None, 'stopped_at': stopped_at,
         'requested_steps': len(profile), 'accepted_steps': sum(t['outcome']['allowed'] for t in trace),
         'elapsed_minutes': elapsed, 'stored_energy_change_kwh': net_energy,
         'final_state': state.to_dict(), 'initial_state': initial_state.to_dict(),
         'scope': 'Preview only; synthetic time-varying balanced steady-state operating points.'}
