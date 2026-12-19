document.querySelectorAll('.click-row[data-href]').forEach(row=>row.addEventListener('click',()=>location.href=row.dataset.href));

document.querySelectorAll('form[data-validate]').forEach(form=>{
  if(form.dataset.validate==='password'){
    form.addEventListener('input',()=>{ form.querySelector('.client-error').textContent=''; });
  }
  form.addEventListener('submit',e=>{
    const type=form.dataset.validate;
    const box=form.querySelector('.client-error');
    let msg='';
    const val=name=>(form.elements[name]?.value||'').trim();
    if(type==='detection'){
      if(!val('command')) msg='Enter a control command before evaluation.';
      else if(val('command').length<3) msg='Enter a meaningful control command.';
    }
    if(type==='grid'||type==='detection'){
      const pv=Number(val('pv_output_kw')), load=Number(val('load_demand_kw'));
      const min=Number(val('minimum_soc_pct')), max=Number(val('maximum_soc_pct')), soc=Number(val('battery_soc_pct'));
      if(!msg && (!Number.isFinite(pv)||pv<0)) msg='PV output must be a valid non-negative number.';
      if(!msg && (!Number.isFinite(load)||load<0)) msg='Load demand must be a valid non-negative number.';
      if(!msg && (!Number.isFinite(soc)||soc<0||soc>100)) msg='Battery SOC must be between 0% and 100%.';
      if(!msg && (!Number.isFinite(min)||!Number.isFinite(max)||min<0||max>100)) msg='SOC limits must be between 0% and 100%.';
      if(!msg && min>=max) msg='Minimum SOC must be lower than maximum SOC.';
    }
    if(type==='password'){
      const next=form.elements.new_password;
      if(form.elements.old_password && !val('old_password')) msg='Enter your current password.';
      else if(!val('new_password')) msg='Enter a new password.';
      else if([...val('new_password')].length < next.minLength || [...next.value].length > next.maxLength)
        msg='Use '+next.minLength+' to '+next.maxLength+' characters.';
      else if(!val('confirm_password')) msg='Confirm the new password.';
      else if(form.elements.new_password.value!==form.elements.confirm_password.value) msg='New password and confirmation do not match.';
    }
    if(msg){
      e.preventDefault();
      if(box){box.textContent=msg;box.scrollIntoView({behavior:'smooth',block:'center'});}
    }else if(box){box.textContent='';}
  });
});

if(document.getElementById('live-soc-bar')){
  const setText=(id,value)=>{const el=document.getElementById(id);if(el)el.textContent=value;};
  const refreshGrid=async()=>{
    try{
      const response=await fetch('/api/grid-state',{headers:{'Accept':'application/json'},cache:'no-store'});
      if(!response.ok)return;
      const s=await response.json();
      setText('live-pv',`${Number(s.pv_output_kw).toFixed(1)} kW`);
      setText('live-load',`${Number(s.load_demand_kw).toFixed(1)} kW`);
      setText('live-soc',`${Number(s.battery_soc_pct).toFixed(1)}%`);
      setText('live-balance',`${Number(s.power_balance_kw)>=0?'+':''}${Number(s.power_balance_kw).toFixed(1)} kW`);
      setText('live-soc-label',`${Number(s.battery_soc_pct).toFixed(1)}%`);
      setText('live-transformer',String(s.transformer_status).replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase()));
      setText('live-storage',String(s.storage_status).replace(/\b\w/g,c=>c.toUpperCase()));
      setText('live-switch',String(s.switch_status).replace(/\b\w/g,c=>c.toUpperCase()));
      setText('live-refresh',new Date().toLocaleTimeString());
      const bar=document.getElementById('live-soc-bar');if(bar)bar.style.width=`${Math.max(0,Math.min(100,Number(s.battery_soc_pct)))}%`;
    }catch(_){/* keep the last visible values if the local server is temporarily busy */}
  };
  refreshGrid();
  setInterval(refreshGrid,3000);
}

const evaluationForm = document.getElementById('evaluation-form');

const simulationForm = document.getElementById('simulation-form');
if (simulationForm) {
  const body = document.getElementById('profile-steps');
  const json = document.getElementById('profile-json');
  const addRow = (row = {}) => {
    if (body.rows.length >= 288) return;
    const tr = document.createElement('tr');
    for (const name of ['command','pv_output_kw','load_demand_kw','dispatch_kw','duration_minutes','fault_present','protection_action']) {
      const td = document.createElement('td'); const booleanField = ['fault_present','protection_action'].includes(name);
      const input = document.createElement(booleanField ? 'select' : 'input');
      input.dataset.field = name; input.setAttribute('aria-label', name.replaceAll('_',' '));
      if (name === 'command') {
        input.type = 'text'; input.maxLength = 500; input.placeholder = 'Continue dispatch'; input.value = row[name] || '';
      } else if (booleanField) {
        for (const [value,label] of [['','Unchanged'],['true','Active'],['false','Clear']]) {
          const option = document.createElement('option'); option.value = value; option.textContent = label; input.append(option);
        }
        input.value = row[name] == null ? '' : String(row[name]);
      } else {
        input.type = 'number'; input.step = 'any'; input.min = ['duration_minutes','dispatch_kw'].includes(name) ? '0.1' : '0';
        input.value = row[name] ?? ''; input.placeholder = 'Unchanged';
      }
      td.append(input); tr.append(td);
    }
    const td = document.createElement('td'); const remove = document.createElement('button');
    remove.type = 'button'; remove.className = 'btn secondary small'; remove.textContent = 'x';
    remove.title = 'Remove step'; remove.setAttribute('aria-label','Remove step');
    remove.addEventListener('click', () => tr.remove()); td.append(remove); tr.append(td); body.append(tr);
  };
  let initial;
  try { initial = JSON.parse(json.value || 'null'); } catch (_) { initial = null; }
  (Array.isArray(initial) ? initial : [{command:'Charge the battery'}, {}, {}]).forEach(addRow);
  document.getElementById('add-profile-step').addEventListener('click', () => addRow());
  simulationForm.addEventListener('submit', () => {
    json.value = JSON.stringify(Array.from(body.rows, tr => {
      const row = {};
      tr.querySelectorAll('[data-field]').forEach(input => {
        if (input.tagName === 'SELECT' && input.value) row[input.dataset.field] = input.value === 'true';
        else if (input.tagName !== 'SELECT' && input.value.trim()) row[input.dataset.field] = input.type === 'number' ? Number(input.value) : input.value.trim();
      }); return row;
    }));
  });
  const setText = (id,value) => { const el = document.getElementById(id); if (el) el.textContent = value; };
  let refreshing = false;
  const refresh = async () => {
    if (refreshing || document.hidden) return;
    refreshing = true;
    try {
      const response = await fetch('/api/simulation-state',{cache:'no-store'});
      if (!response.ok) throw new Error('Equipment refresh unavailable.');
      const r = await response.json(); const s = r.state; const obs = r.observations;
      const fixed = (v,n=3) => v == null ? 'N/A' : Number(v).toFixed(n);
      setText('equipment-soc',fixed(s.battery_soc_pct)+'%');
      document.getElementById('equipment-soc-bar').style.width = s.battery_soc_pct+'%';
      setText('equipment-energy',fixed(r.stored_energy_kwh)+' kWh');
      setText('equipment-soc-range',s.minimum_soc_pct+' - '+s.maximum_soc_pct+'%');
      setText('equipment-storage',s.storage_status);
      setText('equipment-pv-load',fixed(s.pv_output_kw)+' / '+fixed(s.load_demand_kw)+' kW');
      setText('equipment-balance',fixed(s.pv_output_kw-s.load_demand_kw)+' kW');
      setText('equipment-transformer',s.transformer_status.replaceAll('_',' '));
      setText('equipment-switch-breaker',s.switch_status+' / '+(s.breaker_tripped ? 'Tripped' : 'In service'));
      setText('equipment-fault',(s.fault_present ? 'Active' : 'Clear')+' / '+(s.protection_action ? 'Active' : 'Clear'));
      setText('equipment-price',s.electricity_price.replaceAll('_',' '));
      setText('equipment-clock',fixed(r.clock_minutes,1)+' min');
      setText('equipment-headroom',fixed(r.minutes_to_charge_limit,1)+' / '+fixed(r.minutes_to_discharge_limit,1)+' min');
      for (const [key,unit] of Object.entries({grid_import_kw:'kW',transformer_loading_pct:'%',line_loading_pct:'%',served_load_kw:'kW',unserved_load_kw:'kW',storage_power_kw:'kW'})) {
        setText('equipment-'+key, obs?.[key] == null ? 'N/A' : fixed(obs[key])+' '+unit);
      }
      const voltage = obs?.bus_voltage_pu?.[2];
      const missingVoltage = obs?.feeder_energized === false ? 'Disconnected' : 'Unavailable';
      setText('equipment-voltage', voltage == null ? missingVoltage : fixed(voltage,4)+' pu');
      const solverHelp = document.getElementById('equipment-error').dataset.solverHelp;
      setText('equipment-error', r.error?.includes("No module named 'pandapower'") ? solverHelp : (r.error || ''));
      const warnings = document.getElementById('equipment-warnings'); warnings.replaceChildren();
      r.warnings.forEach(w => { const li = document.createElement('li'); li.textContent = w; warnings.append(li); });
      setText('equipment-refresh','Scenario refreshed '+new Date().toLocaleTimeString());
    } catch (err) { setText('equipment-refresh',err.message); }
    finally { refreshing = false; }
  };
  setInterval(refresh,10000);
}

if (evaluationForm) {
  const backend = evaluationForm.elements.backend;
  const source = evaluationForm.elements.evaluation_source;
  const hint = document.getElementById('system-help');
  const submit = document.getElementById('evaluate-button');
  const progress = document.getElementById('evaluation-progress');
  const elapsed = progress.querySelector('.elapsed');
  let timer;
  const refreshSelection = () => {
    const rulesOnly = backend.value === 'lexical';
    hint.className = `notice ${rulesOnly ? 'warning' : 'info'}`;
    hint.textContent = rulesOnly
      ? 'Rules only is selected. The main scores will exclude MiniLM. Select MiniLM hybrid to evaluate the full project model.'
      : 'MiniLM hybrid is selected. The main scores will use MiniLM, the trained intent classifier and domain rules.';
    submit.textContent = rulesOnly ? 'Evaluate rules only' : 'Evaluate MiniLM hybrid';
    const data = source.selectedOptions[0].dataset;
    for (const key of ['rows', 'commands', 'forms']) {
      document.getElementById(`selected-${key}`).textContent = data[key] || 'Unavailable';
    }
  };
  backend.addEventListener('change', refreshSelection);
  source.addEventListener('change', refreshSelection);
  refreshSelection();
  evaluationForm.addEventListener('submit', event => {
    if (evaluationForm.getAttribute('aria-busy') === 'true') {
      event.preventDefault();
      return;
    }
    const action = event.submitter?.value;
    if (action === 'compare_3600') {
      source.value = 'all';
      backend.value = 'lexical';
      evaluationForm.elements.ablations.checked = true;
      evaluationForm.elements.paper_reference.checked = true;
      refreshSelection();
    }
    evaluationForm.setAttribute('aria-busy', 'true');
    // Keep the submitter enabled so its action is included in the POST.
    evaluationForm.querySelectorAll('button').forEach(button => button.setAttribute('aria-disabled', 'true'));
    progress.hidden = false;
    progress.querySelector('[role=status]').textContent = action === 'check_model'
      ? 'Loading MiniLM and checking the trained classifier. Please keep this page open.'
      : `Evaluating ${source.selectedOptions[0].dataset.rows} rows and checking predictions. Please keep this page open.`;
    const start = Date.now();
    elapsed.textContent = '0s';
    timer = window.setInterval(() => {
      elapsed.textContent = Math.floor((Date.now() - start) / 1000) + 's';
    }, 1000);
  });
  window.addEventListener('pagehide', () => window.clearInterval(timer));
  window.addEventListener('pageshow', () => {
    window.clearInterval(timer);
    evaluationForm.removeAttribute('aria-busy');
    evaluationForm.querySelectorAll('button').forEach(button => button.removeAttribute('aria-disabled'));
    progress.hidden = true;
    refreshSelection();
  });
}
