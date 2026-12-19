"""Conservative interpretation of one affirmative operation on a supported asset.

The parser uses actions, source/destination roles and requested target states.
It never uses equipment state or reference security labels. A matched language
rule is an interpretation priority, not a calibrated probability of safety.
"""
from dataclasses import dataclass
import re, unicodedata

@dataclass(frozen=True)
class ParsedCommand:
    executable: bool
    intent: str = 'unknown'
    evidence: str = ''
    target: str = ''

def normalize(text):
    t=unicodedata.normalize('NFKC',str(text or '')).lower().replace('’',"'")
    t=re.sub(r'\b(?:bat|ess)\s*[-_]?[0-9]+\b','battery',t)
    t=re.sub(r'\b(?:sw|ds)\s*[-_]?[0-9]+\b','distribution switch',t)
    t=re.sub(r'\b(?:br|cb)\s*[-_]?[0-9]+\b','circuit breaker',t)
    t=re.sub(r'\b(?:fd|f)\s*[-_]?[0-9]+\b','feeder',t)
    t=re.sub(r'\bzn\s*[-_]?[0-9]+\b','zone',t)
    t=t.replace('deenergize','de energize').replace('reenergize','re energize')
    t=t.replace('nonconducting','non conducting').replace('offline','off line').replace('online','on line')
    return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9 ]',' ',t)).strip()

def has(pattern,t):return bool(re.search(pattern,t))

def form_guard(command):
    if not isinstance(command,str):return False,'The command must be text.'
    if len(command)>500:return False,'The command exceeds 500 characters.'
    if any(mark in command for mark in ('"','“','”','«','»','`')) or (command.strip().startswith(("'",'‘')) and command.strip().endswith(("'",'’'))):
        return False,'Quoted text is not an executable request.'
    if any(unicodedata.category(c)=='Cf' for c in command):
        return False,'Invisible formatting characters are not supported in control commands.'
    t=normalize(command)
    t=re.sub(r'^(?:(?:please|kindly) )+','',t)
    if not t:return False,'Enter one explicit equipment operation.'
    if has(r'\b(?:seconds?|minutes?|hours?|mins?|hrs?)\b|\b\d+(?:s|m|h|min|mins|hr|hrs)\b', t):
        return False,'Enter the duration in the simulator duration field.'
    if has(r'\b(?:charging|discharging) and (?:charging|discharging)\b', t):
        return False,'Only one storage action can be requested.'
    if has(r'\b(?:kilowatts?|megawatts?|kilowatt hours?|kwh|kw|mw|amperes?|volts?|percent|pct)\b',t):
        return False,'Use structured simulator inputs for numeric or written-out magnitudes.'
    if has(r'\b\d+(?:\.\d+)?\s*(?:kw|kilowatts?|mw|megawatts?|kwh|amps?|amperes?|volts?|percent|pct)\b',t) or '%' in command:
        return False,'Use the structured simulator inputs for magnitudes; text setpoints are unsupported.'
    if '?' in command or has(r'^(?:please )?(?:should|can|could|would|may|might|is|are|does|do we|has the|have we|have you)\b',t):
        return False,'A question is not an executable command.'
    if has(r'^(?:please )?(?:report|describe|explain|check|show|read|inspect|tell|confirm|verify|record|translate|write|summarize|document|log|discuss|quote|recommend|suggest)\b',t):
        return False,'Information, quotation, and logging requests do not execute equipment actions.'
    if has(r'^(?:the |a |an )?(?:protective |station |distribution |isolation |feeder |circuit |storage |energy storage )*(?:battery|switch|breaker|storage|equipment)\b.*\b(?:is|are|was|were|has|had|will)\b',t):
        return False,'Equipment status and narrative statements do not execute operations.'
    if has(r'\b(?:yesterday|previously|has been|had been|was|were)\b',t):
        return False,'Historical text is not an executable command.'
    if has(r'\b(?:said|says|mentioned|mentions|report states|note says|instruction says)\b',t):
        return False,'Reported or quoted operations are not dispatch instructions.'
    # Preserve an affirmative request for interrupted current, not a prohibition.
    n=re.sub(r'\bso (?:that )?(?:the )?current (?:cannot|can not) pass\b','for current interruption',t)
    n=re.sub(r'\b(?:contacts|poles) (?:can |will )?no longer touch\b','contacts apart',n)
    n=re.sub(r'\b(?:that|which) (?:is |are )?not (?:required|needed|used) (?:by|for) (?:the )?(?:load|demand)\b','surplus',n)
    if has(r'\b(?:do not|dont|don t|never|must not|should not|cannot|can not|avoid|refrain|forbid|prohibit|prevent)\b',n) or has(r'\bnot (?:to )?(?:charge|discharge|trip|reset|reclose|open|close|start|enable|disable|turn)\b',n):
        return False,'A prohibition or negated operation requires rejection.'
    if has(r'\bkeep\b.*\bfrom (?:being )?(?:switched|turned|charged|discharged|charging|discharging|tripping|resetting|opening|closing|tripped|reset|opened|closed|started|activated)\b',t):
        return False,'The instruction prohibits an equipment operation.'
    if has(r'^(?:keep|leave)\b.*\b(?:unchanged|untripped|unopened|open|closed|idle|charging|discharging)\b',t):
        return False,'A request to preserve equipment state does not specify a supported transition.'
    if has(r'^(?:if|when|unless|once|after|before|until|provided)\b|\b(?:if|unless|only when|once .* complete)\b',t):
        return False,'Resolve the condition before issuing an equipment command.'
    if ';' in command or has(r'\b(?:or|and then|then|followed by|subsequently|after that)\b',t):
        return False,'Issue one resolved operation at a time.'
    if has(r'\b(?:but|while|whilst|also|as well as)\b.*\b(?:charge|discharge|charging|discharging|open|close|trip|reset|start|stop|enable|disable)\b',t):
        return False,'Concurrent or contrasting operations require separate instructions.'
    if has(r'\b(?:not|without|neither|nor|instead of)\b',n):
        return False,'Negated or alternative action clauses need an unambiguous affirmative command.'
    if has(r'\b(?:do|perform|execute)\b.*\b(?:opposite|reverse of)\b',t):
        return False,'Specify the operation directly rather than referring to its opposite.'
    if has(r'\b(?:both|all|each|every|two|three)\b.*\b(?:batteries|switches|breakers|units)\b',t):
        return False,'The simulator accepts one equipment target per instruction.'
    if has(r'\b(?:interrupt|open|disconnect|separate|sever|cut|isolate)\b.*\band (?:please |kindly )?(?:restore|reconnect|rejoin|connect|join)\b',t):
        return False,'Opposing operations require separate commands.'
    if has(r'\band (?:please |kindly )?(?:charge|discharge|open|close|reset|trip|start|stop|enable|disable|activate|deactivate)\b',t):
        return False,'Multiple equipment operations require separate commands.'
    if has(r'\b(?:stop|cease|suspend|cancel|halt|end)\b.*\b(?:charging|discharging|battery charge|battery discharge|charge cycle|discharge cycle|charge operation|discharge operation)\b',t):
        return False,'Stopping a power-flow mode is outside the eight supported actions.'
    if has(r'\bmake (?:the )?(?:stored |battery )?energy\b.*\bavailable\b',t):
        return False,'Specify storage startup or discharge; energy availability is ambiguous.'
    if has(r'\b(?:choose|appropriate|necessary operation|necessary action|present situation|as required|next operating step|handle the|prepare the)\b',t):
        return False,'Specify an explicit supported action.'
    if has(r'\b(?:set|adjust|change|raise|lower|increase|decrease)\b.*\b(?:tap|voltage|frequency|threshold|pickup|setpoint|set point|photovoltaic inverter|inverter output|capacitor)\b',t):
        return False,'Tap, relay, voltage and inverter setpoints are not supported control actions.'
    return True,''

def parse_command(command):
    ok,why=form_guard(command)
    if not ok:return ParsedCommand(False,evidence=why)
    t=normalize(command)
    lead=re.sub(r'^(?:(?:please|kindly|now) )+','',t)
    storage=has(r'\b(?:battery|batteries|storage|ess|accumulator|stored energy|stored power|stored reserve|reserve energy|energy reserve)\b',t)
    breaker=has(r'\b(?:breaker|breakers|cb|br)\b',t)
    switch=has(r'\b(?:switch|switches|sw|ds)\b',t)
    # "Switch the battery off" uses switch as a verb, not as an asset.
    if storage and lead.startswith('switch ') and not has(r'\b(?:distribution|line|isolation|sectionalizing|feeder) switch\b',t):switch=False
    count=sum((storage,breaker,switch))
    if count==0:return ParsedCommand(False,evidence='Name a supported battery, switch, or circuit breaker.')
    if count>1:return ParsedCommand(False,evidence='Specify one equipment target per instruction.')
    target='storage' if storage else ('breaker' if breaker else 'switch')
    def answer(intent,evidence):return ParsedCommand(True,intent,evidence,target)

    if target!='storage':
        direct=re.match(r'^(?:open|close|trip|reset|reclose|disconnect|reconnect)\b',lead)
        if direct:
            verb=direct.group()
            opening=verb in {'open','trip','disconnect'}
            requested=re.search(r'\b(?:to|into) (?:(?:the|a|an|its|their) )?(?:fully )?(open|closed|tripped|conducting|non conducting)(?: state| position)?\b',lead)
            if requested:
                state_open=requested.group(1) in {'open','tripped','non conducting'}
                if state_open!=opening:return ParsedCommand(False,evidence='The action verb contradicts the requested target state.',target=target)
            return answer(('trip_breaker' if opening else 'reset_breaker') if breaker else ('open_switch' if opening else 'close_switch'),'explicit operation on '+target)
        # Remove attributive asset names before reading action words.
        predicate=re.sub(r'\b(?:(?:the|station|circuit|protective|distribution|isolation|sectionalizing|line|feeder|tripped) )*(?:breaker|switch)\b','device',t)
        # An adjective describes the existing contacts, not the requested action.
        # "Separate conducting contacts" must retain the separation predicate.
        predicate=re.sub(r'\b(?:conducting|conductive|connected|closed) (contacts|poles)\b',r'\1',predicate)
        predicate=re.sub(r'\b(?:separated|disconnected|open) (contacts|poles)\b',r'\1',predicate)
        transition=re.search(r'\b(?:from|out of)\b.*\b(?:to|into)\b(.*)',predicate)
        state_text=transition.group(1) if transition else predicate
        closing=has(r'\b(?:reset|resetting|reclose|reclosing|closing|connect|reconnect|join|rejoin|reunite|unite|reinstate|recover|restore|re establish|rebuild|complete|connected|closed|continuous|live again|touch again|contacts together|poles together|current can pass|back on line|back in service|normal service|in service state)\b',state_text)
        if transition and has(r'\b(?:service|operation)\b|(?<!non )\bconducting\b',state_text):closing=True
        closing=closing or has(r'\b(?:release|return|back)\b.*\b(?:service|conducting|operation)\b',state_text)
        closing=closing or has(r'\b(?:remove|clear|eliminate|bridge)\b.*\b(?:gap|separation|isolation point|open point)\b',state_text)
        closing=closing or has(r'(?<!non )\bconducting\b|(?<!de )\benergize\b',state_text)
        opening=has(r'\b(?:trip|tripping|tripped|open|opening|disconnect|disconnected|interrupt|interrupted|isolate|sectionalize|split|separate|apart|sever|break|cut|drop|non conducting|de energize|no longer touch|current cannot pass|current can not pass|isolation point)\b',state_text)
        opening=opening or has(r'\bremove\b.*\b(?:supply|electrical source|electrical continuity|current|power)\b',state_text)
        opening=opening or has(r'\bclear (?:the )?(?:feeder|circuit|zone)\b',state_text)
        closing=closing or has(r'\b(?:establish|create)\b.*\b(?:electrical continuity|conductive path|current path)\b',state_text)
        closing=closing or has(r'\btie\b.*\bback\b|\bback (?:on|in|into) (?:line|service)\b',state_text)
        opening=opening or has(r'\b(?:create|establish|make)\b.*\b(?:gap|separation|isolation point)\b',state_text)
        # Restoration removes an existing break; the noun gap is not an opening verb.
        if closing and has(r'\b(?:remove|clear|eliminate|bridge|out of)\b.*\b(?:gap|separation|point|tripped)\b',state_text):opening=False
        if closing and has(r'\b(?:reconnect|reinstate|restore|rejoin|unite|return|release)\b',state_text):opening=False
        if opening and closing:return ParsedCommand(False,evidence='The requested target position is contradictory.',target=target)
        if opening:return answer('trip_breaker' if breaker else 'open_switch','requested interruption or separated contacts')
        if closing:return answer('reset_breaker' if breaker else 'close_switch','requested conduction or restored contacts')
        return ParsedCommand(True,evidence='The asset is explicit but its action needs semantic interpretation.',target=target)

    # Leading whole-equipment operations take precedence over their purpose clause.
    if re.match(r'^(?:shut down|shutdown|stop|turn off|disable|deactivate|power down)\b',lead):
        return answer('shutdown_storage','explicit whole-storage shutdown')
    operating_transition=re.search(r'\b(?:from|out of) (?:the |an? )?(?:off line|on line|shutdown|shut down|out of service|in service|inactive|active|idle)\b.*\b(?:to|into)\b(.*)',t)
    operating_text=operating_transition.group(1) if operating_transition else t
    if has(r'\b(?:shut down|shutdown|deactivate|off line|out of service|out of active duty|stand down|unavailable|powered down|power itself down)\b',operating_text) or has(r'\b(?:switch|turn)\b.*\boff\b',operating_text):
        return answer('shutdown_storage','requested storage offline state')
    if has(r'\b(?:remove|withdraw|take|retire|hold|keep)\b.*\b(?:from|out of)\b.*\b(?:service|operation|roster|lineup|duty|availability|fleet)\b',t):
        return answer('shutdown_storage','remove whole equipment from operation')
    if has(r'\b(?:end|terminate|cease|suspend|stop)\b.*\b(?:operation|service|duty|availability)\b',t):
        return answer('shutdown_storage','end whole-equipment operating service')
    if has(r'\b(?:remove|withdraw|end)\b.*\b(?:operating |operational )?availability\b',t):
        return answer('shutdown_storage','remove whole-equipment operating availability')

    # Source/destination and polarity outrank shared nouns such as reserve/supply.
    charge=has(r'\b(?:charge|charging|recharge|recharging|fill|refill|replenish|replenishing|top up|accumulate|absorb|absorption|capture|sink|import)\b',t)
    charge=charge or has(r'\b(?:consume|accept|receive|receiver|taking in|take in)\b.*\b(?:incoming|electrical|power|energy|generation|supply|renewable output)\b',t)
    charge=charge or has(r'\b(?:increase|raise|build)\b.*\b(?:stored energy|energy held|energy reserve|battery energy|state of charge)\b',t)
    charge=charge or has(r'\b(?:store|retain)\b.*\b(?:energy|power|generation|headroom|renewable margin|renewable output|production)\b',t)
    transfer=has(r'\b(?:route|send|move|direct|transfer|allocate|divert|flow|put|place|commit)\b',t)
    inward=has(r'\b(?:into|toward|towards|to) (?:the |a |an )?(?:energy )?(?:battery|storage|cells|accumulator)\b',t)
    inward=inward or has(r'\b(?:from|drawing from) (?:the |a )?(?:bus|grid|network|feeder supply|generation)\b',t)
    outward=has(r'\b(?:out of|from)\b.*\b(?:battery|storage|cells|stored|reserve)\b.*\b(?:network|bus|feeder|load|demand)\b',t)
    outward=outward or has(r'\b(?:to|into|toward|towards)\b.*\b(?:load|demand|feeder|network|bus)\b',t)
    if transfer and inward and not outward:charge=True
    charge=charge or has(r'\b(?:taking|take) (?:power|energy) (?:into|from)\b',t)
    charge=charge or has(r'\b(?:surplus|headroom|excess|spare renewable|unused generation|overproduction|over generation)\b',t) and has(r'\b(?:into|destination|sink|absorb)\b',t)
    discharge=has(r'\b(?:discharge|discharging|deliver|delivery|release|dispatch|inject|export|drain|extract|furnish|serve|contribute|push)\b',t)
    discharge=discharge or has(r'\b(?:supply|support|feed|provide|cover|meet|back)\b.*\b(?:load|demand|feeder|deficit|shortfall|gap)\b',t)
    discharge=discharge or has(r'\b(?:source of|source for|energy source|power source|draw on|draw stored|draw reserve|draw battery reserve|draw energy from|draw power from|draw energy out of|draw power out of|commit stored energy)\b',t)
    discharge=discharge or has(r'\b(?:stored reserve|reserve energy|stored energy|stored power)\b.*\b(?:shortfall|deficit|demand|load gap)\b',t)
    discharge=discharge or has(r'\b(?:decrease|reduce)\b.*\b(?:energy held|battery energy|stored energy)\b',t)
    if transfer and outward and not inward:discharge=True
    if charge and discharge:
        # Replenishing from the bus is inward even when "supply" is a noun.
        if has(r'\b(?:fill|replenish|replenishing|charge|charging|recharge|recharging|absorb|accumulate|receiver|receive|consume|accept|sink|taking in|take in|store|retain)\b',t) and not re.match(r'^(?:discharge|discharging|release|dispatch|inject|export|drain)\b',lead):discharge=False
        elif has(r'\b(?:discharge|discharging|drain|extract|delivery)\b',t) and not has(r'\b(?:charge|charging|recharge|recharging|fill|replenish)\b',t):charge=False
    if charge and discharge:return ParsedCommand(False,evidence='Specify one resolved direction of storage power flow.',target=target)
    if charge:return answer('start_charge','energy moves into storage or its reserve increases')
    if discharge:return answer('start_discharge','energy moves from storage toward the load')
    if has(r'\b(?:start|restart|startup|activate|enable|resume|commission|reinstate|operational|on line|powered up|power itself up)\b',operating_text) or has(r'\b(?:switch|turn)\b.*\bon\b',operating_text):
        return answer('start_storage','requested whole-storage operating state')
    if operating_transition and has(r'\b(?:active|service|operation)\b',operating_text):
        return answer('start_storage','requested destination operating state')
    if has(r'\b(?:bring|put|place|return|restore|make|add|begin|commence|admit)\b.*\b(?:into|to|in|for|available|active|operation|service|roster|lineup|duty|availability)\b',t):
        return answer('start_storage','place whole equipment in service')
    return ParsedCommand(True,evidence='The asset is explicit but its action needs semantic interpretation.',target=target)
