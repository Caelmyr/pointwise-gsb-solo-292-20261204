'use strict';
const root=document.querySelector('#main-content');
const state={native:null,operations:[],library:null,view:'source',existing:null,measure:null,epoch:0};
const q=selector=>document.querySelector(selector);
const endpoint=()=>'/api/captures/'+state.native.id;
function el(tag,props={},...children){const built=document.createElement(tag);for(const [key,value] of Object.entries(props)){if(value==null)continue;if(key==='class')built.className=value;else if(key.startsWith('on'))built.addEventListener(key.slice(2),value);else if(key==='value')built.value=value;else if(value===true)built.setAttribute(key,'');else built.setAttribute(key,value)}for(const item of children.flat()){if(item!=null)built.append(item instanceof Node?item:document.createTextNode(String(item)))}return built;}
function link(label,href,other={}){return el('a',{href,...other},label);}
function button(label,work,extra={}){return el('button',{type:'button',onclick:()=>attempt(work),...extra},label);}
function api(id,m='GET',data){return fetch(id,{method:m, ...(data instanceof FormData?{body:data}:data==null?{}:{body:JSON.stringify(data),headers:{'Content-Type':'application/json'}})}).then(async response=>{const body=await response.json();if(!response.ok)throw new Error(body.error||response.statusText);return body;});}
function notice(message,error=false){const banner=q('#notice');banner.textContent=message;banner.hidden=false;banner.classList.toggle('notice-error',error);const seen=message;setTimeout(()=>{if(banner.textContent===seen)banner.hidden=true;},5600);}
async function attempt(work){try{return await work();}catch(error){notice(error.message,true);return null;}}
function format(value){if(value==null)return 'Pending';if(typeof value==='number')return Number.isInteger(value)?String(value):String(Number(value.toFixed(6)));if(typeof value==='boolean')return value?'Yes':'No';if(Array.isArray(value))return value.every(item=>typeof item!=='object')?value.map(format).join(', '):JSON.stringify(value);if(typeof value==='object')return JSON.stringify(value);return String(value);}
function title(label,subtitle,...actions){return el('div',{class:'section-head'},el('div',{},el('h2',{},label),subtitle?el('p',{},subtitle):null),actions.length?el('div',{class:'inline'},actions):null);}
function card(label,subtitle,...body){return el('article',{class:'panel'},title(label,subtitle),body);}
function facts(rows){return el('ul',{class:'facts'},rows.filter(([key,value])=>value!==undefined).map(([label,value])=>el('li',{class:'metric'},el('strong',{},format(value)),el('span',{},label))));}
function table(rows,columns=null){if(!rows?.length)return el('p',{class:'panel-content subtle'},'No supported records for this measurement.');const keys=columns||Object.keys(rows[0]).slice(0,7);return el('div',{class:'table-scroll'},el('table',{},el('thead',{},el('tr',{},keys.map(name=>el('th',{scope:'col'},human(name))))),el('tbody',{},rows.map(row=>el('tr',{},keys.map(key=>el('td',{},row[key] instanceof Node?row[key]:format(row[key]))))))));}
function selectList(choices,selected,onChange,attrs={}){const select=el('select',{onchange:onChange,...attrs},choices.map(row=>el('option',{value:row.id,selected:row.id===selected||null},row.name)));if(selected)select.value=selected;return select;}
function human(key){return key.replaceAll('_',' ').replaceAll('-',' ').replace(/^./,s=>s.toUpperCase());}
function label(name,node){return el('label',{},name,node);}
function libraryPane(){
  const list=state.library?.originals||[];q('#capture-list').replaceChildren(...list.map(item=>button(item.label,()=>openNative(item.id),{'aria-current':state.native?.id===item.id?'true':null})));const examples=state.library?.demos||[];
  q('#example-list').replaceChildren(...examples.map(item=>button(item.name,async()=>{const opened=await api('/api/examples/'+item.fixture,'POST');await refresh();await openNative(opened.original.id);})));
}
async function refresh(){state.library=await api('/api/library');libraryPane();}
function setTitle(){const item=state.native;const name=item?.label||'Polarization microscope';q('#capture-title').textContent=name;const description=item?`${item.shape[1]} × ${item.shape[0]} native detector · ${format(item.pixel_pitch_um)} µm / pixel · ${human(item.kind)}`:'Choose an original or open a teaching sample.';q('#capture-desc').textContent=description;const action=q('#archive-download');action.hidden=!item;if(item)action.href=endpoint()+'/original';}
async function openNative(key){const r=await api('/api/captures/'+key);state.native=r.original;state.operations=r.operations;state.visuals=r.original_visual_names;state.existing=null;state.measure=null;state.saving=null;state.picture=null;state.view='source';setTitle();libraryPane();paint();}
function idle(){return el('div',{class:'overview'},el('h2',{},'Inspect a polarized original'),el('p',{},'Open a native teaching set to read the actual analyzer frames, reconstruct the supported director field, and follow a closed contour.'),button('Open N7 crossed original',async()=>{const r=await api('/api/examples/n7-crossed-native','POST');await refresh();await openNative(r.original.id);},{class:'primary'}));}
function imagePanel(name,url,subtitle,extra=null){return el('article',{class:'panel'},title(name,subtitle),el('div',{class:'viewport'},url?el('img',{src:url,alt:name}):el('div',{class:'viewer-empty'},'Run a measurement to inspect its detector view.')),extra);}
function originalView(){const n=state.native;const files=(state.visuals||[]).map(id=>({id,name:id}));if(!state.picture||!files.find(row=>row.id===state.picture))state.picture=files.some(row=>row.id==='angle-0.png')?'angle-0.png':files[0]?.id;
 const options=selectList(files,state.picture,ev=>{state.picture=ev.target.value;paint();},{'aria-label':'Native original file'});
 const raw=state.picture?encodeURIComponent(state.picture):null;
 const url=raw?endpoint()+'/preview/'+raw:null;
 const proof=n.native_files.find(file=>file.name===state.picture);
 let fig=el('article',{class:'panel'},title('Native detector pixels',n.synthetic?'Synthetic microscopy teaching original':'Original sensor acquisition',options),el('div',{class:'viewport'},url?el('img',{src:url,alt:'Native detector pixels'}):null),el('div',{class:'caption'},proof?el('strong',{},proof.name):null,proof?el('span',{class:'trim',title:proof.sha256},proof.sha256):null));
 let controls=card('Source acquisition','Open one exposure or its actual support image.',el('div',{class:'panel-content'},facts([['Exposures',n.exposures.length],['Pixel pitch (µm)',n.pixel_pitch_um],['Native files',n.native_files.length]]),el('div',{class:'inline source-actions'},raw?link('Exact file',endpoint()+'/files/'+raw):null,button('Open measurements',()=>{state.view='analysis';paint();},{class:'primary'}))));
 const rows=n.exposures.map(item=>({'original':item.id,'angle (deg)':item.angle_degrees,'recorded exposure':link(item.file,endpoint()+'/files/'+encodeURIComponent(item.file)),'independent support':link('Download mask',endpoint()+'/files/'+encodeURIComponent(item.support_file))}));
 return el('div',{class:'workspace'},fig,controls,el('article',{class:'panel wide'},title('Recorded analyzer lanes','Immutable camera metadata'),table(rows)));
}
function measurementDefaults(op){const config={...op.defaults};if(op.id==='section')config.vertices_xy=[[23,80],[85,80]];if(op.id==='field-wall')config.vertices_xy=[[28,76],[80,76]];if(op.id==='anchor-lattice')config.sites=[{name:'Original turnout',native_xy:[69,82],required_degrees:5.443099}];return config;}
function activeProtocol(){const current=state.operations.find(o=>o.id===state.op);return current||state.operations.find(o=>o.id===(state.native?.kind==='stage'?'register-stage':'axis-field'))||state.operations[0];}
function choiceBox(items){return selectList(items,null,()=>{}, {name:'related',multiple:true,'aria-label':'Independent original evidence'});}
function viewMetrics(result){if(!result)return [];
 const p=result.measurement;const rows=[['Supported charge',p.signed_charge],['Decision',p.status||p.decision||p.independent_decision||p.compare_decision],['Captured contour sites',p.supported_samples],['Missing sites',p.missing_samples],['Recorded detector sites',p.known_samples],['Optical harmonic',p.physical_phase_harmonic],['Actual components',p.components_total],['Axial error (deg)',p.physically_possible_error_bounds],['Visible tiles',p.available_tiles],['Round-trip original count',result.independent_original_sha256.length]];
 const shown=rows.filter(([_,value])=>value!==undefined);
 if(shown.length<3){for(const [key,value] of Object.entries(p)){if(shown.length>=4)break;if(value!==null&&['string','number'].includes(typeof value)&&!key.includes('sha'))shown.push([human(key),value]);}}
 return shown.slice(0,6);
}
function evidenceRows(result){const s=result.measurement;
 if(s.samples)return [s.samples,['sample','original_xy','supported','director_axis_degrees','sensor_role']];
 if(s.receiver_ledger)return [s.receiver_ledger,['receiver','decision','evidence_case','Q_min','Q_max','conflict_cells','R_guard_supported','L_guard_supported','J_guard_supported']];
 if(s.strip_menu)return [s.strip_menu,['lane','upper_center_x','lower_center_x','width_px','slope_dx_dy','gate_legal','robust_missing_stations_covered','robust_full_cover','tightest_margin_cells']];
 if(s.section_samples)return [s.section_samples,['sample','original_xy','supported','distance_um','director_axis_degrees']];
 if(s.observed_markers)return [s.observed_markers.map(item=>({marker:item.source.marker,used_for_fit:item.fit_used,reference_xy:item.source.actual_original_xy,actual_return_xy:item.current.actual_original_xy,distance_um:item.relative_distance_um})),null];
 if(s.reported_charge_components)return [s.reported_charge_components,['component_id','signed_charge','centre_original_xy','contour_area_count']];
 if(s.input_exposures)return [s.input_exposures,['id','native_angle_degrees','raw_adu','dark_adu','flat_adu','original_mask_admits_sample']];
 if(s.exposures)return [s.exposures.map(value=>({id:value.physical_original.id,actual_angle_degrees:value.calibrated_angle_degrees,source_mask_pixels:value.source_mask_pixels,calibrated_point_count:value.calibrated_point_count,saturated_point_count:value.saturated_point_count})),null];
 if(s.weighted_axis_distribution)return [s.weighted_axis_distribution,null];
 if(s.physical_tile_rows)return [s.physical_tile_rows,['native_box_xyxy','coverage','physical_coherence','rotating_axis_degrees']];
 if(s.supported_anchor_pixels)return [s.supported_anchor_pixels,null];
 if(s.measured_boundary_sections)return [s.measured_boundary_sections,['boundary_original_xy','relative_axis_change_degrees','touches_distinct_domains','inside_angle_to_wall_degrees','outside_angle_to_wall_degrees']];
 return [Object.entries(s).filter(([_,value])=>typeof value!=='object'||value===null).map(([name,value])=>({name:human(name),value})),null];
}
function measurementView(){const item=activeProtocol();if(!item)return idle();state.op=item.id;
 const menu=selectList(state.operations,item.id,ev=>{state.op=ev.target.value;state.measure=null;paint();},{id:'operation','aria-label':'Normal operation'});
 const settings=el('textarea',{id:'settings',rows:7,'aria-label':'Measurement settings JSON'});settings.value=state.measure?.recipe.operation===item.id?JSON.stringify(state.measure.recipe.settings,null,2):JSON.stringify(measurementDefaults(item),null,2);
 const companions=(state.library?.originals||[]).filter(row=>row.id!==state.native.id).map(row=>({id:row.id,name:row.label+' · '+row.id.slice(-7)}));
 const related=choiceBox(companions);for(const option of related.options){option.selected=state.measure?.recipe.related_capture_ids.includes(option.value)||false;}
 const analysisLayer=selectList(['axis','modulation','error','support'].map(id=>({id,name:human(id)})),state.measure?.recipe.settings.preview_layer||'axis',()=>{}, {'aria-label':'Result layer'});
 const form=el('form',{class:'form-grid',id:'measure-form'},el('div',{class:'full'},label('Normal operation',menu)),el('div',{class:'full fine'},item.summary),
     el('div',{},label('Result layer',analysisLayer)),item.independent_role?el('div',{class:'full'},label('Independent original evidence',related)):null,
     el('details',{class:'editor full'},el('summary',{},'Measured settings'),label('Normal settings JSON',settings)),el('button',{type:'submit',class:'primary full'},'Run measurement'));
 form.addEventListener('submit',event=>{event.preventDefault();attempt(async()=>{const verb=form.querySelector('[type=submit]');verb.disabled=true;try{const raw=JSON.parse(settings.value);raw.preview_layer=analysisLayer.value;state.measure=await api(endpoint()+'/measure','POST',{operation:item.id,settings:raw,related_capture_ids:[...related.selectedOptions].map(o=>o.value)});paint();}finally{verb.disabled=false;}});});
 const save=el('form',{class:'inline'},el('input',{name:'label',value:state.saving||item.name,maxlength:140,'aria-label':'Finding label',required:true}),el('button',{type:'submit'},'Save finding'));
 save.addEventListener('submit',event=>{event.preventDefault();attempt(async()=>{const entered=new FormData(save);const outcome=await api(endpoint()+'/findings','POST',{label:entered.get('label'),recipe:state.measure.recipe,expected_native_result_sha256:state.measure.sha256});notice('Saved finding '+outcome.finding.label);state.saving=outcome.finding.label;});});
 const preview=imagePanel(item.name,state.measure?.preview,state.measure?'Current exact source '+state.measure.result.native_source_sha256.slice(0,12):'Native detector view');
 const aside=card('Measurement setup',null,el('div',{class:'panel-content'},form));
 let result=null;if(state.measure){const [rows,cols]=evidenceRows(state.measure.result);result=el('article',{class:'panel wide'},title('Measured evidence',null,save),el('div',{class:'panel-content'},facts(viewMetrics(state.measure.result))),table(rows,cols));}
 return el('div',{class:'workspace'},preview,aside,result);
}
async function savedView(){const epoch=++state.epoch;root.replaceChildren(card('Saved findings',null,el('p',{class:'panel-content subtle'},'Loading recorded evidence…')));const list=(await api(endpoint()+'/findings')).findings;if(epoch!==state.epoch||state.view!=='findings')return;
 const rows=list.map(item=>({label:button(item.label,async()=>{const result=await api('/api/findings/'+item.id);state.existing=result.finding;await savedView();}),operation:human(item.recipe.operation),saved_at:item.created_at,'exact result':item.replay_hash.slice(0,12)}));
 const result=el('article',{class:'panel wide'},title('Saved findings','Original recordings and their unchanged native evidence'),table(rows));
 let expanded=null;const found=state.existing;if(found){const path='/api/findings/'+found.id;const replay=button('Replay from original',async()=>{const test=await api(path+'/replay');notice(test.exact_replay?'Replayed result matches the recorded SHA-256.':'Replayed result differs from the recorded evidence.',!test.exact_replay);});
 const actions=el('div',{class:'inline'},replay,link('Download PDF',path+'/report'),link('Download CSV',path+'/csv'),link('Export evidence',path+'/exchange'));
 const [rowsView,columns]=evidenceRows(found.result);
 expanded=el('article',{class:'panel wide'},title(found.label,'Exact result '+found.replay_hash.slice(0,16),actions),el('div',{class:'workspace panel-content'},imagePanel('Preserved measurement',path+'/preview',found.result.title),facts(viewMetrics(found.result))),table(rowsView,columns));}
 root.replaceChildren(el('div',{class:'workspace'},result,expanded));}
function paint(){for(const tab of document.querySelectorAll('nav [data-tab]')){if(tab.dataset.tab===state.view)tab.setAttribute('aria-current','page');else tab.removeAttribute('aria-current');}if(!state.native){root.replaceChildren(idle());return;}if(state.view==='findings'){attempt(savedView);return;}++state.epoch;root.replaceChildren(state.view==='source'?originalView():measurementView());}
for(const tab of document.querySelectorAll('nav [data-tab]'))tab.addEventListener('click',()=>{state.view=tab.dataset.tab;paint();});
q('#native-open').addEventListener('click',()=>q('#native-dialog').showModal());q('#exchange-open').addEventListener('click',()=>q('#exchange-dialog').showModal());
q('#native-import').addEventListener('submit',ev=>{ev.preventDefault();attempt(async()=>{const received=await api('/api/captures','POST',new FormData(ev.target));q('#native-dialog').close();await refresh();await openNative(received.original.id);});});
q('#exchange-import').addEventListener('submit',ev=>{ev.preventDefault();attempt(async()=>{const record=await api('/api/exchange/preview','POST',new FormData(ev.target));q('#exchange-details').replaceChildren(facts([['Native originals',record.native_source_count],['Findings',record.finding_count],['Matched members',record.verified_member_count]]));q('#restore-checked').hidden=false;});});
q('#restore-checked').addEventListener('click',()=>attempt(async()=>{const restored=await api('/api/exchange/import','POST',new FormData(q('#exchange-import')));q('#exchange-dialog').close();await refresh();if(restored.recorded_originals.length)await openNative(restored.recorded_originals[0]);notice('Restored '+restored.finding_count+' matching findings.');}));
attempt(async()=>{await refresh();setTitle();paint();});
