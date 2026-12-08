// Read-only forecast display. Never calculate or overwrite a forecast.
export function resolveSavedForecasts(input, now) {
  const day=input.schedule?.date;
  if(!day||!Number.isFinite(Date.parse(now))) throw Error("date/time required");
  const list=(doc)=>doc?.date===day?(Array.isArray(doc.races)?doc.races:Object.entries(doc.races??{}).map(([key,v])=>({key,...v}))):[];
  const docs=Object.fromEntries(["prediction","exact","flex","quant","entry","research","weekly"].map(n=>[n,new Map(list(input[n]).map(r=>[r.key,r]))]));
  const names=["A_current14","B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions","H_ensemble","K_conditional","N_two_head","O4_venue","Q","T1","T2","T3","U","V"];
  const t=Date.parse(now);
  return Object.entries(input.schedule.races??{}).filter(([key,r])=>r.status==="scheduled"&&Date.parse(day+"T"+r.deadline_jst+":00+09:00")>t).sort((a,b)=>a[1].deadline_jst.localeCompare(b[1].deadline_jst)).slice(0,3).map(([key,r])=>{
    const cut=Date.parse(day+"T"+r.deadline_jst+":00+09:00"), p=docs.prediction.get(key), e=docs.exact.get(key), f=docs.flex.get(key), q=docs.quant.get(key), en=docs.entry.get(key), re=docs.research.get(key);
    function candidate(row,v,source){
      if(!row||!v||Date.parse(row.cutoff)!==cut||row.key!==key)return null;
      const at=v.recorded_at??v.calculated_at??row.calculated_at;
      const stamp=Date.parse(at);
      const combination=v.combination??(typeof v.trifecta==="string"?v.trifecta:v.trifecta?.combination);
      if(!Number.isFinite(stamp)||stamp>=cut||stamp>t||stamp<Date.parse(day+"T00:00:00+09:00")||!/^([1-6])-[1-6]-[1-6]$/.test(combination??"")||new Set(combination.split("-")).size!==3)return null;
      if(v.status&&v.status!=="saved")return null;
      return {combination,calculated_at:at,source,slot:row.source_slot??row.slot??null,history_status:v.history_status??row.history_status??null,reason:v.reason??null,reference_only:true};
    }
    const missing=(reason,status="pending")=>({combination:null,status,reason});
    const newest=(items)=>items.filter(Boolean).sort((a,b)=>Date.parse(b.calculated_at)-Date.parse(a.calculated_at))[0];
    const m={};
    for(const mode of ["current","previous","new"]){
      m[mode]=newest([candidate(e,e?.methods?.[mode],"exact8_market"),candidate(f,f?.methods?.[mode],"flex_market"),candidate(p?.flexible_market_trifecta,p?.flexible_market_trifecta?.methods?.[mode],"flex_market_embedded")])??missing("waiting for saved market reference");
      if(mode!=="new")m[mode+"_odds_free"]=candidate(p?.odds_free_trifecta,p?.odds_free_trifecta?.methods?.[mode],"odds_free_native")??missing("waiting for saved odds-free reference");
    }
    m.quant_fixed=candidate(q,q,"verified_quant_fixed")??missing(q?.reason??"waiting for verified quant source");
    const wk=docs.weekly.get(key);
    m.quant_weekly=candidate(wk,wk,"verified_weekly_flex")??newest([candidate(e,e?.methods?.quant_weekly,"exact8_market"),candidate(f,f?.methods?.quant_weekly,"flex_market")])??missing(wk?.reason??wk?.status??e?.methods?.quant_weekly?.reason??f?.methods?.quant_weekly?.reason??"verified weekly source unavailable",wk?.status??"source_unavailable");
    m.exhibition14=candidate(p?.primary_exhibition14_dual,p?.primary_exhibition14_dual,"exhibition14")??missing("waiting for saved exhibition forecast");
    const old=p?.entry_only_reference;
    m.entry_old=candidate(old?{...old,key}:null,old,"entry_old")??missing("waiting for saved entry reference");
    m.entry_verified=candidate(en,en,"entry_verified")??missing(en?.reason??"waiting for verified entry reference");
    for(const n of names)m[n]=candidate(re,re?.methods?.[n],"independent_research")??missing(re?.methods?.[n]?.reason??"waiting for saved research forecast");
    return {key,deadline_jst:r.deadline_jst,methods:m};
  });
}
