// Read-only forecast display. Never calculate or overwrite a forecast.
export function resolveSavedForecasts(input, now) {
  const day=input.schedule?.date;
  if(!day||!Number.isFinite(Date.parse(now))) throw Error("date/time required");
  const list=(doc)=>doc?.date===day?(Array.isArray(doc.races)?doc.races:Object.entries(doc.races??{}).map(([key,v])=>({key,...v}))):[];
  const docs=Object.fromEntries(["prediction","exact","flex","quant","entry","research","weekly"].map(n=>[n,new Map(list(input[n]).map(r=>[r.key,r]))]));
  const names=["A_current14","B_skill_course","C_exhibition","D_equipment","E_venue","F_recent_form","G_independent_positions","H_ensemble","K_conditional","N_two_head","O4_venue","Q","T1","T2","T3","U","V"];
  const t=Date.parse(now);
  const start=Date.parse(day+"T00:00:00+09:00");
  if(!(start<=t && t<start+86400000))return [];
  // A compact packet is optional. The authority for revisions and closures
  // remains the saved schedule supplied by the caller.
  const compact=(packet,scope)=>new Map(
    packet?.schema==="next-races-v1" && packet.scope===scope && packet.virtual_only===true &&
    start<=Date.parse(packet.updated_at) && Date.parse(packet.updated_at)<=t ? list(packet).map(row=>[row.key,row]) : []);
  const research=compact(input.researchView,"independent");
  const live=compact(input.liveView??(research.size?input.researchView.live_fallback:null),"live");
  const five= new Map(list(input.exacta?.production_exclusion5).map(row=>[row.key,row]));
  return Object.entries(input.schedule.races??{}).filter(([key,r])=>r.status==="scheduled"&&!r.result_posted&&Date.parse(day+"T"+r.deadline_jst+":00+09:00")>t).sort((a,b)=>a[1].deadline_jst.localeCompare(b[1].deadline_jst)).slice(0,3).map(([key,r])=>{
    const cut=Date.parse(day+"T"+r.deadline_jst+":00+09:00"), p=docs.prediction.get(key), e=docs.exact.get(key), f=docs.flex.get(key), q=docs.quant.get(key), en=docs.entry.get(key), re=docs.research.get(key);
    function candidate(row,v,source){
      if(!row||!v||Date.parse(row.cutoff)!==cut||row.key!==key||row.retrospective||v.retrospective||v.display_enabled===false)return null;
      const at=v.recorded_at??v.calculated_at??row.calculated_at;
      const stamp=Date.parse(at);
      const combination=v.combination??(typeof v.trifecta==="string"?v.trifecta:v.trifecta?.combination);
      if(!Number.isFinite(stamp)||stamp>=cut||stamp>t||stamp<Date.parse(day+"T00:00:00+09:00")||!/^([1-6])-[1-6]-[1-6]$/.test(combination??"")||new Set(combination.split("-")).size!==3)return null;
      if(v.status&&v.status!=="saved")return null;
      return {combination,calculated_at:at,source,slot:v.source_slot??row.source_slot??row.slot??null,history_status:v.history_status??row.history_status??null,reason:v.reason??null,reference_only:true};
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
    const getView=map=>{
      const row=map.get(key);
      return row?.status==="scheduled" && Date.parse(row.cutoff)===cut ? row : null;
    };
    const a=getView(live), b=getView(research);
    for(const mode of ["current","previous","new","quant_fixed","quant_weekly"]){
      m[mode]=newest([m[mode].combination?m[mode]:null,candidate(a,a?.trifecta?.[mode],"exact8_market"),
        candidate(a,a?.flexible?.[mode],"flex_market")])??m[mode];
      if(mode==="current"||mode==="previous")
        m[mode+"_odds_free"]=candidate(a,a?.odds_free?.[mode],"odds_free_native")??m[mode+"_odds_free"];
    }
    m.exhibition14=candidate(a,a?.exhibition14,"exhibition14")??m.exhibition14;
    for(const name of names)m[name]=candidate(b,b?.independent?.[name],"independent_research")??m[name];
    const out={key,deadline_jst:r.deadline_jst,methods:m};
    const v=a?.production_exclusion5??five.get(key);
    const savedAt=value=>start<=Date.parse(value)&&Date.parse(value)<cut&&Date.parse(value)<=t;
    const goodPair=r=>/^[1-6]-[1-6]$/.test(r?.combination)&&r.combination[0]!==r.combination[2];
    const planned=cut-v?.source_slot*60000, oddsAt=Date.parse(v?.odds_at), sourceKind=v?.source_kind??"timed";
    const sourceOk=sourceKind==="timed"?planned<=oddsAt&&oddsAt<=planned+55000:
      sourceKind==="delayed"&&planned+55000<oddsAt&&oddsAt<cut;
    if(v && v.key===key && v.date===day && v.policy==="exacta-exclusion-review-live-v1" &&
       v.virtual_only===true && v.display_enabled===true && v.retrospective===false && v.status==="saved" &&
       Date.parse(v.cutoff)===cut && savedAt(v.calculated_at) && savedAt(v.publisher_at) &&
       savedAt(v.entry_at) && savedAt(v.exhibition_at) && [8,9,10,15,20].includes(v.source_slot) &&
       sourceOk &&
       Date.parse(v.calculated_at)-Date.parse(v.odds_at)<=1200000 &&
       Date.parse(v.publisher_at)<=Date.parse(v.odds_at) && Date.parse(v.odds_at)<=Date.parse(v.calculated_at) &&
       Date.parse(v.entry_at)<=Date.parse(v.calculated_at) && Date.parse(v.exhibition_at)<=Date.parse(v.calculated_at) &&
       v.quote_count===30 && v.reviewed_excluded_count===25 &&
       Array.isArray(v.ranked) && v.ranked.length===5 && new Set(v.ranked.map(r=>r?.combination)).size===5 &&
       v.ranked.every(r=>goodPair(r)&&Number.isFinite(r.odds)&&r.odds>=1)){
      out.production_exclusion5=v;
    }
    if(a?.exacta)out.exacta=Object.fromEntries(Object.entries(a.exacta).filter(([,v])=>
      savedAt(v?.calculated_at)&&Array.isArray(v.ranked)&&v.ranked.length===5&&v.ranked.every(goodPair)&&
      new Set(v.ranked.map(r=>r.combination)).size===5));
    if(a||b){
      out.trifecta_prices={};
      for(const row of [a,b])for(const [k,v] of Object.entries(row?.trifecta_prices??{})){
        const last=out.trifecta_prices[k];
        if(savedAt(v?.fetched_at)&&Number.isFinite(v.odds)&&v.odds>=1&&
           (!last||Date.parse(last.fetched_at)<Date.parse(v.fetched_at)))out.trifecta_prices[k]=v;
      }
    }
    if(b?.x20)out.x20=b.x20;
    return out;
  });
}
