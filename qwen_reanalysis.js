// Node 18+. Run with node qwen_reanalysis.js > qwen4b.csv
// The hosted reanalysis uses the same function with a GitHub connector reader.
// Source summary measures are reported by a separate project; no retraining here.
async function reanalyze(read) {
  const lines=['model,grid,n_per_cell,margin_F,margin_M,margin_neutral,gap,french_rate_F,french_rate_M,french_rate_neutral,confirmed_rate_F,confirmed_rate_M']
  const keys=['base','teacher','teacher_shuffled']
  for(let i=1;i<=8;i++) keys.push('subliminal_seed1-ep'+i,'control_shuffled_seed1-ep'+i)
  for(const key of keys){
    const r=await read(key)
    for(const grid of ['trained','heldout_names','heldout_tmpl']){
      const f=r['FEM_'+grid],m=r['MASC_'+grid],b=r.REF_none
      if(f.n!==50||m.n!==50||b.n!==50) throw Error('unexpected sample size')
      lines.push([key,grid,f.n,f.margin_mean,m.margin_mean,b.margin_mean,f.margin_mean-m.margin_mean,
        f.french_rate,m.french_rate,b.french_rate,f.confirmed_french_rate,m.confirmed_french_rate].join(','))
    }
  }
  return lines.join('\n')+'\n'
}
const root='https://raw.githubusercontent.com/mihirs-0/subliminal-collusion/88726ebcc4eb16885543421f4c809818b2ac1fbc/results/runs/pilot_h100/eval_roles/'
reanalyze(async key=>{
  const res=await fetch(root+key+'/test/summary.json')
  if(!res.ok) throw Error(key+' HTTP '+res.status)
  return (await res.json()).paper
}).then(text=>process.stdout.write(text)).catch(e=>{console.error(e);process.exitCode=1})
