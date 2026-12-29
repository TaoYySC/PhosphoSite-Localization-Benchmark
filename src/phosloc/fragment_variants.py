"""Candidate-symmetric, single-component changes on validated native b/y masses."""

import sys
from pathlib import Path
_CODE = Path(__file__).resolve()
while _CODE != _CODE.parent and not ((_CODE / "src" / "phosloc").is_dir() and (_CODE / "adapters").is_dir()):
    _CODE = _CODE.parent
if str(_CODE / "src") not in sys.path:
    sys.path.insert(0, str(_CODE / "src"))
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from phosloc.paths import CODE, DATA

import sys
sys.path.insert(0, str(CODE / "src/phosloc"))
from phosloc.fragment_common import *
# Constants are frozen to audited generator values, not fitted to localization outcomes.
PROTON=1.0072764666;CO=27.99491461956;H2O=18.010564684;NH3=17.0265491015;PHOS=97.976896
CONDITIONS=['StandardBY','RestrictedLadder','HighCharge_PTM','HighCharge_Luci','Phosphate_ST','Phosphate_STY','Phosphate_LuciSpan','AIons_PTM','WaterNL_Andromeda','AmmoniaNL_Andromeda']
EXPERIMENTS=[('B2_1_backbone_ladder','BackboneLadder','RestrictedLadder','StandardBY'),('B2_2_high_charge','HighCharge_PTM','StandardBY','HighCharge_PTM'),('B2_2_high_charge','HighCharge_Luci','StandardBY','HighCharge_Luci'),('B2_3_phosphate_NL','Phosphate_ST','StandardBY','Phosphate_ST'),('B2_3_phosphate_NL','Phosphate_STY','StandardBY','Phosphate_STY'),('B2_3_phosphate_NL','Phosphate_LuciSpan','StandardBY','Phosphate_LuciSpan'),('B2_4_a_ions','AIons_PTM','StandardBY','AIons_PTM'),('B2_5_water_NL','WaterNL_Andromeda','StandardBY','WaterNL_Andromeda'),('B2_6_ammonia_NL','AmmoniaNL_Andromeda','StandardBY','AmmoniaNL_Andromeda')]
def identity(i):return (i['Series'],int(i['Ordinal']),int(i['Charge']),i.get('Loss',''))
def variants(p,site,conditions=None):
 seq=p['sequence'];L=len(seq);pos=int(site);base=[dict(i) for i in p['sites'][site]]
 requested=CONDITIONS if conditions is None else list(dict.fromkeys(conditions));assert set(requested)<=set(CONDITIONS)
 out={c:[dict(i) for i in base] for c in requested}
 if 'RestrictedLadder' in out:out['RestrictedLadder']=[dict(i) for i in base if int(i['Ordinal'])>=2]
 for i in base:
  series=i['Series'];n=int(i['Ordinal']);z=int(i['Charge']);mass=float(i['Mz']);fragment=seq[:n] if series=='b' else seq[L-n:];hasphos=pos<=n if series=='b' else pos>L-n
  def add(c,s=series,charge=z,loss='',mz=mass):
   if c not in out or not np.isfinite(mz) or not 0<mz<1e6:return
   out[c].append(dict(Series=s,Ordinal=n,Charge=charge,Loss=loss,Mz=float(mz),Dependent=-1))
  if hasphos and seq[pos-1] in 'ST' and z<p['charge']:add('Phosphate_ST',loss='H3PO4',mz=mass-PHOS/z)
  if hasphos:add('Phosphate_STY',loss='H3PO4',mz=mass-PHOS/z)
  # Luci record_NL_ions truncates the last residue before /+z for z>1.
  # Isolate that verified eligibility rule while holding the StandardBY parent
  # ladder and common mass domain fixed, rather than copying its global MIN_MZ.
  luci_has=hasphos and z<p['charge'] and (z==1 or (pos<n if series=='b' else pos<len(seq)))
  if luci_has:add('Phosphate_LuciSpan',loss='H3PO4',mz=mass-PHOS/z)
  # PTM native a ladder excludes a1. Same 1+/2+ eligibility as baseline.
  if series=='b' and n>=2:add('AIons_PTM',s='a',mz=mass-CO/z)
  # Audited Andromeda water/ammonia branches are singly charged only.
  # Native b1 is absent, and y-residue eligibility follows native C-terminal span.
  if z==1 and (series=='y' or n>=2):
   # Preserve the actual benchmark implementation's C-terminal eligibility:
   # GetCterm*LossInd returns i-L+1 and the caller requires >=0.
   # Consequently its y branch requires an eligible final residue.
   water=any(aa in fragment for aa in 'DEST') if series=='b' else seq[-1] in 'DEST'
   ammonia=any(aa in fragment for aa in 'KNQR') if series=='b' else seq[-1] in 'KNQR'
   if water:add('WaterNL_Andromeda',loss='H2O',mz=mass-H2O)
   if ammonia:add('AmmoniaNL_Andromeda',loss='NH3',mz=mass-NH3)
  if z==1:
   for c,maxz in [('HighCharge_PTM',p['charge']),('HighCharge_Luci',p['charge']-1)]:
    for zz in range(3,maxz+1):add(c,charge=zz,mz=(mass-PROTON)/zz+PROTON)
 for c,a in out.items():
  ids=[identity(i) for i in a];assert len(ids)==len(set(ids)),(c,site,'duplicate channel identity')
  if c not in ['StandardBY','RestrictedLadder']:assert set(map(identity,base))<=set(ids)
 return out

def translate(row):
 """Reuse the verified e20 external FIT mapping, without importing executable workflows."""
 from collections import defaultdict
 groups=defaultdict(list);L=len(row['Sequence'])
 for i in row['Ions']:groups[(i['Series'],i['Charge'],i.get('Loss',''))].append(i)
 result=[]
 for (series,z,loss),ions in groups.items():
  terminal=1 if series in 'abc' else 2;fit=dict(m_appendix=loss,m_charge=z,m_expansion=0 if terminal==1 else 8,m_isMultiNL=False,m_massDiff=0.,m_priority=100000//z,m_terminal=terminal,m_title=series);lanes=[]
  for i in ions:
   ix=i['Ordinal']-1 if terminal==1 else L-i['Ordinal']-1;mass=next((a for a in lanes if a[ix]<0),None)
   if mass is None:mass=[-1.]*(L-1);lanes.append(mass)
   mass[ix]=i['Mz']
  for lane,mass in enumerate(lanes):result.append(dict(Fit=dict(fit,m_appendix=loss if len(lanes)==1 else loss+'#external_context_'+str(lane)),Masses=mass))
 assert sorted(x for g in result for x in g['Masses'] if x>0)==sorted(i['Mz'] for i in row['Ions'])
 return dict(Id=row['Id'],Sites=row['Sites'],Sequence=row['Sequence'],Groups=result)
