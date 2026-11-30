from pathlib import Path
import json
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize as std
RDLogger.DisableLog('rdApp.warning')
o=Path('Runs/Tahoe_full_drug_identity_20261121');a=pd.read_csv(o/'dose_triplets.csv');m=pd.read_parquet('RawData/Tahoe/metadata/drug_metadata.parquet');m['source_label']=m.drug;m.drug=m.drug.str.strip()
old=pd.read_csv('ProcessedData/tahoe_six_lines_hvg_deg_20261025/chemistry/drugs.csv').set_index('drug')
inchi=json.loads((o/'pubchem_cid_inchi.json').read_text());rows=[]
for drug,b in a.groupby('drug'):
 r=m[m.drug==drug].iloc[0];s=r.canonical_smiles;sm='';key='';source='Tahoe SMILES → RDKit ChargeParent';kind='single'
 if drug=='Verteporfin':key='MIX:Verteporfin';kind='regioisomer_mixture';source='FDA Visudyne label'
 elif drug=='Sacubitril/Valsartan':key='COMBO:Sacubitril+Valsartan';kind='fixed_combination';source='Tahoe treatment label'
 else:
  mol=Chem.MolFromSmiles(s);metal=any(x.GetSymbol() in {'Pt','Au','As','Fe','Cu','Bi','Sb','Ru','Gd'} for x in mol.GetAtoms())
  if metal:
   parent=mol;source='Tahoe whole metal-containing structure'
  else:parent=std.ChargeParent(mol)
  sm=Chem.MolToSmiles(parent);key=Chem.MolToInchiKey(parent)
  pub=Chem.MolFromInchi(inchi[str(int(r.pubchem_cid))])
  if pub is not None and not metal:
   pp=std.ChargeParent(pub);pk=Chem.MolToInchiKey(pp)
   if pk[:14]==key[:14]:
    sm=Chem.MolToSmiles(pp);key=pk;source='PubChem CID → RDKit ChargeParent'
   else:print('CID conflict:',drug,key,pk)
  if drug in old.index and not metal:
   sm=old.loc[drug,'parent_smiles'];key=old.loc[drug,'parent_InChIKey'];source='six-line reviewed parent'
 rows.append(dict(drug_label=drug,official_label=r.source_label,parent_group=key,entity_type=kind,parent_smiles=sm,tahoe_cid=r.pubchem_cid,assignment=source,cell_lines=b.line.nunique(),cells=int(b[['0.05','0.5','5.0']].sum().sum())))
x=pd.DataFrame(rows);x.to_csv(o/'drug_label_to_parent.csv',index=False,encoding='utf-8-sig')
y=x.groupby('parent_group',as_index=False).agg(labels=('drug_label',' | '.join),n_labels=('drug_label','size'),cells=('cells','sum'),entity_type=('entity_type','first'))
y.to_csv(o/'parent_groups.csv',index=False,encoding='utf-8-sig')
print(len(x),len(y),x.parent_group.isna().sum(),x.cells.sum());print(y[y.n_labels>1].labels.to_string(index=False));print(x[x.drug_label.str.contains('sacubitril|valsartan',case=False)].drug_label.tolist())
