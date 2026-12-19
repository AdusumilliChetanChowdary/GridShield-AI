"""Frozen MiniLM encoder + grouped-development linear head and held-out temperature scaling."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import argparse,json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold,cross_val_score
from sklearn.metrics import log_loss,accuracy_score
from src.config import MINILM_MODEL_NAME
from src.training_data import load_training_rows,load_upgrade_split,text_hash
from hosted.encoder import CompactMiniLM as MiniLMService
from src.semantic_input import restrict_probabilities
from src.evaluation import sha256_file

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output', type=Path, default=ROOT/'private'/'trained');args=parser.parse_args()
 args.output.mkdir(exist_ok=True,parents=True)
 INTENT_MODEL_PATH=args.output/'intent_classifier.npz'
 train=load_training_rows();cal=load_upgrade_split('calibration')
 service=MiniLMService(backend='minilm',use_classifier=False,use_prototypes=False)
 X=service.model.encode(train.canonical_command.tolist(),normalize_embeddings=True,batch_size=64,show_progress_bar=False)
 Z=service.model.encode(cal.canonical_command.tolist(),normalize_embeddings=True,batch_size=64,show_progress_bar=False)
 y=train.intent.to_numpy();cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
 candidates=[]
 for c in (.5,1.,5.,10.):
  clf=LogisticRegression(C=c,max_iter=4000,class_weight='balanced',random_state=42)
  scores=cross_val_score(clf,X,y,groups=train.family,cv=cv,scoring='f1_macro')
  candidates.append({'C':c,'development_cv_macro_f1':float(scores.mean()),'folds':scores.tolist()})
 best=max(candidates,key=lambda a:(a['development_cv_macro_f1'],-a['C']))
 clf=LogisticRegression(C=best['C'],max_iter=4000,class_weight='balanced',random_state=42).fit(X,y)
 logits=clf.decision_function(Z);labels=cal.intent.to_numpy();classes=clf.classes_
 objective=lambda logt:log_loss(labels,restrict_probabilities(softmax(logits/np.exp(logt),axis=1),classes,cal.command),labels=classes)
 fit=minimize_scalar(objective,bounds=(np.log(.25),np.log(4)),method='bounded');temperature=float(np.exp(fit.x))
 probs=restrict_probabilities(softmax(logits/temperature,axis=1),classes,cal.command);rank=np.sort(probs,axis=1);pred=classes[probs.argmax(axis=1)]
 # Conservative selection on calibration only. Reject class is never executable.
 choices=[]
 for confidence in (.70,.75,.80,.85,.90,.95):
  for margin in (.10,.15,.20,.25,.30):
   accepted=(pred!='unknown')&(rank[:,-1]>=confidence)&(rank[:,-1]-rank[:,-2]>=margin)
   wrong=int(((pred!=labels)&accepted).sum());correct=int(((pred==labels)&accepted).sum())
   choices.append(dict(confidence=confidence,margin=margin,accepted=int(accepted.sum()),incorrect_accepted=wrong,correct_accepted=correct))
 feasible=[x for x in choices if x['incorrect_accepted']==0]
 selected=max(feasible,key=lambda a:(a['correct_accepted'],a['confidence'],a['margin'])) if feasible else dict(confidence=.95,margin=.30,accepted=0,incorrect_accepted=0,correct_accepted=0)
 np.savez_compressed(INTENT_MODEL_PATH,coef=clf.coef_,intercept=clf.intercept_,classes=classes.astype(str),temperature=np.array(temperature))
 def ece(p):
  conf=p.max(axis=1);correct=(classes[p.argmax(axis=1)]==labels);value=0.
  for low,high in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
   mask=(conf>low)&(conf<=high)
   if mask.any():value+=mask.mean()*abs(float(correct[mask].mean())-float(conf[mask].mean()))
  return float(value)
 before=restrict_probabilities(softmax(logits,axis=1),classes,cal.command)
 meta={'schema_version':3,'model_name':MINILM_MODEL_NAME,'model_revision':service.revision,'encoder_finetuned':True,
  'encoder_sha256':sha256_file(ROOT/'models/minilm/model.safetensors'),
  'training_rows':len(train),'calibration_rows':len(cal),'canonical_training_hashes':sorted(text_hash(x) for x in train.canonical_command),
  'canonical_calibration_hashes':sorted(text_hash(x) for x in cal.canonical_command),'training_source':'User-supplied private dataset',
  'asset_conditioned':True,'selected_C':best['C'],'development_cv':candidates,
  'cv_grouping':'Variants of each generated phrase family stay together. Head-only diagnostic; a fine-tuned encoder has already seen all development training labels. This is not independent end-to-end CV.',
  'temperature':temperature,'calibration':{'nll_before':float(log_loss(labels,before,labels=classes)),'nll_after':float(log_loss(labels,probs,labels=classes)),
   'ece_10bins_before':ece(before),'ece_10bins_after':ece(probs),'head_accuracy':float(accuracy_score(labels,pred))},
  'selective_thresholds':selected,'threshold_candidates':choices,'score_scope':'Temperature-scaled intent probabilities; never a probability of maliciousness. Explicit parser decisions take priority.',
  'classifier_sha256':sha256_file(INTENT_MODEL_PATH),'corpus_sha256':sha256_file(ROOT/'private/training.csv')}
 INTENT_MODEL_PATH.with_suffix('.json').write_text(json.dumps(meta,indent=2))
 print(json.dumps({k:meta[k] for k in ['training_rows','calibration_rows','selected_C','temperature','calibration','selective_thresholds']},indent=2))
if __name__=='__main__':main()
