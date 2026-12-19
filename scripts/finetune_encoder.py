"""Development-only MiniLM triplet experiment. Never reads evaluation CSVs."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse,json,math
import numpy as np
import torch
from sentence_transformers.sentence_transformer.losses import BatchHardSoftMarginTripletLoss
from sklearn.metrics import f1_score,accuracy_score
from src.minilm_service import MiniLMService,command_form_gate
from src.semantic_input import ASSET_INTENTS
from src.command_parser import parse_command
from src.training_data import load_training_rows,load_upgrade_split
from src.evaluation import sha256_file


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--base-model',type=Path,required=True,help='Original pinned MiniLM directory, not an already fine-tuned checkpoint.')
    args=parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT/'models').resolve()):
        parser.error('Keep experiments outside the distributed models directory.')
    torch.manual_seed(42);rng=np.random.default_rng(42)
    train,cal=load_training_rows(),load_upgrade_split('calibration')
    if args.base_model is None and (ROOT/'models/minilm/finetuning.json').exists():
        raise ValueError('The bundled encoder is already fine-tuned. Supply --base-model with the original pinned MiniLM directory to reproduce this experiment.')
    service=MiniLMService(**({'model_name':str(args.base_model)} if args.base_model else {}),backend='minilm',use_classifier=False,use_prototypes=False)
    model=service.model; model.max_seq_length=128
    classes=sorted(train.intent.unique())
    groups=[np.flatnonzero(train.intent.to_numpy()==c) for c in classes]
    history=[]
    def score(epoch):
        model.eval()
        x=model.encode(train.canonical_command.tolist(),normalize_embeddings=True,show_progress_bar=False)
        z=model.encode(cal.canonical_command.tolist(),normalize_embeddings=True,show_progress_bar=False)
        similarity=z@x.T
        values=np.column_stack([np.sort(similarity[:,ids],axis=1)[:,-5:].mean(axis=1) for ids in groups])
        for i,command in enumerate(cal.command):
            allowed=ASSET_INTENTS.get(parse_command(command).target,set())|{'unknown'}
            values[i,[c not in allowed for c in classes]]=-1
        pred=np.array(classes)[values.argmax(axis=1)]
        pred[[not command_form_gate(c)[0] for c in cal.command]]='unknown'
        return dict(epoch=epoch,calibration_accuracy=float(accuracy_score(cal.intent,pred)),
            calibration_macro_f1=float(f1_score(cal.intent,pred,average='macro')))
    baseline=score(0);history.append(baseline);best=baseline['calibration_macro_f1'];selected=None
    loss_fn=BatchHardSoftMarginTripletLoss(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    for epoch in range(1,args.epochs+1):
        model.train();total=0.
        for _ in range(math.ceil(len(train)/36)):
            indices=np.concatenate([rng.choice(g,4,replace=False) for g in groups])
            rng.shuffle(indices)
            labels=torch.tensor([classes.index(x) for x in train.iloc[indices].intent],dtype=torch.long)
            features=model.tokenize(train.iloc[indices].canonical_command.tolist())
            optimizer.zero_grad();loss=loss_fn([features],labels)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            total+=float(loss.detach())
        result=score(epoch);result['mean_training_loss']=total/math.ceil(len(train)/36)
        history.append(result);print(json.dumps(result),flush=True)
        if result['calibration_macro_f1']>best:
            best=result['calibration_macro_f1'];selected=epoch
            model.save(str(args.output))
    report=dict(selected_epoch=selected,baseline=baseline,history=history,
        model_revision=service.revision,training_rows=len(train),calibration_rows=len(cal),
        encoder_finetuned=True,seed=42,loss='BatchHardSoftMarginTripletLoss',learning_rate=2e-5,
        corpus_sha256=sha256_file(ROOT/'private/training.csv'),
        selection='Calibration macro F1 only; no evaluation commands or labels used.')
    if selected is not None:
        (args.output/'finetuning.json').write_text(json.dumps(report,indent=2))
    else:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'rejected_experiment.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
