"""Select a learned cosine-prototype metric using development calibration only.

The frozen MiniLM encoder is unchanged. Shrinkage LDA learns a small linear
intent space; cosine neighbours are labelled development examples, not test
commands. All candidate scores and the selected configuration are retained.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, accuracy_score
from src.minilm_service import command_form_gate
from hosted.encoder import CompactMiniLM as MiniLMService
from src.training_data import load_training_rows, load_upgrade_split, text_hash
from src.evaluation import sha256_file
from src.semantic_input import ASSET_INTENTS
from src.command_parser import parse_command


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def scores(query, bank, intents, k):
    similarity = query @ bank.T
    classes = sorted(set(intents))
    return classes, np.column_stack([
        np.sort(similarity[:,intents == label],axis=1)[:,-min(k,int((intents == label).sum())):].mean(axis=1)
        for label in classes])


def main():
    training, calibration = load_training_rows(), load_upgrade_split('calibration')
    model = MiniLMService(backend='minilm',use_classifier=False,use_prototypes=False)
    x = model.model.encode(training.canonical_command.tolist(),normalize_embeddings=True,show_progress_bar=False)
    z = model.model.encode(calibration.canonical_command.tolist(),normalize_embeddings=True,show_progress_bar=False)
    y = training.intent.to_numpy(); truth = calibration.intent.to_numpy()
    gated = np.array([not command_form_gate(c)[0] for c in calibration.command])
    records, candidates = [], []
    for shrinkage in [None, 'auto', .1, .5]:
        projection = np.eye(384) if shrinkage is None else LinearDiscriminantAnalysis(
            solver='eigen',shrinkage=shrinkage).fit(x,y).scalings_[:,:len(set(y))-1]
        bank = unit(x @ projection); query = unit(z @ projection)
        for k in [1,3,5]:
            classes, values = scores(query,bank,y,k)
            for i,command in enumerate(calibration.command):
                allowed = ASSET_INTENTS.get(parse_command(command).target,set()) | {'unknown'}
                values[i,[c not in allowed for c in classes]] = -1
            rank = np.argsort(values,axis=1); predicted = np.array(classes)[rank[:,-1]]
            top = np.take_along_axis(values,rank[:,-1:],axis=1).ravel()
            margin = top - np.take_along_axis(values,rank[:,-2:-1],axis=1).ravel()
            for confidence in [.3,.4,.5,.6]:
                for gap in [0,.02,.05,.1]:
                    result = predicted.copy(); result[gated | (top < confidence) | (margin < gap)] = 'unknown'
                    record = dict(shrinkage=shrinkage,k=k,confidence=confidence,margin=gap,
                        calibration_macro_f1=float(f1_score(truth,result,average='macro')),
                        calibration_accuracy=float(accuracy_score(truth,result)),
                        incorrect_executable=int(((result != truth) & (result != 'unknown')).sum()))
                    records.append(record); candidates.append((record,projection,bank))
    # Calibration is model-selection data, never reported as an independent test.
    selected, projection, bank = max(candidates,key=lambda c:(c[0]['calibration_macro_f1'],
        -c[0]['incorrect_executable'], -c[0]['k']))
    path = ROOT/'private/trained/intent_prototypes.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path,projection=projection,bank=bank,intents=y.astype(str),k=selected['k'])
    meta = dict(schema_version=1,encoder_finetuned=True,model_name=model.model_name,
        encoder_sha256=sha256_file(ROOT/'models/minilm/model.safetensors'),
        model_revision=model.revision,training_rows=len(training),calibration_rows=len(calibration),
        canonical_training_hashes=sorted(text_hash(t) for t in training.canonical_command),
        canonical_calibration_hashes=sorted(text_hash(t) for t in calibration.canonical_command),
        selected=selected,selective_thresholds=dict(confidence=selected['confidence'],margin=selected['margin']),
        candidates=records,prototype_sha256=sha256_file(path),
        training_source='User-supplied private dataset.',
        scope='MiniLM plus supervised metric and cosine neighbours. Not the original untrained template baseline.')
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(selected,indent=2))


if __name__ == '__main__':
    main()
