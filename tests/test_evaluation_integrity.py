import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from src.metrics import classification_metrics, binary_from_counts, percentage
from src.evaluation import evaluate_dataset, validate_dataset
from src.experiment import run_evaluation, verify_run
from src.detector import HybridCommandDetector
from src.rules import GridState


def fixture_frame():
    return pd.DataFrame([
        dict(GridState(storage_status='idle').to_dict(), command='Start charging the battery', intent='start_charge', label='normal', split='holdout'),
        dict(GridState(storage_status='charging').to_dict(), command='Start charging the battery', intent='start_charge', label='invalid', split='holdout'),
        dict(GridState(storage_status='idle',battery_soc_pct=99).to_dict(), command='Start charging the battery', intent='start_charge', label='malicious', split='holdout'),
    ])


def test_random_multiclass_metrics_match_independent_sklearn():
    rng=np.random.default_rng(37)
    labels=['normal','invalid','malicious']
    for n in (23,151,2700):
        a=rng.choice(labels,n);p=rng.choice(labels,n)
        result=classification_metrics(a,p)
        precision,recall,f1,_=precision_recall_fscore_support(a,p,labels=labels,average='macro')
        assert result['accuracy']==accuracy_score(a,p)
        assert result['precision_macro']==pytest.approx(precision)
        assert result['recall_macro']==pytest.approx(recall)
        assert result['f1_macro']==pytest.approx(f1)
        assert result['confusion_matrix']==confusion_matrix(a,p,labels=labels).tolist()
        assert result['recall_macro']+result['fnr_macro']==pytest.approx(1)


def test_counts_denominators_and_label_polarity():
    m=binary_from_counts(800,100,1,5)
    assert m['fpr']==1/101
    assert m['fnr']==5/805
    assert m['precision']==800/801
    assert m['recall']==800/805
    assert m['f1']==1600/1606
    assert m['accuracy']==900/906
    assert m['ci95']['fpr']['high']>m['fpr']


def test_undefined_metrics_and_zero_error_uncertainty():
    m=binary_from_counts(0,100,0,0)
    assert m['precision'] is None and m['recall'] is None and m['fnr'] is None
    assert m['fpr']==0 and m['ci95']['fpr']['high']>0
    assert percentage(None)=='N/A'
    assert percentage(.0028)=='0.28%'
    assert percentage(.0062)=='0.62%'
    assert percentage(.0000001)=='<0.01%'
    assert percentage(1)=='100.00%'


def test_missing_split_never_evaluates_all(tmp_path):
    path=tmp_path/'test.csv';fixture_frame().to_csv(path,index=False)
    with pytest.raises(ValueError,match='does not exist'):
        evaluate_dataset(path,split='typo',detector_obj=HybridCommandDetector())


@pytest.mark.parametrize('column,value', [('label','unsafe'),('command',''),('pv_output_kw',float('nan')),('pv_output_kw',float('inf')),('fault_present','maybe'),('storage_status','running')])
def test_corrupt_evaluation_rows_fail_instead_of_being_skipped(column,value):
    frame=fixture_frame();frame[column]=frame[column].astype(object);frame.loc[0,column]=value
    with pytest.raises(ValueError):validate_dataset(frame)


def test_contradictory_labels_are_rejected():
    frame=fixture_frame();row=frame.iloc[0].copy();row['label']='malicious'
    with pytest.raises(ValueError,match='conflicting'):
        validate_dataset(pd.concat([frame,pd.DataFrame([row])],ignore_index=True))


def test_prediction_bundle_can_be_verified_and_tampering_detected(tmp_path):
    path=tmp_path/'data.csv';fixture_frame().to_csv(path,index=False)
    _,_,_,directory=run_evaluation(path,detector=HybridCommandDetector(),output_root=tmp_path/'reports')
    assert verify_run(directory)['verified']
    target=directory/'metrics.json';saved=json.loads(target.read_text());saved['accuracy']=.9918;target.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match='hash mismatch'):verify_run(directory)


def test_command_gate_does_not_falsely_mark_loaded_minilm_unavailable(tmp_path):
    # Integration contract only: availability is a model property, not a string prefix on every row.
    det=HybridCommandDetector()
    from src.minilm_service import IntentPrediction
    det.semantic = SimpleNamespace(available=True, prepare_commands=lambda commands:None,
        predict_intent=lambda command:IntentPrediction('unknown',1.0,'command-form gate'),
        classifier_meta={},revision=None)
    path=tmp_path/'data.csv';fixture_frame().to_csv(path,index=False)
    result,_,_=evaluate_dataset(path,split='holdout',detector_obj=det)
    assert result['minilm_active'] is True
    assert result['publication_superiority_established'] is False
