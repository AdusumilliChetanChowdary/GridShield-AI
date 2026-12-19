"""Check the real bundled model and classifier without changing reports."""
from pathlib import Path
import platform
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    print('Python:', platform.python_version())
    print('Interpreter:', sys.executable)
    print('Bundled MiniLM:', 'present' if (ROOT/'models/minilm/model.safetensors').is_file() else 'missing')
    print('Intent classifier:', 'present' if (ROOT/'models/intent_classifier.npz').is_file() else 'missing')
    try:
        from src.model_runtime import load_trained_hybrid, system_name
        model = load_trained_hybrid()
        probe = model.semantic.predict_intent('Start charging the battery')
        if model.semantic.prototype_bank is None:
            raise RuntimeError("Learned prototypes are unavailable. Extract the complete models folder.")
        if not probe.backend.startswith('MiniLM') or probe.intent != 'start_charge':
            raise RuntimeError('The MiniLM inference probe did not return the expected intent.')
    except Exception as exc:
        print(f'CHECK FAILED: {type(exc).__name__}: {exc}')
        print('Activate the project environment and run: python -m pip install -r requirements.txt')
        print('Keep the complete weights folder and run python restore_weights.py.')
        return 1
    print('READY:', system_name(model))
    print('Model source:', model.semantic.model_source)
    print('Model revision:', model.semantic.revision)
    print('Inference check:', probe.backend, '/', probe.intent)
    print('No evaluation results, datasets or model files were changed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
