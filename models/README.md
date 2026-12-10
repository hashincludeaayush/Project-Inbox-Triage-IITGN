# Saved models

The Product Owner predictor is intended to load a saved PyTorch checkpoint so routing can work without training. No neural checkpoint is included on this branch; the predictor is not runnable until its model implementation and saved artifact are integrated.

- Keep each file under 50 MiB. GitHub warns above 50 MiB and refuses files above 100 MiB.
- Save everything a model needs to run: the scikit-learn model and its vectoriser together, and for the PyTorch model the weights (the state dictionary) together with the vocabulary and the settings that rebuild the network.
- Name files by system and tag, for example `baseline_v1.joblib` or `neural_v1.pt` with `neural_v1_vocab.json`.
- For each model, write in `docs/DECISIONS.md` or the README the commit that trained it and the command that reproduces it.
- Load only model files your own team produced; a pickled file can run code when it is loaded.

When the required neural model files are integrated, the intended single-message demo is:

```bash
python src/predict.py --message "I think I was charged twice for a transfer"
```

Confirm the checkpoint path and operating threshold from the integrated and reviewed model artifacts before documenting results or presenting the demo as runnable.
