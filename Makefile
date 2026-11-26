PY ?= python

.PHONY: all features folds full submission clean

all: features folds full submission

features:
	$(PY) src/build_features.py

folds:
	for f in 1 2 3 4 5; do FOLD=$$f $(PY) src/train_fold.py || exit 1; done

full:
	$(PY) src/train_full.py

submission:
	$(PY) src/make_submission.py

clean:
	rm -rf artifacts
