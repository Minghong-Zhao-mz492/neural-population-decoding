# Neural population decoding

**Can principal component analysis keep 95% of the variance and lose the information needed to identify a stimulus?** In this simulation, four principal components (PCs) preserve 97.3% of the variance. A decoder using those components identifies one of eight motion directions at chance level. Keeping two more PCs raises accuracy from **12.5% to 86.6%**.

[Open the worked notebook](walkthrough.ipynb) · [Read the NumPy implementation](decoding.py) · [Inspect the results](results.json)

![Variance and direction accuracy for the first eight PCs, followed by the effect of increasing unrelated activity](overview.png)

## Why the accuracy changes

A simulated population of 32 units responds to a dot moving in one of eight equally spaced directions. Two patterns of activity carry the cosine and sine of its direction. Four unrelated patterns fluctuate independently. All six patterns are orthonormal, so strong fluctuations can occupy the leading PCs while leaving the signal almost entirely in PCs five and six.

At gain 5, the four unrelated patterns dominate. The table reports means over 40 simulated populations. The ± values give one sample standard deviation across populations.

| Components | Training variance retained | Signal subspace retained | Held-out accuracy | Shuffled training labels |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 97.32% | 0.015% | 12.5% ± 1.5 pp | 12.7% |
| 5 | 97.89% | 49.72% | 43.8% ± 3.1 pp | 12.7% |
| 6 | 98.43% | 99.43% | 86.6% ± 1.7 pp | 12.4% |
| 32 | 100% | 100% | 84.5% ± 1.7 pp | 12.2% |

The signal column measures how much of the two known signal axes survives projection, averaged over the axes. Only this diagnostic uses their true orientation. With no unrelated fluctuations, the same 95% rule retains 29 PCs and reaches 84.8% accuracy.

## Experimental design

- Each seed from 0 to 39 generates independent sets of 640 training and 400 test trials. Every direction appears equally often. Each response has independent Gaussian noise with standard deviation 0.25.
- The gain multiplies four independent standard normal amplitudes. Within each seed, the gain sweep reuses all draws to isolate that change.
- The training data determine the centre, PCA axes and the smallest rank reaching 95% variance. A linear discriminant classifier estimates class means and one pooled covariance with equal class priors.
- Six PCs serve as a control motivated by the simulation design. With real recordings, rank selection would need separate validation inside the training data.

This example deliberately separates signal from shared variability. It shows one way the variance rule can fail. It cannot estimate decoding accuracy on biological recordings.

## Reproduce the experiment

The checked environment used Python 3.10.13. The calculation and [nine tests](test_decoding.py) require NumPy. Matplotlib draws the figure. The notebook also requires a Jupyter kernel.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_decoding
python decoding.py > results.json
python make_figure.py
```

[An optional independent check](check_reference.py) fits PCA by full singular value decomposition and uses scikit-learn's linear discriminant classifier. It evaluates the full-rank baseline directly on the original features. All 2,360 accuracy comparisons matched in the checked environment. Small numerical differences can arise across platforms.

```sh
python -m pip install scikit-learn==1.6.1
python check_reference.py
```

## Origin

An AI-assisted follow-up to ideas from Cambridge 4G10, written separately for this portfolio. All trials are synthetic. The repository contains no assessed solutions, course code, neural recordings or submission files.
