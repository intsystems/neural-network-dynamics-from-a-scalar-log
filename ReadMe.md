# What Can a Time Series of Loss, Weight Norm, or Neuron Activation Reveal About a Neural Network?

What can a record of loss, weight norm, or one neuron's activation reveal about a network's dynamics? The paper tests this question in recurrent generators, image classifiers, and a text variational autoencoder. It also evaluates whether scalar logs help select models or warn of training changes.

| Folder | What you will find |
| --- | --- |
| [`code/reproduction/`](code/reproduction/ReadMe.md) | Scripts and numerical data for regenerating figures and checking reported results. |
| [`code/synthetic/`](code/synthetic/ReadMe.md) | Controlled experiments with known dimensions, estimator checks, and learned recurrent generators. |
| [`code/real/`](code/real/ReadMe.md) | Recorded runs for grokking, training diagnostics, and model selection. |
| [`code/actdim/`](code/actdim/ReadMe.md) | The MG estimator and tools for compressing trajectories and calculating their effective rank. |

The [reproduction guide](code/ReadMe.md) explains how to regenerate figures from the bundled logs and identifies the experiments with fresh training commands.

[Setup and reproduction](code/ReadMe.md) · [MIT license](LICENSE)

## Citation

If you use this code or its data, please cite the paper accepted at the [NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality](https://artifactsasdata.org/).

```bibtex
@unpublished{karlov2026scalarlog,
  author = {Karlov, Nikolay and Kravatskiy, Alexey},
  title  = {{What Can a Time Series of Loss, Weight Norm, or Neuron Activation Reveal About a Neural Network?}},
  year   = {2026},
  note   = {Accepted at the NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality.}
}
```

[CITATION.cff](CITATION.cff) contains the machine-readable citation.
