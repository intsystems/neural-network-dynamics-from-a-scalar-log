# Regenerate paper figures

Run these commands from the repository root after installing the [analysis dependencies](../../ReadMe.md#run-the-code). Generated PDFs go to `code/runs/redrawn/paper/`. Use `--output PATH` to select another folder.

| Command | Figures |
| --- | --- |
| `python code/reproduction/figures/plot_method_geometry.py` | Delay reconstruction and eligible nearest neighbors for a sinusoid and a text VAE loss record. |
| `python code/reproduction/figures/plot_force_log_geometry.py` | Single-neuron activation and delay geometry at the first and last FORCE checkpoints. |
| `python code/reproduction/figures/plot_force_training_transition.py` | Fixed-weight FORCE simulations, delay geometry, and rolling MG across training checkpoints. |
| `python code/reproduction/figures/plot_application_traces.py` | ResNet backbone freezing, modular-addition grokking, and noisy-label MNIST stopping. |
| `python code/reproduction/figures/plot_selection_and_warning.py` | Walker2d policy selection, self-supervised encoder selection, transformer loss spikes, and neuron-activity forecasts. |

The [text VAE](../../real/scalar_log_diagnostics/text_vae_latent_code/ReadMe.md) and [delay-reconstruction examples](../../synthetic/delay_embedding_and_limits/delay_embedding/ReadMe.md) have their own plotting commands. The paper's oscillation comparisons use the [linear regression](../../synthetic/poster_examples/known_linear_modes/ReadMe.md) and [four-tone RNN](../../synthetic/poster_examples/four_tone_rnn/ReadMe.md) results.

The FORCE transition plot recomputes MG from the bundled [checkpoint rollouts](../../real/scalar_log_diagnostics/force_rnn_cycle/logs/ReadMe.md). It skips windows in which over 1% of the neighbor distances or query sums reach their lower bounds. Use `--rollout-dir PATH` to plot a freshly generated run, or `--summary PATH` to save per-checkpoint MG summaries.

The selection and warning plots use the [five evaluation repeats](data/ssl_probe_scores.csv), the [loss-spike window statistics](data/slingshot_windows.csv) and [frozen warning thresholds](data/slingshot_example.json), and the [saved forecast choices](../../real/model_selection_and_stopping/rnn_forecast_selection/logs/query_fresh_comparisons.csv). See the [table data](../tables/ReadMe.md) for the full selection and warning comparisons.
