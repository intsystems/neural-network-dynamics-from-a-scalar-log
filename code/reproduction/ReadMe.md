# Reproducing the paper's results

- [Figures](figures/ReadMe.md) gives commands for regenerating the plots from the bundled observations.
- [Table data](tables/ReadMe.md) gives the calibration and scored runs for CNN interventions, encoder selection, and transformer loss spikes.
- [Experiment code](../ReadMe.md) explains setup and links to the training and analysis commands for each experiment.

For the text VAE results, use confirmation seeds 1?9 in the [per-seed records](../real/scalar_log_diagnostics/text_vae_latent_code/logs/ReadMe.md). For the [forecast comparison](../real/model_selection_and_stopping/rnn_forecast_selection/ReadMe.md), average errors across tasks within a repeat, then compute the mean and standard deviation across repeats.
