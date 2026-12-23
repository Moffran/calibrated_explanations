# Get started

Choose the browser or Python path. Both show how to read a calibrated prediction,
a factual explanation of the observed case, and alternatives for changed feature
conditions.

## Explore in your browser

[Open Expert Hub](https://calibrated-explanations-demo.ju.se/expert), choose the
Diabetes binary classification example, and prepare and calibrate the model.
Open the explanation view and select a test case. Read the calibrated prediction
and its bounds, then compare the factual rules with the alternative rules for
the same case.

Continue with {doc}`Read your first explanation <../foundations/how-to/interpret_explanations>`.

## Run your first example in Python

1. Follow {doc}`Installation <installation>` and verify the import.
2. Run the {doc}`classification quickstart <quickstart_classification>` or the
   {doc}`regression quickstart <quickstart_regression>`.
3. Follow {doc}`Read your first explanation <../foundations/how-to/interpret_explanations>`
   with the prediction and explanation you just generated.

Once you have run a core example, try the
{doc}`guarded explanations quickstart <quickstart_guarded>` or use the
{doc}`Quick API <quick_api>` to look up individual calls.

For a short overview, see {doc}`../getting_started_60s`. For the meaning and
assumptions of each output, see
{doc}`../foundations/concepts/calibrated_interval_semantics`.

```{toctree}
:maxdepth: 1

installation
quick_api
quickstart_classification
quickstart_regression
quickstart_guarded
../getting_started_60s
troubleshooting
```

Entry-point tier: Tier 1.
