# Agent Campaign Optimization Loop

For a concise user-facing explanation of the automatic controller, see
[`AUTOMATIC_CAMPAIGN.md`](AUTOMATIC_CAMPAIGN.md). This reference continues with
the detailed configuration, proposal, and migration behavior.

This document describes the NodeField campaign loop used to optimize graph-generation
hyperparameters across the two supported domains:

- molecules
- artificial graphs

The campaign implementation lives in:

- [`../conditional_node_field_graph_generator/nodefield_campaign.py`](../conditional_node_field_graph_generator/nodefield_campaign.py)
- [`../conditional_node_field_graph_generator/campaign_search.py`](../conditional_node_field_graph_generator/campaign_search.py)
- [`campaign_cli.py`](../src/conditional_node_field_graph_generator/campaign_cli.py)
- [`../conditional_node_field_graph_generator/scientific_state.py`](../conditional_node_field_graph_generator/scientific_state.py)
- [`../conditional_node_field_graph_generator/scientific_observations.py`](../conditional_node_field_graph_generator/scientific_observations.py)

The default campaign configs live in:

- [`../configs/campaigns/molecules_small.yaml`](../configs/campaigns/molecules_small.yaml)
- [`../configs/campaigns/molecules_large.yaml`](../configs/campaigns/molecules_large.yaml)
- [`../configs/campaigns/artificial_graphs_small.yaml`](../configs/campaigns/artificial_graphs_small.yaml)
- [`../configs/campaigns/artificial_graphs_large.yaml`](../configs/campaigns/artificial_graphs_large.yaml)

## Goal

The campaign also maintains a separate scientific belief state at
`artifact/<domain>/<prefix>_state.yaml`. It records immutable experiment
summaries, deterministic observations, hypotheses, beliefs, open questions,
candidate experiments, controlled relations, and controller budgets. Full epoch
curves remain in trial-local JSONL/CSV/PDF artifacts.

The loop is designed for iterative hyperparameter campaigns, not one-off notebook
experiments. Each campaign attempt:

1. checks the latest run state, metrics, proposal, and domain logbook context,
2. records a reason for the next proposal,
3. calls OpenAI at deterministic decision points,
4. validates the strict JSON decision and any campaign YAML patch,
5. chooses a small batch of candidate configurations,
6. writes exact patched trial configs,
7. trains/evaluates those candidates sequentially in a child process,
8. scores them by feasibility violations,
9. records artifacts and metrics under `artifact/`,
10. appends an analysis block to the domain logbook,
11. uses the results to inform the next proposal.

For molecules, the primary score is `average_num_violations` on generated molecules.
For artificial graphs, the same score is used to track graph validity and feasibility.
Lower is better.

## Campaign Domains

Campaigns are separated by domain:

```text
artifact/molecules/molecules_small_YYYYMMDD_HHMMSS_<shortid>/
artifact/molecules/molecules_large_YYYYMMDD_HHMMSS_<shortid>/
artifact/artificial_graphs/artificial_graphs_small_YYYYMMDD_HHMMSS_<shortid>/
artifact/artificial_graphs/artificial_graphs_large_YYYYMMDD_HHMMSS_<shortid>/
```

Each run contains:

```text
configs/      resolved campaign and trial configs
trials/       one folder per candidate trial
logs/         stdout/stderr or future agent logs
metrics/      summary JSON/CSV files
samples/      generated graph or molecule previews
state.json    machine-readable campaign status
proposal.json proposed ranges/configs and sampled exact patches
campaign_result.json strict mini-batch result summary
agent_decision.json  strict OpenAI decision for this completed run
```

Campaign-level strict JSON state is also kept beside the timestamped run
folders:

```text
artifact/<domain>/<prefix>_campaign_state.json
artifact/<domain>/<prefix>_agent_decisions.jsonl
artifact/<domain>/logs/<run>.log
```

The main CLI output is intentionally terse. Full training, sampling, warnings,
and traceback output for each candidate goes to per-trial logs:

```text
artifact/<domain>/<run>/logs/trial_001.log
artifact/<domain>/<run>/logs/trial_002.log
...
```

When a trained generator exposes metric plotting, the campaign exports loss
curves beside the trial metrics:

```text
artifact/<domain>/<run>/trials/trial_001/metrics/loss_curves.pdf
```

The latest log directory and discovered loss PDFs are shown by `status`.

The domain logbooks are:

- [`../LOGBOOK_molecules.md`](../LOGBOOK_molecules.md)
- [`../LOGBOOK_artificial_graphs.md`](../LOGBOOK_artificial_graphs.md)

## OpenAI Decision Contract

`./run_nodefield_campaign run <campaign>` starts or resumes the OpenAI-backed
parent loop. The parent loop launches an internal `run-mini-batch` child process
for deterministic execution, polls that child at `runner.poll_seconds`, and calls
OpenAI at deterministic polling points. When the child is still active, the
agent can continue waiting or semantically stop an uninformative run; when the
child has completed or failed, the agent decides whether to patch the campaign
YAML and launch the next mini-batch.

OpenAI settings are configured under `agent`:

```yaml
agent:
  model: gpt-5.3-codex
  reasoning_effort: medium
  max_output_tokens: 2000
  api_key_env: OPENAI_API_KEY
```

The response uses the OpenAI Responses API with strict structured output:

```json
{
  "decision": "no_action | update_logbook | propose_trial | terminate_run_and_propose_trial | stop_campaign",
  "reason": "short rationale",
  "logbook_markdown": "human-facing summary",
  "campaign_patch": "{\"agent\": {...}}"
}
```

`campaign_patch` is deliberately a JSON-encoded string. The controller decodes
it locally, validates it, and only then mutates the tracked campaign YAML.
Accepted patch paths are limited to:

- `agent.reason`
- `agent.next_attempt`
- `agent.default_trial_patch_space`
- `agent.default_trial_configs`

Patches touching `dataset`, `generation`, `runner`, `artifacts`, `logbook`, or
output roots are rejected. OpenAI quota or billing exhaustion is terminal for the
loop and writes `openai_credits_exhausted`; transient OpenAI or parse failures
write `agent_decision_failed` and are retried on the next poll.

For an active mini-batch, `no_action` keeps the child running until the next
poll. `terminate_run_and_propose_trial` sends `SIGTERM` to the active child
process group, marks the run state as `terminated_by_agent`, writes
`agent_decision.json`, applies the validated patch to the named campaign YAML,
and immediately launches the next timestamped run. This is semantic early
stopping: it should be used only when partial metrics, logs, or repeated failure
patterns make the current run clearly uninformative.

## Scientific State Controller

Built-in campaigns enable `agent.stateful_loop`. The LLM returns typed
operations over hypotheses, beliefs, questions, candidates, and relations. It
cannot rewrite experiments or observations. Deterministic code validates
allowlisted parameter paths, candidate cost, budgets, and evidence references,
then chooses the highest scientific-value-per-GPU-hour candidate with stable
ID tie-breaking.

Training writes `metrics/epoch_telemetry.jsonl` and
`metrics/observations.jsonl` for each trial. The latter contains deterministic
signals such as validation plateaus, generalisation gaps, non-finite metrics,
gradient instability, and anomalous runtime. At controller boundaries these
signals are imported into the campaign `state.yaml`.

## Proposal Modes

The controller supports two proposal styles.

Before creating a new proposal, the controller checks the latest timestamped run
for the same named campaign. This latest-result context is written to
`proposal.json` as `previous_result` and includes:

- latest run directory,
- latest status,
- latest metrics or error,
- previous proposal path,
- summary CSV path when available,
- recent logbook text.

The proposal reason combines that latest-result context with the campaign
config's `agent.reason`. This keeps the attempt reproducible even while the
range proposal itself remains config-driven.

## LLM Prompts And Polling

The shared prompt templates live in:

- [`../configs/campaigns/prompts/nodefield_campaign_proposal.md`](../configs/campaigns/prompts/nodefield_campaign_proposal.md)
- [`../configs/campaigns/prompts/nodefield_campaign_logbook.md`](../configs/campaigns/prompts/nodefield_campaign_logbook.md)

Campaign configs reference them under `agent.prompts`:

```yaml
agent:
  prompts:
    proposal: configs/campaigns/prompts/nodefield_campaign_proposal.md
    logbook: configs/campaigns/prompts/nodefield_campaign_logbook.md
```

The controller includes those prompt files, the latest metrics, the latest
campaign state, the resolved campaign config, and the recent logbook tail in the
OpenAI decision request. The resolved prompt paths are also recorded in each
run's `proposal.json`.

Polling cadence is configured per named campaign under `runner.poll_seconds`:

```yaml
runner:
  config_path: notebooks/configs/artificial_graph_hyperparameter_optimization.yaml
  poll_seconds: 1800
```

Current defaults are:

- small campaigns: `1800` seconds, 30 minutes
- large campaigns: `3600` seconds, 1 hour

`status` prints the resolved poll interval, campaign-level state, active child
PID/run, child log path, latest metrics, discovered loss PDFs, and the latest
decision/error.

### `range_search`

In `range_search`, the agent proposes ranges. The controller samples a small number
of exact trial patches from those ranges.

This is the default because it separates strategic exploration from concrete
execution:

- the agent says what region to explore,
- the controller deterministically samples exact candidates,
- training sees only exact resolved configs.

Example:

```yaml
agent:
  proposal_mode: range_search
  default_trial_patch_space:
    model:
      fixed:
        number_of_transformer_layers:
          type: int
          low: 1
          high: 4
        latent_embedding_dimension:
          type: choice
          values: [32, 64, 128]
```

The mini-batch size is controlled by:

```yaml
random_search:
  batch_size: 1
  random_state: 101
```

### `exact_configs`

In `exact_configs`, the agent supplies complete candidate patches directly.

This is useful for ablations, follow-up checks, or retrying known-good regions
without random sampling.

Example:

```yaml
agent:
  proposal_mode: exact_configs
  default_trial_configs:
    - model:
        fixed:
          number_of_transformer_layers: 2
    - model:
        fixed:
          number_of_transformer_layers: 3
```

Exact configs are still validated against the campaign allowlist.

## Mutable Groups

Campaign configs expose hyperparameters through mutable groups. These are
allowlist shortcuts that determine which parts of the workflow an agent may
change.

Supported groups:

```yaml
agent:
  mutable_groups:
    - architecture
    - training
    - loss_weights
    - sampling
```

The default campaigns also allow broad hyperparameter edits through explicit
paths:

```yaml
agent:
  allowed_paths:
    - model.fixed
    - model.search_space
```

This lets the agent change model/training/search-space hyperparameters while
keeping dataset, generation, and unsafe operational paths locked. In particular,
campaign proposals should not mutate:

- `dataset`
- `generation`
- `outputs`
- artifact roots
- checkpoint roots
- arbitrary filesystem paths

Those are controlled by the campaign runner.

## Fixed Dataset And Generation Campaigns

Dataset size, graph complexity, and generation settings are fixed by the named
campaign. They are not agent-mutable trial parameters. This keeps trials within
a campaign comparable and makes "small/simple" and "large/complex" results
separate experimental conditions.

The initial named campaigns are:

```text
molecules-small             100 ZINC graphs
molecules-large            1000 ZINC graphs with larger molecular graphs
artificial-graphs-small     100 artificial graphs
artificial-graphs-large    1000 artificial graphs with larger cycle/path/star units
```

The old `molecules` and `artificial-graphs` commands remain aliases for the
small campaigns. The older artificial `simple` and `complex` aliases are also
accepted for compatibility, but new configs use `small` and `large`.

Campaign configs set fixed dataset settings directly:

```yaml
dataset:
  num_graphs: 100
  min_size: 4
  max_size: 10
  random_state: 42

generation:
  n_samples: 16
  feasibility_effort: 2
  feasibility_filter: none
```

For artificial graphs, campaign-level complexity can include:

```yaml
dataset:
  num_graphs: 1000
  cycle_length: 6
  path_length: 4
  num_rays: 3
  ray_length: 2
```

To change dataset scale or complexity, create a new named campaign config rather
than allowing the agent to modify `dataset` inside a campaign run. Use the same
pattern for generation settings such as `n_samples` and `feasibility_effort`.

## Architecture Search

The campaign loop can explore architectural changes when the `architecture`
group or `model.fixed` path is enabled.

Typical architecture knobs include:

- `latent_embedding_dimension`
- `node_embedding_svd_dimension`
- `graph_embedding_svd_dimension`
- `number_of_transformer_layers`
- `transformer_attention_head_count`
- `transformer_dropout`
- `locality_horizon`
- `locality_sample_fraction`

Example:

```yaml
agent:
  default_trial_patch_space:
    model:
      fixed:
        latent_embedding_dimension:
          type: choice
          values: [32, 64, 128]
        number_of_transformer_layers:
          type: int
          low: 1
          high: 4
        transformer_attention_head_count:
          type: choice
          values: [2, 4, 8]
```

Architecture search should be used deliberately because it changes model
capacity and makes trials less directly comparable than pure loss-weight or
sampling sweeps.

## Trial Resolution

Each trial starts from the base workflow YAML:

- molecules:
  [`../notebooks/configs/zinc_molecule_hyperparameter_optimization.yaml`](../notebooks/configs/zinc_molecule_hyperparameter_optimization.yaml)
- artificial graphs:
  [`../notebooks/configs/artificial_graph_hyperparameter_optimization.yaml`](../notebooks/configs/artificial_graph_hyperparameter_optimization.yaml)

The controller then applies:

1. fixed campaign-level overrides such as `dataset`, `generation`, or `model`,
2. the sampled exact trial patch,
3. campaign-managed output paths under `artifact/`.

For entries under `model.search_space`, exact sampled values are converted into
one-point ranges:

```yaml
sampling_step_size:
  type: real
  low: 0.047
  high: 0.047
```

This keeps compatibility with the existing random-search notebook helpers while
making each campaign candidate reproducible.

## CLI

List campaigns:

```bash
python -m conditional_node_field_graph_generator.campaign_cli list
```

The `list` command prints campaign names. Use those names as arguments to
`run`, `status`, `terminate`, and `force-restart`.

Campaign `run` defaults to CPU execution so local machines with visible but
unsupported CUDA devices still work with the simple command. Use
`--device auto` or `--device cuda` only on machines where the installed PyTorch
build supports the available GPU.

Start or resume a molecule campaign loop:

```bash
./run_nodefield_campaign run molecules-small
./run_nodefield_campaign run molecules-large
```

Run one parent-loop tick and exit:

```bash
./run_nodefield_campaign run artificial-graphs-small --once
```

Start a clean new run even when the campaign state is stale or already running:

```bash
./run_nodefield_campaign force-restart artificial-graphs-large
./run_nodefield_campaign run artificial-graphs-large --force-restart
```

`force-restart` terminates the recorded child process if it is still alive,
marks an active old run as `terminated_by_force_restart`, preserves all old
artifact folders, writes the previous run pointer into the new campaign state,
and then launches a fresh timestamped run. By default it stays attached like
normal `run`, streaming bounded child-log updates until the next poll. Add
`--once` to launch the clean run and return to the shell immediately.

Dry-run one artificial graph campaign status check without launching jobs,
calling OpenAI, or mutating files:

```bash
./run_nodefield_campaign run artificial-graphs-small --dry-run
./run_nodefield_campaign run artificial-graphs-large --dry-run
```

The internal child command is available for tests and debugging, but normal use
should go through `run`:

```bash
./run_nodefield_campaign run-mini-batch artificial-graphs-small \
  --config configs/campaigns/artificial_graphs_small.yaml \
  --run-timestamp 20260625_091011 \
  --run-id debug01
```

Check status:

```bash
python -m conditional_node_field_graph_generator.campaign_cli status molecules
python -m conditional_node_field_graph_generator.campaign_cli status molecules-large
python -m conditional_node_field_graph_generator.campaign_cli status artificial-graphs
python -m conditional_node_field_graph_generator.campaign_cli status artificial-graphs-large
```

Request termination of the latest run:

```bash
python -m conditional_node_field_graph_generator.campaign_cli terminate molecules
```

Status reads the campaign-level `artifact/<domain>/<prefix>_campaign_state.json`
and the latest timestamped run state.

## Logbook Contract

After a completed run and OpenAI decision, the controller writes a marked block
to the domain logbook from the strict `logbook_markdown` field. Controller-only
mini-batch entries use the same readable structure:

- one plain-English paragraph explaining how the run went,
- a compact Markdown metrics table,
- one plain-English paragraph explaining what to try next and why,
- a deterministic `Files to inspect` section with links to `proposal.json`,
  configs, logs, metrics, loss PDFs, and `agent_decision.json` when present.

Long absolute paths should not appear in the narrative text; they belong in the
linked `Files to inspect` section.

The markers allow the same run block to be upserted if a run is retried or
updated:

```text
<!-- nodefield-campaign:<run-id>:begin -->
...
<!-- nodefield-campaign:<run-id>:end -->
```

## Practical Guidance

Use `range_search` when the next step is exploratory. The default `batch_size`
is `1`, so the campaign can react after every completed trial.

Use `exact_configs` when the next step is confirmatory, such as rechecking a
promising configuration or running a controlled ablation.

Expose broad model hyperparameter paths when iterating locally, but keep dataset,
generation, and operational paths locked. The current campaign design allows
broad model, training, loss-weight, and sampling changes without allowing
proposals to change dataset/generation conditions, redirect outputs, or overwrite
unrelated files.
