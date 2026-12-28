# Architecture

NodeField constructs a graph from a vector that describes the desired outcome.
It learns to propose its parts jointly, turn them into a discrete graph, and
check whether the result satisfies the original request. These responsibilities
are deliberately separated so that the graphical representation, conditioning
semantics, feasibility knowledge and external objective can change independently.

For the motivation behind this design, see [From Intention to Structure](01_philosophy.md).
For runnable examples, see the [five maintained notebooks](../notebooks/README.md)
and the [API reference](03_api.md).

**Reading map**

- [Overview and study configuration](#shared-pipeline)
- [Node features](#node-representation) and [inventory](#request-planner-and-inventory)
- [Joint field](#joint-node-field) and [context reconstruction](#context-reconstruction-and-latent-feedback)
- [Graph head](#typed-graph-head) and [MILP decoder](#connected-discrete-decoder-milp)
- [Feasibility and repair](#feasibility-aware-decoding), [graph feedback](#actual-graph-feedback), and [sampling](#sampling-selection-and-deduplication)
- [Imitation](#training-objective) and [experimental learning](#learning-from-imitation-and-experimentation)
- [Oracle optimization](#oracle-driven-optimization) and [public interface](#public-façade-contracts-and-persistence)

## Shared pipeline

There are two complementary flows. During fitting, observed graphs provide
node representations, graph targets and conditioning vectors. During generation,
only the requested condition and the fitted components are available; the actual
reference graph is neither needed nor consulted.

```mermaid
flowchart TD
    Q[Requested condition] --> I[Request planner]
    Q --> A[Joint regression anchor + noise]
    I --> A
    A --> F[Equivariant conditional flow]
    Q --> F
    I --> F
    F --> R[Context reconstruction / correction]
    Q --> R
    R --> H[Typed graph head]
    Q --> H
    H --> D[Connected discrete decoder]
    I --> D
    D --> V{Structural feasibility enabled?}
    V -->|Pass or disabled| C[Actual graph feedback]
    V -->|Fail| P[Optional node-local repair]
    Q --> P
    P -->|Pass| C
    P -->|Fail or budget exhausted| X[Reject / resample]
    Q --> C
    C --> G[Rank and deduplicate]
    G --> R2[Optional feasible conditioning refinement]
    R2 --> OUT[Return distinct graphs]
```

The rest of this document describes each module in the order of the data flow,
followed by the learning and optimization controllers. Each section begins with
the core idea, then explains the interface and implementation.

## Configurable study and notebook boundary

**Concept.** A study specifies what a graph means for a particular application.
It supplies the model with numeric conditions, node features, label vocabularies
and structural knowledge without telling the generator how to construct a
particular kind of graph.

**Details.**

- **Inputs:** a repeatable train/validation/test corpus, graph conversion and
  conditioning providers, node representation, inventory and feasibility settings.
- **Outputs:** a configured, fitted representation, request planner, reverse
  context estimator, and decoder; encoded examples and a `NodeField` instance
  ready for neural training.
- `GraphAdapter` implements common preparation. A condition provider may compute
  a descriptor on any graph (`NSPPKCondition`) or retrieve an opaque vector
  associated with an observed graph (`MetadataCondition`).
- Vocabulary, representation, reverse-map mode, exact-count callback and
  decomposition operators are independent configuration choices.
- Data adapters and reporting callbacks are the only parts that need to
  understand dataset semantics. They are not part of the graph-generation algorithm.

The [molecular](../notebooks/01_train_mol.ipynb) and
[artificial](../notebooks/03_train_artificial.ipynb) notebooks differ only in these
choices and in the training budget:

| Independent parameter | ZINC example | Artificial example |
|---|---|---|
| Data and conversion | SMILES to labeled graph | Synthetic graph corpus |
| Condition | Observed NSPPK descriptor | Opaque structural-parameter vector |
| Node representation | Rooted NSPPK | AbstractGraph structural decomposition |
| Scaling | Standard | Min-max |
| Context reconstruction | Exact sum | Nonlinear learned readout |
| Actual-graph feedback | Direct observed condition | Learned condition readout |
| Inventory | Supplied total node/edge counts; learned categories | Learned totals and categories |
| Feasibility | Labeled neighborhoods, rings and paths | Unlabeled structural fragments |
| Independent reporting | RDKit and actual descriptor discrepancy | Artificial grammar error |
| Default field | Anchored flow (Euler 4, temperature 1.0) | Anchored flow (Euler 4, temperature 0.25) |
| Graph head adaptation | Half real, half fresh sampled embeddings | Half real, half fresh sampled embeddings |
| Independent preference verifier | Actual descriptor error | Actual structural grammar error |

**Implementation:** [graph study](../src/nodefield/graph_adapter.py),
[preparation](../src/nodefield/training/prepare.py), and
[domain callbacks](../src/nodefield/domains/molecular/study.py).

## Node representation

**Concept.** A node embedding describes a node in its structural surroundings,
not merely its label or position in an adjacency matrix. The chosen
representation determines what structural distinctions the generator can learn.
It is also the language through which the system interprets a constructed graph.

**Details.**

- **Inputs:** an observed or generated graph.
- **Outputs:** one feature vector per base node, in the same order as the
  graph's nodes; training additionally uses node labels and typed adjacency.
- The feature transformer is fitted on training graphs, then reused unchanged
  for validation, generation feedback and experimental measurements.
- Raw sparse features are compressed with fitted truncated SVD projections
  and scaled. Padding and masks align variable-size graphs in a batch.
- The node feature space and condition space need not have the same
  dimensionality or meaning. They are connected through context reconstruction.

### Molecular node representation

Rooted NSPPK counts features of pairs of neighborhoods and their connecting
structure around each root. Summing the rooted count vectors recovers the
compatible graph-level NSPPK descriptor. The current NSPPK route computes one
raw vector per node, then fits two linear projections: one on individual node
rows and one on graph-level sums. The former preserves local distinctions;
the latter preserves the additive identity useful for exact context reconstruction.

Both blocks are concatenated and scaled. The exact sum is imposed only on
the additive block in `sum` mode. With standard scaling, the projected
graph condition must be centered by the number of nodes times the fitted
node mean before dividing by the fitted scale. This maintains the identity
even when graph size changes. The raw conditioning descriptor is unchanged.

### Generic additive node conditions

The NSPPK sum is not a requirement of the architecture. If the requested
condition is the sum of an arbitrary node transformer's raw vectors, use
`NodeSumCondition(transformer)` with that same transformer as the node
representation and `context_mode="sum"`. Two fitted SVD projections (one on
node rows, one on graph sums) preserve an exact additive block in the same way
as NSPPK. Feature standardization is accounted for using the node count.
The adapter verifies the raw sum identity before fitting and can compute
the condition and node projections from the same raw feature extraction pass.

The conditioning provider can instead be arbitrary and unknown to NodeField;
a learned linear or nonlinear readout handles that general case. Explicit
exact-size callbacks are optional, not assumed for arbitrary node sums.

### Long-range node-pair anchors

`DistancePairNodeTransformer` decorates any node transformer with participation
counts of endpoint pairs at shortest-path distances 1 through a configurable
cutoff, or a configurable set of inclusive distance intervals. Each unordered
pair contributes to both endpoints. Distance has an explicit feature block:
the induced subgraph of two nonadjacent vertices would otherwise hash
identically at distances two and six. The AbstractGraph operator variant
composes `combination(number_of_elements=(2,2),distance=(lo,hi))` with
`node()`, preserving endpoint labels and adjacent bond labels; its optimized
implementation materializes the combination over the full range once and
assigns each pair to the appropriate interval block. For example, six
multiscale blocks can be 1, 2, 3, 4, 5–7 and 8–12. Endpoints may
encode labels, degree, a labeled/unlabeled neighborhood signature, or a
sum of remote abstract-fragment participation in each distance shell. The
features are permutation-equivariant and remain compatible with the additive
`NodeSumCondition`. A `BlockTruncatedSVD` projection can reserve part of the
latent budget for the pair block instead of fitting a joint projection.

The default **distance auxiliary objective** teaches the existing
typed head to predict capped shortest-path classes of every active unordered
node pair, from the same pairwise head activations. It supplies a global
topological training signal in addition to the ordinary edge/label/degree
losses; the field receives this loss through its frozen head during training.
The default weight is 0.7, with classes 1–6 and one farther/disconnected
class; setting the weight to zero disables this training objective.
Distance scores are not used to rewire generated graphs. An optional,
non-default probability fusion
combines edge-existence logits with the distance-one logits without modifying
the generic MILP decoder.

### Structural expertise as a representation prior

A domain expert can instead supply an `AbstractGraphNodeTransformer` or use an
unlabeled structural encoder. A decomposition defines meaningful objects
such as ego neighborhoods, degree patterns, cycles and unions of shortest
paths. The resulting vectors encode node participation in those objects.

This is how domain knowledge is injected: not by specifying a graph generator,
but by selecting a richer structural language. A learned reverse context map
can then predict any paired conditioning vector, even one whose computation is
unknown. For example, artificial graph parameters need not be reconstructed by
analytically counting components in each generated graph.

**Implementation:** [rooted NSPPK](../src/nodefield/representation/rooted_nsppk.py),
[AbstractGraph node encoder](../src/nodefield/representation/abstract_structure_nodes.py),
and [graph study](../src/nodefield/graph_adapter.py).

## Request planner and inventory

**Concept.** Before constructing the parts, the model needs to know roughly how
many parts there should be and, optionally, how many of each kind. The inventory
estimator predicts these quantities from the intended condition.

**Details.**

- **Input:** the requested condition vector.
- **Output:** a `RequestPlan` containing node count, edge count, optional
  node/edge-category histograms and the exact additive goal when applicable.
- A regularized regression learns counts from paired training graphs.
  Small condition vectors can use polynomial features; high-dimensional
  vectors use regularized linear regression.
- Predicted counts are rounded and constrained to the model's capacity and
  the range permitting a connected simple graph. Category counts are rounded
  to nonnegative integers that sum to the corresponding total.
- If the external condition reliably supplies exact totals, an explicit
  count callback can replace the learned total predictions. This is the
  conventional molecular NSPPK configuration; the artificial configuration
  learns counts without knowing parameter semantics.
- During training the actual graph sizes are used; prediction errors in the
  planner are not treated as ground truth. Category inventories may be
  enforced, learned but not enforced, or omitted. Automatic enforcement
  uses evidence of stable repeated-condition inventories.

The inventory constrains possible constructions but does not specify topology,
motif placement or chemical rules.

**Implementation:** [learned request planner](../src/nodefield/generation/learned_request.py),
[integer category allocation](../src/nodefield/generation/learned_inventory.py),
and `GraphRequestPlanner` in the [graph study](../src/nodefield/graph_adapter.py).

## Joint node field

**Concept.** Individual nodes are proposed together so that every candidate
node is informed by all the other candidate nodes and by the global condition.
A graph has no intrinsic ordering; a joint field avoids making its construction
depend on an arbitrary serialization.

**Details.**

- **Inputs:** the scaled condition, total node/edge counts, optional category
  inventory and active-node mask. The regression field also has learned
  slot coordinates; the default anchored flow starts from a random assignment
  of those fitted centers plus exchangeable noise.
- **Outputs:** an unordered matrix of proposed node embeddings, one row per
  requested node.
- In the **regression** field, a condition MLP combines the condition with normalized inventory, size
  and additive-goal information. Its output is broadcast to learned slots,
  along with optional slot-category embeddings.
- A Transformer encoder allows the active slots to exchange information
  through self-attention. A shared output MLP maps them to the fitted node
  representation coordinates. Inactive slots are masked.
- Training aligns the proposed and observed node sets using Hungarian matching
  before measuring their discrepancy. Matching also reorders the target
  labels and adjacency consistently. There is no target node order to predict.
- Generation can introduce dropout or latent noise to produce different
  candidate node sets from the same requested condition. Exact-sum mode
  applies an affine projection to the additive coordinates.

### Conditional flow matching: stochastic joint node generation

The default notebook field learns a transport from a random node set to a
distribution of jointly coherent node sets. A condition can specify several
valid graphs; a squared-error point predictor may average incompatible
solutions while still satisfying their shared context. Flow matching learns
local motion along stochastic paths rather than directly averaging complete
target sets.

- Sample a Gaussian noise set using diagonal statistics fitted only on
  training embeddings. Optionally, a fitted linear request-to-mean readout
  centers the particles around the expected graph-average embedding and
  estimates residual scales. Both are exchangeable particle sources; neither
  sees reference nodes during generation. A typed conditional source can
  add exchangeable category-specific offsets and noise scales when
  category inventories are informative. The default anchored source
  instead perturbs a frozen fitted joint field and randomly assigns its
  centers to particles within each slot category, using independent
  assignment keys. The initial set has the requested population and
  optional slot categories.
- Pair noise particles to observed nodes by optimal within-graph Hungarian
  assignment, in scaled embedding coordinates. This defines a straight
  interpolation between two unordered sets; it is not minibatch OT between
  distinct graphs.
- At a uniformly sampled time, the model predicts the constant target
  velocity from the interpolated node states, condition, inventory and time.
  Shared per-node projections and self-attention have **no absolute position
  embeddings**. Permuting particles, their categories and mask permutes their
  velocities identically.
- By default each training update evaluates the velocity network once,
  without numerical ODE unrolling. The shared typed-graph and reverse-context
  losses supervise the one-step terminal estimate. Optional differentiable
  rollout supervision instead also starts from the inference prior and
  integrates a short trajectory; it can supervise the resulting node set
  or just its reconstructed conditioning vector. The ordinary flow-matching
  objective remains active. Both rollout weights default to zero.
- At generation, integrate the learned velocities jointly with configurable
  Euler (one evaluation per step) or Heun (two). All graphs of the same active
  size are sampled in parallel tensor batches; adjacent sizes may share
  a padded batch when at least 80% of its quadratic attention capacity
  is active. Request, slot and integration-time embeddings are cached
  inside the integration loop.
- For exact-sum conditioning, project the initial state onto the affine
  constraint and every velocity onto its zero-sum tangent space. This
  maintains the requested sum at every integration step. The learned
  reverse readout still performs final latent correction in its configured
  coordinates. The graph head and discrete MILP use the final node set
  unchanged.

The flow is stochastic even in evaluation mode: an independent noise draw
rather than small dropout perturbations determines the sample. Its
representation, inventory adapter, graph head and decoder are identical
to the regression field. Training may still fail to learn a useful
distribution; compare the two using matched held-out tests, not latent
conditioning error alone.

### Default fitting schedule

1. Fit the ordinary joint point field and typed graph head (`model.fit`).
   Molecular training uses real graphs. Artificial training can additionally
   use measured graded perturbations, retaining all pristine examples. The
   optional interleaved feasibility readout is trained on actual decoded
   alternatives during the point-field stage, and its predicted risk supplies
   a differentiable penalty on field updates.
2. Freeze the fitted point field as the conditional anchor. Fit only the
   equivariant flow (`model.fit_flow`); the default adds up to 1,600 field
   updates with anchor noise 0.5, and uses four Euler evaluations at inference.
   Experimental feasibility learning is not refreshed in this stage.
3. Freeze the field and adapt the typed graph head with
   `model.fit_decoder`: 400 updates on a balanced mixture of real and
   inference-style sampled node states, refreshing up to 2,048 training
   examples every 100 updates without resetting the optimizer. Hungarian
   alignment supplies imitation targets.
4. Generate bounded counterfactual node states and decode them. Evaluate
   their actual graph-level condition error and retain improvements without
   increasing learned support violations. Learn a soft preference between
   the original and improved graph at the same original node state, alongside
   imitation and a trust penalty. The default adds up to 200 decoder updates.
   The field remains frozen throughout steps 3–4: preference gradients update
   only the typed graph head. This is learning from experimentation, not
   differentiating through the MILP or assimilating corrected node sets into
   the field.
   Independent validation can retain the pre-preference head if no improvement
   is observed. For opaque conditions supply an independent error callback;
   without one, skip verified preferences.

The two training notebooks select this schedule by default. Generation
loads the fitted field and head together; it does not train again. Compared
with equally adapted direct regression, the molecular version improved raw
RDKit validity; the artificial comparison is mixed and novel conditions
remain difficult. See [the matched flow study](experiments/conditional_flow.md).
The direct and pure-flow variants remain available for controlled comparisons.

This module follows the simulation-free conditional velocity regression idea
of [Lipman et al., Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
and the coupling perspective of [Tong et al., Improving and Generalizing
Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482).
The within-set assignment and affine constraint are NodeField-specific design
choices.

**Implementation:** [conditional flow field](../src/nodefield/generation/conditional_flow.py).

### Why a joint field

The earlier sequential proposal and end-to-end autoregressive experiments
did not establish an advantage over direct joint generation. They have been
retired, with results preserved in the [component ablation](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/component_ablation/README.md)
and [gradient-flow study](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/end_to_end_proposal/README.md).
An autoregressive model remains a future possibility for an intrinsically
ordered domain, rather than a requirement for graphs.

**Implementation:** [joint field](../src/nodefield/generation/joint_set.py),
[batched proposal generation](../src/nodefield/generation/joint_generation.py),
and [node matching](../src/nodefield/training/node_matching.py).

## Context reconstruction and latent feedback

**Concept.** Producing individually plausible nodes is insufficient: taken
together they must express the requested intention. A reverse readout estimates
the intended condition from the proposed set, so its discrepancy provides a
global correction signal before the graph has even been constructed.

**Details.**

- **Inputs:** the unordered node embeddings and active-node mask; the requested
  condition is supplied separately as the target, not as a readout input.
- **Outputs:** reconstructed conditioning coordinates, a normalized
  discrepancy, and optionally corrected node embeddings.
- Three interchangeable modes are supported:

| Mode | Reverse mapping | Correction |
|---|---|---|
| `sum` | Known sum over additive node coordinates | Exact affine projection distributing the residual across active nodes |
| `linear` | Fitted affine map of pooled node features and count | Bounded differentiable condition projection |
| `nonlinear` | Learned permutation-invariant set network | Bounded differentiable condition projection |

- The nonlinear estimator uses a shared input MLP, optional self-attention
  without positional embeddings, masked mean, standard deviation, maximum
  and log-count pooling, followed by an output MLP. This permits interactions
  and nonlinear readouts beyond a sum.
- Learned readouts are trained on paired real node sets and observed condition
  vectors, normalized for the scale of the target coordinates. Their parameters
  are frozen when supervising the generator; the context loss is differentiable
  with respect to generated nodes.
- At inference the node vectors can be corrected while holding the readout
  fixed. For small condition vectors the method uses a damped, minimum-change
  projection; for high-dimensional conditions it uses bounded first-order
  updates that reduce error without forming a dense Jacobian.

Latent agreement is not proof that a realizable graph exists. Later actual-graph
feedback checks a different object: the reconstructed discrete graph.

**Implementation:** [context reconstruction](../src/nodefield/context/context_reconstruction.py),
[nonlinear readout](../src/nodefield/context/node_set_condition.py), and
[projection](../src/nodefield/context/condition_projection.py).

## Typed graph head

**Concept.** A set of node embeddings is not yet a graph. The graph head interprets
those embeddings as a distribution over node categories, node degrees and typed
connections. It provides the discrete decoder with learned preferences rather
than hand-coded graph-construction rules.

**Details.**

- **Inputs:** the proposed node embeddings, scaled condition and active mask.
- **Outputs:** node-category probabilities, expected node degrees and a
  probability distribution over no-edge and each possible edge category for
  every unordered pair.
- A conditional Transformer contextualizes the node embeddings. Shared
  prediction heads estimate node category and degree.
- Symmetric pair features use the sum, absolute difference and elementwise
  product of the two contextualized vectors. An MLP predicts edge existence
  and, separately, edge type conditional on existence.
- The probability of a typed edge is its existence probability times its
  conditional type probability. The probability of no edge is one minus
  the existence probability.
- The head learns from real labeled adjacency matrices, with losses for
  node categories, degrees, edge existence, edge types and agreement
  between degree predictions and edge probabilities.
- Only the upper triangle is evaluated; pair scores are symmetric, and
  optional factoring/chunking reduces pair-activation memory. The number
  of candidate pairs still grows quadratically with graph size.

**Implementation:** [typed graph head](../src/nodefield/reconstruction/typed_graph_head.py).

## Connected discrete decoder (MILP)

**Concept.** The graph head predicts probabilities, but independently taking
the most likely edges could produce a disconnected graph or the wrong number
of connections. The decoder chooses a globally consistent graph that best
respects those learned probabilities and the requested inventory.

**Details.**

- **Inputs:** the `NodeProposal` containing node and pair probabilities,
  degrees, counts and optional category inventories.
- **Outputs:** a concrete labeled, connected graph, plus diagnostics such as
  the number of MILP calls and whether a fallback was used.
- Node types are selected by maximum probability, or by optimal assignment
  to a specified node-category histogram.
- The mixed-integer linear program (MILP) has one binary decision per
  unordered node pair. It chooses which pairs to connect. Its objective
  rewards the log-odds of the most likely typed edge relative to no edge and
  penalizes absolute deviation from the expected node degrees (default
  degree weight 0.5).
- Hard constraints enforce the requested edge count, no self-loops or parallel
  edges, at least one incident edge per node in nontrivial graphs, and global
  connectivity. The sparse solver iteratively adds connectivity cuts for
  disconnected intermediate solutions.
- Edge types initially take their most likely category. If an edge-category
  histogram is enforced, optimal assignment allocates those categories
  to the selected edge set. Optional pair-group counts exist in the
  lower-level solver but are not imposed by the standard generic decoder.
- If the time/iteration budget is exhausted, a maximum spanning tree plus
  the highest-probability remaining edges provides a connected graph with
  exactly the requested edge count. It does not optimize the degree penalty.

This module knows no molecular valence rules, artificial graph grammar or
reference graph. The historical chemistry-specific MILP jointly chose bond
types and imposed valence constraints, with optional bond and neighbor
inventory penalties. It is preserved only in the historical research tag, not in the current package.
Both active domains use `GenericTypedDecoder`.

**Implementation:** [generic typed reconstruction](../src/nodefield/reconstruction/typed_reconstruction.py),
[sparse connected MILP](../src/nodefield/reconstruction/connected_milp.py), and
[connected fallback](../src/nodefield/reconstruction/direct_graph_decoder.py).

## Feasibility-aware decoding

A graph can be connected, have exactly the requested counts and still contain
structures that are implausible in the domain. Feasibility-aware decoding separates
that determination from probabilistic graph construction. It uses observed
structural fragments instead of hard-coded chemistry or grammar rules.

### Structural feasibility estimator

**Concept.** Learn the vocabulary of structures that occur in real graphs.
When a constructed graph contains an unfamiliar structure, identify where
it occurs rather than treating the whole graph as an undifferentiated failure.

**Details.**

- **Inputs:** decompositions of observed training graphs, and subsequently
  actual candidate graphs.
- **Outputs:** a Boolean supported/unsupported decision, counts of violations
  per decomposition and counts localized at individual base nodes.
- Each named decomposition learns positive support for its structural
  feature buckets. A graph is supported if every selected estimator accepts
  its features; there is no probability threshold.
- Example molecular decompositions include labeled radius-1 neighborhoods,
  labeled cycles, aromatic fragments, unlabeled radius-2 neighborhoods,
  overlapping cycles and labeled three-edge paths. The path decomposition
  detects unsupported bond sequences without specifying a chemical rule.
- Artificial examples use a configurable structural decomposition without
  semantic node or edge labels. The estimator is fitted only on the
  training split and remains fixed.
- Per-node counts are obtained from the same feature rows as the graph-level
  estimator. Summing them recovers the global count. Graphs may still be
  false positives or false negatives because training support is finite.

**Implementation:** [graph-support fitting](../src/nodefield/representation/graph_support.py)
and [structural feasibility](../src/nodefield/representation/structural_feasibility.py).

### Node-local feasibility repair

**Concept.** Instead of discarding every failed graph, use the localized
violations to identify promising places to modify it. The generator and
decoder remain unchanged; the search improves the particular candidate.

**Details.**

- **Inputs:** a rejected decoded graph, the requested condition, per-node
  violation counts, an actual-graph fidelity scorer and a search budget.
- **Outputs:** a repaired graph that passes the learned Boolean check, or
  a failed repair and its cost.
- The search proposes edge relocations, endpoint exchanges and edge-type
  changes. It preferentially explores edits touching violating nodes,
  with random exploration to avoid a purely greedy neighborhood.
- Moves preserve connectivity, node labels, node and edge counts, and any
  enforced edge-category inventory. Candidates are ranked by conditioning
  discrepancy plus normalized structural violations.
- An accepted result must pass the original Boolean estimator and cannot
  increase the initial conditioning discrepancy by more than 0.025. This
  is a fidelity guard, not a relaxed feasibility threshold.
- Repair stops after the first successful scored batch or on exhaustion
  of its edit budget. Failed candidates can be replaced by new proposals,
  within the independent generation attempt cap.

The standard generation notebooks enable bounded repair (24 scored edits per
rejected artificial graph; 96 per rejected molecule). A zero budget reduces
this to Boolean rejection sampling.

### Conditioning refinement after feasibility

Once a candidate passes support, a separate optional search uses the same
generic edits to minimize the discrepancy between the requested condition
and the condition recomputed on the actual edited graph. This also applies
to initially feasible graphs, not only repaired ones. Each new search parent
must strictly improve its parent's discrepancy and pass Boolean support when enabled.
The independent budget counts examined graphs, including rejected edits.
It operates only on selected outputs rather than every oversampled proposal;
the original is retained when no improvement is found or when the edited
graph would duplicate another output. The maintained generation notebooks
expose an independent 24-edit refinement budget and on/off switch;
the core API defaults to zero for explicit cost control. No neural weights
or feasibility estimates change.

A paired smoke check on one held-out ZINC condition (three samples, same
model and seed) improved two graphs and retained the third: mean measured
conditioning discrepancy fell from 0.242 to 0.224 (7.4%), with 72 extra scored
edits and all three remaining distinct and supported. CPU wall time was
17.4 versus 19.6 seconds. This confirms the mechanism, not a population-level
effect size.

RDKit validity is reported independently
after generation; it is not a construction, repair, or acceptance predicate
in the current shared generator.

**Evidence:** in a historical matched molecular search benchmark, node-local
guidance passed 243/256 requests versus 231/256 using global violation counts
and 185/256 using Boolean-only feedback. That benchmark used the historical
chemically constrained decoder. A small follow-up with the unrestricted decoder
recovered 2/24 and 11/24 at budgets 24 and 96, respectively, under the earlier
chemical validation gate. These results establish the mechanism, not a general
quality or efficiency advantage.

**Implementation:** [inference repair](../src/nodefield/generation/feasibility_repair.py)
and [guided graph search](../src/nodefield/training/feasibility_exploration.py).
See [API and accounting](03_api.md#optional-node-local-feasibility-repair-at-generation-time).

## Actual-graph feedback

**Concept.** After construction, inspect the graph itself rather than trusting
the node proposal. Re-embedding a real graph closes the feedback loop between
the original intention and the structure that actually emerged.

**Details.**

- **Inputs:** the requested condition and one or more actual decoded graphs.
- **Outputs:** a discrepancy for each graph, used for ranking, the fidelity term of feasibility repair.
- **Direct feedback** recomputes an observable graph condition (such as
  NSPPK) and compares it with the request.
- **Learned feedback** embeds the actual graph's nodes, applies the fitted
  set-to-context readout, and compares the reconstructed condition.
- **Hybrid feedback** combines the two when both are available; the scorer
  is a composition of separate feedback terms.
- A learned observer is an approximation, not an independent oracle. Its
  error may be low on a graph that does not actually satisfy an opaque
  conditioning request. Independent evaluation, such as an artificial
  grammar error, remains necessary to measure genuine quality.
**Implementation:** [feedback terms](../src/nodefield/context/condition_feedback.py)
and [re-embedding scorer](../src/nodefield/reconstruction/pipeline_feedback.py).

## Sampling, selection and deduplication

**Concept.** A single condition can describe many different graphs. Sample
alternative constructions, retain feasible candidates, and return a bounded
number of distinct graphs that match the request as closely as possible.

**Details.**

- **Inputs:** one or more requested conditions, sample and proposal budgets,
  optional filters, scorer and repair settings.
- **Outputs:** realized candidates, also reporting considered proposals,
  rejected or repaired candidates and duplicate counts.
- Candidate proposals may be decoded in batches. Their support decisions
  and actual-graph scores determine which can enter the returned set.
- Exact typed-graph isomorphism deduplication uses a graph-hash bucket followed
  by an exact comparison; a node ordering is not a graph identity.
- Raw generation attempts and per-candidate repair evaluations are separate
  limits. If the budget cannot deliver the requested number of supported
  distinct graphs, return fewer rather than relaxing the filter silently.

**Implementation:** [sampling controller](../src/nodefield/generation/sampling.py),
[feasibility repair](../src/nodefield/generation/feasibility_repair.py) and
[generic graph identity](../src/nodefield/optimization/spaces.py).

## Training objective

**Concept.** Learning by imitation teaches the system how observed graphs
are made. The graph head learns how to interpret meaningful node representations;
the node field then learns to generate representations that both resemble the
observed node set and support a faithful graph reconstruction.

**Details.**

- **Inputs:** encoded batches of real graph conditions, node embeddings,
  labels and adjacency, with an independent validation partition.
- **Outputs:** fitted head and node field, loss history and best validation
  checkpoint.
- The typed head is first trained using real node embeddings and graph
  targets. It is then frozen while the joint field is trained.
- In regression mode, the forward direction produces proposed nodes and
  Hungarian alignment matches them to the true set. In flow mode the
  base node term is the matched velocity MSE in normalized coordinates,
  and the head/context terms supervise its terminal estimate. Both use
  the same graph-balanced and weighted realization objective:

  `loss = node_loss + graph_weight * graph_loss + reverse_weight * context_loss`

- The graph-head and context losses differentiate through the generated
  node vectors, not through the discrete MILP. The known exact sum is
  enforced analytically, without needing a learned reverse-loss term.
- Heads and fields have separate configurable training budgets and validation.
  Patience counts unsuccessful checks; best parameters can be restored.
  Batching uses masks and graph-size-aware widths to avoid wasting compute
  on padded nodes.

**Implementation:** [training loop](../src/nodefield/training/fit.py),
[joint loss](../src/nodefield/training/loss.py),
[node matching](../src/nodefield/training/node_matching.py) and
[early stopping](../src/nodefield/training/early_stopping.py).

## Learning from imitation and experimentation

**Concept.** Imitation reproduces the knowledge already available in observed
graphs. Experimentation tests a hypothesis by constructing alternatives and
evaluating them. A verified discovery can become a learning example, so the
system may improve future proposals instead of repeating the same correction.

**Details.**

There are several complementary mechanisms. Interleaved feasibility
supervision updates the point field; decoder adaptation and verified
preferences update the head after the field is frozen. Explicit experimental
assimilation is another, optional field-learning procedure. These mechanisms
have different targets and should be evaluated separately.

### Experimental discovery and assimilation

`NodeField.learn_from_experiments()` takes training-side hypotheses such as a
newly interpolated or displaced conditioning vector. It generates alternatives
and refines actual graphs, then uses a configured objective or independent
verifier to evaluate them. Selected feasible improvements are re-encoded and
distilled under their original requested condition. Real imitation examples
remain present in training batches. The representation, planner, head and
context estimator are held fixed while the node field learns from the selected
discoveries.

Interpolation and near-neighbor displacement are available as hypothesis
proposal utilities; ordinary `fit()` does not automatically generate new
conditions using them. Correcting an existing proposal is not evidence that
the learner has improved, particularly when an original training graph
already supplies stronger supervision.

**Implementation:** [experimental learning](../src/nodefield/training/experimental_learning.py),
[teacher](../src/nodefield/training/experimental_learning_teacher.py),
[student](../src/nodefield/training/experimental_learning_student.py), and
[condition exploration](../src/nodefield/training/condition_exploration.py).

### Interleaved feasibility learning

The fixed structural feasibility estimator can provide dense node-local error
information from decoded outputs. An optional differentiable readout learns to
predict these measured violations from generated node embeddings. It is
periodically updated using fresh decoded proposals and replay; when used to
train the node field, the readout itself is frozen. A weighted predicted-risk
penalty augments the imitation objective while conditioning fidelity remains
active.

Both maintained training notebooks enable this option. Their ordinary
interleaved loop samples conditions from training batches after a warm-up;
it is distinct from the explicit interpolation/displacement experiments.
The added benefit over matched continued imitation remains inconclusive.
Node-local inference repair has clearer supporting evidence and does not
require learning the differentiable readout.

**Implementation:** [feasibility learning](../src/nodefield/training/feasibility_learning.py).
See [experimental learning](04_experimental_learning.md) for hypotheses,
controlled results and limitations.

### Graded counterexamples

Artificial training can extend the pristine corpus with locally perturbed
graphs, each remeasured in the same conditioning vocabulary and given
per-parameter structural quality scores. The positive-support estimator
still sees only pristine graphs. Unlike post-field preferences, this alters
the data used to fit the field and decoder themselves. The [10K + 30K
study](experiments/quality_scaling.md) found a 17% lower held-out best-of-eight
grammar error when keeping the same positives and increasing the training
budget; replacing positives under a fixed-total budget was detrimental.
The quality-control effect is measurable, but a stronger response attributable
to augmentation is not established. Molecular training currently does not use
this graded perturbation corpus.

## Oracle-driven optimization

**Concept.** Conditional construction produces a graph matching a requested
description. Optimization instead seeks graphs that receive a high or low
score from an external oracle, even when no target conditioning vector is
known. The fitted generative model supplies proposals, not the objective.

**Details.**

- **Inputs:** starting graphs, a scalar external oracle, a finite query budget
  and optional search settings.
- **Outputs:** the best oracle-scored graph, evaluated archive, convergence
  history and cost statistics.
- An adaptive search combines generic graph edits around good observed
  candidates with periodic proposals from the existing conditional field.
- Candidate conditions are derived from measured graph representations:
  direct descriptors when obtainable, or the learned context readout.
  Allocation changes with search progress and stagnation.
- A surrogate can learn from actual oracle observations to screen
  candidates, but the oracle alone determines measured objective scores.
- Feasibility and graph identity checks filter proposals, while total oracle
  calls and raw proposal attempts are independently bounded. The best
  observed graph is retained even if later proposals are worse.
- Model weights remain fixed during optimization. Using discoveries to
  train the field is an additional experimental-learning decision, not
  an automatic side effect of calling `optimize`.

The older needle-search experiments are archived. The current
[needle-in-the-haystack notebook](../notebooks/05_needle_in_haystack.ipynb)
demonstrates the same public optimizer with a hidden target and withheld
nearest-neighbor benchmark.

**Implementation:** [search controller](../src/nodefield/optimization/search.py),
[generic search spaces](../src/nodefield/optimization/spaces.py),
[local proposals](../src/nodefield/optimization/local.py),
[global proposals](../src/nodefield/optimization/global_search.py), and
[surrogate](../src/nodefield/optimization/surrogate.py).
See [oracle optimization](05_optimization.md) for the algorithm and budget semantics.

## Public façade, contracts and persistence

**Concept.** `NodeField` is the single model object used by callers. It does
not reimplement each algorithm. It owns the fitted components, connects their
interfaces, and delegates training, generation, optimization and persistence
to the responsible modules.

**Details.**

- `RequestPlan`, `EncodedBatch`, `NodeProposal` and `GraphCandidate`
  define the objects passed between components. Configuration is stored
  separately in settings dataclasses.
- The public lifecycle is `fit`, `generate` / `generate_samples`,
  `optimize`, optional `learn_from_experiments`, and `save` / `load`.
- Checkpoints persist the fitted representation, planner, neural components,
  context estimator and optional support estimator together. Training and
  inference can run on different supported devices.
- Version 5 checkpoints use a distinct format marker. Older saved models
  are rejected and must be retrained. Historical code is not installed.

**Implementation:** [public façade](../src/nodefield/pipeline.py),
[contracts](../src/nodefield/contracts.py), [settings](../src/nodefield/settings.py)
and [model persistence](../src/nodefield/model_io.py).

## Code boundaries

| Package | Responsibility |
|---|---|
| `graph_adapter.py`, `training/prepare.py` | Domain-neutral representation and batch preparation |
| `domains/` | Graph conversion and runtime condition/evaluation callbacks |
| `representation/` | Fitted node features and structural support |
| `generation/` | Request planning, joint field, sampling and inference repair |
| `context/` | Context reconstruction, projection and feedback terms |
| `reconstruction/` | Typed graph head and connected solver |
| `training/` | Matching, objectives, optimization of neural weights, experimental learning |
| `optimization/` | Oracle-guided graph search with fixed model weights |
| `pipeline.py`, `contracts.py`, `settings.py`, `model_io.py` | Public façade, interfaces, configuration and model persistence |
| `notebooks/src/` | Notebook-only datasets, graph sampling, rendering, setup, reporting and benchmarks |

This division keeps the domain's structural knowledge out of the generic
construction algorithm. Historical experiment implementations and their tests
are preserved in [the archived Git revision](https://github.com/fabriziocosta/NodeField/tree/bcc8eb0bc608b22aef18fd51e9e5ddf20b688829);
measured records are archived in [experiments](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/README.md).

## Computational efficiency

NodeField batches neural proposals, caches fitted features when requested,
and uses an undirected upper triangle rather than scoring each pair twice.
When `cache_encoded=True`, training batches are now prepared once on CPU
and transferred to the requested device per iteration. This avoids repeated
inventory planning and padding, while keeping the streaming option available
for corpora that do not fit in memory. The optional `bucket_window=4` sorts
within windows of four batches by node count, reducing the number of padded
pairs without dropping examples. It is disabled by default pending a
matched training-quality comparison, because grouping changes minibatches.
In the current corpora, four-batch windows reduced padded pair slots by
8% for molecular graphs (15–18 nodes) and 33% for artificial graphs
(14–25 nodes).

For large proposal batches (64 or more), the generic decoder uses up to
four of the adapter's configured CPU workers. Neural inference and graph
validation stay in the caller, and results preserve proposal order. Small
batches and externally supplied decoders remain serial.

Structural feasibility does not need to allocate a high-dimensional feature
matrix merely to test forbidden fragments. Node-local diagnostics accumulate
the masked fragment contributions directly. The Boolean gate separately
sums each forbidden bucket before checking presence, preserving the exact
Boolean semantics; signed/nonfinite custom attributes use the reference
accumulation order. The built-in AbstractGraph
node encoder also constructs sparse COO rows in one pass; arbitrary
user-provided transformers retain their own semantics.

For graphs of at least 32 nodes, the generic MILP screens pairs using a
certified objective lower bound. A connected incumbent gives an upper
bound. The cost of a proposed pair plus the cheapest remaining edges,
together with a supporting hyperplane of the degree penalty, lower-bounds
any solution containing that pair. A pair is removed only when that bound
exceeds the incumbent objective. All incumbent edges are retained. Exact
pair-inventory constraints bypass screening, and the solver's existing
connected fallback is unchanged. This preserves the optimal objective
rather than imposing a nearest-neighbor cutoff; the usual solver time
limit and relative gap still apply.

### Measured effects (Mac, Python 3.12, December 2026)

| Operation | Before | After | Comparison |
|---|---:|---:|---|
| Molecular sample/repair profile, same 12 raw proposals | 18.18 s | 6.08 s | 3.0×; same accepted count |
| Matched 13-molecule request, MPS + CPU | 31.56 s | 10.87 s | 2.9×; same 64 proposals, 824 repair evaluations, 13 RDKit-valid graphs |
| Artificial sample/repair profile, same 12 raw proposals | 36.92 s | 19.07 s | 1.9×; same accepted count |
| Boolean support, 100 molecular graphs | 2.47 s | 0.42 s | 5.9×; identical decisions |
| Boolean support, 100 artificial graphs | 5.98 s | 1.68 s | 3.6×; identical decisions |
| AbstractGraph node features, 10–80 nodes | — | — | 2.7–5.3×; identical feature matrices |
| 128-graph molecular batch preparation (MPS) | 9.57 ms | 1.75 ms | 5.5×; identical tensors |
| 128-graph artificial batch preparation (MPS) | 8.92 ms | 1.57 ms | 5.7×; identical tensors |
| MILP, 160-node confident synthetic graphs (3 runs) | 0.195 s | 0.0061 s | 32×; ~198 of 12,720 pairs, same objective |
| Generate 100 raw molecular graphs, CPU, warm workers | 1.12 s | 0.59 s | 1.9×; identical graphs |
| Generate 100 raw artificial graphs, CPU, warm workers | 0.76 s | 0.57 s | 1.3×; identical graphs |
| Molecular sampling, 8 accepted graphs, difficult condition | 25.79 s | 17.07 s | 1.51×; same 8 graphs and 48 proposals; 1,400→1,584 scored repair edits |
| Artificial sampling, 6 accepted graphs | 62.33 s | 48.01 s | 1.30×; same 64 proposals, 2,680→2,728 scored edits |
| Needle optimizer, 384 oracle calls | 29.67 s | 7.54 s | 3.9×; same best score 0.060801 and proposal counts |

The MILP result is for confident synthetic edge probabilities, not a claim
of universal speedup or extrapolation to full molecular generation.
The batch figures measure preparation, not total training time. The raw
generation benchmark omits feasibility filtering and deduplication; cold
worker startup took 1.70 s for the molecular 100-graph request, so the
parallel advantage is chiefly in repeated or larger requests. The
paired repair checks returned precisely the same labeled graphs and
attempt counts on eight held-out queries (including failed requests).
Four independent repair processes were used for the two latest sampling timings.
Full waves can spend bounded additional work to avoid a sequential tail; every
actual repair evaluation is included in the reported counts. Model and query
were fixed, but concurrent workloads on the Mac may affect wall time.
The needle result is a repeated run on the same hidden molecule and
budget, not a population-level estimate of optimization quality.

## Reproducibility

Install the dependency revisions specified in `requirements/research.txt`.
The artifact-free smoke test and CI exercise fit and generation in both
domains. Models and validation provenance remain separate from the held-out
evaluation data. See the [API](03_api.md) for configuration and the
[notebooks](../notebooks/README.md) for current execution workflows.


### Graph-to-condition observer

An optional non-differentiable observer estimates the realized condition from
the **actual decoded graph**. `GraphConditionRegressor` uses AbstractGraph ML's
`GraphEstimator`, with an `AbstractGraphTransformer` sharing the decomposition
and hash width of the node transformer, and NodeField's native residual MLP.
The default readout has four hidden layers of width 256: a projection followed
by three residual updates with LayerNorm, GELU and 0.1 dropout, then a linear
multi-output head. Feature scaling and target standardization are fitted only
on the internal training partition; equal conditions stay together in the
internal validation split. AdamW minimizes standardized squared error with
patience and restoration of the best validation checkpoint. Sparse features
are only densified per mini-batch. Training can use Metal/CUDA; inference is
CPU-based for portability and parallel repair. A caller may explicitly inject
another estimator for controlled comparisons.
The graph features are not compressed by the field's node SVD. For an unlabeled
node encoder the observer also ignores labels and graph metadata.

`GraphAdapter(feedback="graph")` uses the trained observer's standardized
condition discrepancy for candidate ranking/repair. `feedback="graph_hybrid"`
combines it with an independently observed descriptor where available.
The differentiable context readout still acts on latent node sets; it is not
replaced by the graph-level MLP. The graph observer is fitted on a bounded
training-only sample and is stored in the model checkpoint. It may later be
refitted from independently measured actual graph/condition pairs. It is not
an independent oracle merely because it sees an actual decoded graph.

For the independent component controls and matched study design, see [component ablation](06_ablation.md).
