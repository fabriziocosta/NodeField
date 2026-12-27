# From Intention to Structure

## NodeField as an architecture of constructive intelligence

**Research white paper · 25 December 2026, revised 27 December 2026**

### Abstract

Generating a complex object is not merely a matter of producing its parts.
The parts must work together, and the object they form must realize the
intention that motivated its construction. NodeField develops this idea as
a general architecture for conditional generation. An intention is represented
by a conditioning vector; a proposal mechanism introduces candidate parts;
a collective node field organizes them in relation to one another; a decoder
constructs a realizable object; and a reverse interpretation of that object
provides feedback about the extent to which the intention has been fulfilled.
Learning proceeds along two complementary paths: imitation of observed
structures and experimentation with new intentions. The latter uses independent
evaluation of generated alternatives to select discoveries for further learning.

The other central principle is that domain knowledge should enter through an
explicit representation of structure, rather than through a proliferation of
specialized generation rules. The AbstractGraph framework supplies a way to
express such knowledge through decompositions that describe the participation
of individual nodes in meaningful structural objects. The generator can remain
agnostic about how its conditioning vector was computed.

This paper develops these principles as a coherent philosophy, using
artificial and molecular graph generation as test beds. It distinguishes the
architecture we aspire to from the mechanisms already established empirically.
The latest realization is a stochastic, permutation-equivariant conditional
vector field learned by flow matching. It treats an intention as a constraint
on a distribution of possible configurations rather than a demand for a single
average configuration. The evidence favors better structural representations
over self-distillation of partially corrected examples; stochastic refinement
and decoder adaptation offer an additional route to improvement.

## 1. Generation as the realization of an intention

Consider the difference between composing an arbitrary collection of
plausible sentences and writing an argument. Each sentence may be well formed,
yet the argument may be incoherent, may fail to support its conclusion, or
may simply be about the wrong subject. Being locally plausible is not enough.
There must also be a relationship between the individual elements, a
relationship between the elements and the whole they form, and a relationship
between that whole and the original purpose of constructing it.

The same problem arises when generating a molecule. The presence of
chemically plausible atom environments does not establish that those
environments can coexist in a valid molecule. Even a perfectly valid molecule
may fail to exhibit the requested properties. In an artificial graph, a
set of individually plausible node neighborhoods need not assemble into the
requested cycle, path and branching structure.

These examples suggest three distinct requirements:

1. **Local plausibility:** are the proposed parts compatible with what
   experience has taught the system about the domain?
2. **Collective coherence:** can those parts coexist and participate in a
   coherent, realizable structure?
3. **Fidelity to intention:** does the resulting object actually have the
   global properties that motivated its construction?

A single generative network might learn all three implicitly. NodeField's
design hypothesis is that making these distinctions explicit gives the
model separate feedback signals during training. The model can use these
signals to identify which requirement a construction fails to meet, direct
additional computation toward that failure, and learn from the outcome to
improve future constructions.

Information flows in three directions during generation. From the whole
to the parts, the target properties guide which node neighborhoods the
model proposes. Between parts, each proposed neighborhood constrains
which others can fit alongside it. From the parts back to the whole, the
model estimates the global properties implied by the proposed neighborhoods.
It then compares those estimates with the target and uses the discrepancy
to guide the next round of refinement or sampling.

## 2. Conditioning: a description of a desired state

Let a vector $q$ describe the state that we want to realize. The system is not
required to understand how $q$ was produced. It learns from paired examples of
objects and conditioning vectors.

We use *intention* to mean the target state that the generated object
should realize. The conditioning vector $q$ encodes this intention. It may
contain a molecular descriptor, four parameters describing the desired
graph structure, or a combination of several measurements. Another model
may also supply $q$ directly.

This separation is fundamental. The conditioning representation is chosen
for its ability to describe **what we want**. The node representation is
chosen for its ability to describe **what we can construct with**. There is
no reason for these two representations to have the same dimension or
meaning, or even to be computed by the same process.

An abstract intention generally specifies a class of satisfactory objects.
For example, suppose $q$ specifies a six-node cycle with two branches, each
one edge long, attached to distinct nodes on the cycle. The branches could
attach to adjacent nodes or to opposite nodes. These graphs are structurally
distinct, yet both satisfy $q$ exactly because $q$ leaves the spacing between
the attachment points unspecified.

The same ambiguity arises in molecular generation. If $q$ specifies only
the molecular formula $\mathrm{C_2H_6O}$, both ethanol ($\mathrm{CH_3{-}CH_2{-}OH}$) and dimethyl ether
($\mathrm{CH_3{-}O{-}CH_3}$) satisfy it. The formula fixes the number of atoms of each
element but leaves their connectivity open.

In both examples, even a perfect match to $q$ leaves room for variation.
The goal of conditional synthesis is to generate plausible objects that
satisfy $q$ while preserving the diversity of valid solutions.

This distinction has several implications:

- A stochastic generator should be capable of producing multiple distinct
  realizations of the same intention.
- A condition can be partially specified, noisy or situated between observed
  examples. It may even describe a state that no feasible object realizes.
- More training data can improve the learned conditional distribution and
  its coverage, but cannot remove ambiguity intrinsic to the condition.
- Exact equality of a descriptor is not necessarily identity of objects.

We should therefore retain uncertainty and diversity rather than treating
all nonidentical reconstructions as failures. The appropriate fidelity
criterion depends on what $q$ was intended to specify.

## 3. The symmetry of the object determines how we construct it

An appropriate generative mechanism should respect the structure of its
output space. When the object is a sequence, each position has meaning
relative to its predecessors and successors. An autoregressive factorization
can exploit that ordering. When the object is a graph, vertex numbering is
an arbitrary convention: permuting the vertices and their incident edges
does not change the object.

It is possible to model a set or graph by sampling elements sequentially.
However, the learner must then either discover a useful serialization or
deal with an arbitrary partial configuration at every step. Sequential
causality makes early decisions depend on incomplete information; repeated
proposal steps also cost computation. Even an exchangeable autoregressive
probability model must learn how to construct a coherent set through these
partial configurations. That is a valid mathematical approach, but it is
not necessarily the most useful inductive bias.

In our experiments the separately trained autoregressive mixture did not
beat the ordinary joint field. Allowing the graph, node and reverse-context
losses to flow through differentiable sequential sampling verified that
the gradient can teach both components, but still did not establish a
held-out improvement over joint generation. These experiments are
preserved in [Notebook 10](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/10_component_ablation.ipynb) and
[Notebook 11](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/11_end_to_end_proposal.ipynb).

The current architecture therefore generates graph node sets jointly.
The graph generator does not contain an autoregressive phase or a
serialization mechanism. A set of candidate representations is learned
from the global intention, with interactions among all candidates and a
permutation-invariant matching objective. This is both a cleaner inductive
bias and a simpler computational pipeline.

The more general philosophy is that the generative mechanism should be
chosen according to the symmetry of the object. For an intrinsically
ordered domain, an autoregressive generator may be an alternative to
the joint field, rather than an extra mandatory stage. The shared
principles of conditioning, interpretation, feedback and learning from
verified correction could remain. That sequential-domain extension is
left to future investigation; it is not part of the graph implementation.

## 4. The node field: context within the emerging whole

The central idea of a node field is that the meaning and suitability of a
part depend on the other parts with which it must coexist.

In a graph, let $Z$ be a collection of node embeddings. These embeddings
describe candidate local environments, roles or structural memberships.
They are not yet the vertices and edges of a realized graph. A field
operates on the entire collection, allowing each embedding to change in
light of the others and the original condition.

A conditioning vector commonly admits more than one realization. A point
regressor may predict an average of incompatible structures: in a simple
example, the average of two distinct two-node arrangements may lie between
both valid arrangements. More examples can help estimate the conditional
distribution, but cannot remove intrinsic ambiguity in the intention.
The constructive task is therefore to sample a coherent configuration, not
necessarily to predict its conditional mean.

NodeField uses an **anchored flow** to sample a graph in three stages.

1. **Predict a starting point.** Given the condition $q$, the requested
   graph size and any specified node categories, a trained regression
   model predicts the entire set of node embeddings jointly. This
   prediction is the *anchor*. The model's weights stay fixed while the
   flow learns to refine its predictions.
2. **Sample and refine the node embeddings.** For each new sample, NodeField
   randomly assigns the predicted embeddings to nodes within each category
   and adds fresh noise. This gives the flow a different starting set
   $Z(0)$ each time, even for the same request. The flow then updates all
   embeddings together according to the learned velocity field $V$.

   $\frac{dZ}{dt} = V(Z(t), t, q)$

   At each step, $V$ determines how each embedding should change given the
   current set $Z(t)$, the time $t$ and the original condition $q$. A change
   to one embedding can therefore influence how the others move at the
   next step.
3. **Construct the graph.** The decoder uses the final embeddings to
   predict node labels and edges. It first learns from embeddings extracted
   from real graphs. Once the flow is trained, we freeze it and continue
   training the decoder on an equal mix of real and flow-generated
   embeddings. This lets the decoder learn to handle the kinds of inputs
   it will receive during generation.

The order in which we list the nodes is arbitrary. The Transformer that
computes $V$ therefore ignores each node's position in the list. Suppose
we swap the first and third entries, moving each node's embedding, category
and mask together. The first and third velocity predictions swap places
too. Each node still receives exactly the same update.

During training, **flow matching** teaches the Transformer how to move
the entire set of embeddings toward a configuration observed in a real
graph. We first pair each noisy starting embedding with a distinct target
embedding from that graph. Each pair defines a straight path from start
to target. At a randomly chosen time $t$, we show the Transformer the
whole set of embeddings along those paths and train it to predict the
direction and speed of motion for every embedding at once.

There is a conceptual difference between a sequential proposal and such a
field. Autoregression models conditional dependencies in an order; the
collective field permits the whole emerging configuration to influence
individual choices. This means an initially proposed part can adapt its
role in response to another part that is subsequently found to be important.

One can think of a cycle not just as several nodes with degree two, but as
a relationship among nodes that must close coherently. Likewise, branching
requires coordination of a junction and its arms. A molecular ring
requires compatible atom and bond environments distributed across the entire
ring. These are not properties of individual nodes in isolation.

We call this rule a *field* because the entire configuration determines
how each node embedding changes. Mathematically, the field $V(Z(t), t, q)$
assigns a velocity to every embedding in the set. Flow matching trains
the Transformer to predict these velocities.

During generation, NodeField starts with a noisy copy of the anchor
predicted by the joint regression model. At each step, the Transformer
predicts velocities for all embeddings, and NodeField uses them to move
the embeddings forward by a small time step. The Transformer then computes
new velocities from the updated configuration. Repeating this process
is how NodeField numerically integrates the field.

The [conditional flow experiments](experiments/conditional_flow.md) show
that flow with an adapted graph head improves raw molecular validity at
comparable conditioning fidelity. The improvement on novel artificial
parameter combinations is not established. A field that produces diverse
hypotheses is not necessarily a field that has learned the right structural
relations; realized quality, diversity and computation remain independent
criteria.

## 5. Domain expertise: choosing the language of parts

It is difficult to coordinate a structure if the representation does not
make the relevant relationships visible.

Imagine a system tasked with generating graphs containing a cycle of a
given length and a specified branching pattern. If the node features
describe only a small immediate neighborhood, two nodes participating in
very different long-range structures may appear nearly identical. The
field must infer distinctions that the representation has largely
discarded. More training may help when a weak distinction remains, but it
cannot restore information that the representation has erased.

The AbstractGraph framework provides a modular means of introducing
structural knowledge. We describe a base graph using a collection of
possibly overlapping substructures, such as:

- degrees or small rooted neighborhoods;
- cycles and their memberships;
- shortest paths and their unions;
- connected components, bridges or branching relationships;
- chemically meaningful labeled neighborhoods, when identity matters.

Each node can be represented according to its participation in those
structures. An abstract element may describe a relationship among many base
vertices, and a single base vertex may participate in many abstract
elements. The transformation from a graph to per-node representations is
therefore not restricted to what lies immediately beside each node.

A domain expert can choose the decomposition based on what is known to
matter for the task, without supplying a construction algorithm for the
desired graph. In the artificial case, a decomposition may emphasize
cycles and paths without being given the original condition, its
parameter values, or an exact grammar for building the answer. In a
molecular domain, a decomposition may preserve chemical labels, bond
environments and rings. The same neural architecture then learns to
generate the corresponding node representations.

This is a form of **representational inductive bias**. We teach the learner
what distinctions are potentially meaningful, not what its output must be.
It is a useful middle ground between an entirely generic representation
and a hand-engineered domain-specific generator.

The distinction is also important for scientific evaluation. A prior that
captures cycle membership can improve topology while losing information
needed for correct node labels. A representation good at distinguishing
chemical environments may not be the best for abstract unlabeled
connectivity. Richer features are not automatically better; redundant
features, computational cost and information loss under projection must
also be considered.

The modular API supports this philosophy by allowing a specified
`AbstractGraphNodeTransformer` or compatible node transformer to define
the node features. The conditioning vector remains independent of that
choice. The field, graph reconstruction and context learning need not be
rewritten when the domain expert changes the decomposition.

## 6. Interpretation and feedback: closing the inner loop

### 6.1 An interpretation of the proposed parts

A set of node embeddings can be locally coherent and still be wrong for the
requested condition. We therefore need a mechanism that interprets the
configuration in the space of the intention.

Write $E(G)$ for the collection of embeddings extracted from a real graph $G$,
and $R(Z)$ for a permutation-invariant network that predicts the conditioning
vector from a collection of node embeddings. This network is trained on
pairs of the form $(E(G), q)$.

One simple case is the sum of node embeddings. If an externally supplied
count descriptor is exactly the sum of rooted node contributions, a shared
linear projection preserves that additive identity. This is the situation
exploited by the original NSPPK sum constraint. There is no need to learn
a known identity approximately just for the sake of generality.

More generally, an affine readout can learn contributions and a count
dependence; a nonlinear set-to-context network can learn transformations
of the parts, interactions and nonlinear aggregation. The sum is a special
case of this broader interpretive mechanism, not a definition of it. Set
pooling architectures such as [Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html)
provide a related mathematical framework for permutation-invariant
functions. Attention-based readouts can also allow collective dependencies
to influence the prediction.

Once trained, $R$ can be applied to a proposed configuration $Z$, even before
a discrete graph has been constructed. The discrepancy between $R(Z)$ and $q$
gives a differentiable signal:

$d_{\mathrm{latent}} = \mathrm{distance}(R(Z), q)$

This signal can be used in two places. During training it augments the
proposal's other objectives and changes the network weights. During
inference it can guide a change to the proposed node embeddings while
the network weights remain fixed. These are different operations, and
neither requires differentiating through the final discrete graph decoder.

### 6.2 Interpretation of the actual object

The fact that a node set is judged to represent the desired condition does
not prove that the decoder can turn it into a graph with that property.
The proposed embeddings may encode incompatible environments. The decoder
may resolve the incompatibility by making a different graph.

The next step is therefore to realize an actual object. In NodeField, a
learned graph head proposes atom or node labels and pairwise edge scores;
a shared unrestricted typed decoder turns those scores into a connected
graph with the requested inventory. Learned structural support acts on the
realized graph; independent chemical-validity checks are evaluation only, not
part of the construction or repair solver. Realization is a
discrete act and may discard information from the continuous proposal.

We can then re-encode the actual graph and ask a second question:

$d_{\mathrm{realized}} = \mathrm{distance}(R(E(G)), q)$

A second interpretation path can work directly on the realized graph,
without passing through the compressed node-set representation. The same
domain-expert AbstractGraph decomposition yields whole-graph fragment
features. A residual multi-output neural regressor learns the mapping from these
features to the conditioning vector. It is a separate predictive model of realized structure and can use
features that were lost in the low-dimensional node projection. The neural
set-to-context network remains useful for differentiable refinement before
decoding; the graph observer supports ranking and editing actual discrete
graphs. The two estimates should be compared, not presumed interchangeable.

If the true condition calculation $C(G)$ is available, it can replace or
supplement the learned interpretation in this second comparison. Thus the
actual graph can be evaluated using either a known external descriptor or
a learned estimate when the condition calculation is opaque. These
possibilities must not be confused: the latter is only as trustworthy
as its training and generalization.

Feedback can guide the selection of alternative realizations, a return to
the continuous node configuration, or bounded changes to the discrete
object. The important design property is that expensive corrections are
accepted on the basis of improved actual outcomes, using independent
measurements whenever possible.

#### How NodeField repairs a decoded graph

Suppose the decoder produces a connected graph with the requested numbers
of nodes and edges, but one branch attaches to a ring in a way the model
has never seen in training. Moving the attachment point might resolve the
problem. How does NodeField decide where to try an edit and whether to
keep the result?

1. **Check the decoded graphs first.** The feasibility estimator breaks
   each graph into structural fragments and checks them against the
   fragments observed during training. NodeField keeps the graphs that
   pass. If it still needs more graphs and repair is enabled, it tries
   to repair rejected graphs one at a time or in parallel.
2. **Locate the problem and record the starting error.** For each rejected
   graph, the estimator counts how many unsupported fragments involve
   each node. In the example, several such fragments might overlap at
   the junction between the branch and the ring. NodeField also scores
   how closely the decoded graph matches the requested condition $q$.
   This error is the baseline for judging every edit to that graph.
3. **Try local edits.** NodeField gives priority to edits involving nodes
   with many violations, while occasionally exploring other locations.
   For example, it can detach the branch from one ring node and reconnect
   it to another. It can also swap edge endpoints or change edge labels.
   The edits preserve the nodes, their labels and the number of edges.
   NodeField skips duplicate or disconnected graphs and enforces any
   required counts of each edge type.
4. **Decide where to search next.** NodeField measures the condition error
   and counts the violations again for each new graph. It favors graphs
   with low condition error and few violations per node. A graph that
   still has an unsupported fragment can serve as the starting point for
   another edit. For example, moving the branch might resolve the problem
   at the old junction but leave one at the new junction.
5. **Decide whether to return a repair.** NodeField stops after the first
   batch of edits that yields an acceptable graph. A repair must have
   zero recorded violations, pass the estimator's final yes-or-no support
   check and have a condition error at most $0.025$ above the original
   graph's error. Among qualifying graphs it chooses the one with the
   lowest error. If the search runs out of edits or reaches its budget
   without a qualifying graph, that rejected graph contributes no result.

For example, if the original error is $0.100$, a supported repair with
error $0.120$ qualifies, while one with error $0.130$ exceeds the limit
of $0.125$. The first repair improves structural support at a small cost
in fidelity. The original node embeddings are unchanged, so their latent
consistency score stays the same. Reporting all three measurements makes
that trade-off visible.

Repair changes only the decoded graph. The model weights stay fixed.
The same procedure uses the structural fragments chosen for molecular
or artificial graphs. Independent checks such as chemical validity are
reported separately and do not determine which edits the search accepts.
See [feasibility-aware decoding](02_architecture.md#feasibility-aware-decoding).

### 6.3 Why learned interpretation is not an oracle

A learned reverse mapping describes what the system has learned to
recognize. It is not necessarily what the world or the requester would
recognize. An observer trained only on clean examples may correctly
interpret every valid training graph and nonetheless be a poor guide
for interpreting malformed generated graphs.

There are two reasons. First, the set representation may lose a
distinction essential to $q$. Second, the generator may eventually discover
configurations on which the observer is confidently wrong. Optimization
of the observer's prediction can then appear successful without making
the object any better.

An observer that will guide search needs exposure to the distribution on
which search operates: actual generated instances, partially corrected
objects and relevant perturbations, as well as valid examples. It also
needs an external basis for assessing improvement, or an explicit
acknowledgment that the objective is a fallible proxy.

The experience with artificial graphs makes this more than a theoretical
concern. Increasing clean observer-training data to 30,720 graphs enabled
exact parameter recovery on $204/204$ valid test graphs, yet optimization
using that observer increased independently measured structural error.
Training on generated and perturbed graphs with independently labeled
errors instead improved the real structural objective. This is why
representation, interpretation and verification are distinct responsibilities.

## 7. Learning through imitation and experimentation

There are two complementary sources of knowledge.

**Learning from imitation** begins with observed pairs of structures and
conditioning vectors. The system learns which parts occur, how they fit
together and how a coherent whole realizes a given intention. This is ordinary
supervised fitting of the node field, decoder and interpretation machinery.

**Learning from experimentation** begins instead with a question: what would
happen if we changed the conditioning vector? A new intention is a hypothesis
about a possible structure, not a claim that such a structure is necessarily
realizable. Generate alternative graphs, examine and refine them, and use an
independent evaluator to decide which outcomes actually satisfy the intention
and domain constraints. The conditioning vector need not have originated from
an observed graph.

The outcome of an experiment is an actual graph together with its requested
condition, feasibility and measured quality. A good experiment can provide
a new training pair that imitation alone could not provide. Re-encode that
verified graph and train the generator on it **alongside observed examples**.
This is self-distillation: the mechanism for assimilating the result of the
experiment into the weights of the generator.

The two forms of learning should be interleaved, rather than replacing one
with the other. Observations ground the model in real structures; experiments
extend what it knows about plausible but unobserved intentions. Each update
can improve the next round of hypotheses and candidate proposals.

This is a counterfactual or hypothesis-testing perspective in a constructive
sense: vary the intention, generate possible realizations and test them.
It does not imply causal identification or that an intervention on an
arbitrary descriptor corresponds to a physical causal intervention.

Suppose we measure the properties of a training graph $G$ and use those
values as the target $q$. We already have an example that matches $q$
exactly, namely $G$ itself. Now suppose the generator produces a graph
that misses the target. A correction may bring it closer to $q$ while
still leaving some error. The correction improves the generated graph,
but the original training graph remains a better example of what we asked
the model to produce.

In our experiments, the correction procedure improved the graphs the
model generated during training. We then trained the model to imitate
those corrected graphs. When we tested it on targets from graphs held
out of training, it showed no consistent improvement. Fixing individual
examples did not reliably teach the model to make better proposals for
new targets.

A more compelling use is to explore new, training-side conditioning states,
for example interpolations, deliberately varied structural parameters, or
conditions suggested by an external oracle. Independent verification is
essential: an inaccurate learned observer can reward its own blind spots.
The method should retain real examples, ensure feasibility and meaningful
fidelity, preserve diversity, and keep held-out evaluation separate.

The optional implementation already accepts caller-supplied conditions and
an independent graph-level verifier, with real-example replay in each mixed
batch. It offers explicit neighbor-interpolation and displacement hypothesis
sampling, but does not yet autonomously select a curriculum or establish
a benefit for general experimental learning. The new interpretation motivates that
research direction, not a claim that the prior experiments demonstrated it.

One way to run an experiment is to choose a new target and ask NodeField
to generate a graph that matches it. We can choose a target halfway
between two nearby examples. We can also take the difference between
two nearby conditioning vectors and add it to a third, as in MIMIC.

We then ask two separate questions about the generated graph.

1. **Does the graph contain unfamiliar structures?** A separate estimator
   checks whether the graph's fragments appeared in the training data.
   We keep the estimator fixed throughout the experiment. If it finds an
   unfamiliar fragment, it identifies the nodes involved so we know where
   to try a repair. Passing this check tells us that the fragments are
   familiar. Establishing physical feasibility requires independent evidence.
2. **Did the graph match the target?** We measure the properties of the
   final graph independently and compare them with the values we requested.

Suppose we ask for a graph with four branches and the model produces one
with three. If the graph passes the other checks, we can still use it as
a training example. We label it with the properties we measured, including
a branch count of three. Using the original target of four would reward
the model for the very mistake we want it to correct.

### The scientific process and surrogate-guided optimization

The distinction between imitation and experimentation is a version of the
scientific process. Imitation learns regularities from what has already been
observed. An experiment tests whether that understanding extends beyond the
observations. A predictive model proposes a hypothesis about an interesting
state; the generative mechanism constructs an instance of that hypothesis;
an independent observation establishes what was actually realized.
The discrepancy between prediction and measurement supplies evidence for
revising the model. An inaccurate prediction is therefore valuable
information, not simply a failed generation.

This is the same logic as surrogate-guided optimization. A surrogate
estimates an expensive objective, directs the next evaluation toward a
promising or uncertain region, and is updated with the measured result.
In NodeField the learned reverse map plays the role of a predictive theory,
the conditional generator proposes the experiment, and a graph measurement
or external oracle tests it. The learned structural feasibility estimator
supplies a distinct source of evidence about support. The oracle can both
identify a better realization for the decoder to prefer and supply the
achieved conditioning vector to improve the graph observer, when such a
vector is independently measurable. A scalar error alone can supervise a
scalar critic or preference, but does not uniquely identify a new condition
vector.

A graded counterexample is especially valuable when the intention describes
several structural properties. A generated object may realize the desired
number of branches but not their uniform length. Instead of discarding it
as a binary failure, record the observed parameter values and give each a
quality coordinate. A decomposition-specific feasibility estimator can
supply learned evidence about the plausibility of that component: for
example, positive support over pairs of connected cycles recognizes
unobserved combinations of cycle sizes. A separate quality score for
each parameter expresses partial success. Shape statistics, such as the
entropy of branch lengths, supply independently measurable complementary
evidence. The field can then be trained on a spectrum of conditions,
including systematically degraded examples, while the positive-support
estimator continues to learn exclusively from pristine observations.
Requesting a high-quality condition is no longer equivalent to assuming
that every training realization is perfect.

The [matched-pristine experiment](experiments/quality_scaling.md) provides
evidence for this principle: adding 30,000 graded perturbations to the same
10,000 pristine examples reduced held-out best-of-eight grammar error by 17%
over 102 strictly unseen parameter combinations. Replacing positives with
perturbations under a fixed total budget hurt performance. In both models
the realized quality responded to the requested score; the augmented model
did not demonstrably improve the response slope. The larger corpus received
more training updates, so a compute-matched comparison remains necessary.
Experimentation should complement, not displace, observation.

This establishes an important separation: a hypothesis can be proposed
and screened by a learned model, but the same model cannot validate its
own prediction as ground truth. A scientific loop closes only when the
constructed instance is measured independently and the new evidence is
used to update the theory. Where no independent measurement is available,
the system can still optimize a learned surrogate, but the result remains
a hypothesis rather than a verified discovery.

The on-policy aspect is related to [DAgger](https://proceedings.mlr.press/v15/ross11a.html),
but its expert-action setting and guarantees do not transfer directly.
The essential hypothesis here is that learning from independently verified
experiments complements learning from observations.

## 8. One architecture, two timescales

The complete philosophy can now be expressed as a cycle rather than a
single feedforward prediction.

```mermaid
flowchart TD
    Q["Intention: conditioning q"] --> P["Propose provisional parts"]
    P --> F["Node field: collective organization"]
    Q --> F
    F --> Z["Continuous node set"]
    Z --> R["Interpret proposed set"]
    Q --> R
    R --> L["Latent condition discrepancy"]
    L -. "Revise" .-> F
    Z --> D["Constrained realization"]
    D --> G["Actual graph"]
    G --> E["Expert structural decomposition / re-encoding"]
    E --> O["Interpret realized graph"]
    Q --> O
    O --> V["Verify fidelity and feasibility"]
    V -. "Refine or resample" .-> F
    V -. "Verified experimental outcome" .-> T["Experimental learning: distil outcomes"]
    I["Observed training examples: imitation"] --> T
    H["New hypotheses: vary q"] -.-> Q
    T -. "Improve future proposals" .-> P
    E -. "Represent training parts" .-> F
```

The **inner loop** changes the candidate. The **outer loop** changes
the ability to generate candidates. Domain expertise defines the
representation in which the field and interpreter operate; it is not an
additional inference step that needs to discover the correct decomposition
from the condition. The diagram describes functional roles, not a
requirement that they all be implemented by distinct networks.

The maintained model uses a joint conditional set Transformer and a
learned graph head. The context reconstruction module generalizes exact
additive projection through learned linear and nonlinear variants;
the domain supplies node features, feasibility and any available exact
measurement. Optional experimental learning adjusts the existing joint
proposer using verified outcomes and imitation replay. There is no separate sequential generator in the maintained
graph pipeline. The historical end-to-end experiment did not establish a
benefit over joint generation, and the sequential components have been
retired. Explicit field assimilation remains an optional research loop.
The maintained fitting schedule instead interleaves measured feasibility with
point-field imitation and then learns verified preferences in the graph head.
During this latter stage the field is frozen. Closing the feedback loop
all the way back into the field from those preferred reconstructions is a
distinct research question.

A separate outer *search* loop can optimize an external oracle over
generated objects: explore conditioning vectors, realize candidates,
score them, and refine locally. In that setting the trained generator
can remain fixed. This is particularly useful when the user knows how
to evaluate a desired property but cannot directly specify a condition
that will produce it. The search itself does not change the generator. Its verified discoveries can
be used in experimental learning, which does change the generator's parameters. See
[Oracle-driven graph optimization](05_optimization.md).

## 9. Cognitive inspiration: construction, interpretation and revision

There are useful parallels with models of cognition, provided we do not
mistake analogy for biological evidence.

In interactive-activation models of perception, information from the
whole can influence the interpretation of ambiguous parts. McClelland
and Rumelhart's [model of letter perception](https://web.stanford.edu/~jlmcc/papers/McClellandRumelhart81.pdf)
is a well-known example: the surrounding word context can help resolve an
ambiguous letter. The parallel in NodeField is not that a graph is a word,
but that mutually compatible interpretations of parts can be better than
independent interpretations.

A second parallel is the process of writing. Flower and Hayes'
[cognitive process theory of writing](https://doi.org/10.58680/ccc198115885)
describes writing as involving planning, producing and reviewing,
organized in relation to goals. A writer can reread what has been written,
discover that it does not express the intended argument, and revise it.
This is closer to the proposed generation loop than the metaphor of a
one-pass sequence generator.

A third parallel comes from [predictive coding](https://doi.org/10.1038/4580),
where Rao and Ballard modeled hierarchical visual processing using
predictions and residual errors exchanged across levels. NodeField instead
compares the interpretation of a constructed object with a prescribed
target state. Both motivate architectures that use discrepancies to guide
computation, but their learning objectives and meanings of prediction
are not identical.

These analogies suggest a direction for computational design: construction
and interpretation should be coupled, rather than regarded as independent
abilities. A system may benefit not only from producing objects, but also
from learning to recognize what those objects amount to and how to revise
them. In machine learning, iterative self-feedback has also been explored
in language generation, for example by [Self-Refine](https://arxiv.org/abs/2303.17651).
NodeField makes a related distinction between initial generation and
subsequent revision, with explicit node representations, discrete graph
realization and independently measurable outcomes.

None of these connections establishes that NodeField reproduces human
cognition. The graph setting is valuable because the consequences of each
computational stage can be independently measured.

## 10. What the experiments have taught us

The following observations define the state of the research, not universal
claims about conditional generation. Scores refer to their actual evaluation
protocols; they are not interchangeable.

| Design question | Observed evidence | Consequence |
|---|---|---|
| Is explicit structural knowledge useful? | On the 10,000-example artificial corpus, switching NSPPK node features to structural AbstractGraph reduced independent final grammar error from 54.70 to 25.84. Exact unlabeled topology rose from 0 to 14 of 102 requests, including 6 exact labeled graphs. | Prioritize the structural representation for artificial graphs. The low exact recovery rate also shows that reconstruction remains difficult. |
| Should we use the same decomposition for every domain? | On 4,096 ZINC training molecules, final ungated cosine was .8346 for exact-sum NSPPK, .8488 for learned-context NSPPK, and .8375 for learned-context labeled AbstractGraph. | Retain the established molecular NSPPK default and test the promising nonlinear alternative at larger scale. No universal win for the alternative decomposition. |
| Must the system know how the condition was calculated? | With 1,536 artificial graphs and an externally supplied 24-dimensional condition, the learned planner predicted both counts for 50/51 held-out requests. On real held-out objects, the linear observer reconstructed the external vector with 0.63% mean relative error; actual four-draw graph error was 0.245. | Opaque conditioning is operationally possible. Interpreting an existing graph is much easier than generating one. |
| Is a learned feedback score sufficient? | Better prediction on clean graphs did not guarantee better feedback on generated graphs; training with independently scored imperfect examples improved the search. | Preserve an independent verifier where available and evaluate under the learner's induced distribution. |
| Can we learn from our own corrections? | Earlier correction-only field distillation did not improve generalization reliably. Later verified decoder preferences with repeated refresh reduced molecular NSPPK error .625→.605 and raised validity 54.7%→60.3% on 100 held-out molecules. | Distinguish a successful decoder preference from learning better node proposals. The field-level transfer remains open. |
| Can counterexamples complement imitation? | Adding 30K measured perturbations to the same 10K pristine graphs reduced artificial best-of-eight error 34.20→28.43 and exact grammar recovery rose 3→6 of 102 unseen conditions. Replacing pristine data hurt. | Preserve all positives; separately control compute and test independent component quality control. |

These findings do not establish that each architectural module is individually
necessary. Nor do they justify comparative claims about training speed when
hardware or early-stopping behavior differed. They provide concrete reasons
for the present research priorities. The detailed protocols, paired
uncertainty estimates and reproducible per-request results are available in
the [structural representation comparison](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/abstractgraph_priority/README.md),
[observer diagnostics](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/reflective_observer_diagnostics/README.md)
and [reflective-learning evaluation](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/reflective_learning/README.md).

## 11. A research program guided by the philosophy

A compelling architecture should give us falsifiable questions. For
NodeField, the most important are:

**Does the representation make the intended structure identifiable?**
Compare alternative decompositions with matched data, capacity, training
budget and an independent evaluation of the realized graph. Measure
reverse-map accuracy on clean, generated and perturbed examples, not only
on the training distribution. Test structural and label fidelity separately.

**What does collective organization contribute?**
Compare joint attention, independent node predictions and different
collective refinement budgets under matched data and compute. Measure the
initial proposal, actual graph, improvement from feedback and invariance to
node relabeling. Sequential generation for intrinsically ordered objects
is a distinct future study, not an additional graph-generation stage.

**When can feedback be trusted?**
Compare exact, learned and combined observers under matched graph
evaluation budgets and with independent ground truth. Measure whether the
gradient from the learned observer leads toward genuine improvement, not
merely toward its own score optimum. Calibrate uncertainty and consider
rejecting or escalating proposals outside its reliable domain.

**Can experimentation expand the generator's competence beyond imitation?**
Distil only verified improvements, measure diversity and feasibility as
well as fidelity, retain matched real-data controls, and distinguish
learning supported training conditions from learning new conditions
without a known solution. Test whether the generator improves before
inference-time correction as well as after it.

**Can this philosophy scale?**
Measure representation cost, neural training, discrete realization and
refinement separately as graph size increases. Use adaptive budgets:
easy conditions should require little or no correction, while difficult
conditions may warrant more exploration. The goal is a better quality-cost
Pareto frontier, not simply greater computation.

The research is not about making every instance of the architecture more
complicated. It is about identifying which kind of computation or knowledge
is missing when a system fails, then testing the simplest intervention
that addresses it.

## 12. Conclusion

NodeField begins with a simple proposition: generation should be guided by
an intention, but it should also be informed by what has actually been
generated.

The central distinction is between the description of the desired whole
and the description of the parts from which it can be constructed. A
conditional proposal introduces possibilities. A collective field coordinates
them. A domain-specific decomposition gives the system access to important
structural distinctions without rewriting the generative algorithm. A
reverse interpreter makes it possible to compare the emerging construction
with the original intention. Discrete realization and verification ensure
that this comparison concerns an actual object rather than only an internal
representation. Successful revisions may eventually become lessons for
the next proposal.

The architecture is therefore general not because it dispenses with
domain knowledge, but because it gives domain knowledge an explicit and
replaceable place. It is reflective not because it attributes consciousness
to a model, but because it couples generation to interpretation and
correction. It is capable of learning from experience in principle, but
the quality of the feedback and the transfer of corrective knowledge
must be established empirically.

The ambition is a generator that does not merely produce plausible
objects, but progressively learns to construct coherent objects that
realize a specified intention.

---

### Implementation and experimental companions

- [Architecture](02_architecture.md) — the maintained modules and interfaces.
- [Learning from experimentation](04_experimental_learning.md) — architectural history,
  feedback pathways, optional outer learning and controlled experiments.
- [Notebook 08](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/08_abstract_structure_conditioning.ipynb) — domain
  decomposition, interchangeable node transformers and opaque conditioning.
- [Notebook 09](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/09_abstractgraph_priority.ipynb) — the executed
  artificial and molecular representation comparison.
- [API](03_api.md) — imitation, generation, experimental learning and oracle optimization.
