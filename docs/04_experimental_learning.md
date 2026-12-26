# NodeField: learning through imitation and experimentation

> **Current architecture.** The graph generator is the joint node field;
> the sequential and stationary-score alternatives described in the history
> below are retired. Their experimental results remain available at
> [the archived revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c).
> The optional experimental-learning loop still applies to the joint field.
> The [molecular](../notebooks/01_train_mol.ipynb) and
> [artificial](../notebooks/03_train_artificial.ipynb) notebooks expose the same
> interleaved feasibility-learning controls. Learned feasibility can guide
> bounded inference-time repair without changing model weights; experimental
> learning changes those weights, and its additional benefit over matched
> imitation is not yet established.

**Research white paper · 25 December 2026**

## Abstract

A conditional generator must do more than produce individually plausible
elements: the elements must be mutually compatible, the result must be
realizable, and the realized structure must satisfy the request. NodeField
separates these problems into a conditional proposal, collective node-field
organization, discrete graph realization, and a reverse mapping from the
realized structure to the requested conditioning space. An error in that
space provides a signal for reflection and correction.

This paper describes an optional extension of this inner loop into an outer
learning loop that interleaves imitation of observed examples with
experimentation on proposed conditioning vectors. The central question is
not just how to correct a failed proposal, but how to learn from a new
hypothesis: change the conditioning, generate alternatives, evaluate them
independently, and assimilate successful outcomes alongside real examples.
Self-distillation is the transfer mechanism. No causal interpretation of an
arbitrary conditioning-vector intervention is assumed.

The earlier correction-only studies motivate this change of emphasis.
They failed to establish held-out student improvement despite stronger
teachers. The experimental-learning API accepts novel training-side
conditions and independent verifiers; choosing exploratory hypotheses
automatically and demonstrating their learning benefit remain open research.


A verified improvement made by the refinement procedure becomes a teaching
example for the initial proposal network. The objective is to amortize
expensive reflection: produce better initial candidates at unchanged inference
cost, while retaining reflection for new or difficult requests. The feedback
need not be a graph descriptor or an additive constraint. It may be a learned
interpretation of an arbitrary conditioning vector, provided its limitations
are respected and the effect is verified on actual outputs.

The proposal builds on previously measured results in artificial graph and
molecular generation, including an earlier reward-distillation experiment
that did **not** establish improved generation. The contribution sought here
is a general, reusable, iterative mechanism for learning from verified
structural corrections, with explicit controls against self-reinforcing
errors. It is not, by itself, a new claim about the mechanisms of human
cognition.

## 1. The central idea in plain English

Imagine constructing something under an intention. First we propose its
parts. Then we see how they fit together. Then we examine what we actually
made and compare it with what we intended. If there is a discrepancy, we
revise the result. Finally, if the revision worked, we learn from it.

A graph generator offers a concrete instance of this process. The intention
could be a desired molecular NSPPK vector, a few topological parameters, or
a representation of a more abstract property. The parts are node embeddings.
A field organizes them together. A decoder transforms the continuous
organization into an actual graph. A reverse model interprets the graph in
the same space as the original intention. The difference between intention
and interpretation guides correction.

Two distinct timescales follow:

- **Reflection:** improve the structure being generated *now*. The model
  parameters need not change.
- **Learning from experimentation:** improve future proposals by assimilating
  independently evaluated outcomes of generated hypotheses, interleaved with
  imitation of real examples. This changes model parameters.

If a powerful refinement procedure repairs every weak initial proposal, final
reconstruction can appear good even though the generator has learned little
about the repair. Conversely, a lower training loss can make the proposed node
vectors more similar to training vectors without producing more accurate
graphs. We must evaluate both the initial and final realizations.

## 2. How the architecture evolved

NodeField's history is best understood as a sequence of responses to specific
failure modes, not as a stack of mandatory modules. Some research configurations
have been superseded. The maintained architecture uses a joint conditional
Transformer for its proposal, rather than requiring an autoregressive stage.

| Stage | Idea | Limitation addressed or discovered |
|---|---|---|
| I. Conditional construction | Learn the distribution of a next node from the intention and the already revealed nodes. Sample a whole configuration sequentially. | Independent draws ignore dependencies; even conditional sequential draws need not form a globally compatible configuration. |
| II. Collective organization | Refine proposed nodes simultaneously; subsequently learn the entire coupled set directly with permutation-invariant matching. | Later nodes should inform earlier ones; graph nodes have no intrinsically privileged sequential order. |
| III. Additive context reconstruction | Conserve the requested projected NSPPK sum across rooted node embeddings. | Locally plausible nodes may have the wrong aggregate descriptor. Exact conservation still does not imply a realizable graph. |
| IV. General reverse context | Learn a permutation-invariant function from a node set to the requested conditioning coordinates. The linear sum is a special case. | An arbitrary condition need not be an additive graph descriptor. |
| V. Graph realization and reflection | Decode a feasible graph, re-encode it, measure realized conditions, and search or edit the graph. | Continuous node embeddings are not themselves discrete graph structures. Correct latent context does not guarantee correct actual context. |
| VI. Amortized correction | Distil expensive structural repairs into a conditional graph denoiser. | Search at generation time can be expensive. A learned editor may approximate useful repairs with fewer evaluations. |
| VII. Experimental learning (optional implementation; formerly reflective learning) | Use improvements verified on actual outputs as new training targets for the initial generator; repeat on its updated proposal distribution. | Successful repairs otherwise need to be rediscovered for each future proposal. |

### 2.1 Sequential proposal and the node field

The historical conditional mixture model learned a distribution over a
hidden node given a randomly revealed subset of the other nodes. At generation
time it repeatedly sampled a node, added it to the available context and
sampled again. This was an autoregressive procedure over an unordered object,
not a claim that a graph is intrinsically a sequence. See
[Conditional mixture proposals](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/artificial/CONDITIONAL_MIXTURE_PROPOSALS.md).

The optional stationary score field then revised the proposed configuration
jointly. The later parallel set model removed the imposed generation
sequence: a conditional Transformer directly predicts all active node
embeddings, trained by permutation matching. A learned decoder predicts
labels, degrees and edges; its supervision can also train the proposal
network to produce node sets that are easier to realize. The current
[architecture](02_architecture.md) uses this joint-set formulation.

In molecular experiments, the strongest 30k-trained realization-aware joint
model obtained average cosine similarity 0.8883 and raw relative error 0.4419
on 64 fresh held-out reconstructions, compared to 0.8522 and 0.5329 for
the previous sequential mixture. All 64 graphs were valid and training-novel
in both arms. These comparisons change training size as well as architecture;
the matched 16k comparisons separately support joint set prediction. The
empirical root dictionary remained stronger overall. See
[Learning coherent molecular node sets](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/molecular/JOINT_SET_REALIZABILITY.md).

### 2.2 From an additive law to learned interpretation

For molecular NSPPK, the underlying graph count vector is the sum of rooted
feature contributions. A useful projected block of the node representation
preserves this additive relation. It is possible to project a predicted
configuration onto an exact *projected* sum constraint.

This is a special property of the representation, not a prerequisite for
NodeField. For artificial graphs, the requested cycle size, path length,
number of branch arms and arm length do not constitute an NSPPK vector.
We introduced a learned reverse function on node embeddings. It interprets
the collective configuration in the space of the requested properties,
providing a differentiable discrepancy loss.

The generalization has empirical support. A learned affine reverse mapper
recovered the known molecular projected sum relation to approximately
$10^{-7}$ relative error. On an artificial fresh-real-graph test, an attention
reverse model correctly reconstructed all four rounded parameters for
192/192 graphs. Yet correctness on *real* node sets does not imply
correctness on generated or off-manifold node sets. The actual graph must
still be realized and tested. See
[General reverse conditioning](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/condition_reverse_mapping/README.md).

### 2.3 Reflection goes beyond latent consistency

The graph decoder realizes a structure subject to size, connectivity, labels
and any domain constraints. Molecular constraints can include valence and
chemical validity. The node vectors can satisfy even a full raw additive
allocation law while corresponding to fractional or mutually incompatible
root environments. Exact conservation in the latent space is therefore not
a certificate that the decoded graph satisfies the intended descriptor.

Re-encoding the actual graph establishes the distinction between
what the generator proposed and what it made. Bounded structural edits can
improve actual descriptor or learned reverse-context agreement. A separate
denoiser can learn to imitate those repairs. In one fixed 48-request
artificial comparison, the unrefined and denoised structures had mean
independent structural errors 10.27 and 6.92, respectively; a more expensive
teacher achieved 6.25. This evidence concerns the editor, not the initial
generator. It supports amortizing some correction, but the accepted repair
must still be checked.

The modular [condition-feedback experiments](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/modular_condition_feedback/README.md)
also suggest a boundary: approximate learned feedback can add information
but can worsen fidelity to an exact supplied descriptor. Optimization of
a learned observer is not a substitute for an exact measurement when the
latter is available.

### 2.4 The missing connection, and an earlier attempt

The feedback already influences the joint proposal during ordinary training
through a differentiable reverse-context loss. During inference a continuous
correction may alter node embeddings, while graph feedback can select or
repair the *discrete* output. However, optimizing one candidate's node
vectors or graph does not by itself train a new proposal network.

This question is not entirely unexplored in NodeField. An earlier molecular
study already sampled four candidates per 2,048 training conditions and
selected valid candidates by actual re-embedded NSPPK agreement. Error
improved from 0.5199 for the first valid candidate to 0.4868 for the best.
Nevertheless, on a 96-draw fresh held-out comparison, distilling the selected
teacher did not reliably beat a random-candidate or ordinary continuation
control:

| Earlier molecular continuation | Raw-only cosine ↑ | Raw relative L2 ↓ |
|---|---:|---:|
| Ordinary real-data continuation | 0.8582 | 0.5018 |
| Random valid proposal teacher | 0.8609 | 0.4912 |
| Best measured proposal teacher | 0.8596 | 0.4985 |
| Best realized graph re-embedded as teacher | 0.8586 | 0.4985 |

All four arms gave 95/96 valid novel molecules. These are historical results,
not measurements of the new implementation. See
[Actual reconstruction reward distillation](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/molecular/JOINT_SET_REALIZABILITY.md#actual-reconstruction-reward-distillation)
and the [underlying comparison](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/molecular/molecular_joint_set_reward_blind_16k/README.md).

This negative precedent is central to the new design. Choosing the best
samples and imitating them is not necessarily enough: random self-generated
examples may provide similar regularization. We need a direct test of
learning from genuine improvements to the same initial realization, under
a fixed original request, and a mechanism to refresh teachers from the
evolving generator. A new experiment can still fail to improve held-out
generation; the goal is to establish when the outer loop helps.

## 3. A general architecture of reciprocal constraint satisfaction

Let $q$ denote a conditioning vector representing the desired global state.
It need not be inferred by NodeField, and need not have the same dimension
as individual node vectors.

```mermaid
flowchart TD
    Q["Intention q"] --> P["Conditional proposal P"]
    Q --> F["Collective refinement F"]
    P --> F
    F --> Z["Continuous set of node vectors Z"]
    Z --> R["Node-set interpretation R"]
    R --> LE["Latent discrepancy to q"]
    Q --> LE
    LE -.-> F
    Z --> D["Feasible discrete decoder D"]
    D --> G["Actual graph G"]
    G --> C["Re-encode and interpret actual graph"]
    C --> GE["Realized discrepancy to q"]
    Q --> GE
    GE -.-> H["Bounded graph correction"]
    G --> H
    H --> C
    H --> V["Verify improvement"]
    GE --> V
    V --> O["Approved corrected training examples"]
    O -.-> W["Outer learner with real-data replay"]
    W -.-> P
```

The diagram is a conceptual decomposition. The current joint Transformer can
combine the first two stages internally; a historical sequential proposer
followed by a residual joint field is another implementation. A separate
intention-readout network can be shared at both levels but need not be the
only actual-graph verifier.

There are three types of consistency:

1. **Local plausibility:** each node embedding resembles components found in
   the training distribution.
2. **Relational coherence and realizability:** the components can coexist in a
   single valid graph, with compatible node and edge types.
3. **Intention fidelity:** the realized graph represents the conditioning
   vector accurately, according to a specified measurement.

These requirements are complementary. None follows in general from the
other two. The architectural principle is to make each explicit rather than
hoping one loss or one generative architecture implicitly enforces them all.

## 4. The computational formulation

### 4.1 Construction and interpretation

Let $Z=(z_1,\ldots,z_n)$ denote an unordered set of proposed node vectors,
with an active mask when the implementation pads variable-size graphs.
The conditional proposal is $P_\theta(q,\xi)$, where $\xi$ represents
sampling randomness and any supplied inventory. A joint correction
$F_\phi(Z,q)$ can revise all active vectors, preserving permutation
equivariance. The feasible discrete decoder $D$ realizes a graph $G$ from
the field and request.

A readout $R_\psi$ estimates the condition, is invariant to permutations of
node order, and accepts the same node representation as the proposal.
A simple parameterization is:

$R_\psi(Z)=\rho_\psi(\sum_{i=1}^{n}\varphi_\psi(z_i),n)$

The learned function may instead use interactions among nodes, pooling or
attention. This expression illustrates the generality of set pooling; it
does not require every reverse model to use this exact architecture.

For a purely additive representation, $R(Z)=\sum_i z_i$ in the selected
coordinates. For fixed $n$, the unconstrained least-change Euclidean
correction that satisfies a requested sum is

$z_i'=z_i+(q-\sum_j z_j)/n$

for each active node. The same principle generalizes to an arbitrary
differentiable readout. If $r=q-R_\psi(Z)$ and $J$ is its Jacobian with
respect to flattened active node vectors, a locally linearized damped
correction is

$\Delta Z=J^\top(JJ^\top+\lambda I)^{-1}r$.

With a fixed additive law and no damping, this recovers the exact
least-change projection above. With a nonlinear function, it is only a local
approximation and requires bounded steps, checking or a suitable optimizer.
In high-dimensional settings a direct gradient of a normalized context
loss can be less expensive than constructing the full Jacobian.

At training time, an illustrative proposal loss is

$L(\theta)=L_{\mathrm{set}}+\beta L_{\mathrm{realize}}+\gamma d(R_\psi(Z),q)$.

The set loss compares embeddings using permutation matching, the realization
loss can be supplied by a frozen differentiable typed graph head, and the
final term compares intended and inferred conditions. Optional terms are
selected by the training configuration. Conditioning-specific scaling is
fitted only on training data.

### 4.2 Structural expertise as an explicit prior

A general architecture does not require a domain-neutral representation.
Experts may know which objects and relationships define the desired graph:
for example, degrees, local neighborhoods, cycles and geodesic paths for
an artificial structural domain. An AbstractGraph decomposition expresses
that knowledge as a family of mapped objects; the
`AbstractGraphNodeTransformer` represents each base node by the structural
objects in which it participates. Changing the node representation changes
what the field and its interpreter can readily perceive, not how the
generator is programmed to build a graph.

This is a different kind of domain prior from an explicit grammar-based
repair algorithm. One can choose an unlabeled decomposition for topology,
a label-aware decomposition for semantic structure, or both as separate
channels. The neural proposal and set-to-context mapping remain the same
learning mechanism. If the original intention is a molecular NSPPK
descriptor, the learned reverse map connects the new node coordinate
system to that intention. If the intention consists of a few abstract
parameters, an expected-decomposition map in the opposite direction
(q to structural features) can supply a richer complementary feedback
signal. Both directions are useful: interpretation and expected-structure
comparison should not be conflated.

### 4.3 Actual-graph feedback

Denote by $B(G)$ the fixed graph encoder that extracts node embeddings from
an actual realized graph. A general measured or estimated realization error is

$e_q(G)=d(q,C(G))$.

A direct descriptor can supply $C$ when the condition is that descriptor.
Otherwise $C(G)=R_\psi(B(G))$ is a natural generic estimator. Direct and
learned terms can also be composed. An external measurement is another
possible verifier, if defined by the task and consistently applied.
Hard validity is tested separately rather than being treated as a small
soft penalty.

The latent discrepancy and $e_q(G)$ are fundamentally different. A continuous
gradient of the first is not a gradient through NSPPK hashing, an integer
solver or a discrete graph move. A decoder and a graph editor can be
black-box components in this loop. The corrected graph must be re-encoded
and measured, rather than trusting an improvement in the pre-decoder state.

No equivalence is assumed between an approximate learned readout and the
actual property. If the task has an exact verifier, use it where appropriate.
If only a learned verifier is available, freeze and validate it, limit the
search, and report independent evaluation whenever possible. Reduction in
a learned score is not proof of satisfying the real-world goal.

## 5. Closing the outer loop

### 5.1 Experimental learning via verified self-distillation

At experimental-learning round $t$, draw training requests using the current proposer
$P_{\theta_t}$. Realize initial graphs $G_0$ and run a bounded teacher
procedure starting from each actual graph. The teacher may use the latent
field, graph-level feedback or an existing valid structural search. Let
$G_+$ denote its resulting candidate.

Retain an improvement only when $G_+$ is valid, representable in the fitted
schema, and demonstrably better than $G_0$ under the declared measurement.
For example:

$\delta=e_q(G_0)-e_q(G_+) > \epsilon$.

A positive margin prevents trivial changes from being treated as substantial
lessons. Optional quality bounds, deduplication, uncertainty checks and
per-condition limits control the synthetic archive. A difficult condition
need not be excluded just because improvements are rare, but its failure to
yield a teacher must remain visible in the statistics.

The target is the re-encoded **actual** improved graph, not an unrealized
latent proposal. Store its node set $B(G_+)$ and training graph labels and
adjacency as appropriate. Importantly, keep the **original request $q$**.
Replacing it with $C(G_+)$ would teach the model to reconstruct the
realized graph's new descriptor; that is useful augmentation but does not
directly teach it to satisfy the original request. When the corrected graph
only approximately matches the intended condition, this is intentionally
noisy supervision and its weight and acceptance threshold matter.

The updated generator sees both ordinary real pairs (imitation) and accepted
experimental pairs (self-distillation). A schematic objective is

$L_{t+1}=(1-\alpha)L_{\mathrm{real}}+\alpha L_{\mathrm{experiment}}$.

Both losses operate on the same fitted coordinate systems and masked,
permutation-matched target-set representation. Training must preserve a
meaningful real-data contribution. The reverse interpreter and decoder can
initially be kept frozen, so a changing measurement or decoder cannot
explain the apparent improvement. Different synthetic weights and optional
anchoring can be studied on development conditions.

The next experimental-learning round uses the updated proposal network, not merely
the same static archive. New errors can be exposed as its distribution
changes. The improvement criterion applies to the actual start of each
round, rather than to arbitrary unrelated alternatives.

### 5.2 Why experimentation should explore new conditioning states

On a training condition derived from a real graph, a genuine reference
already exists, and its node vectors are usually the strongest direct
supervision. Why imitate an imperfect corrected graph?

Because a finite generator and fixed decoder are not perfect inverse maps.
Corrected realizations can reveal alternative node configurations that the
actual decoding mechanism can use, especially when many graphs share
approximately the same condition, or when a condition is not the encoding
of a previously seen graph. They expose the distribution of errors the
generator actually makes, and may regularize training around feasible
solutions the existing decoder understands.

The strongest motivation is a new conditioning state for which no observed
reference is available: an independent evaluator can establish useful new
supervision. This is a hypothesis, not a dominance argument. Imperfect synthetic teachers
can be inferior to ordinary real targets. Too much synthetic replay can
collapse modes, move the decoder off its trained distribution, perpetuate
wrong inverse mappings, or merely teach local neighborhoods already easy to
generate. The ordinary continuation and unrefined/random teacher controls
are therefore essential to isolating the effect of reflection. Synthetic
examples should supplement real examples, not replace them.

### 5.3 Another route: differentiating through reflection

Where the entire refinement operation is differentiable, one could unroll
the continuous steps and train the proposer to minimize an objective after
refinement. This can also train a learned correction network. A second
objective on the initial proposal would still be needed if the aim is a
better unrefined output, rather than relying on downstream repair.

The computational cost and memory grow with the unrolled refinement. More
importantly, graph construction and exact re-embedding are discrete.
Gradients through a relaxation are at best gradients of the approximation.
Learning from verified corrected examples avoids claiming otherwise and
allows the same outer mechanism to work with non-differentiable graph
correction and exact or learned measurements.

The implementation provides this practical distillation route and an
optional paired preference loss. Let $d(Z,X)$ be the graph-balanced mean
squared node discrepancy after Hungarian matching. For a verified pair
$(X^-,X^+)$, independently match the same predicted node set $Z$ to each
actual graph and add
$[m+d(Z,X^+)-d(Z,X^-)]_+$ to the positive imitation loss, weighted by a
configurable nonnegative coefficient. The margin $m$ encourages the proposer
to be closer to the better realization than to its own previous mistake,
rather than simply minimizing distance to a pseudo-target. Real replay and
positive imitation remain; the ranking term is off by default. Its usefulness
is an empirical question. The optional frozen-head alignment stage addresses a second mismatch:
actual node embeddings need not be optimal inputs to the fitted decoder.
Starting from the corrected graph's re-encoded nodes, take a bounded number
of gradient steps through the frozen typed head to reduce its loss on the
teacher's actual labels and adjacency. An anchor penalty and trust radius
keep the optimized rows close to the actual representation; the additive
constraint is maintained when selected. The lowest measured graph-head loss
iterate becomes the positive latent teaching target, while the paired
preference still compares actual initial and corrected embeddings. This is
an optional approximation of decoder inversion, not a guarantee of
discrete realization. Unrolled training or a stochastic policy-gradient
objective are further possible variants, not necessary conditions for a
closed-loop architecture.

### 5.4 Design sketch

```text
start from the fitted generator, encoder, observer and decoder
fix train, development and final held-out conditions

for each outer round:
    for each selected training request:
        generate an initial hard-valid graph using the current proposer
        refine that actual graph under the declared, bounded objective
        independently re-encode and score the initial and corrected graph
        if corrected graph passes validity and improvement gates:
            store original condition + re-encoded corrected graph

    fine-tune a proposal copy on real replay plus accepted examples
    evaluate on development conditions with the same inference budget
    retain the selected state and report failures and trade-offs

evaluate locked variants on held-out conditions
```

By default the teacher uses the same feedback scorer as generation; an
independent verification function can reject an apparent gain. When that
external measurement is trusted and affordable, the optional
`teacher_objective="verifier"` mode also uses it to rank all actual teacher
candidates. It accepts improvements in this explicitly selected objective
rather than forcing agreement with an unreliable learned proxy. The graph
moves do not change. A grammar-aware verifier is appropriate as an
oracle-assisted upper bound for artificial graphs, not as evidence that a
learned readout understands arbitrary structural conditions.

This procedure is an optional continuation of training, not an automatic
online update every time a user requests a graph. The fitted baseline is
retained. It is distinct from [oracle optimization](05_optimization.md): in
that API an independent objective is used to find a better graph for
a particular request, while the generator weights remain fixed. An oracle
could supply future teaching feedback, but that would require separate,
deliberately selected training data and a stated generalization objective.

## 6. Cognitive parallels and existing machine-learning ideas

The architecture takes inspiration from cognitive processes, not claims of
neural or psychological equivalence.

**Parts and wholes constrain one another.** In interactive-activation models,
word-level representations can influence recognition of the letters
composing them. McClelland and Rumelhart's computational account explains
context-dependent letter perception through reciprocal interactions between
levels. Similarly, the NodeField aims for a configuration whose local
components and global constraints agree. This analogy concerns the direction
of information flow; graph generation and human perception are different tasks.

**Construction and review can interleave.** Flower and Hayes' cognitive
model of writing described planning, producing and reviewing as recursively
organized processes, with goals and the evolving text shaping subsequent
decisions. This is a useful analogy: the whole intended meaning is not
simply produced from left to right. What has actually been written becomes
a new source of evidence for reviewing the original goal. Our conditioning
vector is externally specified, whereas human writers may discover or
revise their goals during writing.

**Discrepancies can drive revision.** Predictive-coding models such as Rao and
Ballard's hierarchical visual model use mismatches between top-down
predictions and lower-level signals. The common principle is the use of
residuals to drive an iterative process. NodeField's error instead compares
a specified global request with a readout from a constructed object. It
does not claim to implement cortical feedback or a theory of consciousness.

The outer loop also has machine-learning precedents. Expert Iteration
(Anthony, Tian and Barber, 2017) alternates an expensive planning procedure
and imitation learning, transferring improved choices back to a fast
policy. Dataset Aggregation (DAgger; Ross, Gordon and Bagnell, 2011) uses
supervision on states visited by an evolving learner rather than only on
the original expert distribution. Both are useful precedents for why a
teacher should operate on current proposals. Their particular assumptions
and guarantees do not transfer automatically to graph-level improvement
filtering or conditional node-set prediction.

The research contribution investigated here is the integration of this family of
ideas with permutation-invariant conditional graph generation, explicit
reverse context, feasible realization and verified structural refinement,
including non-additive conditions. Reflection describes a computational
function, not understanding, consciousness or independent agency.

## 7. How to establish that the loop genuinely helps

The test must separate teacher success from the student's generalization.
Showing that a refined graph has a smaller measured discrepancy is not
sufficient; the proposer must generate better *new* graphs after learning.

| Question | Evidence required |
|---|---|
| Can reflection supply useful lessons? | Report how many starts yield valid, distinct improvements; before/after discrepancy; correction effort and teacher acceptance. |
| Has the proposer internalized correction? | Compare initial decoded graphs, without extra correction, at identical held-out conditions and matched seeds. |
| Does the benefit persist through normal generation? | Compare actual final graphs after matching correction evaluations, candidate counts, decoder constraints and stopping policy. |
| Are gains due to reflection rather than training longer? | Compare unchanged checkpoint and real-only continuation using matched optimizer work; where feasible, include equally many random/unrefined generated teachers. |
| Is the learned observer being exploited? | Evaluate independently of the teaching score: exact artificial structural criteria and actual molecular NSPPK; include validity, diversity and count accuracy. |
| Is reflection amortized? | Plot quality versus inference latency or measured evaluations, alongside one-time teacher acquisition and continuation cost. |

Artificial graph evaluation can use class-disjoint conditions so that a
specific combination of cycle size, path length and branching has not
appeared in training. Exact grammar membership and realized parameter
errors are independent of the learned observer; the grammar should not be
silently invoked as a domain-specific repair algorithm in a general
learned-feedback comparison. For interpolation, measure both pointwise
condition fidelity and progress; a constant output can look artificially
smooth.

Molecular evaluation uses scaffold-disjoint reference molecules, exposing
only the requested descriptor (and any permitted count coordinates) to the
generator. Raw NSPPK relative error, cosine similarity, count accuracy,
connected chemical validity, novelty and diversity should be recorded.
NSPPK agreement is not necessarily an isomorphic reconstruction; exact
identity is a separate metric, and chemical validity does not establish
synthesizability or downstream efficacy.

A validation panel may select the outer round, synthetic weight, learning
rate and teacher budget. The final held-out panel must not be used to
select these settings or to fit the observer, optimizer, encoder or
synthetic targets. Repeated draws of one condition are not independent
conditions; draw-level outcomes can be aggregated and paired uncertainty
estimated across conditions. Report invalid or unavailable samples
explicitly in addition to valid-only means.

A positive result is a better distribution of initial realized structures
than the real-only continuation at a matched inference budget, preferably
without losing validity or diversity and with maintained final quality.
A benefit in final graphs only may still be useful but must be explained;
a smaller internal reverse error without better realized outputs is not
successful generalization. The prior reward-distillation result is why
these tests, not a decreasing training loss, are the central criterion.

### 7.1 A warning from optimizing learned interpretation

In the new [matched teacher-only sweep](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/reflective_teacher_sweep/README.md),
48 distinct artificial training classes received the same initial draws.
With a 96-evaluation budget and generic same-size relabeling, optimizing the
learned reverse readout reduced its own discrepancy from 1.420 to 0.244
(83%). Independently measured grammar error, however, **increased** from
62.56 to 73.50 (17.5%). Thirty-five of the 48 cases became structurally
worse. Increasing search capacity did not increase understanding of the
condition; it exposed the readout's extrapolation error.

Using the exact structural discrepancy as an explicitly selected external
teacher objective, with the same generic graph moves and budget, reduced
grammar error from 62.56 to 41.58 (33.5%), improving all 48 cases. None
was an exact reconstruction. This is a training-side teacher diagnostic,
not evidence of a better trained student and not a claim of learned-only
generalization. It shows both why verification matters and why a
differentiable observer alone is not sufficient: the stronger inner loop
can exploit errors of an approximate interpretation.

### 7.2 Measured student outcomes and the representation intervention

The [matched reflective-learning experiments](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/reflective_learning/README.md)
do not establish an outer-loop generative improvement. On 51 unseen
artificial classes with two matched random seeds and eight draws per
request, the validation-selected reflective model attained mean grammar
error 59.13 versus 56.83 for the frozen model and 58.60 for real-only
continuation. The exact artificial teachers produced much better training
graphs, but those corrections were not reliably internalized. On 100
held-out molecular queries with two seeds and matched eight draws, the
validation-selected residual-transfer student returned 120/200 feasible
molecules versus 133/200 for both controls; ungated descriptor cosine was
similar. A fresh second round restored the previous best weights, reproducing
the same test outcomes. The larger 44,653-molecule checkpoint and fractional
condition tests likewise do not justify making reflection the default.

The follow-up [structural representation diagnostics](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/reflective_observer_diagnostics/README.md)
clarify why measuring and representing the intended structure matter:

- Increasing clean reverse-observer samples from 2,048 to 30,720
  improved exact parameter recovery on valid validation graphs from
  168/204 to 204/204, but learned-score optimization increased real
  grammar error on malformed graphs. A calibrated learned error predictor
  trained on 8,192 clean, generated and generically edited graphs instead
  improved independent grammar error from 62.56 to 53.00. Its structural
  error labels were training supervision, not inference-time rules.
- Unlabeled AbstractGraph decomposition feedback recovered four exact
  unlabeled topologies where the initial graphs had none; learning a
  q-to-decomposition target without the reference recovered two. Label
  agreement must be handled separately.
- Directly substituting the AbstractGraph node transformer and retraining
  the same neural architecture with 3,072 matched artificial graphs reduced
  mean best-of-four grammar error from 64.71 to 34.49 (−46.7%; 46/51
  improvements; paired interval −36.29 to −24.08). Eight out of 51
  topologies and three labeled grammar members were exact, compared to
  zero with NSPPK. This is promising exploratory evidence for the
  **representational domain prior**, not the reflective pseudo-training
  mechanism.
- A fully opaque-conditioning proof uses 1,536 graphs with externally
  computed 24-dimensional vectors. The original four structural
  parameters are removed. A learned planner predicts both counts for
  50/51 independent requests, and the learned linear readout estimates
  the actual reference vectors to 0.63% mean relative error. All 51
  generated requests decode. No sum formula is supplied to the proposer.

These experiments motivate a modular expert-supplied representation, a
learned interpreter trained on the distribution in which it will be
optimized, and independent verification before a correction is used as
supervision. The architecture supports reflection, but it should not
automatically modify a fitted generator just because its internal
proxy has improved.

See executed [Notebook 07](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/07_experimental_learning.ipynb)
and [Notebook 08](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/08_abstract_structure_conditioning.ipynb).

## 8. Where this may lead

The broad architectural interpretation is **generation through reciprocal
constraint satisfaction**, with a second timescale for assimilating useful
corrections. An intention conditions construction, interactions establish
coherence, and interpretation lets the system check whether the structure
realizes the intention. A verified improvement can then teach the
constructor itself.

A learned set-to-condition map removes the need for an analytically specified
sum constraint. It makes this architecture relevant to other controllable
structured generators, in which an intention describes functional or
semantic properties not available as an additive descriptor.
General-purpose does not mean assumption-free: object representation,
validity checks and condition interpretation must be appropriate to the
domain, and good extrapolation is not guaranteed.

The empirical question is whether interleaving imitation and independently
evaluated experimentation expands the generator's competence beyond
observed examples. Measure this on untouched conditions, against matched
imitation-only continuation and with fidelity, feasibility and diversity
reported separately.

## References and primary sources

- McClelland, J. L., & Rumelhart, D. E. (1981).
  [An interactive activation model of context effects in letter perception:
  Part 1. An account of basic findings](https://stanford.edu/~jlmcc/papers/McClellandRumelhart81.pdf).
  *Psychological Review*, 88(5), 375–407.
- Flower, L., & Hayes, J. R. (1981).
  [A cognitive process theory of writing](https://eva.fic.udelar.edu.uy/pluginfile.php/26559/mod_resource/content/1/Flower%20y%20Hayes%201981.pdf).
  *College Composition and Communication*, 32(4), 365–387.
- Rao, R. P. N., & Ballard, D. H. (1999).
  [Predictive coding in the visual cortex: a functional interpretation of
  some extra-classical receptive-field effects](https://doi.org/10.1038/4580).
  *Nature Neuroscience*, 2, 79–87.
- Ross, S., Gordon, G., & Bagnell, D. (2011).
  [A reduction of imitation learning and structured prediction to no-regret
  online learning](https://proceedings.mlr.press/v15/ross11a.html).
  *Proceedings of AISTATS*, 627–635.
- Anthony, T., Tian, Z., & Barber, D. (2017).
  [Thinking fast and slow with deep learning and tree search](https://proceedings.neurips.cc/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html).
  *Advances in Neural Information Processing Systems*, 30.

Repository evidence and reproducibility are maintained separately in
[experiments](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/README.md). This white paper describes the architecture, historical evidence, optional learning mechanism, and the measured limitations and successes of the new experiments.

## 9. Learning from feasibility-guided experiments

A learned structural-support estimator can supply an additional source of
experimental evidence. It is not a chemical oracle or a probability of
feasibility: it reports whether a graph contains structural features that
were absent from the positive training set. The trained estimator remains
frozen, and the domain still enforces hard chemical and graph constraints.

### 9.1 Hypotheses obtained by interpolating observations

Draw a random observed conditioning vector and select one of its k nearest
eligible neighbors. Interpolate the **raw** conditioning coordinates:

`q = (1 − α) q_left + α q_right`, with `0 < α < 1`.

There need not be a real graph with precisely this condition. The
conditioning-vector computation remains external to NodeField. Optional
group keys restrict endpoint pairs to compatible discrete metadata; for
molecular NSPPK we group by node and edge counts, so a fractional request
does not imply fractional atoms or bonds. Generation still predicts the
atom inventory from the interpolated condition.

An alternative, adopted from the [MIMIC local-neighbor displacement
policy](https://github.com/fabriziocosta/MIMIC/blob/master/docs/WHITEPAPER.md#policy-b-local-displacement-transfer), transfers an observed direction from one neighborhood to another:

`q_new = q_A + λ (q_C − q_B)`.

Here B is a neighbor of A and C is a neighbor of B; optionally require
the B–C relation to be mutual. This explores states beyond the line between
two observations, while borrowing locally observed directions rather than
adding arbitrary noise. Group keys preserve discrete metadata. A
caller-supplied projection can enforce descriptor support (e.g. nonnegative
NSPPK coordinates); its distortion is reported explicitly. Neither
interpolation nor displacement guarantees that a fractional condition can
be realized by a graph.

Use training-side neighbors to generate experimental training examples;
use independent validation and test scaffold partitions for evaluation.
A condition interpolated between two graphs is a hypothesis about a
possible descriptor, not a claim about physical realizability.

### 9.2 Global and local feasibility evidence

Let `v[i, j]` be the contribution of base node i to the forbidden
feature count of feasibility estimator j. The vectorizer already computes
sparse per-node feature rows. Multiplying each row by the corresponding
frozen forbidden-bucket mask gives the node-local violation matrix.
The global violation count is exactly:

`V(G) = Σ_i Σ_j v[i, j]`.

This is a count of forbidden **feature incidences**, including overlapping
subgraphs and their existing weights, not necessarily the number of distinct
forbidden fragments. The scalar and per-node diagnostics therefore contain
the same total evidence, but the local matrix supplies credit assignment.
A nonzero count is not a calibrated probability.

During bounded search use two separate measurements: the actual-graph
conditioning discrepancy `e(q, G)` and the violation count normalized by
the node count. The current search cost is

`e(q, G) + λ V(G) / |G|`.

This is a search heuristic, not a replacement for the hard Boolean
decision. In particular, a familiar but irrelevant graph with zero
violations should not be preferred as a training target. Keep the condition
fixed, preserve the planned node and edge counts and type inventory, and
accept a teaching graph only if the independent Boolean estimator passes,
the composite objective improves, and the conditioning error is at most
a declared tolerance worse than its original value.

### 9.3 Three matched experimental search policies

- **Gate:** use only the Boolean pass/fail decision when choosing search
  parents; when no initial candidate passes, try edits of the initial
  candidates. Never expand an infeasible edit as a new stepping stone.
- **Count:** use the graded scalar cost, including infeasible but hard-valid
  intermediate graphs, to escape the discontinuous Boolean filter.
- **Local:** use exactly the same scalar cost and scored-candidate budget as
  Count. In addition, prioritize proposed edits that touch nodes with
  high violation burden, while retaining random exploration. The
  priority of an edit is the sum of involved-node burdens divided by
  the square root of the number of involved nodes. No additional
  molecule-specific motif repair rule is given to the generator.

All modes measure actual decoded graphs, deduplicate canonical identities,
and check chemical sanitization and connectivity before scoring. For
accepted experimental examples, train on their actual re-encoded node
sets under the original interpolated request, interleaving real imitation
examples. A discovery may be a novel feasible graph without outperforming the nearest
observed example in conditioning space. That distinction is vital. For
interpolation, the original endpoints can be extraordinarily close to the
target. Measure the nearest observed descriptor error across the training
set, and select useful gap hypotheses without inspecting held-out results.

If the achieved state can be observed independently, an optional transfer
policy labels the verified graph with that achieved conditioning rather
than its imperfect requested conditioning. This supplies exact supervision
for a newly discovered object and still retains the original hypothesis
and its fidelity in the report. For opaque conditions without such an
observer, train under the original request and apply stronger fidelity
verification. The achieved-label policy is an alternative to
same-request preference learning.

A final feasible repair is a discovery, but it is not proof
that the generator has internalized the discovery. That requires a
separate matched continuation experiment and untouched conditioning queries.

A second, optional use of local credit assignment is in experimental
learning itself. Match the initial and corrected actual-node sets
independently to the predicted slots. Transport the initial graph's
measured per-node violation weights through the matching permutation and
apply a margin preference toward the corrected node embeddings, weighted
only at affected slots. This avoids assuming a serialization or a common
node-ID assignment across different generated alternatives. An already
feasible initial graph contributes no local preference loss. The ordinary
positive teacher loss and real imitation replay remain intact. This is
optional, and its merit must be tested separately from localized search.

### 9.4 Measured distinction: improving a search is not improving a learner

On 256 scaffold-held-out molecular interpolation requests, the first
draw passed structural support on 60 requests. At the same 48 additional
scored edits, the Boolean-only, global-count and local-credit policies
reached 185, 231 and 243 feasible results respectively. The node-local
advantage over count search was +4.7 percentage points (paired 95%
bootstrap interval +1.2 to +8.2). Conditioning discrepancy also improved
relative to the original draw. This supports local credit assignment at
the graph-repair stage.

However, proximity to observed endpoints matters: a repaired graph can
be worse supervision for an interpolation than a nearby observed molecule.
Selecting larger training-side gaps found more genuinely improved hypotheses,
but simply increasing numerical novelty via MIMIC-style neighbor
displacement was not enough. Even smaller and PCA-based displacements
largely failed to beat the nearest observed descriptors. A displacement
in hashed feature space is not necessarily a transferable structural edit.
An externally observed achieved context is an alternative precise label
for an experimentally discovered graph.

The full [feasibility experimentation report](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/molecular/feasibility_experimentation/README.md)
and [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/notebooks/archive/12_feasibility_experimentation.ipynb)
separate repair improvement, novel discovery, student-only transfer,
and a differentiable support readout learned from actual localized
violations. Keep successful graph search distinct from an established
benefit to generator learning.

See [API](03_api.md#learn-from-experimentation) for the optional
`FeasibilityGuidance`, `local_preference_weight`, `achieved_fraction`
and neighbor hypothesis utilities.

### 9.5 Interleaving feasibility learning with ordinary NodeField training

Notebook [02_train_zinc](../notebooks/01_train_mol.ipynb) now
enables this option by default. Unlike an extra distillation pass, the
generator and its learned feasibility readout alternate updates during
the same node-training stage. The general API is:

```python
from nodefield import FeasibilityLearningSettings, TrainingSettings

training = TrainingSettings(
    node_steps=10_000,
    patience=8,
    feasibility_learning=FeasibilityLearningSettings(
        weight=.2, warmup_steps=500, refresh_interval=250,
        conditions_per_refresh=64, draws=2, workers=8,
    ),
)
# Set training in PipelineSettings (or ExperimentConfig), then call
# model.fit(batches, validation_batches=validation_batches,
#           feasibility_examples=training_examples).
```

1. Fit the exact feasibility estimator only on the observed training
   graphs, and train the graph head and node field by imitation.
2. After warm-up, periodically generate from a bounded sample of the current
   training batch's **original, unnormalized** conditions. Decode and measure
   per-node forbidden-feature incidences. Failed decodes have no meaningful
   local labels and are counted but not assigned invented targets.
3. Fit the equivariant readout on a bounded FIFO buffer of recent proposals
   and actual violation labels, reserving half of each minibatch for fresh
   measurements when available. Freeze its parameters. Add the mean
   predicted log-incidence to the ordinary graph-balanced node, graph and
   context loss, weighted by the configured coefficient. Repeat using newly
   decoded fields, rather than relying on a permanently stale surrogate.
4. Use the same independent validation conditions and generation seed at
   each checkpoint. Select by imitation validation plus weighted measured
   feasibility severity and actual condition discrepancy; each measured
   penalty is bounded, and failed decodes incur maximum penalty. The
   evolving readout is never used as the validation authority. Patience does
   not terminate the field before its feasibility warm-up completes.

With verbose training, the main optimizer-step bar pauses during exploration
and validation. A secondary bar reports completed proposal decodes, readout
updates, imitation-validation batches and actual-graph fidelity checks.

The readout is a training-time auxiliary network; the saved generator and
exact feasibility estimator suffice for inference. Generation still uses
the Boolean estimator and optional deduplication, with no relaxed feasibility
threshold. Its optional [node-local repair](03_api.md#optional-node-local-feasibility-repair-at-generation-time)
uses measured violations to rescue rejected proposals; it does not train or alter
the saved model. A decoder must preserve proposal slot identifiers and an estimator
must expose `node_violations(graphs)`. No NSPPK-specific assumption is made
by the feasibility learner.

Set `feasibility_learning=None` (or `LEARN_FEASIBILITY=False` in the
notebook) for ordinary imitation. The earlier frozen-readout ablation
supports this direction but did not establish an improvement relative to
matched additional imitation. The new interleaved schedule is not yet a
demonstrated quality improvement; compare it against the same training
budget without this term using independently decoded held-out graphs.

### 9.6 Artificial graphs: reuse the same training loop

[Artificial training](../notebooks/03_train_artificial.ipynb) enables the same
`FeasibilityLearningSettings` schedule. Both domains use the shared
`StructuralFeasibilityEstimator` to measure forbidden feature incidences
at actual base nodes. The domain determines the decomposition and how to
obtain training graphs, not the feasibility learner.

For artificial graphs, the default decomposition is unlabeled: radius-one
and radius-two neighborhoods, cycles, unions of short shortest paths, and
degree patterns. The estimator learns the union of observed feature
support on the training partition only. The four conditioning parameters,
motif labels and exact grammar are not supplied to the estimator. Because
repeated unlabeled isomorphic graphs contribute the same support under the
default decomposition for trees and unicyclic graphs, fitting verifies
isomorphism and processes one representative per shape. Multicyclic or
custom-decomposition graphs are processed without this shortcut.

The same node-local readout and replay loop supervise the generator. The
condition reconstruction and typed decoder still learn the requested
structural and label information from imitation. The current generic
artificial notebook uses a learned request planner, so validation measures
the learned set-to-context discrepancy on decoded graphs, alongside actual
structural feasibility and imitation loss. The exact grammar checker is
reserved for independent final evaluation and does not select checkpoints.
The earlier explicit analytic planner can still be selected as an experiment
baseline and uses its historical grammar-validation criterion. A feasible
graph can belong to the wrong condition, so both measurements are necessary.

The artificial notebook's final held-out evaluation is deliberately
unfiltered: it reports exact grammar fidelity and learned structural
support acceptance separately, including the acceptance of the real held-out
reference graphs as a coverage calibration. `USE_FEASIBILITY=True` can additionally
enable rejection during generation, but rejection must not be confused
with learned improvement. A condition-disjoint split can contain novel
fragment types not present in training; the learned support estimator is
not a certificate of grammatical membership or extrapolation.
