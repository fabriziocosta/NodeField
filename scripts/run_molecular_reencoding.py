"""Real-molecule experiment for conditional proposals and typed re-encoding.

This is deliberately a small, inspectable chemistry benchmark, not a molecular
design or validity guarantee. It uses the actual NodeField mixture proposal
module and a chemistry-specific constrained initializer, not the regular
score-field/ILP graph-generator facade. Atom/bond inventories are explicit
request conditions. Branch count is a genuinely soft condition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import networkx as nx
import scipy
import sklearn
from scipy.optimize import Bounds, LinearConstraint, milp, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from rdkit import Chem, RDConfig, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
import torch

from conditional_node_field_graph_generator.conditional_mixture_proposal import (
    ConditionalMixtureProposal, fit_mixture_proposal,
)

# Neutral main-group heavy atoms. H is implicit. Excludes stereo/isotopic/charged
# distinctions, radicals and unsupported valence states. An aromatic-inclusive
# sensitivity run uses deterministic Kekule single/double/triple bond orders.
ELEMENTS = ("C", "N", "O", "F")
MAX_VALENCE = np.array([4, 3, 2, 1], dtype=int)
BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DEFAULT_OUTPUT = Path("artifact/molecular_reencoding")


@dataclass
class MoleculeCase:
    smiles: str
    atoms: np.ndarray
    adjacency: np.ndarray

    @property
    def condition(self):
        return condition_vector(self.atoms, self.adjacency)


def condition_vector(atoms, a):
    """Counts [C,N,O,F,single,double,triple,branch]. Branches = degree >= 3."""
    atom_counts = np.bincount(atoms, minlength=len(ELEMENTS))
    bonds = a[np.triu_indices(len(a), 1)]
    bond_counts = np.bincount(bonds, minlength=4)[1:]
    return np.r_[atom_counts, bond_counts, ((a > 0).sum(axis=1) >= 3).sum()]


def molecule(atoms, a, *, allow_aromatic=False):
    """Convert typed adjacency to a neutral RDKit molecule; None if unsupported."""
    if np.any(a.sum(axis=1) > MAX_VALENCE[atoms]):
        return None
    try:
        rw = Chem.RWMol()
        for t in atoms:
            rw.AddAtom(Chem.Atom(ELEMENTS[t]))
        for i, j in zip(*np.where(np.triu(a, 1))):
            rw.AddBond(int(i), int(j), BOND_TYPES[int(a[i, j])])
        mol = rw.GetMol()
        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        if any(x.GetNumRadicalElectrons() or x.GetFormalCharge() or
               (x.GetIsAromatic() and not allow_aromatic) for x in mol.GetAtoms()):
            return None
        return mol
    except (ValueError, RuntimeError, KeyError):
        return None


def case_from_mol(mol, min_size=6, max_size=14, *, allow_aromatic=False):
    if mol is None or not min_size <= mol.GetNumAtoms() <= max_size:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(x.GetSymbol() not in ELEMENTS or x.GetFormalCharge() or
           x.GetNumRadicalElectrons() or (x.GetIsAromatic() and not allow_aromatic) or x.GetIsotope()
           for x in mol.GetAtoms()):
        return None
    # The graph domain is explicitly non-stereochemical; equivalent
    # stereoisomers are deduplicated before splitting.
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    if allow_aromatic:
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except (ValueError, RuntimeError):
            return None
    atoms = np.array([ELEMENTS.index(x.GetSymbol()) for x in mol.GetAtoms()], dtype=int)
    a = np.zeros((len(atoms), len(atoms)), dtype=np.int8)
    for b in mol.GetBonds():
        order = int(b.GetBondTypeAsDouble())
        if order not in BOND_TYPES:
            return None
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        a[i, j] = a[j, i] = order
    rebuilt = molecule(atoms, a, allow_aromatic=allow_aromatic)
    if rebuilt is None or Chem.MolToSmiles(rebuilt, isomericSmiles=False) != canonical:
        return None
    return MoleculeCase(canonical, atoms, a)


def load_cases(source=None, *, allow_aromatic=False, min_size=6, max_size=14):
    source = Path(source or (Path(RDConfig.RDDataDir) / "NCI" / "first_5K.smi"))
    cases = {}
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        with rdBase.BlockLogs():
            case = case_from_mol(Chem.MolFromSmiles(line.split()[0]), min_size=min_size,
                                 max_size=max_size, allow_aromatic=allow_aromatic)
        if case is not None:
            cases[case.smiles] = case
    return [cases[k] for k in sorted(cases)], {
        "filename": source.name,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source": "RDKit distribution Data/NCI/first_5K.smi, public NCI compound sample",
        "source_url": "https://github.com/rdkit/rdkit/blob/master/Data/NCI/first_5K.smi",
        "rdkit": rdBase.rdkitVersion,
        "allow_aromatic": allow_aromatic,
        "bond_representation": "RDKit canonical-SMILES Kekule single/double/triple" if allow_aromatic else "nonaromatic single/double/triple",
        "unique_filtered_molecules": len(cases),
    }


def describe_cases(cases):
    """Data diversity accounting; no embedding/model information."""
    def histogram(values):
        return {str(k):int(v) for k,v in sorted(Counter(values).items())}
    cyclic=0
    aromatic=0
    has_double=has_triple=0
    element_support=Counter()
    for case in cases:
        c=case.condition
        cyclic+=int(sum(c[4:7])-len(case.atoms)+1>0)
        has_double+=int(c[5]>0);has_triple+=int(c[6]>0)
        for i,label in enumerate(ELEMENTS):
            element_support[label]+=int(c[i]>0)
        aromatic+=int(any(a.GetIsAromatic() for a in Chem.MolFromSmiles(case.smiles).GetAtoms()))
    return {"molecules":len(cases),"size":histogram(len(x.atoms) for x in cases),
            "edge_count":histogram(int(sum(x.condition[4:7])) for x in cases),
            "branch_count":histogram(int(x.condition[-1]) for x in cases),
            "acyclic":len(cases)-cyclic,"cyclic":cyclic,"aromatic":aromatic,
            "with_double_bond":has_double,"with_triple_bond":has_triple,
            "element_support":dict(element_support)}


def split_cases(cases, seed=181):
    """Unique molecules split by size/branch stratum; one condition unseen.

    Select the fixed inventory from corpus counts alone, never model scores.
    Reserve one interior branch class completely. Reserve at least one train
    example for each other requested branch class. Dedup occurs before split.
    """
    counts=Counter(tuple(x.condition) for x in cases)
    inv=defaultdict(list)
    for key,n in counts.items():
        inv[key[:-1]].append((key[-1],n))
    eligible=[k for k in inv if len(inv[k])>=3 and any(
        min(b for b,_ in inv[k])<b<max(b for b,_ in inv[k]) and n>=2 for b,n in inv[k])]
    best=max(eligible,key=lambda k:(len(inv[k]),sum(n for _,n in inv[k]),-sum(k[:4]),k))
    branch_cells=sorted(inv[best])
    held_branch=min((n,b) for b,n in branch_cells
                    if branch_cells[0][0]<b<branch_cells[-1][0] and n>=2)[1]
    sweep=[np.array(best+(b,),dtype=int) for b,_ in branch_cells]
    rng=np.random.default_rng(seed)
    train,test=[],[]
    strata=defaultdict(list)
    sweep_rows=defaultdict(list)
    for case in cases:
        c=tuple(case.condition)
        if c[:-1]==best:
            sweep_rows[c[-1]].append(case)
        else:
            strata[(len(case.atoms),c[-1])].append(case)
    for branch,rows in sorted(sweep_rows.items()):
        rows=[rows[i] for i in rng.permutation(len(rows))]
        if branch==held_branch:
            test.extend(rows)
        else:
            n_test=max(1,round(len(rows)*.24)) if len(rows)>=3 else 0
            test.extend(rows[:n_test]); train.extend(rows[n_test:])
    for key,rows in sorted(strata.items()):
        rows=[rows[i] for i in rng.permutation(len(rows))]
        n_test=max(1,round(len(rows)*.24)) if len(rows)>=3 else 0
        test.extend(rows[:n_test]);train.extend(rows[n_test:])
    assert not {x.smiles for x in train}&{x.smiles for x in test}
    assert not any(tuple(x.condition)==best+(held_branch,) for x in train)
    return train,test,sweep

def raw_embeddings(atoms, batch):
    """Permutation-equivariant batched local structural encoder, no learned weights.

    Includes atom class, degree, valence, typed immediate neighbours, exact
    distance-2/3 atom counts, triangle participation and branching. Weights are
    normalized separately on training data. No molecule-level target identifier.
    """
    a = np.asarray(batch)
    if a.ndim == 2:
        a = a[None]
    b, n, _ = a.shape
    one = np.eye(len(ELEMENTS), dtype=np.float32)[atoms]
    ab = (a > 0).astype(np.float32)
    degree = ab.sum(-1)
    ones = np.broadcast_to(one, (b, n, one.shape[-1]))
    immediate = [(a == order).astype(np.float32) @ one for order in BOND_TYPES]
    eye = np.eye(n, dtype=bool)[None]
    two = (ab @ ab) > 0
    two_only = two & ~(ab.astype(bool) | eye)
    three = ((ab @ ab) @ ab) > 0
    three_only = three & ~(two | ab.astype(bool) | eye)
    triangles = np.diagonal((ab @ ab) @ ab, axis1=1, axis2=2) / 2
    return np.concatenate([
        ones, degree[..., None], a.sum(-1)[..., None], *immediate,
        two_only.astype(np.float32) @ one, three_only.astype(np.float32) @ one,
        triangles[..., None], (degree >= 3)[..., None],
    ], axis=-1).astype(np.float32)


class MolecularEncoder:
    def __init__(self, train):
        self.scaler = StandardScaler().fit(np.concatenate([
            raw_embeddings(x.atoms, x.adjacency)[0] for x in train
        ]))
        # Ignore very rare/constant dimensions rather than making each rare
        # motif overwhelmingly more costly than all other features.
        self.scaler.scale_ = np.maximum(self.scaler.scale_, .35)

    def encode(self, atoms, a):
        raw = raw_embeddings(atoms, a)
        return self.scaler.transform(raw.reshape(-1, raw.shape[-1])).reshape(raw.shape)

    def decode_features(self, z):
        return self.scaler.inverse_transform(z)


class NSPPKMolecularEncoder:
    """Actual NodeNSPPK on typed molecular graphs; train-only SVD/scaling.

    Unlike handcrafted features, atom class and degree are not explicit
    coordinates. Fit auxiliary predictors on the training embeddings for the
    same typed initializer. The mixture model and reconstruction objective
    both operate solely in the NSPPK/SVD coordinate system.
    """
    def __init__(self, train, seed=52):
        from nsppk import NodeNSPPK
        from sklearn.decomposition import TruncatedSVD
        from scipy.sparse import vstack

        self.node_kernel=NodeNSPPK(radius=1,distance=2,connector=0,nbits=10,
                                  dense=False,parallel=False)
        graphs=[self.graph(x.atoms,x.adjacency) for x in train]
        self.node_kernel.fit(graphs)
        rows=self.node_kernel.transform(graphs)
        self.svd=TruncatedSVD(n_components=32,random_state=seed)
        all_rows=vstack(rows)
        self.svd.fit(all_rows)
        reduced=self.svd.transform(all_rows)
        self.scaler=StandardScaler().fit(reduced)
        self.scaler.scale_=np.maximum(self.scaler.scale_,.05)
        z=self.scaler.transform(reduced).astype(np.float32)
        # Cache only fixed training encodings; no target-based retrieval.
        self._train_cache={}
        offset=0
        for case in train:
            end=offset+len(case.atoms)
            self._train_cache[self._key(case.atoms,case.adjacency)]=z[offset:end]
            offset=end
        targets=np.concatenate([case.atoms for case in train])
        degrees=np.concatenate([(case.adjacency>0).sum(-1) for case in train])
        rng=np.random.default_rng(seed)
        noisy=np.concatenate([z,z+rng.normal(0,.12,z.shape)])
        self.atom_predictor=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=2,
                            n_jobs=1,random_state=seed).fit(noisy,np.tile(targets,2))
        self.degree_predictor=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=2,
                            n_jobs=1,random_state=seed+1).fit(noisy,np.tile(degrees,2))

    @staticmethod
    def graph(atoms,a):
        names={1:"single",2:"double",3:"triple"}
        graph=nx.Graph()
        graph.add_nodes_from((i,{"label":ELEMENTS[t]}) for i,t in enumerate(atoms))
        for i,j in zip(*np.where(np.triu(a,1))):
            graph.add_edge(int(i),int(j),label=names[int(a[i,j])])
        return graph

    @staticmethod
    def _key(atoms,a):
        return np.asarray(atoms,dtype=np.int8).tobytes(),np.asarray(a,dtype=np.int8).tobytes()

    def encode(self,atoms,a):
        from scipy.sparse import vstack
        batch=np.asarray(a)
        if batch.ndim==2:
            batch=batch[None]
        outputs=[None]*len(batch)
        pending=[]
        for i,mat in enumerate(batch):
            row=self._train_cache.get(self._key(atoms,mat))
            if row is None:
                pending.append(i)
            else:
                outputs[i]=row
        if pending:
            graphs=[self.graph(atoms,batch[i]) for i in pending]
            rows=self.node_kernel.transform(graphs)
            values=self.scaler.transform(self.svd.transform(vstack(rows))).astype(np.float32)
            values=values.reshape(len(pending),len(atoms),-1)
            for i,z in zip(pending,values):
                outputs[i]=z
        return np.stack(outputs)

    def decode_features(self,z):
        # Return exactly the coordinates needed by TypedInitializer:
        # four atom-class probabilities followed by expected degree.
        prob=np.zeros((len(z),len(ELEMENTS)))
        prob[:,self.atom_predictor.classes_.astype(int)]=self.atom_predictor.predict_proba(z)
        degree=self.degree_predictor.predict_proba(z)@self.degree_predictor.classes_
        return np.c_[prob,degree]


def pair_features(z, i, j, c):
    x, y = z[i], z[j]
    return np.concatenate([x+y, np.abs(x-y), x*y,
                           np.broadcast_to(c, (len(i), len(c)))], axis=1)


class TypedInitializer:
    """Learn typed pair probabilities and make a feasible initial simple graph.

    Atom-class slots are assigned by min-cost matching to the requested atom
    inventory (never the unknown true slot order). The MILP chooses one of
    nonedge/single/double/triple per pair, exact bond inventory, bounded
    valence, and degree soft slack. Connectivity is enforced with lazy cuts.
    """

    def __init__(self, encoder, scaler, train, seed, *, allow_aromatic=False):
        self.encoder = encoder
        self.scaler = scaler
        self.allow_aromatic=allow_aromatic
        feats, labels = [], []
        rng = np.random.default_rng(seed)
        for case in train:
            z = encoder.encode(case.atoms, case.adjacency)[0]
            c = scaler.transform(case.condition[None])[0]
            i, j = np.triu_indices(len(z), 1)
            feats.append(pair_features(z, i, j, c))
            labels.append(case.adjacency[i, j])
            # Mild feature noise, training graphs only.
            feats.append(pair_features(z+rng.normal(0,.12,z.shape), i, j, c))
            labels.append(case.adjacency[i, j])
        self.classifier = ExtraTreesClassifier(
            n_estimators=64, min_samples_leaf=3, max_features=.8,
            n_jobs=1, random_state=seed,
        ).fit(np.concatenate(feats), np.concatenate(labels))

    def initial_graph(self, z, requested, *, time_limit=8.0, degree_weight=.5):
        raw = self.encoder.decode_features(z)
        desired_atoms = np.repeat(np.arange(len(ELEMENTS)), requested[:len(ELEMENTS)])
        n = len(z)
        if n != len(desired_atoms):
            raise ValueError("Requested inventory doesn't match proposal node count")
        cost = ((raw[:, None, :len(ELEMENTS)] - np.eye(len(ELEMENTS))[desired_atoms])**2).sum(-1)
        r, s = linear_sum_assignment(cost)
        atoms = np.empty(n, dtype=int)
        atoms[r] = desired_atoms[s]
        i, j = np.triu_indices(n, 1)
        m = len(i)
        c = self.scaler.transform(requested[None])[0]
        predicted = self.classifier.predict_proba(pair_features(z, i, j, c))
        probability = np.full((m, 4), 1e-6)
        probability[:, self.classifier.classes_.astype(int)] = predicted
        odds = np.log(np.maximum(probability[:, 1:], 1e-6)) - np.log(np.maximum(probability[:, :1], 1e-6))
        degree_target = np.clip(np.rint(raw[:, len(ELEMENTS)]), 1, MAX_VALENCE[atoms])
        # Pair-major binary typed bond variables + one degree slack per node.
        size = m*3+n
        cost = np.r_[-odds.ravel(), np.full(n, degree_weight)]
        constraints = []
        def add(indices, values, lo, hi):
            constraints.append((np.asarray(indices, dtype=int), np.asarray(values, dtype=float), lo, hi))
        ids = np.arange(m*3).reshape(m, 3)
        for pair in ids:
            add(pair, [1,1,1], 0, 1)
        for k in range(3):
            add(ids[:, k], np.ones(m), requested[4+k], requested[4+k])
        for node in range(n):
            incident = ids[(i==node)|(j==node)].flatten()
            add(incident, np.tile([1,2,3], len(incident)//3), 1, MAX_VALENCE[atoms[node]])
            add(np.r_[incident, m*3+node], np.r_[np.ones(len(incident)), -1.], -np.inf, degree_target[node])
            add(np.r_[incident, m*3+node], np.r_[np.ones(len(incident)), 1.], degree_target[node], np.inf)
        start = time.perf_counter()
        for _ in range(20):
            remaining = time_limit - (time.perf_counter()-start)
            if remaining <= 0:
                break
            matrix = lil_matrix((len(constraints), size), dtype=float)
            lo, hi = [], []
            for row, (idx, vals, low, high) in enumerate(constraints):
                matrix[row, idx] = vals
                lo.append(low); hi.append(high)
            result = milp(cost, integrality=np.r_[np.ones(m*3), np.zeros(n)],
                          bounds=Bounds(np.zeros(size), np.r_[np.ones(m*3), np.full(n, n)]),
                          constraints=LinearConstraint(matrix.tocsr(), lo, hi),
                          options={"time_limit": remaining, "mip_rel_gap": .01})
            if result.x is None:
                break
            x = result.x[:m*3].reshape(m,3)
            if np.max(np.abs(x-np.rint(x))) > 1e-5:
                break
            a = np.zeros((n,n), dtype=np.int8)
            vals = (np.rint(x) @ np.array([1,2,3])).astype(np.int8)
            a[i,j] = vals; a[j,i] = vals
            if not np.array_equal(condition_vector(atoms,a)[:-1], requested[:-1]):
                break
            if np.any(a.sum(1) > MAX_VALENCE[atoms]):
                break
            ncc, component = connected_components(a > 0, directed=False)
            if ncc > 1:
                for g in range(ncc):
                    crosses = (component[i]==g) ^ (component[j]==g)
                    chosen = ids[crosses].ravel()
                    add(chosen, np.ones(len(chosen)), 1, np.inf)
                continue
            if molecule(atoms, a, allow_aromatic=self.allow_aromatic) is not None:
                return atoms, a
            # Domain/sanitization rejection: exclude this exact typed adjacency.
            picked = ids[np.rint(x).astype(bool)]
            add(picked, np.ones(len(picked)), 0, len(picked)-1)
        return atoms, None


def assignment_rmse(encoder, atoms, a, z):
    delta = encoder.encode(atoms,a)[0][:,None]-z[None]
    cost = (delta**2).mean(-1)
    # Nodes may be matched only within the same inferred atom slots.
    cost[atoms[:,None] != atoms[None]] = 1e10
    i,j = linear_sum_assignment(cost)
    return float(np.sqrt(cost[i,j].mean()))


def fingerprint_similarity(a, b):
    return float(DataStructs.TanimotoSimilarity(FP.GetFingerprint(a), FP.GetFingerprint(b)))


def classify_unseen_topologies(train, test):
    """Unlabelled connectivity isomorphism, with WL hash as shortlist only.

    Not a scaffold-group split; this identifies the stricter subset that has
    no isomorphic untyped connectivity whatsoever in training.
    """
    signatures=defaultdict(list)
    for case in train:
        graph=nx.from_numpy_array(case.adjacency>0)
        signatures[nx.weisfeiler_lehman_graph_hash(graph)].append(graph)
    result={}
    for case in test:
        graph=nx.from_numpy_array(case.adjacency>0)
        shortlist=signatures[nx.weisfeiler_lehman_graph_hash(graph)]
        result[case.smiles]=not any(nx.is_isomorphic(graph,other) for other in shortlist)
    return result


def train_proposals(train, encoder, cond_scaler, seed, steps):
    cap = max(len(x.atoms) for x in train)
    width = len(encoder.scaler.scale_)
    z = np.zeros((len(train),cap,width), np.float32)
    p = np.zeros((len(train),cap), bool)
    for i, case in enumerate(train):
        n = len(case.atoms)
        z[i,:n] = encoder.encode(case.atoms,case.adjacency)[0]
        p[i,:n] = True
    c = cond_scaler.transform(np.stack([x.condition for x in train])).astype(np.float32)
    torch.manual_seed(seed)
    model = ConditionalMixtureProposal(width,c.shape[-1],components=64,
                                      hidden_dim=64,layers=2,heads=4,min_scale=.055)
    losses = fit_mixture_proposal(model,torch.from_numpy(z),torch.from_numpy(c),
                                  torch.from_numpy(p),steps=steps,batch_size=48,
                                  learning_rate=.002,seed=seed)
    return model, losses


def row_metrics(atoms, a, requested, z, encoder, target, train_set, *, allow_aromatic=False):
    if a is None or molecule(atoms,a, allow_aromatic=allow_aromatic) is None:
        return dict(valid=0, inventory_exact=0, branch=None, branch_error=None,
                    rms=None, exact=None, similarity=None, novel=None, smiles=None, aromatic=None)
    mol = molecule(atoms,a, allow_aromatic=allow_aromatic)
    observed = condition_vector(atoms,a)
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    return dict(valid=1, inventory_exact=int(np.array_equal(observed[:-1],requested[:-1])),
                branch=int(observed[-1]),branch_error=int(abs(observed[-1]-requested[-1])),
                rms=assignment_rmse(encoder,atoms,a,z),
                exact=None if target is None else int(canonical==target.smiles),
                similarity=None if target is None else fingerprint_similarity(mol, molecule(target.atoms,target.adjacency, allow_aromatic=allow_aromatic)),
                novel=int(canonical not in train_set),smiles=canonical,aromatic=int(any(x.GetIsAromatic() for x in mol.GetAtoms())))


def optimize(atoms, a, z, cond, encoder, weight, budget, seed, *, targeting=True, allow_aromatic=False, use_cache=False):
    from conditional_node_field_graph_generator.reencoding import reencode_adjacency
    # Atom labels are immutable. This callback checks valence and full RDKit
    # sanitize (including graph domain). Connectivity is enforced by the core.
    def valid(candidate):
        return molecule(atoms, candidate, allow_aromatic=allow_aromatic) is not None

    def branches(batch):
        return ((batch>0).sum(-1)>=3).sum(-1)[:,None].astype(float)

    kwargs = dict(
        validity=valid, allow_node_reassignment=True, reassignment_groups=atoms,
        preserve_edge_labels=True, max_evaluations=budget, max_iterations=25,
        beam_width=2,batch_size=48,neighbors_per_state=48,seed=seed,targeting=targeting,
    )
    if weight:
        # One branch mismatch costs weight * 1^2. This is independent of node
        # feature width, with weight fixed before test evaluation.
        kwargs.update(condition_target=np.array([cond[-1]],dtype=float),
                      encode_conditions=branches,condition_weight=weight)
    encode=lambda b:encoder.encode(atoms,b)
    if use_cache:
        from conditional_node_field_graph_generator.reencoding_cache import IsomorphicEncoderCache
        cache=IsomorphicEncoderCache(encode,node_groups=atoms,max_entries=256)
        optimized=reencode_adjacency(a,z,cache,**kwargs)
        return replace(optimized,encoder_cache_info=cache.cache_info())
    return reencode_adjacency(a,z,encode,**kwargs)


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def run(output=DEFAULT_OUTPUT, *, seeds=(41,73,109), source=None, steps=1500,
        heldout_n=36, generated_n=24, budget=350, condition_weight=.08,
        allow_aromatic=False, large_holdout_n=10, encoder_name="molecular_features"):
    """Return complete raw rows and metadata, writing after each seed."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cases, provenance=load_cases(source, allow_aromatic=allow_aromatic)
    train, test, sweep=split_cases(cases)
    large, _=load_cases(source,allow_aromatic=allow_aromatic,min_size=15,max_size=22) if large_holdout_n else ([],None)
    train_set={x.smiles for x in train}
    unseen_topologies=classify_unseen_topologies(train,test)
    unseen_topologies.update({x.smiles:True for x in large})  # larger than any training graph
    from conditional_node_field_graph_generator import reencoding
    core_hash=hashlib.sha256(Path(reencoding.__file__).read_bytes()).hexdigest()
    if encoder_name=="molecular_features":
        encoder=MolecularEncoder(train)
        encoder_info={"kind":"fixed molecular local features","dimension":len(encoder.scaler.scale_)}
    elif encoder_name=="nsppk":
        import nsppk
        encoder=NSPPKMolecularEncoder(train)
        encoder_info={"kind":"NSPPK fitted SVD","radius":1,"distance":2,"connector":0,
                      "nbits":10,"dimension":32,
                      "nsppk_sha256":hashlib.sha256(Path(nsppk.__file__).read_bytes()).hexdigest(),
                      "isomorphic_cache_entries":256}
    else:
        raise ValueError("Unknown encoder")
    cond_scaler=StandardScaler().fit(np.stack([x.condition for x in train]))
    cond_scaler.scale_=np.maximum(cond_scaler.scale_,.5)
    sweep_counts={str(int(c[-1])):sum(np.array_equal(x.condition,c) for x in train) for c in sweep}
    config=dict(**provenance,encoder=encoder_info,train_count=len(train),test_count=len(test),
                large_size_pool=len(large),large_holdout_n=large_holdout_n,
                split_seed=181,seeds=list(seeds),steps=steps,
                unseen_unlabelled_topologies=sum(unseen_topologies[x.smiles] for x in test),
                unseen_large_pool=len(large),
                core_sha256=core_hash,heldout_n=heldout_n,
                noise_sd=0.20,initializer_seeded_trees=64,initializer_time_limit_seconds=8.0,
                mixture_components=64,
                software_versions={"torch":torch.__version__,"numpy":np.__version__,
                    "scipy":scipy.__version__,"scikit_learn":sklearn.__version__,
                    "networkx":nx.__version__},
                mixture_hidden_dim=64,mixture_layers=2,mixture_heads=4,
                condition_weight_strong_counterfactual=.4,
                generated_n=generated_n,budget=budget,condition_weight=condition_weight,
                sweep=[c.tolist() for c in sweep],sweep_training_counts=sweep_counts,condition_names=[*ELEMENTS,"single","double","triple","branches"],
                train_sha256=hashlib.sha256("\n".join(sorted(train_set)).encode()).hexdigest(),
                test_sha256=hashlib.sha256("\n".join(sorted(x.smiles for x in test)).encode()).hexdigest(),
                large_sha256=hashlib.sha256("\n".join(sorted(x.smiles for x in large)).encode()).hexdigest())
    save_json(output/"configuration.json",config)
    save_json(output/"data_distribution.json",{"train":describe_cases(train),
                "small_test":describe_cases(test),"large_test_pool":describe_cases(large)})
    save_json(output/"training_class_examples.json",[
        {"condition":c.tolist(),"train_smiles":[x.smiles for x in train if np.array_equal(x.condition,c)][:6], "heldout_smiles":[x.smiles for x in test if np.array_equal(x.condition,c)][:6]}
        for c in sweep])
    print("dataset", config, flush=True)
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        init=TypedInitializer(encoder,cond_scaler,train,seed, allow_aromatic=allow_aromatic)
        model,losses=train_proposals(train,encoder,cond_scaler,seed,steps)
        print("mixture",seed,"first/last NLL",np.mean(losses[:100]),np.mean(losses[-100:]),flush=True)
        save_json(output/f"loss_{seed}.json", losses)
        jobs=[]
        # Uniform draw of unseen molecules; same cases clean and noisy.
        chosen=[test[i] for i in rng.choice(len(test),min(len(test),heldout_n),replace=False)]
        for k,target in enumerate(chosen):
            z=encoder.encode(target.atoms,target.adjacency)[0]
            perm=rng.permutation(len(z)); z=z[perm]
            jobs.extend([
                ("heldout_clean",k,target.condition,z,target,target.condition),
                ("heldout_noisy",k,target.condition,z+rng.normal(0,.20,z.shape),target,target.condition),
            ])
        if large:
            # Size extrapolation: no molecule with >14 heavy atoms is in train.
            big=[large[i] for i in rng.choice(len(large),min(len(large),large_holdout_n),replace=False)]
            for k,target in enumerate(big):
                z=encoder.encode(target.atoms,target.adjacency)[0]
                z=z[rng.permutation(len(z))]
                jobs.extend([
                    ("heldout_large_clean",k,target.condition,z,target,target.condition),
                    ("heldout_large_noisy",k,target.condition,z+rng.normal(0,.20,z.shape),target,target.condition),
                ])
            requests=np.stack([x.condition for x in big[:max(1,len(big)//2)]])
            big_proposals=model.sample(torch.tensor(cond_scaler.transform(requests),dtype=torch.float32),
                                      requests[:,:4].sum(-1),
                                      generator=torch.Generator().manual_seed(seed*100+97))
            for k,c in enumerate(requests):
                z=big_proposals.embeddings[k,big_proposals.presence_mask[k]].cpu().numpy()
                jobs.append(("generated_large",k,c,z,None,c))
        for c in sweep:
            cond=np.repeat(c[None],generated_n,axis=0)
            packed=model.sample(torch.tensor(cond_scaler.transform(cond),dtype=torch.float32),
                                [int(sum(c[:4]))]*generated_n,
                                generator=torch.Generator().manual_seed(seed*100+int(c[-1])))
            for k,z in enumerate(packed.embeddings.cpu().numpy()):
                jobs.append(("generated",k,c,z,None,c))
        # Additional generation requests varying formula, size and bond inventory.
        # We condition only on observed count vectors, not their source graph.
        candidates={tuple(x.condition) for x in test if not any(np.array_equal(x.condition,c) for c in sweep)}
        varied=[np.array(c,dtype=int) for c in sorted(candidates)]
        vcount=min(len(varied), max(3, generated_n//2))
        requests=np.stack([varied[i] for i in rng.choice(len(varied),vcount,replace=False)])
        packed=model.sample(torch.tensor(cond_scaler.transform(requests),dtype=torch.float32),
                            requests[:,:4].sum(-1),
                            generator=torch.Generator().manual_seed(seed*100+99))
        for k,c in enumerate(requests):
            z=packed.embeddings[k,packed.presence_mask[k]].cpu().numpy()
            jobs.append(("generated_varied",k,c,z,None,c))
        # Counterfactual steering: freeze the selected source proposal and
        # initial adjacency; only the requested branch count changes.
        observed_counts=Counter(int(x.condition[-1]) for x in train if
                               np.array_equal(x.condition[:-1],sweep[0][:-1]))
        base_branch=max(observed_counts,key=lambda b:(observed_counts[b],b))
        frozen=[job for job in jobs if job[0]=="generated" and
                job[2][-1]==base_branch and job[1]<min(6,generated_n)]
        for _,k,original,z,_,_ in frozen:
            for requested in sweep:
                jobs.append(("generated_counterfactual",k,requested,z,None,original))
        initial_cache={}
        for count,(scenario,index,c,z,target,source_condition) in enumerate(jobs):
            now=time.perf_counter()
            if scenario=="generated_counterfactual":
                atoms,a,init_time=initial_cache[(index,int(source_condition[-1]))]
            else:
                atoms,a=init.initial_graph(z,source_condition)
                init_time=time.perf_counter()-now
                if scenario=="generated" and int(c[-1])==base_branch and index<min(6,generated_n):
                    initial_cache[(index,int(c[-1]))]=(atoms,a,init_time)
            meta=dict(seed=seed,scenario=scenario,example=index,
                      condition=",".join(map(str,c)),requested_branch=int(c[-1]),source_branch=int(source_condition[-1]),
                      n=int(sum(c[:4])),edges=int(sum(c[4:7])),
                      target_smiles=None if target is None else target.smiles,
                      target_aromatic=None if target is None else int(any(x.GetIsAromatic() for x in Chem.MolFromSmiles(target.smiles).GetAtoms())),
                      target_unseen_topology=None if target is None else int(unseen_topologies[target.smiles]))
            methods=[("initializer",None,True),("reencode",0.,True),
                     ("reencode_condition",condition_weight,True)]
            # Matched-budget uniform-move ablation on a prespecified subset.
            if count%4==0 and scenario!="generated_counterfactual":
                methods.append(("reencode_uniform",0.,False))
            if encoder_name=="nsppk" and count%6==0 and scenario!="generated_counterfactual":
                methods.append(("reencode_no_cache",0.,True))
            # A second, pre-specified stronger constraint weight only in
            # frozen-draw interventions; not used to choose main results.
            if scenario=="generated_counterfactual":
                methods.append(("reencode_strong_condition",.4,True))
            for method,weight,targeting in methods:
                now=time.perf_counter()
                if method=="initializer" or a is None:
                    b=a
                    evaluations=0
                    proposals=rejections=batches=0
                    initial_loss=final_loss=None
                    cache_encoded=cache_hits=0
                else:
                    search_seed=seed*10000+(5000+index if scenario=="generated_counterfactual" else count)
                    result=optimize(atoms,a,z,c,encoder,weight,budget,search_seed,targeting=targeting,allow_aromatic=allow_aromatic,
                                    use_cache=encoder_name=="nsppk" and method!="reencode_no_cache")
                    b=result.adjacency
                    evaluations=result.evaluated
                    assert result.final_loss <= result.initial_loss + 1e-10
                    initial_loss=float(result.initial_loss);final_loss=float(result.final_loss)
                    proposals=result.stats.proposed;rejections=result.stats.rejected
                    batches=result.stats.encoder_batches
                    ci=result.encoder_cache_info
                    cache_encoded=int(ci.encoded) if ci is not None else int(evaluations)
                    cache_hits=(int(ci.exact_hits)+int(ci.isomorphic_hits)) if ci is not None else 0
                elapsed=time.perf_counter()-now
                scores=row_metrics(atoms,b,c,z,encoder,target,train_set,allow_aromatic=allow_aromatic)
                if a is not None:
                    assert b is not None and scores["valid"] and scores["inventory_exact"]
                rows.append(dict(**meta,method=method,**scores,init_seconds=init_time,
                                 refine_seconds=elapsed,evaluations=int(evaluations),
                                 proposals=int(proposals),rejections=int(rejections),
                                 encoder_batches=int(batches),initial_loss=initial_loss,final_loss=final_loss,
                                 actual_encoder_graphs=int(cache_encoded),isomorphic_or_exact_cache_hits=int(cache_hits)))
            if (count+1)%10==0:
                print(seed,count+1,"/",len(jobs),flush=True)
                write_csv(output/"paired_results.csv",rows)
        write_csv(output/"paired_results.csv",rows)
    return rows,config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--source",type=Path,default=None)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--allow-aromatic",action="store_true",help="Include aromatic input/output via Kekule bond representation.")
    parser.add_argument("--seeds",type=int,nargs="+",default=[41,73,109])
    parser.add_argument("--steps",type=int,default=1500)
    parser.add_argument("--heldout",type=int,default=36)
    parser.add_argument("--draws",type=int,default=24)
    parser.add_argument("--budget",type=int,default=350)
    parser.add_argument("--large-holdout",type=int,default=10)
    parser.add_argument("--encoder",choices=["molecular_features","nsppk"],default="molecular_features")
    args=parser.parse_args()
    run(args.output,seeds=args.seeds if not args.quick else args.seeds[:1],source=args.source,
        steps=args.steps if not args.quick else 60,heldout_n=args.heldout if not args.quick else 3,
        generated_n=args.draws if not args.quick else 3,budget=args.budget if not args.quick else 30,
        allow_aromatic=args.allow_aromatic,large_holdout_n=args.large_holdout if not args.quick else 1,
        encoder_name=args.encoder)


if __name__=="__main__":
    main()
