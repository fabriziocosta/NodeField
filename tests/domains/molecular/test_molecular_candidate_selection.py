import pandas as pd
from conditional_node_field_graph_generator.experiments.molecular_candidate_selection import select

def test_candidate_selection_depends_on_condition_error_not_target_identity():
    rows=pd.DataFrame([
        dict(train_size=10,target_id=0,draw=0,variant="A",method="graph_raw_only_feasibility",valid=True,novel=True,raw_relative_l2=.4,violations=0,realized_n=10,graph_cosine=.8,morgan_similarity=.3),
        dict(train_size=10,target_id=0,draw=1,variant="A",method="graph_raw_only_feasibility",valid=True,novel=True,raw_relative_l2=.6,violations=0,realized_n=10,graph_cosine=.7,morgan_similarity=.99),
        dict(train_size=10,target_id=1,draw=0,variant="A",method="graph_raw_only_feasibility",valid=False,novel=False,raw_relative_l2=None,violations=None,realized_n=None,graph_cosine=None,morgan_similarity=None)])
    chosen=select(rows,["A"],2)
    assert len(chosen)==2 and chosen.valid.sum()==1
    assert chosen[chosen.target_id==0].draw.iloc[0]==0
