from __future__ import annotations
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from focused_audit.common import OUT, RELATIONS, frame_fingerprint, load_manifest, write_json
from focused_audit.preprocessing import make_features

def load_real_graph() -> tuple[nx.Graph, pd.DataFrame, dict]:
    metadata=pd.read_parquet(OUT/"preprocessed"/"metadata.parquet"); memberships=json.loads((OUT/"preprocessed"/"memberships.json").read_text(encoding="utf-8")); edges=pd.read_parquet(OUT/"graph"/"projected_edges.parquet"); graph=nx.Graph(); graph.add_nodes_from(metadata.node_id.astype(str))
    for row in edges.itertuples(index=False): graph.add_edge(row.source,row.target,relations=tuple(row.relations.split("|")),weight=int(row.weight))
    return graph,metadata,memberships

def relation_graph(graph:nx.Graph,relation:str)->nx.Graph:
    out=nx.Graph(); out.add_nodes_from(graph.nodes); out.add_edges_from((u,v) for u,v,d in graph.edges(data=True) if relation in d["relations"]); return out

def combine_relations(parts:dict[str,nx.Graph])->nx.Graph:
    out=nx.Graph(); out.add_nodes_from(next(iter(parts.values())).nodes)
    for relation,graph in parts.items():
        for u,v in graph.edges:
            if out.has_edge(u,v): out.edges[u,v]["relations"] = tuple(sorted(set(out.edges[u,v]["relations"]+(relation,))))
            else: out.add_edge(u,v,relations=(relation,))
    for u,v in out.edges: out.edges[u,v]["weight"]=len(out.edges[u,v]["relations"])
    return out

def random_graph_control(graph:nx.Graph,seed:int)->nx.Graph:
    nodes=sorted(graph.nodes); parts={}
    for offset,relation in enumerate(RELATIONS):
        real=relation_graph(graph,relation); generated=nx.gnm_random_graph(len(nodes),real.number_of_edges(),seed=seed*101+offset); parts[relation]=nx.relabel_nodes(generated,dict(enumerate(nodes)))
    return combine_relations(parts)

def degree_preserving_control(graph:nx.Graph,seed:int)->nx.Graph:
    parts={}
    for offset,relation in enumerate(RELATIONS):
        part=relation_graph(graph,relation).copy(); swaps=max(1,part.number_of_edges()*5)
        if part.number_of_edges()>=2:
            try: nx.double_edge_swap(part,nswap=swaps,max_tries=swaps*30,seed=seed*101+offset)
            except nx.NetworkXAlgorithmError: pass
        parts[relation]=part
    return combine_relations(parts)

def control_path(kind:str,horizon:int,lag_window:int,seed:int)->Path:
    return OUT/"controls"/kind/f"features_h{horizon}_l{lag_window}_seed{seed}.parquet"

def build_graph_control(kind:str,config,horizon:int,lag_window:int,seed:int)->Path:
    real,metadata,_=load_real_graph(); control=random_graph_control(real,seed) if kind=="random" else degree_preserving_control(real,seed)
    panel=pd.read_parquet(OUT/"preprocessed"/"panel.parquet"); frame,manifest=make_features(panel,metadata,control,config,horizon,lag_window); real_manifest=load_manifest(horizon,lag_window)
    if manifest["row_fingerprint"]!=real_manifest["row_fingerprint"]: raise ValueError("Control and real feature-store rows differ")
    path=control_path(kind,horizon,lag_window,seed); path.parent.mkdir(parents=True,exist_ok=True); frame.to_parquet(path,index=False)
    invariants={r:{"real_edges":relation_graph(real,r).number_of_edges(),"control_edges":relation_graph(control,r).number_of_edges(),"degree_preserved":sorted(dict(relation_graph(real,r).degree()).values())==sorted(dict(relation_graph(control,r).degree()).values())} for r in RELATIONS}
    write_json(path.with_suffix(".manifest.json"),{"kind":kind,"seed":seed,"row_fingerprint":manifest["row_fingerprint"],"invariants":invariants}); return path

def build_permuted_control(horizon:int,lag_window:int,seed:int)->Path:
    from focused_audit.common import feature_path
    frame=pd.read_parquet(feature_path(horizon,lag_window)); manifest=load_manifest(horizon,lag_window); rng=np.random.default_rng(seed)
    for column in manifest["feature_groups"]["neighbor_graph"]:
        frame[column]=frame.groupby("forecast_origin",group_keys=False)[column].transform(lambda values: pd.Series(rng.permutation(values.to_numpy()),index=values.index))
    path=control_path("permuted",horizon,lag_window,seed); path.parent.mkdir(parents=True,exist_ok=True); frame.to_parquet(path,index=False); write_json(path.with_suffix(".manifest.json"),{"kind":"permuted","seed":seed,"row_fingerprint":manifest["row_fingerprint"]}); return path
