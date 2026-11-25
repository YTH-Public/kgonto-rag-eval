"""지식그래프 지표 - 모델을 부르지 않는 시험(판정 모델은 정해진 답을 내는 가짜)"""
import pytest

from kgonto_rag_eval import EvaluationDataset, evaluate, suggest_cut, to_dataset, to_kg_dataset
from kgonto_rag_eval.metrics import (
    ContextRelevance, CypherExecutionAccuracy, GraphContextRelevance, GraphEntityRecall, GraphEvidenceCoverage, GraphEvidenceRecall,
    GraphFaithfulness, OntologyConformance, TripleF1, TripleFaithfulness,
)

A, B = ["법 제29조", "위임", "영 제30조"], ["영 제30조", "위임", "고시"]
BASE = {"no": "Q1", "question": "법 제29조가 맡긴 고시는?", "answer": "고시입니다."}


def rows(**kw):
    return [{**BASE, **kw}]


def ds(**kw):
    names = {k: k for k in kw if k != "contexts"}
    return to_dataset(rows(**kw), id="no", **names, **({"contexts": "contexts"} if "contexts" in kw else {}))


class Judge:
    """정해 둔 답을 차례로 내는 가짜 판정 모델"""
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def with_structured_output(self, shape):
        self.shape = shape
        return self

    def invoke(self, messages):
        self.sent.append(messages)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return self.shape(**a)


def one(dataset, metric, llm=None):
    return evaluate(dataset, [metric], llm=llm or Judge()).explain("Q1", metric.name)


# ---------------------------------------------------------------- 입력
def test_input_errors_tell_where():
    for bad in ([["가", "공급"]], ["가공급나"], [{"source": "가"}], [["가", "", "나"]], "가", [["가", "공급", 3]]):
        with pytest.raises(ValueError, match="0번째 기록"):
            ds(triples=bad)
    with pytest.raises(KeyError):
        to_dataset(rows(), triples="없는열")
    with pytest.raises(ValueError, match="이어지지"):
        ds(triples=[A], paths=[[B, A]])
    with pytest.raises(ValueError, match="빈 묶음"):
        ds(triples=[A], gold_triples=[[A], []])


def test_triples_become_text_for_old_metrics():
    s = ds(triples=[A], gold_triples=[[A]]).samples[0]
    assert s.retrieved_contexts == ["법 제29조 -위임-> 영 제30조"]
    s = ds(triples=[A], contexts=["본문"]).samples[0]
    assert s.retrieved_contexts == ["본문"]
    assert "정답" not in str(s.retrieved_contexts)


def test_dict_triples_and_text_facts():
    s = ds(triples=[{"source": "가", "relation": "공급", "target": "나"}, {"text": "본문 영 제16조"}]).samples[0]
    assert s.metadata["graph"]["facts"] == [("가", "공급", "나"), ("글", "본문 영 제16조")]
    assert s.retrieved_contexts == ["가 -공급-> 나", "본문 영 제16조"]


# ---------------------------------------------------------------- 검색
def test_evidence_recall_direction_and_alternatives():
    assert one(ds(triples=[A, B], gold_triples=[A, B]), GraphEvidenceRecall())["score"] == 1
    r = one(ds(triples=[A, B[::-1]], gold_triples=[A, B]), GraphEvidenceRecall())
    assert r["score"] == 0.5 and r["verdict"] == "partial" and r["details"]["reversed"] == ["영 제30조 -위임-> 고시"]
    other = [["법 제29조", "인용", "고시"]]
    assert one(ds(triples=other, gold_triples=[[A, B], other]), GraphEvidenceRecall())["score"] == 1     # 다른 길
    assert one(ds(triples=[A, B, B, ["무관", "인용", "무관2"]], gold_triples=[A, B]), GraphEvidenceRecall())["score"] == 1   # 군더더기 · 중복
    assert one(ds(triples=[A], paths=[[A, B]], gold_triples=[A, B]), GraphEvidenceRecall())["score"] == 1  # 경로 속 관계도 찾은 것


def test_empty_none_and_missing_gold_differ():
    assert one(ds(triples=[], gold_triples=[A]), GraphEvidenceRecall())["score"] == 0
    for r in (one(ds(triples=None, gold_triples=[A]), GraphEvidenceRecall()), one(ds(triples=[A], gold_triples=None), GraphEvidenceRecall())):
        assert r["score"] is None and r["status"] == "not_applicable"


def test_entity_recall_ignores_direction_and_normalizes():
    assert one(ds(triples=[A[::-1], B[::-1]], gold_triples=[A, B]), GraphEntityRecall())["score"] == 1
    r = one(ds(triples=[A], gold_triples=[A, B]), GraphEntityRecall())
    assert r["score"] == pytest.approx(2 / 3) and r["details"]["missing"] == ["고시"]
    strip = lambda x: x.replace("(주)", "")
    assert one(ds(triples=[["(주)가", "공급", "나"]], gold_triples=[["가", "공급", "(주)나"]]), GraphEntityRecall(normalize=strip))["score"] == 1
    assert one(ds(triples=[["(주)가", "공급", "나"]], gold_triples=[["가", "공급", "나"]]), GraphEvidenceRecall())["score"] == 0
    assert one(ds(triples=[], entities=["가", "나"], gold_entities=["가", "다"]), GraphEntityRecall())["score"] == 0.5


def need(*patterns):
    return {"patterns": [dict(zip(("source", "relation", "target"), p)) for p in patterns]}


def vote(score, *evidence):
    return {"evidence": list(evidence), "reason": "r", "score": score}


def test_relevance_evidence_numbers():
    assert one(ds(triples=[A]), GraphContextRelevance(), Judge(vote(2, 9), vote(2, 1)))["status"] == "error"     # 없는 번호
    assert one(ds(triples=[A]), GraphContextRelevance(), Judge(vote(2, 1), vote(1)))["status"] == "error"        # 번호 없이 점수
    assert one(ds(triples=[A]), GraphContextRelevance(), Judge(vote(0), vote(0)))["score"] == 0


def test_direction_is_checked_by_code():
    back, M = [A[::-1]], {"위임": "맡긴 쪽 -> 맡은 쪽"}
    rel = lambda triples, *p: one(ds(triples=triples), GraphContextRelevance(M), Judge(vote(2, 1), vote(2, 1), need(*p)))
    r = rel(back, ("법 제29조", "위임", "?"))
    assert r["score"] == 0 and r["details"]["reversed"] == ["법 제29조 -위임-> ?"]
    assert rel([A, B], ("법 제29조", "위임", "?"), ("?", "위임", "고시"))["score"] == 1
    assert rel([A], ("'법 제29조'", "위임", "?"))["score"] == 1                          # 따옴표 · 공백
    assert rel(back, ("법 제29조", "모르는 관계", "?"))["score"] == 1                      # 뜻을 적지 않은 관계는 건드리지 않음
    assert rel([A], ("전혀 다른 이름", "위임", "?"))["score"] == 1                        # 거꾸로 있는 것도 아니면 건드리지 않음
    j = Judge(vote(2, 1), vote(2, 1))
    assert one(ds(triples=back), GraphContextRelevance(), j)["score"] == 1 and len(j.sent) == 2      # 뜻이 없으면 확인하지 않음(두 번만 부름)
    c = claim("supported", [1], source="법 제29조", relation="위임", target="영 제30조")
    f = lambda triples, *cs, m=M: one(ds(triples=triples), GraphFaithfulness(m), fj(*cs))
    assert f(back, c)["details"]["items"][0]["label"] == "contradicted"
    assert f([A], c)["score"] == 1 and f(back, c, m=None)["score"] == 1
    assert f([A], {**c, "label": "not_in_evidence", "evidence": []})["score"] == 1            # 같은 관계가 있으면 코드가 지지로


def test_paths_only_and_text_only_are_searches():
    d = ds(paths=[[A, B]], gold_triples=[A, B])
    assert one(d, GraphEvidenceRecall())["score"] == 1 and one(d, GraphEntityRecall())["score"] == 1
    assert one(ds(paths=[]), GraphContextRelevance())["score"] == 0
    assert one(ds(triples=None, contexts=["본문"]), GraphContextRelevance(), Judge(vote(2, 1), vote(2, 1)))["score"] == 1
    assert one(ds(triples=None, contexts=[]), GraphFaithfulness(), fj(claim("not_in_evidence")))["score"] == 0


def test_blank_values_are_input_errors():
    for kw in ({"triples": [{"text": "  "}]}, {"entities": [""]}, {"gold_entities": [" "]}):
        with pytest.raises(ValueError, match="비어"):
            ds(**kw)


def test_numpy_and_pandas_cells():
    np, pd = pytest.importorskip("numpy"), pytest.importorskip("pandas")
    a = np.arange(2000); b = a.copy(); b[1000] = -1
    assert cy([{"v": a}], [{"v": b}])["score"] == 0 and cy([{"v": a}], [{"v": a.copy()}])["score"] == 1
    assert cy([{"v": np.int64(3)}], [{"v": 3}])["score"] == 1
    nan = pd.DataFrame([{"n": float("nan")}])
    assert cy(nan, nan)["score"] == 1 and cy(nan, [{"n": None}])["score"] == 1 and cy(nan, [{"n": 0}])["score"] == 0
    with pytest.raises(ValueError, match="비교할 수 없습니다"):
        cy([{"v": object()}], [{"v": 1}])
    with pytest.raises(ValueError, match="tolist"):
        ds(triples=np.array([A]))


def test_column_order_in_dicts_does_not_matter():
    made = [{"a": 1, "b": 2}, {"b": 4, "a": 3}]
    assert cy(made, [{"a": 1, "b": 2}, {"a": 3, "b": 4}], by="name")["score"] == 1
    assert cy(made, [{"a": 1, "b": 2}, {"a": 3, "b": 4}])["score"] == 1


def test_quote_must_not_cut_numbers():
    data = to_kg_dataset([{"chunk_id": "d", "source": "지원율", "relation": "값", "target": "5%"}], [{"id": "d", "text": "지원율은 15%다."}])
    d = evaluate(data, [TripleFaithfulness({"값": "수치"})], llm=Judge(verdicts("맞음", quote="5%"))).explain("d", "triple_faithfulness")
    assert d["score"] == 0 and d["details"]["counts"]["확인 필요"] == 1


def test_pass_table_for_own_metrics():
    pytest.importorskip("pandas")
    from kgonto_rag_eval import metric

    @metric
    def number(sample):
        return 1.0

    @metric
    def yes(sample):
        return True

    t = evaluate(ds(triples=[A]), [number, yes]).pass_table().set_index("지표")
    assert t.loc["number", "통과"] is None or t.loc["number", "통과"] != t.loc["number", "통과"]      # 정하지 않음
    assert t.loc["yes", "통과"] == 1
    assert "pass_at" not in evaluate(ds(triples=[A]), [number]).meta["metrics"]["number"]


def test_context_relevance_two_votes_and_failures():
    j = Judge(vote(2, 1, 2), vote(1, 1), need(("법 제29조", "위임", "?")))
    r = one(ds(triples=[A, B]), GraphContextRelevance(meanings={"위임": "맡김"}), j)
    assert r["score"] == 0.75 and r["verdict"] == "pass" and [v["score"] for v in r["details"]["votes"]] == [2, 1]
    assert "[1] 법 제29조 -위임-> 영 제30조" in j.sent[0][1].content and "- 위임: 맡김" in j.sent[0][1].content
    r = one(ds(triples=[A]), GraphContextRelevance(), Judge(vote(2, 1), RuntimeError("끊김")))
    assert r["score"] is None and r["status"] == "error"                       # 한 번만 성공하면 점수 없음
    assert one(ds(triples=[]), GraphContextRelevance())["score"] == 0
    assert one(ds(triples=None), GraphContextRelevance())["status"] == "not_applicable"
    assert one(ds(triples=[A] * 50), GraphContextRelevance(max_chars=100))["status"] == "error"   # 자르지 않음


# ---------------------------------------------------------------- 답
def claim(label, evidence=(), text="c", source="", relation="", target=""):
    return {"claim": text, "source": source, "relation": relation, "target": target, "label": label, "evidence": list(evidence)}


def fj(*claims):
    """주장 뽑기 -> 판정 두 번 부르는 가짜 판정 모델"""
    return Judge({"claims": [{k: c[k] for k in ("claim", "source", "relation", "target")} for c in claims]},
                 {"items": [{"index": i, "reason": "r", "label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1)]})


def test_faithfulness_counts_and_checks():
    r = one(ds(triples=[A, B]), GraphFaithfulness(), fj(claim("supported", [1, 2]), claim("not_in_evidence")))
    assert r["score"] == 0.5 and r["verdict"] == "partial"
    assert r["details"]["items"][0]["evidence"] == ["법 제29조 -위임-> 영 제30조", "영 제30조 -위임-> 고시"]
    assert one(ds(triples=[A]), GraphFaithfulness(), fj(claim("supported", [9])))["status"] == "error"
    assert one(ds(triples=[A]), GraphFaithfulness(), fj(claim("supported")))["status"] == "error"
    assert one(ds(triples=[A]), GraphFaithfulness(), Judge({"claims": []}))["status"] == "not_applicable"       # 거절
    assert one(ds(triples=[]), GraphFaithfulness(), fj(claim("not_in_evidence")))["score"] == 0


def test_faithfulness_claims_without_evidence_and_all_judged():
    j = fj(claim("supported", [1]))
    one(ds(triples=[A]), GraphFaithfulness(), j)
    assert "위임" not in j.sent[0][1].content.split("질문:")[1].split("답:")[1] and "[1]" not in j.sent[0][1].content      # 주장을 뽑을 때 근거를 보여 주지 않음
    j = Judge({"claims": [{"claim": "a", "source": "", "relation": "", "target": ""}] * 2}, {"items": [{"index": 1, "reason": "r", "label": "supported", "evidence": [1]}]})
    assert one(ds(triples=[A]), GraphFaithfulness(), j)["status"] == "error"                                              # 판정 빠짐


def test_faithfulness_numbers_texts_after_triples():
    j = fj(claim("supported", [2]))
    r = one(ds(triples=[A], contexts=["본문 글"]), GraphFaithfulness(), j)
    assert r["details"]["items"][0]["evidence"] == ["본문 글"]


def test_evidence_coverage_is_fact_coverage_with_own_cut():
    data = ds(triples=[A], gold_facts=["고시다"])
    out = {"answered": True, "items": [{"index": 1, "reason": "r", "label": "present", "quotes": ["고시"]}]}
    assert one(data, GraphEvidenceCoverage(), Judge(out))["score"] == 1
    assert one(ds(triples=[A], gold_facts=None), GraphEvidenceCoverage())["status"] == "not_applicable"


# ---------------------------------------------------------------- Cypher
def cy(made, gold, status=None, **kw):
    return one(ds(cypher_rows=made, gold_rows=gold, cypher_status=status), CypherExecutionAccuracy(**kw))


def test_cypher_rows():
    assert cy([{"a": 1}, {"a": 2}], [{"n": 2}, {"n": 1}])["score"] == 1            # 열 이름 · 순서
    assert cy([{"a": 1}, {"a": 2}], [{"n": 2}, {"n": 1}], mode="ordered")["score"] == 0
    assert cy([{"a": 1}], [{"n": 1}], by="name")["score"] == 0
    assert cy([{"a": 1, "b": 2}], [{"n": 1}])["score"] == 0                          # 열 수
    assert cy([], [{"n": 1}])["score"] == 0 and cy([], [])["score"] == 1
    assert cy(None, [{"n": 1}], status="query_error")["score"] == 0
    assert cy(None, [{"n": 1}])["status"] == "not_applicable"


# ---------------------------------------------------------------- 구축
def kg(**kw):
    return to_kg_dataset(**kw)


REL = [{"source": "가", "relation": "공급", "target": "나", "chunk_id": "d1"}, {"source": "나", "relation": "공급", "target": "다", "chunk_id": "d1"}]
TXT = [{"id": "d1", "text": "가는 나에 공급한다. 다는 나에 공급한다."}, {"id": "d2", "text": "빈 원문"}]


def test_triple_f1():
    gold = [REL[0], {"source": "다", "relation": "공급", "target": "나", "chunk_id": "d1"}]
    rep = evaluate(kg(relations=REL, texts=TXT, gold=gold), [TripleF1()])
    d = rep.explain("d1", "triple_f1")
    assert d["score"] == 0.5 and d["details"]["reversed"] == ["나 -공급-> 다"]
    assert rep.explain("d2", "triple_f1")["status"] == "not_applicable"
    whole = evaluate(kg(relations=REL, gold=gold, by=None), [TripleF1()])
    assert whole.summary["triple_f1"] == 0.5
    assert evaluate(kg(relations=[], texts=TXT, gold=gold), [TripleF1()]).explain("d1", "triple_f1")["score"] == 0
    assert evaluate(kg(relations=REL), [TripleF1()]).explain("d1", "triple_f1")["status"] == "not_applicable"


def test_ontology():
    labels = {"가": "회사", "나": "회사", "다": "품목"}
    d = evaluate(kg(relations=REL), [OntologyConformance([("회사", "공급", "회사")], labels)]).explain("d1", "ontology_conformance")
    assert d["score"] == 0.5 and "허용하지 않은 모양" in d["details"]["bad"][0]
    d = evaluate(kg(relations=REL), [OntologyConformance([("회사", "공급", "회사")], {"가": "회사", "나": "회사"})]).explain("d1", "ontology_conformance")
    assert "종류를 모름" in d["details"]["bad"][0]
    with pytest.raises(ValueError):
        OntologyConformance([], labels)


def verdicts(*labels, quote="가는 나에 공급한다"):
    return {"items": [{"index": i, "reason": "r", "label": v, "quote": quote if v == "맞음" else ""} for i, v in enumerate(labels, 1)]}


def test_triple_faithfulness():
    means = {"공급": "판다"}
    j = Judge(verdicts("맞음"), verdicts("틀림"))
    d = evaluate(kg(relations=REL, texts=TXT), [TripleFaithfulness(means, per_call=1)], llm=j).explain("d1", "triple_faithfulness")
    assert d["score"] == 0.5 and d["details"]["counts"]["틀림"] == 1 and len(j.sent) == 2
    d = evaluate(kg(relations=REL[:1], texts=TXT), [TripleFaithfulness(means)], llm=Judge(verdicts("맞음", quote="없는 문구"))).explain("d1", "triple_faithfulness")
    assert d["score"] == 0 and d["details"]["counts"]["확인 필요"] == 1
    for data, m in ((kg(relations=REL), means), (kg(relations=REL, texts=TXT), {"구매": "산다"})):
        assert evaluate(data, [TripleFaithfulness(m)], llm=Judge()).explain("d1", "triple_faithfulness")["status"] == "error"
    d = evaluate(kg(relations=REL, texts=TXT), [TripleFaithfulness(means, per_call=2)], llm=Judge(verdicts("맞음"))).explain("d1", "triple_faithfulness")
    assert d["status"] == "error"                                                    # 번호 빠짐
    with pytest.raises(ValueError):
        TripleFaithfulness({})


def test_kg_dataset_errors():
    with pytest.raises(KeyError):
        kg(relations=[{"source": "가", "relation": "공급", "target": "나"}])
    with pytest.raises(KeyError, match="원문 표에 없는"):
        kg(relations=[{**REL[0], "chunk_id": "d9"}], texts=TXT)
    with pytest.raises(ValueError, match="겹칩니다"):
        kg(relations=REL, texts=TXT + TXT[:1])


# ---------------------------------------------------------------- 통과 기준
def test_pass_at_and_table():
    pytest.importorskip("pandas")
    data = EvaluationDataset(samples=[s for i, t in enumerate(([A], [A, B])) for s in
                                      to_dataset([{**BASE, "no": f"Q{i}", "triples": t, "gold_triples": [A, B]}], id="no", triples="triples", gold_triples="gold_triples")])
    strict, loose = evaluate(data, [GraphEvidenceRecall()]), evaluate(data, [GraphEvidenceRecall(pass_at=0.5)])
    assert strict.pass_table().iloc[0][["방향", "기준", "통과", "채점", "구간"]].tolist() == ["높을수록 좋음", 1.0, 1, 2, "보통"]
    assert loose.pass_table().iloc[0][["기준", "통과"]].tolist() == [0.5, 2]
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError):
            GraphEvidenceRecall(pass_at=bad)


def test_metric_guide():
    pytest.importorskip("pandas")
    import kgonto_rag_eval.metrics as m
    from kgonto_rag_eval import metric_guide
    from kgonto_rag_eval.guide import _GUIDE, DOWN, level

    made = [TripleF1(), OntologyConformance([("a", "b", "c")], {}), TripleFaithfulness({"a": "b"}), GraphEntityRecall(), GraphEvidenceRecall(),
            GraphContextRelevance(), GraphFaithfulness(), GraphEvidenceCoverage(), CypherExecutionAccuracy(), *m.ALL_METRICS]
    assert {x.name for x in made} <= set(_GUIDE)                          # 안내 없는 공개 지표가 없음
    for x in made[:9]:
        assert _GUIDE[x.name][3] <= x.pass_at + 1e-9 or x.name == "cypher_execution_accuracy"
    assert [level("graph_evidence_recall", s) for s in (1, 0.7, 0.2, None)] == ["좋음", "보통", "낮음", None]
    assert [level("wrong_pass", s) for s in (0.1, 0.2, 0.5)] == ["좋음", "보통", "많음"] and level("직접 만든 것", 1) is None
    table = metric_guide({"graph_faithfulness": 1, "내 지표": 0})
    assert list(table["방향"]) == ["높을수록 좋음", ""] and "suggest_cut" in table.iloc[1]["좋음"]
    assert (metric_guide()["방향"] == DOWN).sum() == 6


def test_suggest_cut():
    recs, labels = [], {}
    for i, n in enumerate([2, 2, 2, 1, 1, 0]):
        recs.append({**BASE, "no": f"Q{i}", "triples": [A, B][:n], "gold_triples": [A, B]})
        labels[f"Q{i}"] = n == 2
    rep = evaluate(to_dataset(recs, id="no", triples="triples", gold_triples="gold_triples"), [GraphEvidenceRecall()])
    out = suggest_cut(rep, "graph_evidence_recall", labels)
    assert out["cut"] == 1.0 and "흔들릴" in out["note"]
    assert [r["wrong_pass"] for r in out["table"]] == pytest.approx([2 / 3, 0])
    with pytest.raises(ValueError):
        suggest_cut(rep, "graph_evidence_recall", {"Q0": True})
    with pytest.raises(KeyError):
        suggest_cut(rep, "graph_evidence_recall", {"Q0": True, "없음": False})
    for bad in (2, True, -0.1):
        with pytest.raises(ValueError, match="비율"):
            suggest_cut(rep, "graph_evidence_recall", labels, max_wrong_pass=bad)


def test_fake_judges_do_not_look_good():
    """전부 지지 · 전부 확인 불가라고 하는 판정기는 근거 번호 · 문구 검사에 걸리거나 낮은 점수"""
    assert one(ds(triples=[A]), GraphFaithfulness(), fj(claim("supported")))["score"] is None
    d = evaluate(kg(relations=REL[:1], texts=TXT), [TripleFaithfulness({"공급": "판다"})], llm=Judge(verdicts("확인 불가"))).explain("d1", "triple_faithfulness")
    assert d["score"] == 0


def test_old_metrics_still_work_on_graph_data():
    data = ds(triples=[A])
    r = one(data, ContextRelevance(), Judge({"items": [{"index": 1, "label": "relevant"}], "reason": "r"}))
    assert r["score"] == 1
