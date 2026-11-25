"""지표 안내표: 무엇을 묻는지 · 높을수록/적을수록 좋은지 · 대략 몇 점이면 좋은지 · 낮으면 어디를 볼지.

구간은 **여러 문항의 평균**을 읽는 안내입니다. 문항 하나의 통과는 지표의 pass_at 으로 봅니다(예: 필요한 관계가 하나라도 빠진 문항은 탈락).
구간은 **시작할 때 쓰는 안내**이지 논문이나 표준이 정한 값이 아닙니다. 자료와 판정 모델이 바뀌면 점수의 뜻도 바뀝니다.
내 자료의 기준은 사람 판정으로 정하세요(suggest_cut). 고친 효과는 절대 점수보다 고치기 전과의 차이로 봅니다.
"""
from __future__ import annotations

from typing import Optional

UP, DOWN = "높을수록 좋음", "적을수록 좋음"

# 이름: (단계, 묻는 것, 방향, 좋음 하한, 보통 하한, 낮으면 볼 곳)
_GUIDE: dict[str, tuple] = {
    # 지식그래프
    "triple_f1": ("구축", "정답 트리플과 같은가", UP, 0.8, 0.6, "재현율이 낮으면 추출 규칙 · 프롬프트, 정밀도가 낮으면 extra 를 원문에서 확인(정답표가 빠뜨렸을 수도)"),
    "ontology_conformance": ("구축", "온톨로지에 맞는 관계인가", UP, 0.98, 0.9, "관계 이름 · 양 끝 종류, 종류를 모르는 노드"),
    "triple_faithfulness": ("구축", "트리플이 원문에 적혀 있나", UP, 0.9, 0.75, "틀림 줄의 원문, 확인 불가가 많으면 원문 범위와 관계 뜻"),
    "graph_entity_recall": ("검색", "필요한 노드를 찾아왔나", UP, 0.9, 0.7, "출발점 찾기(벡터 · 전문 검색, 이름 맞추기)"),
    "graph_evidence_recall": ("검색", "필요한 관계 묶음을 찾아왔나", UP, 0.9, 0.7, "넓히는 단계 수 · 방향 · 잘라 보내는 길이(details 의 missing · reversed)"),
    "graph_context_relevance": ("검색", "찾아온 그래프가 질문에 맞나", UP, 0.75, 0.5, "출발점 · 관계 종류. 1점이어도 군더더기가 많을 수 있음"),
    "graph_faithfulness": ("답", "답이 찾아온 관계로 뒷받침되나", UP, 0.9, 0.75, "프롬프트의 근거 규칙, 근거가 모자라 지어낸 것은 아닌지(검색 지표와 함께)"),
    "graph_evidence_coverage": ("답", "필수사실이 답에 다 있나", UP, 0.9, 0.7, "검색 지표가 높으면 프롬프트, 낮으면 검색부터"),
    "cypher_execution_accuracy": ("Cypher", "질의 결과가 정답과 같나", UP, 0.9, 0.7, "스키마 설명 · 값 규칙 · 예시. 반례 데이터로도 확인"),
    # 글 RAG
    "faithfulness": ("답", "답이 근거 글로 뒷받침되나", UP, 0.9, 0.7, "근거에 없는 주장 목록(unsupported)"),
    "context_relevance": ("검색", "근거 조각이 질문에 쓸모 있나", UP, 0.7, 0.4, "검색기 · k 값. 조각을 많이 가져올수록 낮아짐"),
    "context_precision": ("검색", "쓸모 있는 근거가 앞에 있나", UP, 0.8, 0.5, "리랭커 · 순위"),
    "context_recall": ("검색", "기준 답의 내용을 찾아왔나", UP, 0.9, 0.7, "검색기 · 청킹"),
    "answer_correctness": ("답", "기준 답과 같은 내용인가", UP, 0.8, 0.6, "빠진 내용과 틀린 내용을 나눠 보기"),
    "answer_relevancy": ("답", "질문에 맞게 답했나", UP, 0.8, 0.6, "질문의 요구를 빠뜨렸는지, 장황한지"),
    "answered_relevancy": ("답", "거절하지 않고 질문에 답했나", UP, 0.8, 0.5, "거절한 답이 많으면 검색부터"),
    "fact_coverage": ("답", "필수사실이 답에 다 있나", UP, 0.9, 0.7, "빠진 사실(missing) · 어긋난 사실(contradicted)"),
    "cited_retrieved": ("답", "적은 출처가 검색된 자료인가", UP, 1.0, 0.9, "출처 표기 규칙"),
    "answer_similarity": ("답", "기준 답과 뜻이 비슷한가", UP, 0.8, 0.6, "모델마다 점수 범위가 다름 - 차이로만 보기"),
    # 점수 옆에 나오는 수
    "missing": ("상세", "빠진 관계 · 노드 · 사실의 수", DOWN, 0, None, "무엇이 빠졌는지 이름을 보기"),
    "reversed": ("상세", "방향이 반대인 관계의 수", DOWN, 0, None, "적재 · Cypher 의 화살표 방향"),
    "extra": ("상세", "정답표에 없는 트리플의 수", DOWN, 0, None, "틀린 것인지 정답표가 빠뜨린 것인지 원문 확인"),
    "wrong_pass": ("기준", "탈락인데 통과시킨 비율(suggest_cut)", DOWN, 0.1, 0.2, "기준을 올림"),
    "wrong_fail": ("기준", "통과인데 떨어뜨린 비율(suggest_cut)", DOWN, 0.2, 0.3, "기준을 내림"),
    "세 번 갈림": ("흔들림", "같은 입력을 여러 번 채점했을 때 판정이 갈린 비율", DOWN, 0.05, 0.1, "기준 글을 더 분명하게, 여러 번 채점해 평균"),
}


def level(name: str, score: Optional[float]) -> Optional[str]:
    """점수의 구간: 좋음 · 보통 · 낮음(적을수록 좋은 수는 좋음 · 보통 · 많음). 안내표에 없으면 None"""
    if score is None or name not in _GUIDE:
        return None
    _, _, way, good, fair, _ = _GUIDE[name]
    if way == UP:
        return "좋음" if score >= good - 1e-9 else "보통" if score >= fair - 1e-9 else "낮음"
    return "좋음" if score <= good + 1e-9 else "보통" if fair is not None and score <= fair + 1e-9 else "많음"


def metric_guide(names=None):
    """지표 안내표(DataFrame). names 를 주면 그 지표만 - metric_guide(report.summary) 처럼도 씁니다."""
    import pandas as pd  # pandas 는 선택 의존성

    names = [names] if isinstance(names, str) else list(names) if names is not None else list(_GUIDE)
    rows = []
    for n in names:
        if n not in _GUIDE:
            rows.append({"지표": n, "단계": "", "묻는 것": "", "방향": "", "좋음": "안내 없음(직접 만든 지표) - suggest_cut 으로 정하세요", "보통": "", "낮으면 볼 곳": ""})
            continue
        stage, ask, way, good, fair, look = _GUIDE[n]
        if way == UP:
            good_text, fair_text = f"{good} 이상" if good < 1 else "1.0", f"{fair} 이상"
        else:
            good_text, fair_text = f"{good} 이하" if good else "0", f"{fair} 이하" if fair is not None else ""
        rows.append({"지표": n, "단계": stage, "묻는 것": ask, "방향": way, "좋음": good_text, "보통": fair_text, "낮으면 볼 곳": look})
    return pd.DataFrame(rows)
