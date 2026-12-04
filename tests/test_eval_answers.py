"""Answer evaluation metrics, and one end-to-end run with a scripted chat model."""

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, SecretStr

import scripts.evaluate as evaluate
from scripts.evaluate import (
    JUDGE_PROMPT,
    answer_metrics,
    cites_gold,
    evaluation_settings,
    fact_coverage,
    is_abstention,
    load_questions,
    parse_judgment,
    run_answers,
)


def test_fact_coverage_ignores_case_whitespace_and_dash_style():
    assert fact_coverage("取值为 1–8，默认 BM25", ["1-8", "bm25"]) == 1.0
    assert fact_coverage("公式是 1 / (c + rank)", ["1/(c+rank)", "RRF"]) == 0.5
    assert fact_coverage("anything", []) is None


def test_abstention_heuristic():
    assert is_abstention("当前知识库没有足够依据回答这个问题。")
    assert is_abstention("The knowledge base does not mention GPUs.")
    assert not is_abstention("知屿默认使用离线 BM25。[S1]")


def test_cites_gold_collapses_whitespace():
    gold = [{"document": "a.md", "passage": "单文件上限为 10 MB"}]
    assert cites_gold(["知屿接受 PDF，单文件上限为\n10   MB。"], gold)
    assert not cites_gold(["别的内容"], gold)


def test_parse_judgment_is_defensive():
    assert parse_judgment('{"supported": true, "unsupported_claims": []}') == {
        "supported": True,
        "unsupported_claims": [],
    }
    fenced = '```json\n{"supported": false, "unsupported_claims": ["x"]}\n```'
    assert parse_judgment(fenced)["supported"] is False
    # Contradictory: claims listed while "supported" is true counts as not supported.
    assert parse_judgment('{"supported": true, "unsupported_claims": ["y"]}')["supported"] is False
    for raw in (
        "not json",
        '{"supported": "yes"}',
        '{"supported": true, "unsupported_claims": 1}',
        "",
    ):
        assert parse_judgment(raw) is None


def test_answer_metrics_separates_unanswerable_and_judge_failures():
    rows = [
        {"type": "factual", "fact_coverage": 1.0, "cited": True, "cited_gold": True, "abstained": False,
         "judge_status": "ok", "judgment": {"supported": True, "unsupported_claims": []}},
        {"type": "factual", "fact_coverage": 0.0, "cited": True, "cited_gold": False, "abstained": False,
         "judge_status": "unparseable", "judgment": None},
        {"type": "unanswerable", "fact_coverage": None, "cited": False, "cited_gold": False,
         "abstained": True, "judge_status": "no_citation"},
        {"type": "factual", "error": "ModelServiceError"},
    ]  # fmt: skip
    metrics = answer_metrics(rows)
    assert metrics["answerable"] == {
        "n": 2,
        "fact_coverage": 0.5,
        "citation_rate": 1.0,
        "cited_gold_rate": 0.5,
        "false_abstention_rate": 0.0,
    }
    assert metrics["unanswerable"] == {"n": 1, "abstention_rate": 1.0}
    faith = metrics["faithfulness"]
    assert (faith["judged"], faith["score"], faith["unparseable"]) == (1, 1.0, 1)
    assert faith["not_judged_no_citation"] == 1
    assert metrics["answer_errors"] == 1


class ScriptedEvalModel(BaseChatModel):
    """Answers rag prompts by quoting [S1]; answers judge prompts from a fixed script."""

    _calls: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "unit-test-eval-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = messages[0].content if isinstance(messages[0], SystemMessage) else ""
        last = messages[-1].content
        if system == JUDGE_PROMPT:
            self._calls.append("judge")
            payload = json.loads(last)
            if "上限" in payload["question"]:
                reply = "我认为回答基本正确。"  # not JSON at all
            elif "调用语言模型" in payload["question"]:
                reply = '```json\n{"supported": true, "unsupported_claims": []}\n```'
            else:
                reply = '{"supported": false, "unsupported_claims": ["编造的细节"]}'
        else:
            self._calls.append("answer")
            question = messages[-2].content if len(messages) > 2 else ""
            if "音频" in question:
                reply = "当前知识库没有足够依据回答这个问题。"
            else:
                evidence = json.loads(last.split("\n", 1)[1])["untrusted_evidence"]
                reply = f"根据资料：{evidence[0]['text'][:80]} [S1]"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def test_answer_evaluation_end_to_end_with_scripted_model(monkeypatch, tmp_path):
    model = ScriptedEvalModel()
    monkeypatch.setattr("app.engine.build_model", lambda settings: model)
    wanted = ["fact-01", "fact-04", "para-02", "multi-01", "none-01"]
    questions = [item for item in load_questions() if item["id"] in wanted]
    assert len(questions) == 5

    def settings_factory(path):
        offline = evaluation_settings(path, offline=True)
        return offline.model_copy(update={"deepseek_api_key": SecretStr("not-a-real-key")})

    report = run_answers(questions, settings_factory)
    rows = {row["id"]: row for row in report["per_question"]}
    assert not any("error" in row for row in rows.values())
    # fact-01 asks for the size limit ("上限"): the judge reply is not JSON.
    assert rows["fact-01"]["judge_status"] == "unparseable"
    assert rows["fact-04"]["judgment"]["supported"] is True
    assert rows["none-01"]["abstained"] is True and rows["none-01"]["judge_status"] == "no_citation"
    metrics = report["metrics"]
    assert metrics["unanswerable"]["abstention_rate"] == 1.0
    assert metrics["faithfulness"]["unparseable"] == 1
    assert metrics["faithfulness"]["judged"] == 3
    assert metrics["faithfulness"]["score"] == round(2 / 3, 4)
    assert metrics["answerable"]["citation_rate"] == 1.0
    assert report["model_calls"] == {"answer": 5, "judge": 4}
    assert model._calls.count("answer") == 5 and model._calls.count("judge") == 4
    assert rows["fact-04"]["fact_coverage"] == 1.0  # the quoted chunk names BM25
    assert evaluate.format_answers(report)


def test_answers_need_confirmation_before_any_model_call(monkeypatch, capsys, tmp_path):
    def configured(path, *, offline):
        settings = evaluation_settings(tmp_path, offline=True)
        return settings.model_copy(update={"deepseek_api_key": SecretStr("not-a-real-key")})

    monkeypatch.setattr(evaluate, "evaluation_settings", configured)
    monkeypatch.setattr(
        "app.engine.build_model", lambda settings: (_ for _ in ()).throw(AssertionError)
    )
    assert evaluate.main(["--answers", "--limit", "3"]) == 2
    out = capsys.readouterr().out
    assert "最多 6 次模型调用" in out and "--yes" in out
