from src.data_loader import normalize_corpus_rows, normalize_question_rows


def test_normalize_corpus_rows_maps_common_columns():
    docs = normalize_corpus_rows(
        [{"article_id": 123, "title": "Domains", "article_text": "Connect your domain."}]
    )

    assert docs[0].article_id == "123"
    assert docs[0].title == "Domains"
    assert docs[0].text == "Connect your domain."


def test_normalize_question_rows_maps_common_columns():
    questions = normalize_question_rows(
        [{"id": "q1", "question": "How?", "article_ids": ["123"], "answer": "Do this."}]
    )

    assert questions[0].question_id == "q1"
    assert questions[0].question == "How?"
    assert questions[0].expected_article_ids == ["123"]
    assert questions[0].answer == "Do this."

