def test_health_reports_mock_mode(client):
    h = client.get("/api/health").json()
    assert h["mode"]["mock"] is True and h["whisper"] is True and "konjunktiv2" in h["skills"]


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Übungsheft" in r.text


def test_next_hides_the_answer_and_explains_choice(client):
    r = client.post("/api/next", json={}).json()
    ex = r["exercise"]
    assert "answer" not in ex and "accepted" not in ex and "explanation_de" not in ex
    assert r["reason"] and [t["tool"] for t in r["trace"]][-1] == "select_exercise"


def test_full_round_trip_wrong_then_right(client):
    n = client.post("/api/next", json={}).json()
    cid = n["card_id"]
    wrong = client.post("/api/answer", json={"card_id": cid, "answer": "zzz"}).json()
    assert wrong["feedback"]["verdict"] == "incorrect"
    assert wrong["feedback"]["corrections"][0]["error_type"]
    assert wrong["review"]["interval_days"] == 0  # lapse -> short relearn step
    assert wrong["level"]["new"] < wrong["level"]["old"]
    assert [t["tool"] for t in wrong["trace"]] == ["grade_answer", "log_error", "update_learner_model", "schedule_review"]

    d = client.get("/api/dashboard").json()
    assert d["streak"] == 1 and d["total_reviews"] == 1 and d["errors"][0]["n"] == 1


def test_answer_validation_and_unknown_card(client):
    assert client.post("/api/answer", json={"card_id": 1, "answer": "  "}).status_code == 422
    assert client.post("/api/answer", json={"card_id": 999, "answer": "x"}).status_code == 404
    assert client.post("/api/answer", json={"card_id": "a", "answer": "x"}).status_code == 422
    assert client.post("/api/answer", json={"card_id": 1, "answer": "x" * 5000}).status_code == 422


def test_focus_skill_is_respected(client):
    r = client.post("/api/next", json={"focus_skill": "passiv"}).json()
    assert r["exercise"]["skill"] == "passiv"


def test_pronunciation_compare_word_level(client):
    r = client.post("/api/pronunciation/compare", json={
        "target": "Ich möchte mich für die Stelle bewerben.", "transcript": "ich möchte mir die Stelle bewerben heute"}).json()
    status = {w["word"]: w["status"] for w in r["words"]}
    assert status["Ich"] == "ok" and status["mich"] in ("wrong", "close") and status["für"] == "missing"
    assert r["extra_words"] == ["heute"] and r["ok"] == 5 and r["total"] == 7


def test_pronunciation_check_with_fake_stt(client):
    r = client.post("/api/pronunciation/check", data={"target": "Ich möchte mich bewerben."},
                    files={"audio": ("rec.webm", b"\x1a\x45\xdf\xa3fake", "audio/webm")})
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"] == "ich möchte mir bewerben" and body["words"][2]["heard"] == "mir"


def test_pronunciation_rejects_empty_audio(client):
    r = client.post("/api/pronunciation/check", data={"target": "Hallo"}, files={"audio": ("a.webm", b"", "audio/webm")})
    assert r.status_code == 422
