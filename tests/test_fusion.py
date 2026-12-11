from droneaudio.fusion import FusionConfig, fuse, timeline


def test_status_matrix():
    cfg = FusionConfig(audio_threshold=0.6, vision_threshold=0.25)
    assert fuse(0.9, 0.8, cfg)[1] == "CONFIRMED"
    assert fuse(0.9, 0.01, cfg)[1] == "HEARD"
    assert fuse(0.1, 0.8, cfg)[1] == "SEEN"
    assert fuse(0.1, 0.01, cfg)[1] == "CLEAR"
    assert fuse(None, None, cfg)[1] == "CLEAR"


def test_agreement_beats_either_sensor_alone():
    both, _ = fuse(0.8, 0.8)
    assert both > 0.8
    assert fuse(None, None)[0] == fuse(None, None, FusionConfig(prior=0.1))[0]


def test_missing_sensor_adds_no_evidence():
    assert abs(fuse(0.7, None)[0] - 0.7) < 1e-6


def test_timeline_marks_unseen_steps_inside_video():
    rows = timeline({0.5: 0.9, 1.0: 0.9, 1.5: 0.2}, {0.5: 0.6, 1.5: 0.0})
    by_t = {r["t"]: r for r in rows}
    assert by_t[1.0]["p_vision"] == 0.01 and by_t[1.0]["status"] == "HEARD"
    assert by_t[0.5]["status"] == "CONFIRMED"
