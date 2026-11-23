from clipforge.cache import Job, url_key
from clipforge.campaigns.loader import load_campaign

CAMPAIGN = """
id: test-campaign
langue: fr
plateformes: [tiktok, youtube_shorts]
sources_autorisees:
  - type: youtube
    url: "https://www.youtube.com/watch?v=abc123"
duree_min: 10
duree_max: 45
profil_layout: gameplay
credit_obligatoire:
  type: handle_plus_cta
  handles:
    tiktok: "@streamer"
  cta_exemples: ["Abonne-toi a {handle} !"]
"""


def test_campaign_loads(tmp_path):
    (tmp_path / "test-campaign.yaml").write_text(CAMPAIGN, encoding="utf-8")
    c = load_campaign(tmp_path, "test-campaign")
    assert c.langue == "fr"
    assert c.target_duration() == (20.0, 45.0)
    assert c.layout_mode() == "gameplay"
    assert c.source_allowed("https://www.youtube.com/watch?v=abc123")
    assert not c.source_allowed("https://www.youtube.com/watch?v=autre")
    assert c.credit_line("tiktok") == "Abonne-toi a @streamer !"
    assert c.credit_line("instagram") is None


def test_job_steps_are_idempotent(tmp_path):
    j = Job(tmp_path, "https://example.com/v")
    assert j.key == url_key("https://example.com/v")
    assert not j.done("download")
    j.mark("download", path="source.mp4")
    assert Job(tmp_path, "https://example.com/v").done("download")
    j.reset("download")
    assert not j.done("download")
