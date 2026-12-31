"""The weekly limit is read from muse.ai's settings action, whose id may change."""
import json
from types import SimpleNamespace

import pytest

from museai_acp import cli
from museai_acp.config import load_config
from museai_acp.usage import UsageError, read_usage

NEW = "40" + "ab" * 20
METERED = {"state": "METERED", "percentUsed": 1, "resetsAt": 1799293371}


def answer(usage):
    return '0:{"a":"$@1","q":""}\n1:' + json.dumps(
        {"success": True, "subscription": {"usageRowLabel": "Free plan", "usage": usage}}) + "\n"


class Site:
    """muse.ai: the page, its scripts, and the action under its current id."""

    def __init__(self, usage=METERED, status=200):
        self.usage, self.status, self.log = usage, status, []

    def get(self, url, headers=None, timeout=None):
        path = url.removeprefix("https://muse.ai/")
        self.log.append(path or "page")
        if not path:
            return SimpleNamespace(text="".join(
                f'<script src="/_next/static/immutable/chunks/{n}.js">' for n in "abc"))
        assert headers is None, "the login must not go along with public files"
        return SimpleNamespace(text=(
            f'(0,b.createServerReference)("{NEW}",b.callServer,void 0,b.findSourceMapURL,'
            '"fetchSubscriptionAction")' if path.endswith("b.js") else "x"))

    def post(self, url, headers, data, timeout):
        self.log.append("post")
        known = headers["next-action"] == NEW
        return SimpleNamespace(
            status_code=self.status if known else 409, text=answer(self.usage) if known else "",
            headers={} if known else {"x-nextjs-action-not-found": "1"})


@pytest.fixture
def config():
    config = load_config()
    config.cookies_file.parent.mkdir(parents=True, exist_ok=True)
    config.cookies_file.write_text("hatch_sess=test")
    yield config
    config.cookies_file.unlink()


def test_id_is_found_once_and_again_after_a_release(config):
    site = Site()
    found = read_usage(config, site)
    assert (found["plan"], found["used_percent"], found["resets_at"]) == ("Free plan", 1, 1799293371)
    site.log.clear()
    read_usage(config, site)
    assert site.log == ["post"]
    (config.state_dir / "usage-action").write_text("40" + "cd" * 20)
    site.log.clear()
    assert read_usage(config, site)["used_percent"] == 1
    assert site.log[:2] == ["post", "page"] and site.log[-1] == "post"


def test_unlimited_plan_has_no_percentage(config):
    found = read_usage(config, Site({"state": "UNLIMITED", "percentUsed": 0}))
    assert found["used_percent"] is None and found["resets_at"] is None


def test_problems_are_told_without_the_login(config, monkeypatch, capsys):
    with pytest.raises(UsageError, match="HTTP 500"):
        read_usage(config, Site(status=500))
    broken = Site()

    def fail(*args, **kwargs):
        raise OSError("Cookie: hatch_sess=test")

    broken.post = broken.get = fail
    with pytest.raises(UsageError) as error:
        read_usage(config, broken)
    assert "hatch_sess" not in str(error.value)
    monkeypatch.setattr("museai_acp.usage.read_usage", lambda config: (_ for _ in ()).throw(UsageError("no")))
    assert cli.main(["usage", "--json"]) == 1
    assert capsys.readouterr().out == ""


def test_not_signed_in():
    with pytest.raises(UsageError, match="museai-acp login"):
        read_usage(load_config(), Site())
