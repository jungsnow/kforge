import textwrap

from kforge import knowledge, museum
from kforge.config import Beam, load_op
from kforge.prompt import PromptCtx, build_task

CARD = textwrap.dedent("""\
    +++
    title = "Demo attention kernel"
    slug = "demo-attn"
    arch = ["gfx942"]
    lang = "hip"
    ops = ["attention", "sparse-mla"]
    bottleneck = ["memory"]
    techniques = ["xcd-remap", "lazy-rescale"]
    numbers = "none published"
    +++

    # Demo attention kernel

    ## What it is
    A gather attention kernel. It keeps rows of one request on one XCD.

    ## Techniques
""")

LESSON = textwrap.dedent("""\
    +++
    title = "Conditional prefetch kills the ring"
    tags = ["register-ring-prefetch", "gather"]
    summary = "Issue ring loads unconditionally or the compiler waits on vmcnt(0)."
    +++
    ## Situation
""")


def write_kb(repo):
    (repo / "museum" / "demo-attn").mkdir(parents=True)
    (repo / "museum" / "demo-attn" / "CARD.md").write_text(CARD)
    (repo / "knowledge" / "lessons" / "ring.md").write_text(LESSON)
    (repo / "knowledge" / "PRIORS.md").write_text("# Priors\n\n## gfx942 LDS\nTags: lds-swizzle, gfx942\n64 KB per CU.\n")


def test_cards_index_and_reading_list(repo):
    write_kb(repo)
    cards = museum.cards(repo)
    assert cards[0].title == "Demo attention kernel"
    assert cards[0].summary.startswith("A gather attention kernel.")
    assert "xcd-remap" in cards[0].tags
    idx = museum.write_index(repo).read_text()
    assert "[Demo attention kernel](demo-attn/CARD.md)" in idx
    rl = knowledge.reading_list(repo, {"gather", "xcd-remap", "gfx942", "sparse-mla"})
    assert [d.kind for d in rl] == ["lesson", "card", "prior"]
    assert knowledge.reading_list(repo, {"moe"}) == []


def ctx(repo, rows=(), **kw):
    if not (repo / "museum" / "demo-attn").exists():
        write_kb(repo)
    base = dict(attempt_id="0042", beam=Beam("w8", "structural", 1, "8 waves x 16 heads"),
                parent={"id": "0040", "dir": "attempts/0040"}, rules="RULES-TEXT", contract="CONTRACT-TEXT",
                board=[{"case": "P100k_s20", "target": True, "us": 15100.0, "prod_us": 55400.0, "sol_us": 9000.0}],
                rows=list(rows), graveyard=["- [0007] (w8) triple-buffer K — regress: P100k_s20 -4.1%"],
                notes=["focus on 100K"], reading=knowledge.reading_list(repo, {"gather"}))
    base.update(kw)
    return PromptCtx(**base)


def test_task_has_the_curated_sections(repo):
    op = load_op(repo, "demo")
    text = build_task(op, ctx(repo), repo)
    for s in ("RULES-TEXT", "CONTRACT-TEXT", "8 waves x 16 heads", "| P100k_s20 | yes | 15100.0 | 3.67x | 60% |",
              "triple-buffer K", "focus on 100K", "knowledge/lessons/ring.md"):
        assert s in text, s
    human = build_task(op, ctx(repo, beam=Beam("human", "human"), idea="use 32x32x8 MFMA"), repo)
    assert "use 32x32x8 MFMA" in human


def test_task_never_shows_hidden_settings_and_stays_bounded(repo):
    p = repo / "ops" / "demo" / "op.toml"
    p.write_text(p.read_text().replace("seeds = [1, 2]", "seeds = [1, 2]\nsecret_isl = 54321"))
    op = load_op(repo, "demo")
    rows = [{"id": f"{i:04d}", "beam": "w8" if i % 2 else "exploit", "verdict": "near_miss", "objective": 0.01,
             "idea": "x" * 200, "reasons": ["r" * 200]} for i in range(500)]
    text = build_task(op, ctx(repo, rows=rows), repo)
    assert "54321" not in text
    assert len(text) < 60_000


def test_rules_use_the_op_file_names(repo):
    from conftest import REPO
    from kforge.prompt import rules_for
    rules = (REPO / "prompts" / "attempt.md").read_text()
    op = load_op(repo, "demo")
    text = rules_for(op, rules)
    assert "Edit `kernel.cu`." in text and "`kernel.parent.cu`" in text and "flags.txt" not in text
    toy = load_op(REPO, "toy_softmax")
    assert "Edit `kernel.py`." in rules_for(toy, rules)
    assert "flags.txt" in rules_for(load_op(REPO, "mv5243"), rules)
