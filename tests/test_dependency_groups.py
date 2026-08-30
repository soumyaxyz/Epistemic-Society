"""Tests for dependency-group resolution (PLAN.md Phase 5.7 prerequisite).

The property under test is the one the partition contract actually depends on
(docs/dataset_audit.md): a quoted/duplicate/thread family must land in one
group, so a holdout boundary can never cut through one. Over-grouping is the
intended failure mode, but not unboundedly -- the boilerplate guard is tested
explicitly, since a shared disclaimer merging the whole corpus into one group
would destroy the partition just as surely as under-grouping would.
"""

from __future__ import annotations

from calibration.dependency_groups import (
    MAX_DISTINCT_OWN_SENDERS,
    MAX_POSTING_LIST,
    _distinctive,
    resolve_dependency_groups,
    split_own_and_quoted,
)
from calibration.schema import Message

# Comfortably over MIN_DISTINCTIVE_LEN (40 chars) once normalized.
DISTINCTIVE = "the quarterly gas position report is attached for your review"
OTHER = "please confirm the counterparty limits before the close of business"


def msg(
    mid: str,
    sender: str,
    body: str,
    timestamp: str,
    thread_id: str | None = None,
    subject: str = "",
    recipients: tuple[str, ...] = ("b@enron.com",),
) -> Message:
    return Message(
        message_id=mid,
        sender=sender,
        recipients=recipients,
        timestamp=timestamp,
        subject=subject,
        body=body,
        thread_id=thread_id if thread_id is not None else f"thread-{mid}",
        source_corpus="enron",
    )


def test_split_detects_notes_style_unprefixed_quote():
    """Enron's Lotus Notes export used a separator with the original text
    following unprefixed -- the case '>' matching alone would miss entirely."""
    body = f"Sounds good to me.\n\n-----Original Message-----\nFrom: a\n\n{DISTINCTIVE}"

    own, quoted = split_own_and_quoted(body)

    assert "Sounds good to me." in own
    assert any(DISTINCTIVE in line for line in quoted)
    assert not any(DISTINCTIVE in line for line in own)


def test_split_detects_caret_prefixed_quote():
    body = f"Agreed.\n> {DISTINCTIVE}"

    own, quoted = split_own_and_quoted(body)

    assert "Agreed." in own
    assert any(DISTINCTIVE in line for line in quoted)


def test_quoted_text_links_reply_to_original_across_different_subjects():
    """The load-bearing case for Enron: no References header, and the subject
    changed, so only the quoted body can establish the link."""
    original = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00", subject="Gas position")
    reply = msg(
        "m2",
        "b@enron.com",
        f"Looks fine.\n\n-----Original Message-----\n{DISTINCTIVE}",
        "2001-01-01T11:00:00+00:00",
        subject="totally different subject",
    )

    assignment, report = resolve_dependency_groups([original, reply])

    assert assignment["m1"] == assignment["m2"]
    assert report.total_groups == 1
    assert report.quote_links == 1


def test_group_id_is_the_earliest_message():
    original = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00")
    reply = msg(
        "m2",
        "b@enron.com",
        f"ok\n> {DISTINCTIVE}",
        "2001-01-01T11:00:00+00:00",
    )

    assignment, _ = resolve_dependency_groups([reply, original])  # deliberately out of order

    assert assignment["m1"] == "m1"
    assert assignment["m2"] == "m1"


def test_quote_link_is_backward_in_time_only():
    """A message cannot be quoting text that did not exist yet; linking
    forward would merge families through coincidental repetition."""
    later_original = msg("m_late", "a@enron.com", DISTINCTIVE, "2001-06-01T10:00:00+00:00")
    earlier = msg("m_early", "b@enron.com", f"ok\n> {DISTINCTIVE}", "2001-01-01T10:00:00+00:00")

    assignment, report = resolve_dependency_groups([later_original, earlier])

    assert assignment["m_early"] != assignment["m_late"]
    assert report.quote_links == 0


def test_unrelated_messages_stay_in_separate_groups():
    a = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00")
    b = msg("m2", "b@enron.com", OTHER, "2001-01-02T10:00:00+00:00")

    assignment, report = resolve_dependency_groups([a, b])

    assert assignment["m1"] != assignment["m2"]
    assert report.total_groups == 2


def test_shared_thread_id_groups_messages():
    a = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00", thread_id="t1")
    b = msg("m2", "b@enron.com", OTHER, "2001-01-02T10:00:00+00:00", thread_id="t1")

    assignment, report = resolve_dependency_groups([a, b])

    assert assignment["m1"] == assignment["m2"]
    assert report.thread_id_links == 1


def test_duplicate_body_from_same_sender_groups():
    """The same physical message re-exported into two custodians' folders
    under different Message-IDs -- Message-ID dedup in the parser misses this."""
    a = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00")
    b = msg("m2", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00")

    assignment, report = resolve_dependency_groups([a, b])

    assert assignment["m1"] == assignment["m2"]
    assert report.duplicate_links == 1


def test_same_send_event_still_merges_regardless_of_recipient_order():
    """The same physical message re-exported into two custodians' folders
    has an identical recipient list but not necessarily the same on-disk
    order -- the recipient key must be order-insensitive."""
    a = msg(
        "m1",
        "a@enron.com",
        DISTINCTIVE,
        "2001-01-01T10:00:00+00:00",
        recipients=("b@enron.com", "c@enron.com"),
    )
    b = msg(
        "m2",
        "a@enron.com",
        DISTINCTIVE,
        "2001-01-01T10:00:00+00:00",
        recipients=("c@enron.com", "b@enron.com"),
    )

    assignment, report = resolve_dependency_groups([a, b])

    assert assignment["m1"] == assignment["m2"]
    assert report.duplicate_links == 1


def test_templated_body_from_same_sender_does_not_merge_across_recipients():
    """A prolific sender re-using an identical short cover-note template
    ('Attached please find the agreement for your review...') across many
    genuinely different messages, to different counterparties, at different
    times, must not fingerprint-link -- body text alone is not enough
    evidence of a physical duplicate, only of a shared habit. Real example,
    2026-08-30: carol.clair@enron.com's templated contract-review cover
    notes bridged thousands of unrelated deals together this way, and
    Apache's Maven release managers did the same with a "[VOTE] Release
    Maven X.Y.Z" template across dozens of different releases."""
    template = "attached please find the agreement for your review and call with any questions"
    a = msg(
        "m1",
        "carol.clair@enron.com",
        template,
        "2001-01-01T10:00:00+00:00",
        recipients=("counterparty1@example.com",),
    )
    b = msg(
        "m2",
        "carol.clair@enron.com",
        template,
        "2001-06-01T14:00:00+00:00",
        recipients=("counterparty2@example.com",),
    )

    assignment, report = resolve_dependency_groups([a, b])

    assert assignment["m1"] != assignment["m2"]
    assert report.duplicate_links == 0


def test_shared_disclaimer_does_not_merge_the_corpus():
    """A corporate disclaimer is long and passes the distinctiveness filter,
    but is written by hundreds of unrelated messages. Without the posting-list
    guard, one quoting message would merge every one of them into a single
    group and silently destroy the partition."""
    disclaimer = "this message contains confidential information intended only for the addressee"
    messages = [
        msg(
            f"d{i}",
            f"sender{i}@enron.com",
            f"unique body line number {i} about a wholly unrelated matter\n{disclaimer}",
            f"2001-01-01T{i // 60:02d}:{i % 60:02d}:00+00:00",
        )
        for i in range(MAX_POSTING_LIST + 10)
    ]
    quoter = msg(
        "q1",
        "z@enron.com",
        f"noted\n> {disclaimer}",
        "2001-06-01T10:00:00+00:00",
    )

    assignment, report = resolve_dependency_groups(messages + [quoter])

    assert report.suppressed_boilerplate_lines >= 1
    # Every disclaimer-bearing message stays in its own group, and the quoter
    # is not dragged in with them.
    assert report.total_groups == len(messages) + 1
    assert report.largest_group_size == 1
    assert assignment["q1"] != assignment["d0"]


def test_boilerplate_rare_as_own_text_but_often_quoted_is_still_suppressed():
    """A gateway-appended disclaimer might appear as *original* text on only
    a single outbound message, yet get quoted back by hundreds of unrelated
    reply chains. Counting only own-side frequency (as this guard did before
    2026-08-29) missed exactly this case and let it bridge a 55k-message
    giant component together on the real Enron corpus -- one rarely-original,
    often-quoted line chaining hundreds of otherwise-unrelated messages into
    a single dependency group via one shared original."""
    disclaimer = "this message contains confidential information intended only for the addressee"
    original = msg(
        "orig",
        "gateway@enron.com",
        f"the quarterly report you requested is attached\n{disclaimer}",
        "2001-01-01T00:00:00+00:00",
    )
    quoters = [
        msg(
            f"q{i}",
            f"sender{i}@enron.com",
            f"unrelated reply body number {i}\n> {disclaimer}",
            f"2001-06-01T{i // 60:02d}:{i % 60:02d}:00+00:00",
        )
        for i in range(MAX_POSTING_LIST + 10)
    ]

    assignment, report = resolve_dependency_groups([original] + quoters)

    assert report.suppressed_boilerplate_lines >= 1
    # None of the quoters should be merged with each other or with the
    # original purely on the strength of the shared disclaimer.
    assert report.largest_group_size == 1
    assert len({assignment[f"q{i}"] for i in range(MAX_POSTING_LIST + 10)}) == MAX_POSTING_LIST + 10


def test_line_independently_authored_by_many_senders_is_suppressed():
    """A popular .sig quote or template line, each sender's *own* text (not a
    quote), appears well under MAX_POSTING_LIST times total -- so the
    frequency guard alone wouldn't catch it -- but is independently "written"
    by many distinct senders, which is not organic reuse at 40+ characters.
    Real example, Apache corpus, 2026-08-29: literary .sig quotes bridged a
    254k-message giant component this way even after the frequency fix."""
    sig_quote = "be not afraid of growing slowly, be only afraid of standing still today"
    authors = [
        msg(
            f"a{i}",
            f"person{i}@apache.org",
            f"unrelated message body number {i} about a wholly different topic\n{sig_quote}",
            f"2001-01-01T{i // 60:02d}:{i % 60:02d}:00+00:00",
        )
        for i in range(MAX_DISTINCT_OWN_SENDERS + 2)
    ]

    assignment, report = resolve_dependency_groups(authors)

    assert report.suppressed_boilerplate_lines >= 1
    assert report.largest_group_size == 1
    assert len({assignment[f"a{i}"] for i in range(MAX_DISTINCT_OWN_SENDERS + 2)}) == len(authors)


def test_automated_sender_text_never_anchors_a_link():
    """jira@/bugzilla@/jenkins@-style bot senders regenerate near-identical
    ticket/build text across thousands of unrelated tickets -- that text must
    never anchor a quote or duplicate link, even well under both suppression
    thresholds. Real example, Apache corpus, 2026-08-29: jira@apache.org
    alone contributed 44k messages to a 254k-message giant component."""
    template = "please review and vote on the release candidate for this component"
    bot_messages = [
        msg(f"bot{i}", "jira@apache.org", f"ticket {i} update\n{template}", f"2001-01-01T00:{i:02d}:00+00:00")
        for i in range(2)
    ]
    human_quoting_bot = msg(
        "h1",
        "human@apache.org",
        f"following up\n> {template}",
        "2001-06-01T10:00:00+00:00",
    )

    assignment, report = resolve_dependency_groups(bot_messages + [human_quoting_bot])

    assert report.quote_links == 0
    assert report.duplicate_links == 0
    assert len({assignment["bot0"], assignment["bot1"], assignment["h1"]}) == 3


def test_quote_overlap_ratio_ignores_a_diluted_boilerplate_match():
    """A quoting message that shares ONE boilerplate line with an unrelated
    original, but whose quoted block is MOSTLY genuine content copied from a
    different message, should link to the genuine source -- not the
    boilerplate line's owner. Requiring a majority of the quoted block's
    distinctive lines to trace back to the same candidate (MIN_QUOTE_OVERLAP)
    is what makes that distinction; matching on any single shared line, as
    before, would incorrectly merge the boilerplate owner in too."""
    disclaimer = "this confidentiality notice applies to every message sent from this account"
    real_line_1 = "the vendor contract renewal terms are attached for your review before friday"
    real_line_2 = "please flag any pricing discrepancies compared to last year's agreement text"

    boilerplate_owner = msg("o1", "gateway@enron.com", disclaimer, "2001-01-01T00:00:00+00:00")
    real_source = msg("r1", "a@enron.com", f"{real_line_1}\n{real_line_2}", "2001-01-01T01:00:00+00:00")
    quoter = msg(
        "q1",
        "b@enron.com",
        f"ok\n> {real_line_1}\n> {real_line_2}\n> {disclaimer}",
        "2001-01-01T02:00:00+00:00",
    )

    assignment, report = resolve_dependency_groups([boilerplate_owner, real_source, quoter])

    assert assignment["q1"] == assignment["r1"]
    assert assignment["q1"] != assignment["o1"]


def test_stack_trace_line_numbers_are_normalized_before_suppression_counts():
    """The same library frame differs in exact line number across dependency
    versions ('ThreadPoolExecutor.java:907' vs ':830'), so without
    normalizing the number away, each version is a separate hash that stays
    individually under MAX_DISTINCT_OWN_SENDERS while collectively still
    bridging unrelated bug reports. Blanking the line number collapses them
    back to one hash so the existing suppression can actually see the
    repeat."""
    frame = "at java.util.concurrent.threadpoolexecutor$worker.run(threadpoolexecutor.java:{})"
    authors = [
        msg(
            f"a{i}",
            f"dev{i}@apache.org",
            f"unrelated bug report body number {i} about a completely different failure\n"
            f"{frame.format(800 + i)}",
            f"2001-01-01T{i // 60:02d}:{i % 60:02d}:00+00:00",
        )
        for i in range(MAX_DISTINCT_OWN_SENDERS + 2)
    ]

    assignment, report = resolve_dependency_groups(authors)

    assert report.suppressed_boilerplate_lines >= 1
    assert report.largest_group_size == 1


def test_link_heavy_signature_line_is_not_distinctive():
    """A social/marketing signature block built mostly of URLs carries no
    authorship signal even when it isn't *purely* a bare URL -- the older
    'whole line is just a URL' rule missed lines like this one. Real
    example, Apache corpus, 2026-08-29."""
    line = "distinguished engineer <https://www.linkedin.com/company/example/> <https://github.com/example/>"

    assert _distinctive([line]) == []


def test_quoted_recipient_list_is_not_distinctive():
    """Lotus Notes drops the 'To:' keyword when forwarding, leaving a bare
    comma-separated address list with no header tag to match on -- detected
    structurally instead. Real example, Enron corpus, 2026-08-29."""
    line = "cook/hou/ect@ect, brent hendry/na/enron@enron, tana jones/hou/ect@ect, robert baker/hou/ect@ect"

    assert _distinctive([line]) == []


def test_report_share_reflects_largest_group():
    a = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00", thread_id="t1")
    b = msg("m2", "b@enron.com", OTHER, "2001-01-02T10:00:00+00:00", thread_id="t1")
    c = msg("m3", "c@enron.com", "something else entirely, unrelated to both", "2001-01-03T10:00:00+00:00")

    _, report = resolve_dependency_groups([a, b, c])

    assert report.largest_group_size == 2
    assert report.largest_group_share == 2 / 3
