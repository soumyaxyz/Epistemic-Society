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
    MAX_POSTING_LIST,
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


def test_report_share_reflects_largest_group():
    a = msg("m1", "a@enron.com", DISTINCTIVE, "2001-01-01T10:00:00+00:00", thread_id="t1")
    b = msg("m2", "b@enron.com", OTHER, "2001-01-02T10:00:00+00:00", thread_id="t1")
    c = msg("m3", "c@enron.com", "something else entirely, unrelated to both", "2001-01-03T10:00:00+00:00")

    _, report = resolve_dependency_groups([a, b, c])

    assert report.largest_group_size == 2
    assert report.largest_group_share == 2 / 3
